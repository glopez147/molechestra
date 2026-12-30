"""MCPB.py <-> Psi4 bridge: the bonded model of a metal site without Gaussian.

MCPB.py (AmberTools; Li & Merz, J. Chem. Inf. Model. 56 (2016) 599) builds the
BONDED model of any metal site in four steps:

  -s 1  cuts out the small and large models and writes the QM inputs
  [QM]  small model: Opt + Freq  ->  .fchk with the Hessian
        large model: Merz-Kollman ESP  ->  .log
  -s 2  bond/angle constants of the metal by the Seminario method
  -s 3  RESP charges
  -s 4  tleap input

The [QM] step is the one MCPB only knows how to ask of Gaussian or GAMESS-US,
which are not freely downloadable. This module does it with Psi4 (LGPL,
`mcpb_worker.py` in the `molechestra-qm` env) and writes a .fchk and a .log with
EXACTLY what MCPB reads from them, so steps 2-4 run without touching MCPB.

What MCPB reads (pymsmt/mol/gauio.py, AmberTools 26):
  * from the .fchk: 'Current cartesian coordinates' (bohr) and 'Cartesian Force
    Constants' (lower triangle of the Hessian, Hartree/bohr^2);
  * from the .log: the 'Atomic Center' / 'ESP Fit Center' lines (angstrom, by
    columns) of the last 'Electrostatic Properties Using The SCF Density'
    section, and the 'Atom' / 'Fit' potentials of 'Electrostatic Properties
    (Atomic Units)'.

THE PARTIAL HESSIAN (the decision that makes this viable). Seminario builds each
constant with the 3x3 H_AB blocks of the bonded atoms, and MCPB only fits the
terms that touch the metal (M-L, L-M-L', M-L-X). All those blocks come out of
displacing the METAL and its atoms closer than `cut_off`: displacing L gives the
whole row H[., L], which contains L-X. In 1OKL that is 6 atoms -> 36 gradients
instead of 456 (21 h -> ~1 h). Verified WITHOUT QM: with the Gaussian Hessian of
the official tutorial, zeroing every other block, MCPB gives an IDENTICAL
frcmod. It holds if every ligand is displaced: the active ones are taken over
the input geometry AND the optimised one, because an opt can push a ligand
beyond the cut_off (F83: OE1 of Glu72 in 5CPA, 2.18 -> 3.06 A, came out with
k = 0). A bond to the metal with k <= 0 aborts after -s 2
(check_metal_constants).
"""
from __future__ import annotations

import json
import logging
import math
import re
import shutil
import subprocess
import time
from pathlib import Path

from .errors import PreflightError, StageError
from .metal_elements import MCPB_CATIONS

LOG = logging.getLogger("molechestra")

BOHR = 0.52917721067
#: step of the central differences, in bohr (the Psi4 default)
DELTA = 0.005
#: elements that count as a metal of the small model (whose surroundings have
#: to be displaced): the cations pymsmt can read as an ion_ids atom, the single
#: source in metal_elements (F369). Before it was a list of its own, 32
#: elements, without the lanthanides among others (F368).
METALS = MCPB_CATIONS


# --------------------------------------------------------------------------- #
# Gaussian inputs written by MCPB -s 1                                         #
# --------------------------------------------------------------------------- #
def read_com(path: Path) -> dict:
    """Geometry, charge, multiplicity, level of theory and radii of a .com."""
    lines = Path(path).read_text().splitlines()
    i = 0
    while i < len(lines) and not lines[i].lstrip().startswith("#"):
        i += 1
    if i == len(lines):
        raise StageError(f"[mcpb] {path.name}: I cannot find the route line (#).")
    route = []
    while i < len(lines) and lines[i].strip():
        route.append(lines[i].strip())
        i += 1
    route = " ".join(route)
    m = re.search(r"#\w?\s+([A-Za-z0-9\-]+)/(\S+)", route)
    if not m:
        raise StageError(f"[mcpb] {path.name}: I do not understand the level of "
                         f"theory in '{route}'.")
    method, base = m.group(1), m.group(2)
    i += 1                                        # blank line
    while i < len(lines) and not lines[i].strip():
        i += 1
    i += 1                                        # title
    while i < len(lines) and not lines[i].strip():
        i += 1
    charge, mult = (int(x) for x in lines[i].split()[:2])
    i += 1
    symbols, xyz = [], []
    while i < len(lines) and lines[i].strip():
        p = lines[i].split()
        symbols.append(p[0])
        xyz.append([float(v) for v in p[-3:]])     # 'El [0|-1] x y z'
        i += 1
    radii = {}
    for l in lines[i:]:
        # 'Zn 1.456 !VDW radius of Zn2+ from Smith et al. ...' (AmberTools 26)
        p = l.split("!")[0].split()
        if len(p) == 2 and re.fullmatch(r"[A-Za-z]{1,2}", p[0]):
            try:
                radii[p[0].upper()] = float(p[1])
            except ValueError:
                pass
    return {"metodo": method, "base": base, "carga": charge, "mult": mult,
            "simbolos": symbols, "xyz": xyz, "radios": radii,
            "opt": bool(re.search(r"\bOpt\b", route, re.IGNORECASE))}


def active_atoms(symbols: list[str], xyz: list, cutoff: float, *,
                   input_xyz: list | None = None) -> list[int]:
    """Metals + every atom within `cutoff` of a metal (the MCPB cut_off), in the
    optimised geometry OR in the input one. MCPB defines the site bonds over the
    input one (SITE_small.pdb): a ligand that the opt pushes beyond the cutoff
    is still a ligand, and if it is not displaced its Hessian block stays zero
    and its constant comes out 0.0 (F83, Glu72 of 5CPA)."""
    metals = [i for i, s in enumerate(symbols) if s.upper() in METALS]
    if not metals:
        raise StageError("[mcpb] the small model has no metal at all.")
    act = set(metals)
    for geo in (xyz, input_xyz or xyz):
        for m in metals:
            for i, c in enumerate(geo):
                if math.dist(c, geo[m]) <= cutoff:
                    act.add(i)
    return sorted(act)


# --------------------------------------------------------------------------- #
# What MCPB reads                                                              #
# --------------------------------------------------------------------------- #
def _fchk_block(name: str, values) -> list[str]:
    out = [f"{name:<40}   R   N={len(values):>12}"]
    for s in range(0, len(values), 5):
        out.append("".join(f"{v:16.8E}" for v in values[s:s + 5]))
    return out


def write_fchk(path: Path, symbols, xyz_ang, hess) -> None:
    """Minimal .fchk: geometry (bohr) + lower triangle of the Hessian."""
    n3 = 3 * len(symbols)
    coords = [v / BOHR for c in xyz_ang for v in c]
    tri = [hess[a][b] for a in range(n3) for b in range(a + 1)]
    lines = ["MCPB.py <- Psi4 (molechestra/mcpb.py)", "FREQ RB3LYP",
              f"Number of atoms                            I     {len(symbols):>12}"]
    lines += _fchk_block("Current cartesian coordinates", coords)
    lines += _fchk_block("Cartesian Force Constants", tri)
    Path(path).write_text("\n".join(lines) + "\n")


#: centres (atoms + points) that fit in the I5 of the .log and the .esp of MCPB
MAX_CENTRES = 99999


def check_columns(xyz_ang) -> None:
    """Every coordinate has to fit in the F10.6 that MCPB reads by columns:
    -99.999999 to 999.999999 (a three-digit negative takes 11)."""
    for c in xyz_ang:
        if any(v <= -99.9999995 or v >= 999.9999995 for v in c):
            raise StageError(f"[mcpb] coordinate {list(c)} outside the F10.6 "
                             "column MCPB reads: translate the structure so "
                             "that the site ends up at coordinates > -100 A.")


def write_esp_log(path: Path, xyz_ang, points_ang, esp_au) -> None:
    """The two sections of the Gaussian .log that get_esp_from_gau reads.

    MCPB reads the coordinates by COLUMNS (line[32:42], [42:52], [52:62]):
    the index goes in I5 right next to the label, as in Gaussian, so that up to
    99999 centres nothing shifts (5CPA has 47264 points; F76), and a coordinate
    that does not fit in F10.6 aborts instead of shifting the columns."""
    if len(xyz_ang) + len(points_ang) > MAX_CENTRES:
        raise StageError(f"[mcpb] {len(xyz_ang) + len(points_ang)} ESP centres: "
                         "the index does not fit in the I5 column MCPB reads.")
    check_columns([*xyz_ang, *points_ang])
    L = [" Psi4 (molechestra/mcpb.py) - only the ESP sections that MCPB reads", "",
         " **********************************************************************",
         "",
         "            Electrostatic Properties Using The SCF Density",
         "",
         " **********************************************************************",
         ""]
    for i, (x, y, z) in enumerate(xyz_ang, 1):
        L.append(f"       Atomic Center{i:5d} is at {x:10.6f}{y:10.6f}{z:10.6f}")
    for i, (x, y, z) in enumerate(points_ang, len(xyz_ang) + 1):
        L.append(f"      ESP Fit Center{i:5d} is at {x:10.6f}{y:10.6f}{z:10.6f}")
    L += ["", "              Electrostatic Properties (Atomic Units)", "",
          " -----------------------------------------------------------------",
          "    Center     Electric         -------- Electric Field --------",
          "               Potential          X             Y             Z",
          " -----------------------------------------------------------------"]
    for i in range(1, len(xyz_ang) + 1):
        L.append(f"{i:5d} Atom     {0.0:10.6f}")       # MCPB does not use it
    for i, v in enumerate(esp_au, len(xyz_ang) + 1):
        L.append(f"{i:5d} Fit      {v:10.6f}")
    L.append(" -----------------------------------------------------------------")
    Path(path).write_text("\n".join(L) + "\n")


# --------------------------------------------------------------------------- #
# Running the worker                                                           #
# --------------------------------------------------------------------------- #
def _launch(py: Path, job: dict, folder: Path, name: str):
    from .resp import qm_environment
    # absolute: the worker runs with cwd=carpeta, and a relative one (that of
    # the pipeline, -o w_X) got duplicated (w_X/mcpb/psi4/opt/w_X/mcpb/...)
    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    job_file = folder / f"{name}.json"
    job = dict(job, carpeta=str(folder),
                   salida=str(folder / f"{name}_res.json"))
    job_file.write_text(json.dumps(job), encoding="utf-8")
    # F361: the child gets its own copy of the handle; the parent closes its
    # one as soon as the worker is launched (or failed to launch). Before, it
    # stayed open for the whole run (on Windows it blocks deleting the folder)
    with open(folder / f"{name}.stdout", "w") as log:
        proc = subprocess.Popen(
            [str(py), "-m", "molechestra.mcpb_worker", str(job_file)],
            stdout=log, stderr=subprocess.STDOUT,
            env=qm_environment(), cwd=str(folder))
    return proc, job_file


#: F132/F295: what the worker output carries when the Davidson of the stability
#: analysis did not converge: the Psi4 error ("hessian eigenvectors"), the
#: TypeError Psi4 1.11 raises instead of it, and the worker's own message
STABILITY_MARKS = ("hessian eigenvectors", "SCFConvergenceError.__init__()",
                   "Davidson of its stability analysis did not converge")

#: F295: converged reference orbitals whose stability analysis did not finish
#: (the same suffix as mcpb_worker.ASIDE_SUFFIX, which is not imported here)
ASIDE_SUFFIX = "_sin_estabilidad.npy"


#: F360: seconds between two rounds of poll() over the workers. Operational,
#: not scientific: it only bounds how late a failure (or the end) is noticed,
#: and the workers last minutes to hours
WAIT_POLL_SECONDS = 2.0
#: F360: seconds a worker gets to exit after terminate() before kill().
#: Operational too: Psi4 runs inside the worker process, SIGTERM ends it
TERMINATE_GRACE_SECONDS = 30.0


def _wait(procs) -> list[dict]:
    """Waits for the Psi4 workers and returns their results in the order of
    `procs`. F360: they are polled together, so the first one that fails is
    reported as soon as it ends (before, a serial wait() reported a failed
    grads1 only after grads0 had finished, hours later); and whatever the way
    out (that failure, Ctrl-C, any exception), the workers still alive are
    stopped, so no Psi4 keeps its cores after the stage aborted."""
    procs = list(procs)
    out: list = [None] * len(procs)
    pending = list(range(len(procs)))
    try:
        while pending:
            for i in list(pending):
                p, job_file = procs[i]
                rc = p.poll()
                if rc is None:
                    continue
                pending.remove(i)
                out[i] = _worker_result(rc, job_file)
            if pending:
                time.sleep(WAIT_POLL_SECONDS)
    finally:
        _stop_workers([procs[i] for i in pending])
    return out


def _stop_workers(alive) -> None:
    """F360: terminate the workers still running, give them
    TERMINATE_GRACE_SECONDS to exit and kill the ones that do not."""
    alive = [(p, jf) for p, jf in alive if p.poll() is None]
    if not alive:
        return
    LOG.warning("mcpb: stopping %d Psi4 worker(s) still running: %s",
                len(alive), ", ".join(jf.name for _, jf in alive))
    for p, _ in alive:
        try:
            p.terminate()
        except OSError:                 # it ended in between
            pass
    for p, job_file in alive:
        try:
            p.wait(timeout=TERMINATE_GRACE_SECONDS)
        except subprocess.TimeoutExpired:
            LOG.warning("mcpb: %s did not exit %.0f s after terminate: kill",
                        job_file.name, TERMINATE_GRACE_SECONDS)
            try:
                p.kill()
                p.wait(timeout=TERMINATE_GRACE_SECONDS)
            except (OSError, subprocess.TimeoutExpired):
                LOG.error("mcpb: %s (pid %s) is still alive after kill: "
                          "check it by hand", job_file.name,
                          getattr(p, "pid", "?"))


def _worker_result(rc: int, job_file: Path) -> dict:
    """The result of one finished worker, or StageError with the diagnosis
    of its output (F131/F132/F295/F297/F302/F307)."""
    base = str(job_file.with_suffix(""))
    res = Path(base + "_res.json")
    if rc != 0 or not res.exists():
        everything = Path(base + ".stdout").read_text(errors="replace").strip()
        tail = everything.splitlines()[-5:]
        extra = ""
        if any(m in everything for m in STABILITY_MARKS):
            # F132: the Davidson of the stability analysis also raises
            # SCFConvergenceError, with the SCF already converged; Psi4
            # 1.11 turns it into a TypeError (F295)
            extra = (
                f"\n[mcpb] The SCF converged; what did not converge is the "
                f"Davidson of the stability analysis (Psi4, "
                f"stability_analysis check). Its limit is SOLVER_MAXITER, "
                f"which Psi4 1.11 does not pass to it (fixed 60) and "
                f"molechestra does (--mcpb-stability-maxiter, F296). On "
                f"resuming (molechestra all --from param ...) the reference "
                f"and the ESP of the large model start from their "
                f"converged orbitals if the worker could save them "
                f"(F295/F297), and then the broken-symmetry guess is not "
                f"rebuilt; if what failed was the broken-symmetry SCF "
                f"itself, it is redone from the high-spin guess. See "
                f"{base}.psi4.out and F132/F295/F297 in ANALISIS.md.")
        elif "SCFConvergenceError" in everything and "F307" in everything:
            # F307: the ladder of convergence aids ran and none converged
            extra = (
                f"\n[mcpb] It was the SCF, which did not converge, and "
                f"neither did any step of the ladder of convergence aids "
                f"(F307: SOSCF, damping, level shift; each step and its "
                f"result are the '[mcpb] F307' lines above and in "
                f"{base}.stdout, the iterations in {base}.psi4.out). The "
                f"values of the aids can be set with 'psi4_scf_options' "
                f"in the MCPB input (they win over the ladder). See F307 "
                f"in ANALISIS.md.")
            if "in _bs_guess" in everything:
                # F302: say which SCF it was
                extra += ("\n[mcpb] It died building the broken-symmetry "
                          "state (high-spin SCF or the BS one from its "
                          "orbitals, F260/F301), before any Hessian.")
        elif "SCFConvergenceError" in everything and "in _bs_guess" in everything:
            # F302: it died building the broken-symmetry state (high spin
            # -> BS guess -> SCF following the instability), not in a
            # Hessian displacement
            extra = (
                f"\n[mcpb] It was the broken-symmetry SCF (F260): high-spin "
                f"SCF, then the BS one from its orbitals, rotated along "
                f"each negative stability eigenvalue. Each attempt and its "
                f"'Running SCF again' are in {base}.psi4.out; the spins "
                f"asked for are the 'broken_symmetry' key of the MCPB "
                f"input. Before F301 every rotation shared ONE MAXITER. "
                f"Convergence aids: 'psi4_scf_options' (F260). See F301 "
                f"in ANALISIS.md.")
        elif "SCFConvergenceError" in everything:
            # F131: say WHAT failed and how to go on, not just the traceback
            extra = (
                f"\n[mcpb] It was the SCF, which did not converge: the "
                f"energy per iteration is in {base}.psi4.out. The Hessian "
                "displacements start from the orbitals of the reference "
                "(psi4/ref); if the reference itself failed, it is its SCF "
                "from SAD. On resuming (molechestra all --from param ...) an "
                "already converged reference is reused. See F131 in "
                "ANALISIS.md.")
        raise StageError(f"[mcpb] the Psi4 worker failed ({job_file.name}, "
                         f"rc={rc}):\n    " + "\n    ".join(tail) + extra)
    return read_result(res)


def read_result(path):
    """The `_res.json` of a worker, with a clear error if it is truncated.

    F362: a result that cost hours of QM used to come out as a raw
    JSONDecodeError. `mcpb_worker.write_result` writes it atomically, so a
    truncated file means something interrupted an OLD run (before that fix) or
    the disk filled up.
    """
    path = Path(path)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise StageError(
            f"[mcpb] the result of the worker ({path.name}) could not be "
            f"read: {e}.\n"
            "  It is written atomically since F362, so a truncated one comes "
            "from a run interrupted before that fix, or from a full disk.\n"
            f"  Delete {path.name} and resume: the step is recomputed."
        ) from e


#: what defines the reference: if any of this changes, its orbitals are no use
REF_KEY = ("simbolos", "xyz", "carga", "mult", "metodo", "base")


def _scf_keys(mod: dict) -> dict:
    """F307/F308: what every Psi4 job carries about the SCF besides the model:
    the aids turned off (--mcpb-no-scf-aids) and the user's psi4_scf_options.
    Neither defines the state (they change how the SCF gets there), so they
    are not in REF_KEY; absent when not used, so the jobs of earlier runs are
    the same."""
    out = {}
    if mod.get("ayudas_scf") is False:
        out["ayudas_scf"] = False
    if mod.get("scf"):
        out["scf"] = dict(mod["scf"])
    return out


def scf_user_options(inp: dict) -> dict:
    """F308: `psi4_scf_options` of the MCPB input, with or without
    broken_symmetry (before, it was only read inside that key and ignored in
    silence without it)."""
    from . import broken_symmetry
    try:
        return broken_symmetry.parse_scf_options(inp.get("psi4_scf_options"))
    except ValueError as err:
        raise StageError(f"[mcpb] {err}") from None


def _log_aids(what: str, aids, *, extra: str = "") -> None:
    """F307: an SCF rescued by convergence aids is never silent."""
    if not aids:
        return
    ok = [a for a in aids if a.get("convergio")]
    LOG.warning("mcpb: the SCF of %s did not converge on its own; it converged "
                "with the convergence aid '%s' %s (steps tried: %s). Its state "
                "was checked like any other SCF%s. See F307.", what,
                ok[-1]["escalon"] if ok else "?",
                ok[-1].get("opciones") if ok else "",
                [a["escalon"] for a in aids], extra)


def _checked(r: dict) -> str:
    """F307: what was checked on a rescued SCF, for the warning."""
    if r.get("estabilidad"):
        return (f" (stability eigenvalues {r['estabilidad']}, <S^2> "
                f"{r.get('s2')} expected {r.get('s2_esperado')})")
    return (" (closed shell: Psi4 has no stability analysis for RKS with a "
            "functional, only E and the absence of a fall back to SAD were "
            f"checked; E = {r.get('energia')} Ha)")


def scf_reference(py: Path, mod: dict, folder: Path, *, cores: int,
                   memory: str, stability_maxiter: int | None = None) -> dict:
    """F131: SCF on the undisplaced geometry of the small model. Its orbitals
    are the guess (GUESS READ) of every Hessian displacement. If there already
    is a converged reference for the same model (a run that failed later on), it
    is reused.

    F295: if the SCF converged but its stability analysis did not finish, the
    worker left the converged orbitals aside; the reference is redone from
    them (and analysed again) instead of from SAD."""
    d = Path(folder).resolve() / "ref"
    job_file, res = d / "ref.json", d / "ref_res.json"
    orbitals = d / "ref_orbitales.npy"
    job = {"tarea": "ref", **{k: mod[k] for k in REF_KEY},
               "nucleos": cores, "memoria": memory,
               "orbitales": str(orbitals), **_scf_keys(mod)}
    if stability_maxiter:
        # F296: it does not define the reference (a converged Davidson gives
        # the same eigenvalue), so it is not in REF_KEY
        job["estabilidad_maxiter"] = int(stability_maxiter)
    if mod.get("bs"):
        job["bs"] = mod["bs"]                                       # F260

    def same_model() -> bool:
        previous = json.loads(job_file.read_text(encoding="utf-8"))
        return (all(previous.get(k) == job[k] for k in REF_KEY)
                and previous.get("bs") == job.get("bs"))
    if job_file.exists() and res.exists() and orbitals.exists():
        if same_model():
            r = read_result(res)
            # with multiplicity 1 there is no analysis to do on it (F132)
            if "estabilidad" in r or int(mod["mult"]) == 1:
                LOG.info("mcpb: reusing the already converged reference SCF "
                         "(%s, E = %.8f Ha)", orbitals, r["energia"])
                return dict(r, orbitales=str(orbitals))
            # F132: converged before the stability analysis. The SCF is redone
            # from ITS orbitals (a copy: the worker rewrites `orbitales` only
            # if the reference turns out to be stable)
            guess = d / "ref_guess.npy"
            shutil.copyfile(orbitals, guess)
            job["guess"] = str(guess)
            LOG.info("mcpb: the saved reference (E = %.8f Ha) has no stability "
                     "analysis (F132): its SCF is redone from its orbitals to "
                     "do it", r["energia"])
    from_aside, previous_aside = _resume_from_aside(
        d, "ref", job, lambda: job_file.exists() and same_model(),
        stability_maxiter, "the reference")
    res.unlink(missing_ok=True)
    LOG.info("mcpb: reference SCF of the small model (%s/%s, charge %s, "
             "multiplicity %s): its orbitals start every displacement",
             mod["metodo"], mod["base"], mod["carga"], mod["mult"])
    from .progress import heartbeat
    with heartbeat("reference SCF"):
        (r,) = _wait([_launch(py, job, d, "ref")])
    LOG.info("mcpb: reference E = %.8f Ha in %s iterations (%.1f min), "
             "<S^2> %s (expected %s); stability eigenvalues %s",
             r["energia"], r.get("iteraciones"),
             (r.get("segundos") or 0) / 60, r.get("s2"), r.get("s2_esperado"),
             r.get("estabilidad") or "not asked for (closed shell)")
    _log_aids("the reference", r.get("ayudas_scf"),
              extra=_checked(r))                                    # F307
    _log_restart(from_aside, previous_aside, r)
    return dict(r, orbitales=str(orbitals))


def _resume_from_aside(d: Path, stem: str, job: dict, same_model,
                       stability_maxiter, what: str) -> tuple[bool, dict]:
    """F295 (reference) / F297 (ESP of the large model): if the worker left
    aside the converged orbitals of an SCF whose stability analysis did not
    finish (`<stem>_orbitales_sin_estabilidad.npy` in `d`) and they are of
    THIS model (`same_model()`), the job starts from a copy of them
    (`<stem>_guess.npy`); otherwise they are deleted, so nobody resumes from
    them later on. Refuses to resume with a Davidson limit that already
    failed. Returns (resumed, what is known about them)."""
    aside = d / (f"{stem}_orbitales" + ASIDE_SUFFIX)
    meta = aside.with_suffix(".json")
    previous = (json.loads(meta.read_text(encoding="utf-8"))
                if meta.exists() else {})
    if not aside.exists():
        return False, {}
    if "guess" in job or not same_model():
        # orbitals of ANOTHER model (or superseded): nobody may resume from
        # them later on
        aside.unlink()
        meta.unlink(missing_ok=True)
        return False, {}
    failed = previous.get("maxiter")
    if failed and (not stability_maxiter
                   or int(stability_maxiter) <= int(failed)):
        # the Davidson guess (orbital energy differences) is deterministic:
        # the same limit fails the same way again
        raise StageError(
            f"[mcpb] the stability analysis of {what} already failed with "
            f"{failed} Davidson iterations (last residual "
            f"{previous.get('residuo')}; table in "
            f"{d / (stem + '.psi4.out')}). Resuming with the same limit "
            f"repeats it: pass --mcpb-stability-maxiter larger than "
            f"{failed}. If the table shows the subspace ('guess vectors') no "
            f"longer growing, a larger limit will not help either. See "
            f"F295/F296/F297 in ANALISIS.md.")
    guess = d / f"{stem}_guess.npy"
    shutil.copyfile(aside, guess)
    job["guess"] = str(guess)
    LOG.info("mcpb: the SCF of %s of this model converged but its stability "
             "analysis did not finish (F295/F297): it is redone from its "
             "converged orbitals (%s) and analysed again", what, aside)
    return True, previous


def _log_restart(from_aside: bool, previous: dict, r: dict) -> None:
    """F295 (review): restarted from the orbitals left aside, it should be the
    same state; no tolerance with a source, it is only reported."""
    if from_aside and previous.get("energia") is not None:
        LOG.info("mcpb: restarted from the orbitals left aside: E = %.8f Ha "
                 "against %.8f Ha before (difference %.2e Ha)",
                 r["energia"], previous["energia"],
                 r["energia"] - previous["energia"])


def partial_hessian(py: Path, mod: dict, active: list[int], folder: Path,
                     *, processes: int, cores: int, memory: str,
                     delta: float = DELTA,
                     stability_maxiter: int | None = None) -> list[list[float]]:
    """Hessian (Hartree/bohr^2) with ONLY the columns of the active atoms, by
    central differences of analytic gradients; the rest stays at 0 (Seminario
    does not use it for the metal terms: see the module docstring)."""
    n = len(mod["simbolos"])
    n3 = 3 * n
    d_ang = delta * BOHR
    geoms, idx = [], []
    for a in active:
        for k in range(3):
            for s in (+1, -1):
                g = [list(c) for c in mod["xyz"]]
                g[a][k] += s * d_ang
                geoms.append(g)
                idx.append([3 * a + k, s])
    processes = max(1, min(processes, len(geoms)))
    ref = scf_reference(py, mod, folder, cores=processes * cores,
                         memory=memory, stability_maxiter=stability_maxiter)
    if mod.get("energia_opt") is not None:
        # F132: the reference starts from SAD, not from the optking orbitals;
        # if it fell into another state, the geometry is not stationary for the
        # state of the Hessian. No tolerance with a source: it is reported.
        # F307 (review): if an SCF of the opt needed convergence aids, the
        # opt may have followed another surface: this is the only check of it,
        # so it is a WARNING (still no tolerance with a source)
        log = LOG.warning if mod.get("opt_ayudas") else LOG.info
        log("mcpb: same geometry: E(final opt) = %.8f Ha, "
            "E(reference) = %.8f Ha (difference %.2e Ha)%s",
            mod["energia_opt"], ref["energia"],
            ref["energia"] - mod["energia_opt"],
            "; the optimisation was rescued by SCF convergence aids (F307): "
            "a difference beyond the SCF convergence means another state"
            if mod.get("opt_ayudas") else "")
    LOG.info("mcpb: partial Hessian: %d active atoms out of %d -> %d gradients "
             "%s/%s in %d process(es) x %d thread(s)", len(active), n,
             len(geoms), mod["metodo"], mod["base"], processes, cores)
    base = {"tarea": "grads", "simbolos": mod["simbolos"],
            "carga": mod["carga"], "mult": mod["mult"],
            "metodo": mod["metodo"], "base": mod["base"],
            "nucleos": cores, "memoria": memory,
            "orbitales": ref["orbitales"], **_scf_keys(mod)}
    if mod.get("bs"):
        base["bs"] = mod["bs"]                                      # F260
        if ref.get("espines_fe"):
            # F307 (review): a rescued displacement keeps these valences
            base["espines_ref"] = ref["espines_fe"]
    procs = []
    try:
        for p in range(processes):
            sel = list(range(p, len(geoms), processes))
            procs.append(_launch(py, dict(base, nombre=f"grads{p}",
                                          geometrias=[geoms[i] for i in sel],
                                          indices=[idx[i] for i in sel]),
                                 folder / f"grads{p}", f"grads{p}"))
    except BaseException:
        # F360: a launch that fails must not orphan the ones already running
        _stop_workers(procs)
        raise
    t0 = time.time()
    from .progress import gradient_progress, heartbeat
    with heartbeat("partial Hessian", detail=lambda: gradient_progress(
            Path(folder).resolve(), len(geoms))):
        res = _wait(procs)
    LOG.info("mcpb: %d gradients in %.1f min", len(geoms),
             (time.time() - t0) / 60)
    g = {}
    for r in res:
        for x in r["resultados"]:
            g[tuple(x["i"])] = x["grad"]
    # informative (F131): every displacement has to be in the state of the
    # reference; a large jump in energy would give it away
    dev = [abs(x["energia"] - ref["energia"]) for r in res
           for x in r["resultados"] if x.get("energia") is not None]
    its = [x["iteraciones"] for r in res for x in r["resultados"]
           if x.get("iteraciones") is not None]
    for r in res:
        for x in r["resultados"]:
            if x.get("ayudas_scf"):
                # F307: no tolerance with a source for |dE|: it is reported
                _log_aids(f"the displacement {x['i']}", x["ayudas_scf"],
                          extra=f" (E - E(reference) = "
                                f"{x['energia'] - ref['energia']:.2e} Ha, "
                                f"<S^2> {x.get('s2')} against "
                                f"{ref.get('s2')} of the reference"
                                f"{', stability ' + str(x['estabilidad']) if x.get('estabilidad') else ', closed shell: no stability analysis'})")
    _check_rescued_pairs(res, delta)                                # F307
    if dev:
        LOG.info("mcpb: |E(displaced) - E(reference)| max %.2e Ha; "
                 "SCF iterations per displacement %s-%s (reference %s)",
                 max(dev), min(its, default="?"), max(its, default="?"),
                 ref.get("iteraciones"))
    H = [[0.0] * n3 for _ in range(n3)]
    cols = sorted({c for c, _ in g})
    for c in cols:
        gp, gm = g[(c, 1)], g[(c, -1)]
        for i in range(n3):
            H[i][c] = (gp[i] - gm[i]) / (2.0 * delta)
    # symmetrise: the rows of the active columns; where both are active, the
    # average (finite differences do not give an exactly symmetric matrix)
    active_cols = set(cols)
    for c in cols:
        for i in range(n3):
            if i in active_cols:
                if i < c:
                    v = 0.5 * (H[i][c] + H[c][i])
                    H[i][c] = H[c][i] = v
            else:
                H[c][i] = H[i][c]
    asym = max((abs(H[i][c] - H[c][i]) for c in cols for i in cols), default=0)
    LOG.debug("mcpb: residual asymmetry %.2e", asym)
    return H


def pair_residuals(res: list[dict], delta: float) -> dict:
    """F307 (review): energy-gradient consistency of each central-difference
    pair: E(+h) - E(-h) against h (g+ + g-) on the displaced coordinate,
    which agree to O(h^3) when both displacements are on the same surface
    (h = delta bohr, g in Hartree/bohr). Returns {column: (residual Ha,
    rescued?)}."""
    by = {}
    for r in res:
        for x in r["resultados"]:
            by[tuple(x["i"])] = x
    out = {}
    for (c, sgn), xp in by.items():
        if sgn != 1 or (c, -1) not in by:
            continue
        xm = by[(c, -1)]
        if xp.get("energia") is None or xm.get("energia") is None:
            continue
        resid = abs((xp["energia"] - xm["energia"])
                    - delta * (xp["grad"][c] + xm["grad"][c]))
        out[c] = (resid, bool(xp.get("ayudas_scf") or xm.get("ayudas_scf")))
    return out


def _check_rescued_pairs(res: list[dict], delta: float) -> None:
    """F307 (review): a displacement rescued by convergence aids that landed
    on another state breaks the consistency of its pair. Its residual is
    compared with the LARGEST residual of the pairs that needed no aid (the
    scale of the O(h^3) error and the numerical noise of this very Hessian);
    above it, the run stops. That comparison, with no factor, is our decision:
    there is no tolerance with a source. With every pair rescued there is
    nothing to compare against: it is only reported."""
    pairs = pair_residuals(res, delta)
    plain = [r for r, rescued in pairs.values() if not rescued]
    bad = {c: r for c, (r, rescued) in pairs.items() if rescued}
    if not bad:
        return
    if not plain:
        LOG.warning("mcpb: every displacement pair needed SCF convergence "
                    "aids; energy-gradient residuals %s Ha with nothing to "
                    "compare them with (F307)", bad)
        return
    worst = max(plain)
    over = {c: r for c, r in bad.items() if r > worst}
    LOG.info("mcpb: energy-gradient consistency of the rescued pairs %s Ha "
             "against at most %.2e Ha in the %d pairs without aids (F307)",
             {c: f"{r:.2e}" for c, r in bad.items()}, worst, len(plain))
    if over:
        raise StageError(
            f"[mcpb] a Hessian displacement rescued by SCF convergence aids "
            f"is not on the surface of the others: E(+h) - E(-h) and "
            f"h (g+ + g-) disagree by {over} Ha in its pair, more than the "
            f"largest disagreement of the {len(plain)} pairs without aids "
            f"({worst:.2e} Ha). Its SCF probably converged to another state. "
            f"Set the aids by hand with psi4_scf_options, or turn them off "
            f"with --mcpb-no-scf-aids, and resume. See F307 in ANALISIS.md.")


def optimise(py: Path, mod: dict, folder: Path, *, cores: int,
              memory: str) -> dict:
    LOG.info("mcpb: optimising the small model (%d atoms, %s/%s). It is the "
             "longest part of the calculation.", len(mod["simbolos"]),
             mod["metodo"], mod["base"])
    from .progress import opt_progress, heartbeat
    with heartbeat("optimisation of the small model",
                detail=lambda: opt_progress(Path(folder).resolve() / "opt")):
        (r,) = _wait([_launch(py, {"tarea": "opt",
                                   "simbolos": mod["simbolos"],
                                   "xyz": mod["xyz"], "carga": mod["carga"],
                                   "mult": mod["mult"],
                                   "metodo": mod["metodo"],
                                   "base": mod["base"], "nucleos": cores,
                                   "memoria": memory, **_scf_keys(mod),
                                   **({"bs": mod["bs"]} if mod.get("bs")
                                      else {})},                   # F260
                              folder / "opt", "opt")])
    LOG.info("mcpb: optimisation in %.1f min", r["segundos"] / 60)
    for aids in r.get("ayudas_scf") or []:                          # F307
        _log_aids("a step of the optimisation", aids,
                  extra=" afterwards: the reference SCF on the final geometry")
    return dict(mod, xyz=r["xyz"], energia_opt=r.get("energia"),
                **({"opt_ayudas": True} if r.get("ayudas_scf") else {}))


def metal_mulliken(symbols, charges) -> dict[str, list[float]]:
    """{element: [Mulliken charges]} of the METALS of the model, in order.

    F402: it is the value needed to follow the protocol of Henriques et al.
    2013 (doi 10.1021/jp3082134), which imposes the metal charge inside the
    RESP fit because the ESP determines it poorly for buried atoms. F400
    measured it on our haem c: moving the Fe by 1.14 e changes the quality of
    the fit by 1 %.
    """
    from .metal_elements import MCPB_CATIONS
    if len(symbols) != len(charges):
        raise StageError(
            f"[mcpb] Psi4 returned {len(charges)} Mulliken charges for "
            f"{len(symbols)} atoms: none of them can be assigned.")
    out: dict[str, list[float]] = {}
    for s, q in zip(symbols, charges):
        el = str(s).strip().upper()
        if el in MCPB_CATIONS:
            out.setdefault(el, []).append(round(float(q), 6))
    return out


def large_esp(py: Path, mod: dict, folder: Path, *, cores: int,
               memory: str, density: float, points=None,
               stability_maxiter: int | None = None) -> dict:
    LOG.info("mcpb: ESP of the large model (%d atoms, %s/%s, radii %s)",
             len(mod["simbolos"]), mod["metodo"], mod["base"], mod["radios"])
    d = Path(folder).resolve() / "esp"
    job = {"tarea": "esp", "simbolos": mod["simbolos"],
           "xyz": mod["xyz"], "carga": mod["carga"],
           "mult": mod["mult"], "metodo": mod["metodo"],
           "base": mod["base"], "nucleos": cores,
           "memoria": memory, "radios": mod["radios"],
           "densidad": density, "puntos": points,
           # the .log takes no more centres (F76)
           "max_puntos": MAX_CENTRES - len(mod["simbolos"]),
           **_scf_keys(mod),                                        # F307
           **({"estabilidad_maxiter": int(stability_maxiter)}
              if stability_maxiter else {}),                        # F296
           **({"bs": mod["bs"]} if mod.get("bs") else {})}          # F260

    def same_model() -> bool:
        # what defines its SCF (the radii and the points only define the grid)
        job_file = d / "esp.json"
        if not job_file.exists():
            return False
        previous = json.loads(job_file.read_text(encoding="utf-8"))
        return (all(previous.get(k) == job[k] for k in REF_KEY)
                and previous.get("bs") == job.get("bs"))
    # F297: its converged orbitals, if an earlier attempt left them aside
    from_aside, previous_aside = _resume_from_aside(
        d, "esp", job, same_model, stability_maxiter,
        "the ESP of the large model")
    from .progress import heartbeat
    with heartbeat("ESP of the large model"):
        (r,) = _wait([_launch(py, job, d, "esp")])
    LOG.info("mcpb: ESP on %d points (SCF %.1f min, E = %s Ha, <S^2> %s, "
             "expected %s); stability eigenvalues %s", len(r["puntos"]),
             r["segundos"]["scf"] / 60, r.get("energia"), r.get("s2"),
             r.get("s2_esperado"),
             r.get("estabilidad") or "not asked for (closed shell)")
    _log_aids("the ESP of the large model", r.get("ayudas_scf"),
              extra=_checked(r))                                    # F307
    _log_restart(from_aside, previous_aside, r)                     # F297
    return r


# --------------------------------------------------------------------------- #
# Orchestration                                                                #
# --------------------------------------------------------------------------- #
def read_mcpb_input(path: Path) -> dict:
    out = {}
    for l in Path(path).read_text().splitlines():
        p = l.split()
        if len(p) >= 2 and not l.lstrip().startswith("#"):
            out[p[0].lower()] = p[1:]
    return out


def qm_cores(args) -> int:
    """--mcpb-nucleos (`molechestra mcpb`) > --resp-cores (pipeline) > all but two.
    Before F84 the pipeline ignored --resp-cores."""
    from . import resp
    return int(getattr(args, "mcpb_nucleos", None)
               or getattr(args, "resp_cores", None) or resp._cores())


def constants_step(args) -> str:
    """`-s 2` (Seminario, the MCPB default) or `-s 2e` (empirical)."""
    return "2e" if getattr(args, "mcpb_fc", None) == "empirical" else "2"


#: the only metal MCPB.py's empirical mode knows. Source: the tables that
#: `fcfit_ep_bond` reads in `pymsmt/mcpb/gene_final_frcmod_file.py` are
#: `Zn-N.txt`, `Zn-O.txt` and `Zn-S.txt`, and anything else raises
#: "Not support metal ion other than Znic in current version" (AmberTools 26).
EMPIRICAL_METALS = ("ZN",)


def _ion_element(input_file: Path) -> tuple[str | None, str]:
    """(element of the metal, name of the file it was read from).

    The element comes from the `.mol2` of `ion_mol2files`, not from the file
    NAME: a package may call it anything."""
    inp = read_mcpb_input(input_file)
    files = inp.get("ion_mol2files") or []
    if not files:
        return None, ""
    name = files[0]
    path = Path(input_file).parent / name
    try:
        from . import mol2io
        atoms, _ = mol2io.read(path)
        a = atoms[0]
        # the Tripos type ("FE", or "C.3" for an organic atom); the name is the
        # fallback for a file that leaves the type blank
        el = (a["type"].split(".")[0] or a["name"]).strip().upper()
        return (el or None), name
    except Exception:
        return None, name


def check_empirical_metal(input_file: Path, args) -> None:
    """F445: `--mcpb-fc empirical` only exists for zinc. Stop BEFORE the QM.

    MCPB.py fits the empirical constants from tables that only cover Zn-N,
    Zn-O and Zn-S. With any other metal it dies in `-s 2e`, which runs AFTER
    the SCF and the ESP: on 2026-11-27 an Fe run burned ~53 min of QM per state
    before failing, with a pymsmt message that does not name the flag that
    caused it."""
    if constants_step(args) != "2e":
        return                                  # Seminario works for any metal
    element, name = _ion_element(input_file)
    if element is None:
        raise PreflightError(
            f"[mcpb] --mcpb-fc empirical: the metal could not be read from "
            f"'{name or 'ion_mol2files'}' of {Path(input_file).name}, and that "
            "mode only works with zinc.\n"
            "  molechestra does not guess here: the empirical constants die inside "
            "MCPB.py AFTER the whole QM (an hour or more), so the answer has "
            "to be known before spending it.\n"
            "  Fix the ion file, or use the default --mcpb-fc seminario.")
    if element not in EMPIRICAL_METALS:
        raise PreflightError(
            f"[mcpb] --mcpb-fc empirical with {element}: MCPB.py's empirical "
            f"mode only knows {', '.join(EMPIRICAL_METALS)}.\n"
            "  It fits the metal-ligand constants from tables that only exist "
            "for Zn-N, Zn-O and Zn-S (pymsmt, gene_final_frcmod_file.py); with "
            f"{element} it aborts with 'Not support metal ion other than "
            "Znic'.\n"
            "  That failure happens in step 2e, AFTER the SCF and the ESP, so "
            "molechestra stops here instead of letting you spend the QM first.\n"
            "  Use the default --mcpb-fc seminario (the Hessian, which works "
            f"for {element}). If you only want the CHARGES and not the "
            "constants, --mcpb-steps qm,3 skips the step that fails.")


def water_angle(args) -> str:
    """The H-O-H of a ligand water (F87): Seminario from the Hessian or the
    `hw-ow-hw` of gaff2.dat. The explicit flag wins; otherwise the default
    FOLLOWS THE MODE (F87 amendment, scientific review):

      * with the small model OPTIMISED the Hessian is that of a stationary
        point, Seminario is legitimate and it also includes the metal ->
        'seminario';
      * with `--mcpb-fc empirical` AND `--mcpb-no-opt` the Hessian would be that
        of a NON stationary point (in 5CPA that same Hessian gave a Zn-O with a
        negative k, F86) and EZAFF does not need it for anything else: the fixed
        and citable value of gaff2.dat is better than an ill-conditioned k, and
        that way the empirical mode needs no QM of the small model -> 'gaff2'.

    The two options are within the spread of the AMBER files for that same term
    (frcmod.spcfw 37.95; gaff2.dat 56.51; parm99EP and frcmod.tip4pfb 100.0
    kcal/mol/rad2), so the choice is not one of accuracy but of failure mode."""
    explicit = getattr(args, "mcpb_water_angle", None)
    if explicit:
        return explicit
    if constants_step(args) == "2e" and getattr(args, "mcpb_no_opt", False):
        return "gaff2"
    return "seminario"


def needs_hessian(args) -> bool:
    """With -s 2e MCPB does not read the fchk (gene_by_empirical_way uses the
    small.pdb): if on top of that the H-O-H comes from gaff2.dat, nobody uses
    the QM of the small model (opt and Hessian) (F87)."""
    return not (constants_step(args) == "2e" and water_angle(args) == "gaff2")


def _qm_fingerprint(folder: Path, input_file: Path, args) -> str:
    """What defines the QM: the two Gaussian inputs that -s 1 writes and whether
    it optimises.

    Whether the Hessian is needed does NOT go in: a folder with the Hessian AND
    the ESP is just as good for a run that only needs the ESP, and marking it
    forced the ~57 min of the ESP to be repeated when the water angle changed to
    gaff2. Who decides whether the QM is enough is `run`, looking at whether
    the files are there."""
    import hashlib
    g = read_mcpb_input(input_file).get("group_name", ["MOL"])[0]
    h = hashlib.sha256()
    for f in (f"{g}_small_opt.com", f"{g}_large_mk.com"):
        p = folder / f
        h.update(p.read_bytes() if p.exists() else b"")
    h.update(str(bool(getattr(args, "mcpb_no_opt", False))).encode())
    # F260: only when present, so that the stamps of earlier runs stay valid
    bs = read_mcpb_input(input_file).get("broken_symmetry")
    if bs:
        h.update(("broken_symmetry " + " ".join(bs)).encode())
    return h.hexdigest()


def _stamp_has_hessian(folder: Path, stamp: dict) -> bool:
    """Whether the stamped QM included the Hessian of the small model (F97). The
    fingerprint does not say so (F87 amendment), so it goes separately in the
    stamp. An old stamp without the key: the summary written along with it is
    looked at (`psi4_mcpb.json` carries 'hessiano' since F87); with neither of
    the two it is from before F87, when the QM always included the Hessian."""
    if "hessiano" in stamp:
        return bool(stamp["hessiano"])
    previous = folder / "psi4_mcpb.json"
    if previous.exists():
        return bool(json.loads(previous.read_text()).get("hessiano", True))
    return True


def broken_symmetry_job(inp: dict, small: dict, large: dict) -> dict | None:
    """F260: the `broken_symmetry <hs_mult> <Fe...>` key of the MCPB input
    (MCPB.py ignores it), checked against both QM models before any QM: the
    multiplicity has to be reachable and the Fe ordinals have to exist in
    both."""
    from . import broken_symmetry
    try:
        bs = broken_symmetry.parse_spec(inp.get(broken_symmetry.KEY))
        if not bs:
            return None
        for mod in (small, large):
            broken_symmetry.n_flip(bs["hs_mult"], int(mod["mult"]))
            broken_symmetry.flip_atoms(mod["simbolos"], bs["flip"])
        scf = broken_symmetry.parse_scf_options(inp.get("psi4_scf_options"))
        if scf:
            bs["scf"] = scf
    except ValueError as err:
        raise StageError(f"[mcpb] {err}") from None
    LOG.info("mcpb: broken symmetry (F260): high-spin multiplicity %d, the "
             "spins of Fe %s flip (multiplicity %s of the models)",
             bs["hs_mult"], bs["flip"], small["mult"])
    return bs


def qm(folder: Path, input_file: Path, *, args, opt: bool = True,
       small_model: bool = True) -> dict:
    """The [QM] step between `MCPB.py -s 1` and `-s 2`: leaves
    <g>_small_opt.fchk and <g>_large_mk.log in `folder`. Returns a summary for
    state/methods. With `modelo_chico=False` only the ESP of the large model is
    done (F87)."""
    from . import resp
    py = resp.interpreter(args)
    ok, why = resp.available(args)
    if not ok:
        raise PreflightError(f"[mcpb] Psi4 is needed: {why}")
    inp = read_mcpb_input(input_file)
    g = inp.get("group_name", ["MCPB"])[0]
    cutoff = float(inp.get("cut_off", ["2.8"])[0])
    total_cores = qm_cores(args)
    processes = int(getattr(args, "mcpb_procesos", None) or
                   max(1, min(4, total_cores // 6)))
    cores = max(1, total_cores // processes)
    memory = getattr(args, "mcpb_memoria", None) or "16 GB"
    # F296: limit of the Davidson of the stability analysis (None: SOLVER_MAXITER
    # of Psi4)
    stab_maxiter = getattr(args, "mcpb_stability_maxiter", None)
    qmdir = folder / "psi4"

    small = read_com(folder / f"{g}_small_opt.com")
    large = read_com(folder / f"{g}_large_mk.com")
    check_columns(large["xyz"])          # before hours of QM (F76)
    bs = broken_symmetry_job(inp, small, large)                    # F260
    if bs:
        small["bs"] = large["bs"] = bs
    user_scf = scf_user_options(inp)                               # F308
    if user_scf:
        small["scf"] = large["scf"] = user_scf
        LOG.info("mcpb: psi4_scf_options of the input for every SCF: %s",
                 user_scf)
    if getattr(args, "mcpb_no_scf_aids", False):                   # F307
        small["ayudas_scf"] = large["ayudas_scf"] = False
        LOG.info("mcpb: --mcpb-no-scf-aids: an SCF that does not converge "
                 "aborts without trying the convergence aids (F307)")
    t0 = time.time()
    input_xyz = small["xyz"]
    optimised = bool(small_model and opt and small["opt"])
    active = []
    if optimised:
        small = optimise(py, small, qmdir, cores=total_cores,
                          memory=memory)
    if small_model:
        active = active_atoms(small["simbolos"], small["xyz"], cutoff,
                                 input_xyz=input_xyz)
        H = partial_hessian(py, small, active, qmdir, processes=processes,
                             cores=cores, memory=memory,
                             stability_maxiter=stab_maxiter)
        write_fchk(folder / f"{g}_small_opt.fchk", small["simbolos"],
                      small["xyz"], H)
    else:
        LOG.info("mcpb: empirical constants and H-O-H from gaff2.dat: the small "
                 "model is neither optimised nor has its Hessian computed "
                 "(MCPB does not use it); only the ESP of the large model "
                 "(F87).")

    if large["opt"]:
        LOG.warning("mcpb: the input asks to optimise the LARGE model "
                    "(large_opt 1); the bridge computes the ESP on the input "
                    "geometry (the crystal one), as with large_opt 0.")
    r = large_esp(py, large, qmdir, cores=total_cores, memory=memory,
                   density=float(getattr(args, "mcpb_densidad", None) or 6.0),
                   stability_maxiter=stab_maxiter)
    write_esp_log(folder / f"{g}_large_mk.log", large["xyz"],
                     r["puntos"], r["esp"])
    return {"grupo": g, "metodo": f"{small['metodo']}/{small['base']}",
            "psi4": r.get("psi4"), "atomos_chico": len(small["simbolos"]),
            "activos": len(active), "atomos_grande": len(large["simbolos"]),
            "puntos_esp": len(r["puntos"]), "optimizado": optimised,
            "hessiano": bool(small_model), "minutos": round((time.time() - t0) / 60, 1),
            **({"mulliken_metales": metal_mulliken(large["simbolos"],
                                                   r["mulliken"])}
               if r.get("mulliken") else {}),                       # F402
            **({"broken_symmetry": bs, "espines_fe_esp": r.get("espines_fe")}
               if bs else {})}                                      # F260


# --------------------------------------------------------------------------- #
# `molechestra mcpb`: the whole of MCPB.py with Psi4                                #
# --------------------------------------------------------------------------- #
STEPS = ("1", "qm", "2", "3", "4")


def _force_g16(input_file: Path) -> None:
    """The bridge writes outputs in Gaussian format: MCPB has to read them as
    such (software_version g16)."""
    lines = input_file.read_text().splitlines()
    for i, l in enumerate(lines):
        p = l.split()
        if p and p[0].lower() == "software_version":
            if len(p) > 1 and p[1].lower() in ("g03", "g09", "g16"):
                return
            LOG.warning("mcpb: %s asks for software_version %s; the Psi4 "
                        "bridge writes outputs in Gaussian format -> it is "
                        "changed to g16.", input_file.name,
                        p[1] if len(p) > 1 else "?")
            lines[i] = "software_version g16"
            input_file.write_text("\n".join(lines) + "\n")
            return
    lines.append("software_version g16")
    input_file.write_text("\n".join(lines) + "\n")


def run_qm(folder: Path, input_file: Path, args, steps=STEPS) -> dict | None:
    """The requested steps of MCPB.py, with the QM done by Psi4. Returns the
    summary of the QM (or None if that step was not run)."""
    from .shell import run
    _force_g16(input_file)
    summary = None
    for step in STEPS:
        if step not in steps:
            continue
        if step == "qm":
            fprint = _qm_fingerprint(folder, input_file, args)
            stamp = folder / "qm_hecha.json"
            g = read_mcpb_input(input_file).get("group_name", ["MOL"])[0]
            fchk = folder / f"{g}_small_opt.fchk"
            previous_stamp = (json.loads(stamp.read_text()) if stamp.exists()
                            else {})
            done = (previous_stamp.get("huella") == fprint
                     and (not needs_hessian(args)
                          or (_stamp_has_hessian(folder, previous_stamp)
                              and fchk.exists()))
                     and (folder / f"{g}_large_mk.log").exists())
            if done:
                previous = folder / "psi4_mcpb.json"
                summary = (json.loads(previous.read_text()) if previous.exists()
                           else {})
                LOG.info("mcpb: the QM is already done in %s with the same "
                         "inputs: it is not repeated.",
                         folder.name)
                continue
            with_hessian = needs_hessian(args)
            if not with_hessian and fchk.exists():
                # an fchk from an earlier QM is from ANOTHER geometry or from
                # other inputs: let nobody read it as if it were from this one
                # (F97)
                fchk.unlink()
            summary = qm(folder, input_file, args=args,
                         opt=not getattr(args, "mcpb_no_opt", False),
                         small_model=with_hessian)
            (folder / "psi4_mcpb.json").write_text(
                json.dumps(summary, indent=2), encoding="utf-8")
            stamp.write_text(json.dumps({"huella": fprint,
                                         "hessiano": with_hessian}))
            LOG.info("mcpb: QM with Psi4 ready (%s): %s", summary["metodo"],
                     json.dumps(summary))
        else:
            s_step = constants_step(args) if step == "2" else step
            run(["MCPB.py", "-i", input_file.name, "-s", s_step], stage="mcpb",
                cwd=folder, tag="MCPB.py")
            if step == "2":
                complete_water_angles(folder, input_file,
                                       method=water_angle(args))
                check_metal_constants(folder, input_file)
                if s_step == "2e":
                    outside = outside_ezaff(folder, input_file)
                    summary = dict(summary or {}, ezaff_fuera=outside)
    return summary


# --------------------------------------------------------------------------- #
# F80: the H-O-H angle of a ligand water                                       #
# --------------------------------------------------------------------------- #
# A water on the metal (5CPA) enters the model with the O retyped (OW -> Yn).
# TIP3P has no H-O-H angle (it is rigid through an HW-HW bond, frcmod.tip3p) and
# the WT1.mol2 of MCPB does not carry that bond, so tleap asks for HW-Yn-HW and
# MCPB does not write it: not even its own tleap.in builds the topology
# (measured, AmberTools 26).
# It is completed with the SAME Seminario of MCPB (gene_by_QM_fitting_sem of
# pymsmt, J. M. Seminario, Int. J. Quantum Chem. 60 (1996) 1271) over the same
# Hessian: the O is a ligand of the metal, so it is among the displaced atoms of
# the partial Hessian and the H[H,O] blocks the angle uses are complete.

def ligand_water_types(frcmod: Path) -> list[str]:
    """Types MCPB gave to the O of a ligand water: those that have a bond with
    HW (the water H, which no other residue uses) and are not OW. It comes from
    the frcmod and not from the fingerprint so that a site reused from the
    library, which does not save the fingerprint, can be checked too."""
    types = []
    for l in _section(frcmod, "BOND"):
        pair = [x.strip() for x in l[:5].split("-")]
        if len(pair) == 2 and "HW" in pair:
            o = pair[0] if pair[1] == "HW" else pair[1]
            if o not in ("HW", "OW") and o not in types:
                types.append(o)
    return types


def _section(frcmod: Path, name: str) -> list[str]:
    inside, out = False, []
    for l in Path(frcmod).read_text().splitlines():
        if not inside:
            inside = l.strip() == name
            continue
        if not l.strip():
            break
        out.append(l)
    return out


def missing_angles(frcmod: Path, types: list[str]) -> list[str]:
    """`HW-Yn-HW` that are not in the ANGL section of the final frcmod."""
    present = {l[:8].replace(" ", "") for l in _section(frcmod, "ANGL")}
    return [f"HW-{t}-HW" for t in types if f"HW-{t}-HW" not in present]


def pre_with_angles(pre: Path, angles: list[str], dest: Path) -> Path:
    """Copy of the MCPB pre.frcmod with `NON <angle>` at the start of ANGL (the
    columns get_misstyps reads: types at [4:6], [7:9], [10:12])."""
    out = []
    for l in Path(pre).read_text().splitlines():
        out.append(l)
        if l.strip() == "ANGL":
            out.extend(f"NON {a} " for a in angles)
    dest.write_text("\n".join(out) + "\n")
    return dest


#: the same thing `MCPB.py -s 2` does, with the pre.frcmod that asks for the
#: angle
_SEMINARIO = (
    "import json,sys\n"
    "from pymsmt.mcpb.gene_final_frcmod_file import gene_by_QM_fitting_sem\n"
    "gene_by_QM_fitting_sem(*json.loads(sys.argv[1]))\n")


def hoh_gaff2() -> tuple[float, float, Path]:
    """(k, theta0, file) of the `hw-ow-hw` of the gaff2.dat of the env (F87). It
    is read from the file: there is no number written in the code."""
    import os
    root = Path(os.environ.get("AMBERHOME") or os.environ.get("CONDA_PREFIX")
                or ".")
    f = root / "dat" / "leap" / "parm" / "gaff2.dat"
    if f.exists():
        for l in f.read_text(errors="replace").splitlines():
            # F95: the type field of an ANGLE is 3 atoms (8 characters); if a
            # '-' follows it is a dihedral and its columns are IDIVF/PK.
            if l[:8].replace(" ", "") == "hw-ow-hw" and l[8:9] != "-":
                try:
                    k, t = (float(x) for x in l[8:].split()[:2])
                except ValueError:
                    continue
                return k, t, f
    raise StageError(
        f"[mcpb] --mcpb-water-angle gaff2: I could not find the hw-ow-hw angle "
        f"in {f}. Check AMBERHOME (the AmberTools env) or use Seminario.")


def _insert_angles(final_frcmod: Path, new_lines: list[str]) -> None:
    out = []
    for l in final_frcmod.read_text().splitlines():
        out.append(l)
        if l.strip() == "ANGL":
            out.extend(new_lines)
    final_frcmod.write_text("\n".join(out) + "\n")


def complete_water_angles(folder: Path, input_file: Path,
                           method: str = "seminario") -> list[str]:
    """After `MCPB.py -s 2`: if there is a ligand water without HW-Yn-HW, the
    Seminario fit of MCPB is redone asking it for that angle too, or (F87, with
    method 'gaff2') the hw-ow-hw of gaff2.dat is inserted."""
    import sys

    from .shell import run
    inp = read_mcpb_input(input_file)
    g = inp.get("group_name", ["MOL"])[0]
    fp = folder / f"{g}_standard.fingerprint"
    final_frcmod = folder / f"{g}_mcpbpy.frcmod"
    if not final_frcmod.exists():
        return []
    missing = missing_angles(final_frcmod, ligand_water_types(final_frcmod))
    if not missing:
        return []
    if method == "gaff2":
        k, t, f = hoh_gaff2()
        new_lines = [f"{a:<8}{k:8.2f}{t:12.2f}    hw-ow-hw de gaff2.dat (F87)"
                  for a in missing]
        for l in new_lines:
            LOG.info("mcpb: %s (%s)", l.strip(), f)
        _insert_angles(final_frcmod, new_lines)
        return missing
    required = [folder / f"{g}_mcpbpy_pre.frcmod", fp,
                  folder / f"{g}_small.pdb", folder / f"{g}_small_opt.fchk"]
    if not all(f.exists() for f in required):
        raise StageError(
            f"[mcpb] the site frcmod is missing {', '.join(missing)} (ligand "
            "water) and neither the Hessian nor the MCPB models are there to "
            "get it from "
            f"({', '.join(f.name for f in required if not f.exists())})."
            " It is a site saved before F80: recompute it with "
            "--refresh-params.")
    LOG.info("mcpb: ligand water with no H-O-H angle in the MCPB frcmod (%s): "
             "it is taken by Seminario from the same Hessian (F80).",
             ", ".join(missing))
    pre = pre_with_angles(folder / f"{g}_mcpbpy_pre.frcmod", missing,
                          folder / f"{g}_mcpbpy_pre_agua.frcmod")
    aside = folder / f"{g}_mcpbpy_agua.frcmod"
    arguments = [f"{g}_small.pdb",
                  [int(x) for x in inp.get("ion_ids", [])],
                  int(inp.get("xstru", ["0"])[0]), fp.name, pre.name,
                  aside.name,
                  f"{g}_small_opt.fchk", f"{g}_small_fc.log",
                  inp.get("software_version", ["g16"])[0].lower(),
                  float(inp.get("scale_factor", ["1.0"])[0]),
                  int(inp.get("bondfc_avg", ["0"])[0]),
                  int(inp.get("anglefc_avg", ["0"])[0])]
    run([sys.executable, "-c", _SEMINARIO, json.dumps(arguments)],
        stage="mcpb", cwd=folder, tag="MCPB-agua")
    # from that fit only the water angle is taken and INSERTED into the MCPB
    # frcmod: with -s 2e the metal terms are the empirical ones and are left
    # alone
    bad, new_lines = [], []
    for a in missing:
        line = next((l for l in (_section(aside, "ANGL")
                                  if aside.exists() else [])
                      if l[:8].replace(" ", "") == a), None)
        if line is None or float(line[8:].split()[0]) <= 0:
            bad.append(a)
        else:
            new_lines.append(line)
            LOG.info("mcpb: %s", line.strip())
    if bad:
        raise StageError(
            f"[mcpb] Seminario did not give the {', '.join(bad)} angle of the "
            f"ligand water ({final_frcmod.name}). Without that term tleap does not build "
            "the topology; check that the water is in the small model and in "
            "the Hessian.")
    _insert_angles(final_frcmod, new_lines)
    return missing


def mcpb_cmd(ctx) -> None:
    """MCPB.py -s 1, the QM with Psi4, and -s 2/3/4, over an MCPB input."""
    a = ctx.args
    input_file = Path(getattr(a, "mcpb_input", "") or "")
    if not input_file.is_file():
        raise PreflightError("molechestra mcpb needs --mcpb-input FILE.in (the "
                             "MCPB.py input).")
    input_file = input_file.resolve()
    folder = input_file.parent
    requested = [x.strip() for x in str(getattr(a, "mcpb_steps", None)
                                      or ",".join(STEPS)).split(",") if x.strip()]
    bad = [x for x in requested if x not in STEPS]
    if bad:
        raise PreflightError(f"--mcpb-steps: {bad} do not exist. Steps: "
                             f"{', '.join(STEPS)}.")
    # F445: before spending the QM. Only when step 2 is actually going to run:
    # `--mcpb-steps qm,3` asks for the CHARGES, which do not go through the
    # empirical fit and are perfectly fine with any metal.
    if "2" in requested:
        check_empirical_metal(input_file, a)
    run_qm(folder, input_file, a, requested)
    LOG.info("mcpb: done in %s. With -s 4 <group>_tleap.in is left, to build "
             "the system.", folder)


def check_metal_constants(folder: Path, input_file: Path) -> None:
    """F83: a bond to the metal with k <= 0 in the MCPB frcmod is a missing
    Hessian block (or a ligand the opt let go), not chemistry: the pair is left
    out of the non-bonded terms with nothing holding it. It aborts."""
    g = read_mcpb_input(input_file).get("group_name", ["MOL"])[0]
    final_frcmod = folder / f"{g}_mcpbpy.frcmod"
    if not final_frcmod.exists():
        return
    bad = []
    for l in _section(final_frcmod, "BOND"):
        pair = [x.strip() for x in l[:5].split("-")]
        if len(pair) == 2 and any(re.fullmatch(r"M\d", x) for x in pair):
            k, r0 = (float(x) for x in l[5:].split()[:2])
            if k <= 0:
                bad.append(f"{l[:5].strip()} (k {k:.1f}, r0 {r0:.2f} A)")
    if bad:
        raise StageError(
            f"[mcpb] {final_frcmod.name}: bond(s) to the metal with no force constant: "
            f"{'; '.join(bad)}. Seminario gives 0 when the Hessian block of "
            "that pair is null: the ligand was not displaced in the partial "
            "Hessian, or the optimisation pushed it away from the metal "
            "(r0 > ~2.5 A). Check the optimised geometry (psi4/opt) against "
            "the crystal before using that site.")


def metal_distances(frcmod: Path) -> dict[str, float]:
    """{type pair: r0} of the bonds to the metal of an MCPB frcmod. With
    empirical constants the r0 is the distance of the input geometry and the k
    is a function of it, so this describes the first shell that frcmod was built
    with (F96)."""
    out: dict[str, float] = {}
    if not Path(frcmod).exists():
        return out
    for l in _section(frcmod, "BOND"):
        pair = [x.strip() for x in l[:5].split("-")]
        if len(pair) != 2 or not any(re.fullmatch(r"M\d", x) for x in pair):
            continue
        try:
            out[l[:5].strip()] = float(l[5:].split()[1])
        except (ValueError, IndexError):
            continue
    return out


#: element of the ligand, from the mass MCPB gives to the Yn type
_ELEMENT_BY_MASS = {14: "N", 16: "O", 32: "S"}


def outside_ezaff(folder: Path, input_file: Path) -> list[dict]:
    """M-L bonds whose r0 falls outside the distance range of the table with
    which EZAFF fits k(d) (`$AMBERHOME/dat/pymsmt/Zn-{N,O,S}.txt`; Yu, Li and
    Merz, JCTC 14 (2018) 242). There the constant is an EXTRAPOLATION of the
    exponential fit: it is warned about and 'methods' declares it (F86
    review)."""
    import os
    g = read_mcpb_input(input_file).get("group_name", ["MOL"])[0]
    final_frcmod = folder / f"{g}_mcpbpy.frcmod"
    if not final_frcmod.exists():
        return []
    masses = {}
    for l in _section(final_frcmod, "MASS"):
        p = l.split()
        if len(p) >= 2:
            try:
                masses[p[0]] = round(float(p[1]))
            except ValueError:
                continue
    tables = Path(os.environ.get("AMBERHOME") or os.environ.get("CONDA_PREFIX")
                  or ".") / "dat" / "pymsmt"
    out = []
    for l in _section(final_frcmod, "BOND"):
        pair = [x.strip() for x in l[:5].split("-")]
        metal = [x for x in pair if re.fullmatch(r"M\d", x)]
        if len(pair) != 2 or not metal:
            continue
        lig = pair[1] if pair[0] == metal[0] else pair[0]
        el = _ELEMENT_BY_MASS.get(masses.get(lig))
        table = tables / f"Zn-{el}.txt"
        if el is None or not table.exists():
            LOG.warning("mcpb: I could not locate the EZAFF table for %s (%s): "
                        "whether its constant is extrapolated was not checked.",
                        l[:5].strip(), table)
            continue
        ds = [float(x.split()[0]) for x in table.read_text().splitlines()
              if x.strip()]
        r0 = float(l[5:].split()[1])
        if not min(ds) <= r0 <= max(ds):
            out.append({"enlace": l[:5].strip(), "elemento": el,
                        "r0": round(r0, 3), "rango": [min(ds), max(ds)],
                        "arriba": r0 > max(ds),
                        "asintota": ezaff_asymptote(table)})
    for x in out:
        LOG.warning("mcpb: %s (Zn-%s, r0 %.2f A) is OUTSIDE the range of the "
                    "EZAFF table (%.3f-%.3f A): its constant is an "
                    "extrapolation of the fit, not a datum. It is declared in "
                    "'methods'.%s", x["enlace"], x["elemento"], x["r0"],
                    *x["rango"], _ezaff_direction(x))
    return out


def ezaff_asymptote(table: Path) -> float | None:
    """The `c` of the `a*exp(-b*d)+c` fit with which EZAFF interpolates k(d),
    with the SAME table and the same p0 as `getfc` of pymsmt: it is the value
    the extrapolation saturates at far from the table. None if it cannot be
    fitted."""
    try:
        import numpy
        from scipy.optimize import curve_fit
    except ImportError:                      # scipy is only in the real env
        return None
    x, y = [], []
    for line in Path(table).read_text().splitlines():
        p = line.split()
        if len(p) >= 2:
            try:
                x.append(float(p[0]))
                y.append(float(p[1]))
            except ValueError:
                continue
    if len(x) < 4:
        return None
    try:
        paras, _ = curve_fit(lambda d, a, b, c: a * numpy.exp(-b * d) + c,
                             numpy.array(x), numpy.array(y),
                             p0=[5e6, 5.5, 0.0], maxfev=10000)
    except (RuntimeError, ValueError):
        return None
    return round(float(paras[2]), 1)


def _ezaff_direction(x: dict) -> str:
    """Which way the extrapolation fails (F92). Measured with the AmberTools 26
    tables: Zn-O saturates at +15.0 (it overestimates a long bond), Zn-N at
    -4.6 and Zn-S at -1.5 (they cross zero: there k would come out <= 0 and F83
    aborts)."""
    c = x.get("asintota")
    if c is None or not x.get("arriba"):
        return ""
    if c > 0:
        return (f" Beyond the table the fit saturates at ~{c:.1f} "
                "kcal/mol/A2 instead of going on falling: it OVERESTIMATES the "
                "stiffness of a long bond.")
    return (f" Beyond the table the fit crosses zero (it saturates at {c:.1f} "
            "kcal/mol/A2): a larger r0 would give a k <= 0, which aborts.")
