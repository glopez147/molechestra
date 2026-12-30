"""resp.py - RESP HF/6-31G(d) charges for ligands, cofactors and modified
residues.

Since 2026-09-28 it is the DEFAULT level of everything molechestra parameterises
(ligand, cofactor with no published parameters, modified residue). `--am1bcc`
goes back to the AM1-BCC/ABCG2 of before. If Psi4 is not installed a warning is
issued and it falls back to AM1-BCC: a preparation is never aborted for not
having the high level.

WHY
---
What molechestra computes by default is AM1-BCC (ABCG2) on top of GAFF2: seconds,
deterministic and enough for most cases. But it is an APPROXIMATION to RESP:
the BCCs are bond corrections fitted to REPRODUCE RESP HF/6-31G(d) charges
without paying for the calculation. The protein force field -ff94 and
everything that came after it, ff14SB included- uses real RESP. For a residue
that goes ATTACHED to the chain, computing its charges at the same level as the
rest of the protein is the difference between "compatible" and "consistent".

For a ligand or a cofactor the improvement is the level of theory (1). For a
modified residue there are TWO improvements over the recipe of
`modres_param.py`, and the second matters as much as the first:

1. the ESP comes from a real HF/6-31G(d) calculation (Psi4), not from AM1;
2. **the backbone charges are IMPOSED AS A CONSTRAINT OF THE FIT**, they are
   not overwritten afterwards. In the AM1-BCC recipe, the charges of
   N/H/CA/HA/C/O are replaced by those of ff14SB once computed and the
   difference is spread over the side chain: that deforms the side chain to
   plug an accounting hole. Here the fit already knows that those atoms are
   worth what they are worth in ff14SB and fits the rest AGAINST that
   constraint, which is what makes the residue really fit into the peptide
   bond. The `correccion_carga` of a RESP residue is 0 by construction.

HOW
---
Three chained programs, none of them ours:

    Psi4            geometry + SCF HF/6-31G(d) + ESP on an MK grid
      |                                            (molechestra/resp_worker.py)
    respgen         builds the .respin with the equivalences and the restraints
    resp            the two-stage fit (qwt 0.0005 and 0.001)

`respgen` and `resp` are the AmberTools ones: they are THE programs the AMBER
charges were derived with, not a reimplementation. Psi4 runs in a separate
environment (see `resp_worker.py`).

THE FALLBACK IS AUTOMATIC
-------------------------
RESP does not replace the recipe: it overwrites it at the end.
`modres_param._parameterise` computes the ABCG2 charges anyway (they cost seconds and
incidentally give the GAFF2 types) and only afterwards, if RESP was asked for
and the calculation goes well, replaces them. If Psi4 is not there, if the SCF
does not converge or if the fit fails, the ABCG2 ones stay and a warning is
issued: a preparation is never aborted for not having the high level.

DECLARED LIMITS (read before publishing energies)
-------------------------------------------------
* **a single conformation**, the one of the crystal. Cornell's protocol uses
  several conformations and several orientations so that the charges do not
  depend on one particular geometry. Here the conformation is the one the
  residue has inside the protein, which for a residue anchored by its backbone
  is defensible, but it is not the same thing.
* **a single orientation**. The ESP fit has a weak dependence on the
  orientation of the molecule on the grid.
* the atom types and the bond parameters still come out of GAFF2 +
  `parmchk2`: this changes ONLY the charges.
"""

from __future__ import annotations

import functools
import json
import logging
import os
import re
import subprocess
from pathlib import Path

from .defaults import default
from .errors import StageError
from .paths import getenv
from .shell import copy_file

LOG = logging.getLogger("molechestra")

#: level of theory. Not to be touched lightly: 6-31G(d) with Hartree-Fock is
#: NOT "the one they had in the 90s", it is the one that makes the charges
#: consistent with ff14SB. A higher level would give less polar and therefore
#: WORSE charges for a non-polarisable force field.
METHOD = "hf"
BASE = "6-31G*"

#: weights of the hyperbolic restraint of the two stages (Bayly 1993).
QWT1, QWT2 = 0.0005, 0.001

#: The backbone atoms that are FIXED to ff14SB. They are the four of the
#: peptide bond and NOT CA/HA, and that was measured:
#:
#:   CSD (sulfinic Cys, -1), CB charge depending on what is fixed
#:     only the caps to zero ................ -0.639
#:     caps + N,H,C,O ....................... -0.485
#:     caps + N,H,C,O,CA,HA ................. -1.182   <- broken
#:
#: Fixing CA/HA as well forces the CB to make up 0.7 e, because the CA of the
#: neutral CYS is not the one the ESP of a -1 sulfinate wants and the CB is the
#: only free neighbour left. In ff14SB the CA VARIES from residue to residue
#: (ALA 0.0337; SER -0.0249; CYS 0.0213): it came out of the fit, it is not a
#: constant, and copying it from the parent is making up data. N, H, C and O
#: are indeed practically the same in every neutral residue (-0.4157 / 0.2719 /
#: 0.5973 / -0.5679), which is what makes the peptide bond uniform.
#:
#: The price, declared: the CA comes out up to ~0.15 e away from what it would
#: have in ff14SB. That is the cost of fitting ONE molecule on its own against
#: the simultaneous fit of the twenty amino acids that Cornell did, and it is
#: made up for inside the residue (the net charge is exact).
FIXED_BACKBONE = ("N", "H", "C", "O")

#: name of the conda environment with Psi4
ENV_QM = "molechestra-qm"

CITATIONS = {
    "bayly1993": "Bayly CI, Cieplak P, Cornell WD, Kollman PA. A well-behaved "
                 "electrostatic potential based method using charge restraints "
                 "for deriving atomic charges: the RESP model. J Phys Chem "
                 "1993;97:10269-10280. doi:10.1021/j100142a004",
    "cornell1995": "Cornell WD, Cieplak P, Bayly CI, Kollman PA. Application "
                   "of RESP charges to calculate conformational energies, "
                   "hydrogen bond energies, and free energies of solvation. "
                   "J Am Chem Soc 1993;115:9620-9631. doi:10.1021/ja00074a030",
    "singh1984": "Singh UC, Kollman PA. An approach to computing "
                 "electrostatic charges for molecules. J Comput Chem "
                 "1984;5:129-145. doi:10.1002/jcc.540050204",
    "smith2020": "Smith DGA, Burns LA, Simmonett AC, et al. Psi4 1.4: "
                 "Open-source software for high-throughput quantum chemistry. "
                 "J Chem Phys 2020;152:184108. doi:10.1063/5.0006002",
}


# --------------------------------------------------------------------------- #
# The interpreter with Psi4                                                    #
# --------------------------------------------------------------------------- #
def _candidates(args) -> list[Path]:
    out = []
    explicit = getattr(args, "resp_python", None) or \
        getenv("MOLECHESTRA_RESP_PYTHON")
    if explicit:
        out.append(Path(explicit))
    base = os.environ.get("CONDA_PREFIX")
    if base:
        root = Path(base)
        # if we are INSIDE an env, the conda root is two levels up
        roots = [root, root.parent.parent] if root.parent.name == "envs" \
            else [root]
        for r in roots:
            out.append(r / "envs" / ENV_QM / "bin" / "python")
    out.append(Path.home() / "miniconda3" / "envs" / ENV_QM / "bin" / "python")
    out.append(Path.home() / "anaconda3" / "envs" / ENV_QM / "bin" / "python")
    return out


def interpreter(args) -> Path | None:
    """The python that has Psi4, or None."""
    for p in _candidates(args):
        if p.exists():
            return p
    return None


def available(args) -> tuple[bool, str]:
    """(psi4_is_there, explanation).

    Importing Psi4 takes seconds; the result is remembered per interpreter, so
    a batch of 50 ligands does not pay for it 50 times."""
    py = interpreter(args)
    return _available(str(py) if py else None)


@functools.cache
def _available(py: str | None) -> tuple[bool, str]:
    if py is None:
        return False, (
            f"the environment '{ENV_QM}' (the one with Psi4) is nowhere to be "
            f"found.\n"
            f"  It is created once and for all:\n"
            f"    conda create -y -n {ENV_QM} -c conda-forge psi4\n"
            f"  or it is pointed at by hand with --resp-python /path/to/python "
            f"(or MOLECHESTRA_RESP_PYTHON).")
    try:
        r = subprocess.run([str(py), "-c",
                            "import psi4; print(psi4.__version__)"],
                           capture_output=True, text=True, timeout=300,
                           env=qm_environment(), check=False)
    except (OSError, subprocess.SubprocessError) as e:
        return False, f"could not run {py}: {e}"
    if r.returncode != 0:
        tail = (r.stderr or r.stdout or "").strip().splitlines()
        return False, (f"{py} exists but cannot import Psi4:\n"
                       f"  {tail[-1] if tail else '(no message)'}")
    return True, f"Psi4 {r.stdout.strip()} at {py}"


def qm_environment() -> dict:
    """Environment variables for the Psi4 interpreter.

    On activating the `molechestra` env, AmberTools exports PYTHONPATH pointing at
    ITS site-packages (Python 3.12). Inherited by the Python of `molechestra-qm`, it
    makes it import a numpy compiled for another version and Psi4 does not
    load. It is cleaned out and only the root of the repo is left, so that
    `-m molechestra.resp_worker` is found without dragging anything else in from the
    main environment."""
    env = {k: v for k, v in os.environ.items()
           if k not in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP")}
    env["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent)
    env["PYTHONNOUSERSITE"] = "1"
    return env


# --------------------------------------------------------------------------- #
# Restraints                                                                   #
# --------------------------------------------------------------------------- #
def constraints_file(atoms: list[dict], caps: set[str],
                          fixed: dict[str, float], *,
                          backbone: set[str] | frozenset = frozenset(),
                          extra_groups: list | tuple = ()) -> tuple[str, dict]:
    """The `-a` file of respgen: fixed charges and groups with a total charge.

    Format (it is parsed by `respgen.c`):

        CHARGE  <charge>  <1-based index>      -> the atom stays FROZEN
        GROUP   <n>  <total charge>
        ATOM    <index>                        -> n lines

    The backbone is fixed to ff14SB and each cap is forced to add up to ZERO,
    which is what makes the central residue have an integer charge. It is the
    recipe of the PyRED tutorial for residues compatible with ff14SB.

    For the molecule of a BIcovalent adduct (F78) there is a second residue
    with other names: `esqueleto` adds the names of its backbone that can be
    fixed, and `grupos_extra` [(names, charge)] its two caps to zero and the
    residue itself to its integer charge. The first residue carries NO group:
    the total charge fixes it, and a redundant restraint makes the fit
    singular.
    """
    idx = {a["name"]: i + 1 for i, a in enumerate(atoms)}
    lines, info = [], {"fijas": [], "grupos": []}
    for name, q in sorted(fixed.items()):
        if name in idx and (name in FIXED_BACKBONE or name in backbone):
            lines.append(f"CHARGE {q:12.6f} {idx[name]:5d}")
            info["fijas"].append(name)
    # the two caps, separately: each one neutral
    ace = [n for n in ("CAY", "HY1", "HY2", "HY3", "CY", "OY") if n in idx]
    nme = [n for n in ("NT", "HNT", "CAT", "HT1", "HT2", "HT3") if n in idx]
    for group in (ace, nme):
        not_caps = [n for n in group if n not in caps]
        if not_caps:
            raise StageError(f"[resp] {not_caps} are not cap atoms; the group "
                             "restraint would be wrong.")
        if group:
            lines.append(f"GROUP {len(group):4d} {0.0:8.3f}")
            lines += [f"ATOM {idx[n]:5d}" for n in group]
            info["grupos"].append(len(group))
    for names, q in extra_groups:
        missing = [n for n in names if n not in idx]
        if missing or not names:
            raise StageError(f"[resp] restraint group with atoms that are not "
                             f"in the molecule: {missing or names}.")
        lines.append(f"GROUP {len(names):4d} {float(q):8.3f}")
        lines += [f"ATOM {idx[n]:5d}" for n in names]
        info["grupos"].append(len(names))
    return "\n".join(lines) + "\n", info


def read_qout(path: Path, n: int) -> list[float]:
    """The charges of the `-t` file of resp (8 per line, %10.6f)."""
    txt = Path(path).read_text(encoding="utf-8", errors="replace")
    q = [float(x) for x in re.findall(r"-?\d+\.\d+", txt)]
    if len(q) < n:
        raise StageError(f"[resp] {path.name} carries {len(q)} charges and {n} "
                         f"are needed.")
    return q[:n]


# --------------------------------------------------------------------------- #
# The whole calculation                                                        #
# --------------------------------------------------------------------------- #
def charges(ctx, unit: str, atoms: list[dict], charge: int,
           caps: set[str], fixed: dict[str, float], gaff: str,
           typed_mol2: Path, *, backbone: set[str] | frozenset = frozenset(),
           extra_groups: list | tuple = ()) -> tuple[dict[str, float], dict]:
    """RESP charges {name: charge} and metadata. Raises StageError if it fails.

    `atoms` is the list of the ALREADY TYPED mol2 (in the order of the file,
    which is the one the .ac and the .esp are going to have). Each atom can
    carry an "element"; if not, the element is worked out from the name.

    `caps` and `fixed` are for a residue of the chain (ACE/NME caps to zero,
    backbone fixed to ff14SB). A ligand or a cofactor passes them EMPTY: there
    the fit is the standard RESP, with no restraints, only with the total
    charge.
    """
    from .shell import run_script

    a = ctx.args
    w = ctx.work
    py = interpreter(a)
    if py is None:
        _ok, why = available(a)
        raise StageError(f"[resp] {why}")

    qm = (w / "resp" / unit).resolve()
    qm.parent.mkdir(parents=True, exist_ok=True)
    job = {
        "prefijo": str(qm),
        "atomos": [[_element(x), x["x"], x["y"], x["z"]] for x in atoms],
        "carga": charge,
        "multiplicidad": 1,
        "metodo": METHOD,
        "base": BASE,
        "geometria": getattr(a, "resp_geometry", None) or "none",
        "nucleos": int(getattr(a, "resp_cores", None) or _cores()),
        "memoria": getattr(a, "resp_memory", None) or "8 GB",
    }
    if getattr(a, "resp_density", None):
        job["densidad"] = float(a.resp_density)
    job_file = w / f"{unit}_resp_job.json"
    job_file.write_text(json.dumps(job, indent=2), encoding="utf-8")

    LOG.info("resp: %s -> Psi4 %s/%s, geometry '%s', %d cores. This takes "
             "from minutes to hours depending on the size.", unit,
             METHOD.upper(), BASE, job["geometria"], job["nucleos"])
    log = w / "logs" / f"psi4_{unit}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    # cwd = the folder of the calculation: Psi4 writes timer.dat (and oeprop
    # reads/writes grid.dat) in the current directory BEFORE the worker does
    # its chdir; with cwd in the repo those files were left loose in the root.
    # The package is found through PYTHONPATH.
    from .progress import heartbeat
    with heartbeat(f"QM of {unit} (Psi4)"):
        r = subprocess.run([str(py), "-m", "molechestra.resp_worker",
                            str(job_file.resolve())],
                           capture_output=True, text=True,
                           cwd=str(qm.parent),
                           env=qm_environment(), check=False)
    log.write_text((r.stdout or "") + "\n--- stderr ---\n" + (r.stderr or ""),
                   encoding="utf-8")
    esp = Path(str(qm) + ".esp")
    if r.returncode != 0 or not esp.exists():
        tail = (r.stderr or r.stdout or "").strip().splitlines()[-6:]
        raise StageError("[resp] the QM calculation failed (see "
                         f"{log}):\n  " + "\n  ".join(tail))
    meta_qm = json.loads(Path(str(qm) + "_qm.json").read_text(encoding="utf-8"))
    if meta_qm.get("aviso"):
        LOG.warning("resp: %s: %s", unit, meta_qm["aviso"])
    LOG.info("resp: %s: SCF done, %d grid points, %.0f s in total",
             unit, meta_qm["n_puntos"], meta_qm["segundos"]["total"])

    # --- .ac for respgen (connectivity + equivalences by paths) ---
    ac = w / f"{unit}_resp.ac"
    run_script(f"antechamber -i {typed_mol2.name} -fi mol2 -o {ac.name} "
               f"-fo ac -at {gaff} -nc {charge} -dr no -pf n",
               stage="param", work=w, name=f"ac_{unit}", amber=True,
               tag="antechamber")

    add, info = constraints_file(atoms, caps, fixed,
                                      backbone=backbone,
                                      extra_groups=extra_groups)
    restr = ""
    if add.strip():
        (w / f"{unit}_resp.add").write_text(add, encoding="utf-8")
        restr = f" -a {unit}_resp.add"
        LOG.info("resp: %s: %d backbone charge(s) FIXED to %s and %d cap(s) "
                 "forced to add up to zero; the side chain is fitted against "
                 "that.", unit, len(info["fijas"]),
                 default(a, "protein_ff"),
                 len(info["grupos"]))

    n = len(atoms)
    # With -a, respgen writes QIN with the frozen charges and the first stage
    # has to read it. With no restraints (ligand, cofactor) the first stage
    # starts from zero, which is the standard AmberTools recipe.
    iq1 = f" -q {unit}.qin" if restr else ""
    script = [
        f"respgen -i {ac.name} -o {unit}.respin1 -f resp1{restr} -w {QWT1}",
        *([f"cp QIN {unit}.qin"] if restr else []),
        f"respgen -i {ac.name} -o {unit}.respin2 -f resp2{restr} -w {QWT2}",
        (f"resp -O -i {unit}.respin1 -o {unit}.respout1 "
        f"-p {unit}.punch1{iq1} -t {unit}.qout1 "
        f"-e {esp.name}"),
        (f"resp -O -i {unit}.respin2 -o {unit}.respout2 "
        f"-p {unit}.punch2 -q {unit}.qout1 -t {unit}.qout2 "
        f"-e {esp.name}"),
    ]
    # resp writes in the cwd; the .esp lives in resp/<unit>.esp
    copy_file(esp, w / esp.name)
    run_script("\n".join(script), stage="param", work=w,
               name=f"resp_{unit}", amber=True, tag="resp")

    q = read_qout(w / f"{unit}.qout2", n)
    total = round(sum(q), 6)
    if abs(total - charge) > 1e-3:
        raise StageError(f"[resp] the charges add up to {total:+.4f} and the "
                         f"molecule has charge {charge:+d}.")
    by_name = {a["name"]: qi for a, qi in zip(atoms, q)}
    for names, qg in extra_groups:            # that resp did respect the group
        s = sum(by_name[x] for x in names)
        if abs(s - qg) > 1e-3:
            raise StageError(f"[resp] the group of {len(names)} atoms adds up "
                             f"to {s:+.4f} and it had to add up to {qg:+.3f}.")
    meta = {"charge_model": "resp", "resp_metodo": METHOD, "resp_base": BASE,
            "resp_qwt": [QWT1, QWT2], "resp_fijas": info["fijas"],
            "resp_grupos": info["grupos"], "resp_qm": meta_qm}
    return {a["name"]: qi for a, qi in zip(atoms, q)}, meta


def _element(atom: dict) -> str:
    """Element from the name of the mol2 atom.

    The typed mol2 carries GAFF types (`ca`, `n3`, `hn`), which are NOT
    elements. The explicit "element" wins if it came; if not, the atom name
    starts with the element, following the PDB convention.
    """
    el = (atom.get("element") or "").strip()
    if el and el.isalpha():
        return el.capitalize()
    n = (atom.get("name") or "").strip()
    if len(n) >= 2 and n[:2].upper() in ("CL", "BR"):
        return n[:2].capitalize()
    for ch in n:
        if ch.isalpha():
            return ch.upper()
    raise StageError(f"[resp] cannot work out the element of '{n}'.")


def _cores() -> int:
    try:
        return max(1, len(os.sched_getaffinity(0)) - 2)
    except AttributeError:
        return max(1, (os.cpu_count() or 2) - 2)
