"""mcpb_worker.py - the quantum chemistry of MCPB.py, done with Psi4.

THIS FILE IS NOT IMPORTED FROM molechestra (like resp_worker.py).
------------------------------------------------------------
It runs in the interpreter of the environment that has Psi4 (`molechestra-qm`) and
talks to `molechestra/mcpb.py` through JSON files:

    python -m molechestra.mcpb_worker job.json

MCPB.py (AmberTools) only knows how to ask Gaussian or GAMESS-US for the
calculations, and neither of the two is freely downloadable. Psi4 is (LGPL-3.0).
This worker does the three calculations MCPB needs; `mcpb.py` pours them into
the files MCPB reads (a .fchk and a .log in Gaussian format), and MCPB carries
on unchanged:

  * "opt"   - optimisation of the small model (Seminario is evaluated at a
              stationary point, like the `Opt` of MCPB).
  * "grads" - analytic gradients of a list of geometries. The Hessian is built
              in mcpb.py by central differences of these gradients. For B3LYP
              Psi4 1.11 has no analytic Hessian and does that same thing, but
              serially and for ALL the atoms.
  * "esp"   - SCF + electrostatic potential on the Merz-Kollman grid of the
              large model, with the radii MCPB sets for the metal.

Units: input coordinates in angstrom; gradients in Hartree/bohr.
"""
from __future__ import annotations

import contextlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

BOHR = 0.52917721067


def _molecule(psi4, symbols, xyz, charge, mult):
    body = [f"{charge} {mult}"]
    body += [f"{s} {x:.10f} {y:.10f} {z:.10f}"
               for s, (x, y, z) in zip(symbols, xyz)]
    # the Hessian and the ESP have to end up in the SAME frame as the
    # coordinates that are handed back to MCPB
    body += ["units angstrom", "symmetry c1", "no_reorient", "no_com"]
    return psi4.geometry("\n".join(body))


def _prepare(psi4, t: dict, tmp: Path, name: str):
    os.chdir(tmp)
    psi4.core.set_output_file(str(tmp / f"{name}.psi4.out"), False)
    psi4.set_memory(t.get("memoria", "8 GB"))
    psi4.set_num_threads(int(t.get("nucleos", 1)))
    psi4.core.IOManager.shared_object().set_default_path(str(tmp))
    psi4.core.clean_options()
    op = {"basis": t["base"], "scf_type": "df", "maxiter": 200,
          # the UltraFine grid of Gaussian is (99, 590); with the Psi4 default
          # (75, 302) the finite-difference Hessian comes out noisy
          "dft_radial_points": int(t.get("radial", 99)),
          "dft_spherical_points": int(t.get("esferica", 590)),
          "d_convergence": float(t.get("d_conv", 1e-8)),
          "e_convergence": float(t.get("e_conv", 1e-10))}
    # F260: a broken-symmetry singlet is open shell too (UKS with M_S = 0)
    if int(t["mult"]) != 1 or t.get("bs"):
        op["reference"] = "uks" if t["metodo"].lower() != "hf" else "uhf"
    # F260/F308: `psi4_scf_options` of the MCPB input (e.g. soscf true): they
    # only make it converge, they do not change the state the checks ask for
    op.update(_user_scf(t))
    psi4.set_options(op)


def _user_scf(t: dict) -> dict:
    """F308: the SCF options of the user (`psi4_scf_options`), with or without
    broken symmetry (inside `bs` since F260, as in the jobs of earlier runs)."""
    return dict(t.get("scf") or (t.get("bs") or {}).get("scf") or {})


def _bs_guess(psi4, t: dict, tmp: Path, name: str) -> str | None:
    """F260: orbitals of the broken-symmetry guess (molechestra/broken_symmetry.py)
    saved as a Psi4 wavefunction file, or None if the job has no `bs`.

    A high-spin UKS SCF (multiplicity t['bs']['hs_mult'], from SAD) on the same
    geometry; its magnetic orbitals localised on the Fe to flip move from alpha
    to beta."""
    bs = t.get("bs")
    if not bs:
        return None
    import numpy as np

    from molechestra import broken_symmetry as B
    mult = int(t["mult"])
    nflip = B.n_flip(int(bs["hs_mult"]), mult)
    atoms = B.flip_atoms(t["simbolos"], bs["flip"])
    psi4.set_options({"guess": "sad", "stability_analysis": "none"})
    mol = _molecule(psi4, t["simbolos"], t["xyz"], t["carga"], bs["hs_mult"])
    t0 = time.time()
    (e_hs, w), aids_hs = _scf_with_aids(                            # F307
        psi4, t, tmp, name, "the high-spin SCF of the broken-symmetry guess",
        lambda: psi4.energy(t["metodo"], molecule=mol, return_wfn=True), mol)
    basis = w.basisset()
    nbf = basis.nbf()
    # symmetry c1: the SO basis is the AO basis (checked, not assumed)
    if not np.allclose(w.aotoso().to_array(), np.eye(nbf)):
        raise SystemExit("[mcpb] broken symmetry: the SO basis is not the AO "
                         "basis (symmetry c1 expected).")
    centre = [basis.function_to_center(m) for m in range(nbf)]
    na, nb = w.nalpha(), w.nbeta()
    S, Ca, Cb = w.S().to_array(), w.Ca().to_array(), w.Cb().to_array()
    spins_hs = B.spin_populations(S, w.Da().to_array(), w.Db().to_array(),
                                  centre, len(t["simbolos"]))
    ca_occ, cb_occ, weights = B.bs_orbitals(S, Ca, Cb, na, nb, centre, atoms,
                                            nflip)
    data = w.to_file()
    nmo = Ca.shape[1]
    data["matrix"]["Ca"] = np.hstack([ca_occ, Ca[:, :nmo - ca_occ.shape[1]]])
    data["matrix"]["Cb"] = np.hstack([cb_occ, Cb[:, :nmo - cb_occ.shape[1]]])
    na2, nb2 = ca_occ.shape[1], cb_occ.shape[1]
    data["dimension"].update(nalphapi=(na2,), nbetapi=(nb2,),
                             doccpi=(min(na2, nb2),),
                             soccpi=(abs(na2 - nb2),))
    data["int"].update(nalpha=na2, nbeta=nb2)
    data["molecule"]["molecular_multiplicity"] = mult
    data["molecule"]["fragment_multiplicities"] = [mult]
    raw = tmp / f"{name}_bs_raw.npy"
    psi4.core.Wavefunction.from_file(data).to_file(str(raw))
    psi4.core.clean()
    # The BS SCF from that guess, FOLLOWING any instability. Measured
    # ([Fe2S2]+ of 1ZOY): from the guess alone the mixed-valence BS converged
    # to a saddle (stability eigenvalue -0.0196), so whatever optimisation or
    # Hessian is computed on it would not be of a minimum. Psi4 1.11 refuses
    # STABILITY_ANALYSIS FOLLOW for any reference but UHF at the start of
    # scf_helper (proc.py), and turns UHF into UKS for a functional
    # (proc_util.scf_set_reference_local): with B3LYP it cannot be asked for.
    # The SCF loop itself (scf_iterator.py) re-runs the iterations after a
    # rotation for UHF and UKS alike, and UHF.stability_analysis (the same
    # routine for UKS) only reads the option when deciding whether to rotate.
    # So the SCF runs with CHECK (allowed for UKS) and the routine sees FOLLOW
    # while it runs (_following_instability). Calling it on the wavefunction
    # AFTER psi4.energy returned segfaulted (rc -11, measured): by then the SCF
    # objects it needs are released.
    psi4.set_options({"guess": "read", "stability_analysis": "check",
                      "max_attempts": MAX_FOLLOW})
    mol = _molecule(psi4, t["simbolos"], t["xyz"], t["carga"], mult)
    _orbitals_to_scratch(psi4, mol, str(raw))
    (e_bs, wbs), aids_bs = _bs_scf(psi4, t, tmp, name, mol, str(raw))
    eigen = _stability_eigenvalues(wbs)
    attempt = int(getattr(wbs, "attempt_number_", 1)) - 1
    if min(eigen) < 0:
        raise SystemExit(f"[mcpb] broken symmetry: the SCF is still unstable "
                         f"after following the instability {MAX_FOLLOW} times "
                         f"(eigenvalues {eigen}). See F260 in ANALISIS.md.")
    fe = _bs_check(wbs, t, "the broken-symmetry SCF")
    path = tmp / f"{name}_bs_guess.npy"
    wbs.to_file(str(path))
    (tmp / f"{name}_bs_guess.json").write_text(json.dumps({
        "energia_hs": float(e_hs), "energia_bs": float(e_bs),
        "hs_mult": bs["hs_mult"], "mult": mult,
        "fe_volteados": [i + 1 for i in atoms], "n_volteados": nflip,
        "pesos_volteados": weights,
        "espines_hs": {str(i + 1): round(spins_hs[i], 3)
                       for i, s in enumerate(t["simbolos"]) if s.upper() == "FE"},
        "espines_bs": fe, "estabilidad_bs": eigen,
        "rotaciones": attempt,
        "ayudas_scf": {"alto_espin": aids_hs, "bs": aids_bs},       # F307
        "segundos": round(time.time() - t0, 1)}, indent=1), encoding="utf-8")
    psi4.core.clean()
    psi4.set_options({"stability_analysis": "check" if _wants_stability(t)
                      else "none", "guess": "read",
                      "reference": "uks" if t["metodo"].lower() != "hf"
                      else "uhf"})
    return str(path)


def _bs_scf(psi4, t: dict, tmp: Path, name: str, mol, raw: str):
    """F260: the broken-symmetry SCF from the raw guess `raw`, following any
    instability. F297: its stability analysis runs with the Davidson of F296
    (SOLVER_MAXITER or --mcpb-stability-maxiter, not the fixed 60 of Psi4
    1.11), and a Davidson that does not converge is reported as such (F295)
    instead of the Psi4 TypeError. Its orbitals are NOT kept aside: the
    analysis here decides whether to rotate, so resuming from them would need
    the following again, and this SCF is redone on resuming (decision of
    F297, see ANALISIS.md)."""
    try:
        with _stability_davidson(psi4, t), _following_instability(psi4):
            return _scf_with_aids(                                  # F307
                psi4, t, tmp, name, "the broken-symmetry SCF",
                lambda: psi4.energy(t["metodo"], molecule=mol,
                                    return_wfn=True),
                mol, start=raw, fresh_start=True)
    except Exception as err:
        if not _stability_failure(psi4, err):
            raise
        raise SystemExit(
            f"[mcpb] the broken-symmetry SCF (F260) converged but the "
            f"Davidson of its stability analysis did not converge ({err}), so "
            "it is not known whether the state has to be rotated. The "
            "Davidson limit is SOLVER_MAXITER, which Psi4 1.11 does not pass "
            "to it (fixed 60) and molechestra does: raise it with "
            "--mcpb-stability-maxiter. Its iteration table is in "
            f"{tmp / (name + '.psi4.out')}. See F295, F296 and F297 in "
            "ANALISIS.md.") from err


@contextlib.contextmanager
def _following_instability(psi4):
    """F260: makes UHF.stability_analysis rotate along a negative eigenvector
    (FOLLOW) while the SCF itself was asked for CHECK, the only value Psi4
    1.11 accepts with UKS.

    F301: Psi4 1.11 sets `iteration_ = 0` only in scf_initialize; after a
    rotation scf_finalize_energy calls `self.iterations()` again without
    resetting it, and scf_iterate stops at `iteration_ >= MAXITER`
    (scf_iterator.py). MAXITER was then a budget SHARED by every followed
    attempt (measured, [Fe2S2]+ of 1CZP: saddle converged at iteration 172, the
    rotated SCF hit 200 after 28 smooth iterations). When the routine rotates,
    the counter goes back to 0, so each attempt has the same MAXITER as any
    other SCF of molechestra; the DIIS subspace is already reset by Psi4 there."""
    original = psi4.core.UHF.stability_analysis

    def following(self):
        psi4.core.set_global_option("STABILITY_ANALYSIS", "FOLLOW")
        try:
            rotated = original(self)
        finally:
            psi4.core.set_global_option("STABILITY_ANALYSIS", "CHECK")
        if rotated:
            # F301. Assumes ORBITAL_OPTIMIZER_PACKAGE INTERNAL (the 1.11
            # default): with OpenOrbitalOptimizer, `GUESS READ and
            # iteration_ <= 0` (scf_iterator.py) re-diagonalises and would
            # discard the rotation; do not add it to SCF_OPTIONS without
            # revisiting this. With damping/SOSCF asked for, each attempt
            # starts like a new SCF (damping from iteration 2, SOSCF from 3).
            self.iteration_ = 0
        return rotated
    psi4.core.UHF.stability_analysis = following
    try:
        yield
    finally:
        psi4.core.UHF.stability_analysis = original


def _bs_check(wfn, t: dict, what: str) -> dict | None:
    """F260: Mulliken spin population of every Fe after the SCF; aborts if the
    signs are not the broken-symmetry pattern that was asked for (the SCF fell
    into another state)."""
    bs = t.get("bs")
    if not bs:
        return None
    from molechestra import broken_symmetry as B
    basis = wfn.basisset()
    centre = [basis.function_to_center(m) for m in range(basis.nbf())]
    spins = B.spin_populations(wfn.S().to_array(), wfn.Da().to_array(),
                               wfn.Db().to_array(), centre,
                               len(t["simbolos"]))
    atoms = B.flip_atoms(t["simbolos"], bs["flip"])
    bad = B.check_signs(spins, t["simbolos"], atoms)
    fe = {str(i + 1): round(spins[i], 3) for i, s in enumerate(t["simbolos"])
          if s.upper() == "FE"}
    if bad:
        raise SystemExit(f"[mcpb] {what}: the SCF did not stay in the "
                         f"broken-symmetry state ({bad}). Fe spins: {fe}. "
                         "See F260 in ANALISIS.md.")
    return fe


#: what Psi4 1.11 writes in the .out when GUESS READ cannot find file 180 and
#: carries on with SAD without failing (psi4/driver/procrouting/proc.py)
NO_ORBITALS = "defaulting to SAD guess"

#: F260: how many times an unstable broken-symmetry SCF is rotated along its
#: negative eigenvector and redone (MAX_ATTEMPTS of Psi4 plays this role for
#: UHF; 5 is a cap on the cost, not a physical threshold)
MAX_FOLLOW = 5


def _orbitals_to_scratch(psi4, mol, source: str) -> Path:
    """Copies the saved orbitals into the file 180 that GUESS READ reads for
    `mol`. The destination is the same one `psi4.energy(restart_file=...)`
    builds (psi4 1.11, driver.py), which `psi4.gradient` does not accept."""
    prefix = os.path.split(os.path.abspath(
        psi4.core.get_writer_file_prefix(mol.name())))[1]
    dest = Path(psi4.core.IOManager.shared_object().get_default_path()) \
        / f"{prefix}.180.npy"
    shutil.copyfile(source, dest)
    return dest


def _iterations(psi4) -> int | None:
    try:
        return int(psi4.core.variable("SCF ITERATIONS"))
    except Exception:  # noqa: BLE001 - it is informative
        return None


# --------------------------------------------------------------------------- #
# F307: convergence aids when an SCF does not converge                         #
# --------------------------------------------------------------------------- #
#: The ladder, tried in this order after the plain SCF fails in MAXITER. Each
#: step carries ONLY its own aid (the others go back to what they were) and
#: the same MAXITER as any SCF of molechestra. The aids change the trajectory of the
#: SCF, not its fixed point: the converged state is checked afterwards exactly
#: like a plain one (stability F132, Fe spin signs F260, fall back to SAD F131).
#: Sources (ANALISIS.md F307); the ORDER of the steps is our decision.
SCF_AIDS = (
    # Psi4 manual, SCF > Second-order Convergence: second-order methods "can
    # finish a stubborn SCF"; available for HF and DFT references except CUHF,
    # meta-GGA and VV10. Only SOSCF true: SOSCF_START_CONVERGENCE 1e-2,
    # SOSCF_MAX_ITER 5, SOSCF_MIN_ITER 1 and SOSCF_CONV 5e-3 keep the Psi4
    # 1.11 defaults (core.get_option in molechestra-qm, the GPU station). Psi4 starts it at
    # iteration >= 3 once the orbital gradient is below SOSCF_START_CONVERGENCE
    # (scf_iterator.py). From the last orbitals: the slow tail of F301 (Dnorm
    # 1e-5..1e-8 for ~150 iterations) is where it acts.
    {"nombre": "soscf", "opciones": {"soscf": True}, "desde": "ultimos"},
    # Psi4 manual, SCF > Damping: mixing the densities of adjacent iterations
    # "can quench oscillations" (the DIIS oscillation of F131), activated with
    # a nonzero DAMPING_PERCENTAGE. The manual gives NO value: 20 % is OUR
    # DECISION WITHOUT A SOURCE. DAMPING_CONVERGENCE keeps the Psi4 default
    # (1e-18: damped until the end, scf_iterator.py); a static mixing of D_n
    # and D_n-1 leaves the fixed point where it was.
    {"nombre": "damping", "opciones": {"damping_percentage": 20.0},
     "desde": "ultimos"},
    # Psi4 manual, SCF > Level Shifting: "Reasonable values for the shift and
    # convergence threshold are 5.0 and 1e-2, respectively". Psi4 applies it
    # only while the DIIS error is above LEVEL_SHIFT_CUTOFF (scf_iterator.py)
    # and the manual calls it "most useful in the initial phase", so it starts
    # from the ORIGINAL start (SAD, BS guess or reference orbitals), not from
    # the last orbitals, whose error is usually below 1e-2 already. The manual
    # warns it "may end up converging onto a higher lying SCF solution": that
    # is what the checks after the SCF are for.
    {"nombre": "level_shift",
     "opciones": {"level_shift": 5.0, "level_shift_cutoff": 1e-2},
     "desde": "inicio"},
)
# Left out on purpose: MOM (the manual ties MOM_START to the iteration N at
# which an observed oscillation starts, and it holds occupations, which could
# hold the wrong ones), DIIS_MAX_VECS/DIIS_START (no value with a source) and a
# larger MAXITER (a budget, not an aid; no value with a source).

#: options whose Psi4 type is boolean (core.get_option returns 0/1)
_BOOL_OPTIONS = {"soscf"}

#: what Psi4 1.11 writes when GUESS READ did read the file 180 (proc.py,
#: scf_helper: "Reading orbitals from file ..., no projection.")
READ_ORBITALS = "Reading orbitals from file"


def _scf_options(psi4, keys) -> dict:
    """For each SCF option: (the value in force, whether it is set as a LOCAL
    option of the SCF module, its local value), booleans as bool."""
    def norm(k, v):
        return bool(v) if k in _BOOL_OPTIONS else v
    return {k: (norm(k, psi4.core.get_option("SCF", k.upper())),
                bool(psi4.core.has_local_option_changed("SCF", k.upper())),
                norm(k, psi4.core.get_local_option("SCF", k.upper())))
            for k in sorted(keys)}


def _restore_scf(psi4, state: dict) -> None:
    """F309: puts the SCF-local options back as they were before the plain
    SCF, like Psi4's own OptionState.restore (p4util/optproc.py): the local
    value back and, if it had not been set, its "changed" mark revoked, so
    that a GLOBAL option applies again. Revoking alone keeps the local value
    in force while no global one is set (measured: get_option still gave the
    local READ); leaving them set as local would make a later global
    `guess read` of the worker (the BS SCF after the high-spin one) be
    ignored."""
    for k, (_, local, value) in state.items():
        _set_scf_local(psi4, {k: value})
        if not local:
            psi4.core.revoke_local_option_changed("SCF", k.upper())


def _set_scf_local(psi4, opts: dict) -> None:
    """F309: the options of a step go in as LOCAL options of the SCF module.
    Psi4 1.11 leaves GUESS = SAD as a local SCF option after an SCF that did
    not converge (scf_helper resolves AUTO into a local SAD and its optstash is
    not restored on the exception; measured in molechestra-qm, the GPU station): a GLOBAL
    `guess read` is then ignored, without the "defaulting to SAD" warning."""
    for k, v in opts.items():
        psi4.core.set_local_option("SCF", k.upper(),
                                   v.upper() if isinstance(v, str) else v)


def _scf_unconverged(psi4, err) -> bool:
    """F307: the SCF itself ran out of iterations (and not the Davidson of the
    stability analysis, which also raises SCFConvergenceError, F132/F295)."""
    cls = getattr(psi4, "SCFConvergenceError", None)
    return (cls is not None and isinstance(err, cls)
            and not _stability_failure(psi4, err))


def _last_orbitals(psi4, err, path: Path) -> str | None:
    """The orbitals of the last iteration of an SCF that did not converge
    (SCFConvergenceError carries its wavefunction, p4util/exceptions.py)."""
    wfn = getattr(err, "wfn", None)
    if wfn is None:
        return None
    try:
        wfn.to_file(str(path))
    except Exception as e:  # noqa: BLE001 - reported, the next step starts elsewhere
        print(f"[mcpb] F307: the orbitals of the last iteration could not be "
              f"saved ({e}); the next step starts from the original start.",
              flush=True)
        return None
    return str(path)


#: F309 (review): Psi4 1.11 also leaves D_CONVERGENCE and E_CONVERGENCE set
#: as LOCAL SCF options after a failed SCF when they were not set globally
#: (measured, leak3.py: 1e-6 each). molechestra sets them globally (_prepare), but
#: each step pins them to the values in force before the plain SCF, so that a
#: rescued SCF is never converged more loosely than a plain one
_THRESHOLDS = {"d_convergence", "e_convergence"}


def _scf_with_aids(psi4, t: dict, tmp: Path, name: str, what: str, run, mol,
                   start: str | None = None, extra: dict | None = None,
                   fresh_start: bool | None = None):
    """F307: runs `run()` (a psi4.energy/gradient/optimize of `mol`); if its
    SCF does not converge, retries it with each step of SCF_AIDS before giving
    up. Returns (result, steps), steps None when no aid was needed.

    `start`: orbitals the plain SCF started from (None: SAD), used by the steps
    that start from the beginning. `extra`: options for the rescued SCF only
    (e.g. the stability analysis of a Hessian displacement). The user's
    `psi4_scf_options` win over the values of the ladder; `ayudas_scf` False
    (--mcpb-no-scf-aids) turns it off. All options go back to what they were
    afterwards. If every step fails, the ORIGINAL error goes up.

    `fresh_start`: whether `start` is an unconverged guess (SAD, the raw BS
    guess). Only then does the level-shift step run: from converged orbitals
    (reference, BS guess already converged) the error starts far below
    LEVEL_SHIFT_CUTOFF, Psi4 never applies the shift, and the step would be
    the failed SCF again (review of F307). Default: `start is None`.

    With `_following_instability` around `run` (the BS SCF), every attempt can
    rotate up to MAX_FOLLOW times again (F301): with the ladder, up to
    MAX_FOLLOW x (1 + steps) rotations in all."""
    if (t.get("ayudas_scf") is False
            or getattr(psi4, "SCFConvergenceError", None) is None):
        return run(), None
    aid_keys = {k for s in SCF_AIDS for k in s["opciones"]}
    # F309: what was in force BEFORE the plain SCF (its failure leaves a local
    # GUESS = SAD behind)
    if fresh_start is None:
        fresh_start = start is None
    state = _scf_options(psi4, aid_keys | {"guess"} | _THRESHOLDS
                         | set(extra or {}))
    saved = {k: v[0] for k, v in state.items()}
    try:
        return run(), None
    except Exception as err:
        if t.get("ayudas_scf") is False or not _scf_unconverged(psi4, err):
            raise
        first = err
    out = tmp / f"{name}.psi4.out"
    user = _user_scf(t)
    last = _last_orbitals(psi4, first, tmp / f"{name}_ayuda_ultimos.npy")
    print(f"[mcpb] F307: the SCF of {what} did not converge ({first}). "
          f"Ladder of convergence aids: "
          f"{', '.join(s['nombre'] for s in SCF_AIDS)}"
          f"{'; user options win: ' + str(user) if user else ''}.", flush=True)
    steps = []
    try:
        for step in SCF_AIDS:
            if step["desde"] == "inicio" and not fresh_start:
                steps.append({"escalon": step["nombre"], "omitido": (
                    "inert from converged orbitals: the error starts below "
                    "its cutoff")})
                print(f"[mcpb] F307: step '{step['nombre']}' skipped: it "
                      f"starts from {start}, converged orbitals whose error "
                      "is already below LEVEL_SHIFT_CUTOFF, so Psi4 would "
                      "never apply the shift (it would repeat the failed "
                      "SCF).", flush=True)
                continue
            opts = {k: saved[k] for k in aid_keys}     # only this step's aid
            opts.update({k: saved[k] for k in _THRESHOLDS})       # F309
            opts.update(step["opciones"])
            opts.update(extra or {})
            opts.update(user)                          # the console wins
            source = (last or start) if step["desde"] == "ultimos" else start
            opts["guess"] = "READ" if source else saved["guess"]
            psi4.core.clean()
            _set_scf_local(psi4, opts)                         # F309
            if source:
                _orbitals_to_scratch(psi4, mol, source)
            before = _count(out, NO_ORBITALS)
            read_before = _count(out, READ_ORBITALS)
            shown = {k: opts[k] for k in sorted(step["opciones"])}
            origin = ("the last orbitals" if source and source == last else
                      source or "SAD")
            print(f"[mcpb] F307: step '{step['nombre']}' {shown} from "
                  f"{origin}", flush=True)
            t0 = time.time()
            try:
                result = run()
            except Exception as err:
                if not _scf_unconverged(psi4, err):
                    raise
                steps.append({"escalon": step["nombre"], "opciones": shown,
                              "desde": origin, "convergio": False,
                              "segundos": round(time.time() - t0, 1)})
                print(f"[mcpb] F307: step '{step['nombre']}' did not converge "
                      f"either ({err})", flush=True)
                last = _last_orbitals(psi4, err, tmp / f"{name}_ayuda_ultimos.npy") \
                    or last
                continue
            # F309: that it READ them is checked, not only that it did not
            # announce SAD (a local GUESS SAD makes Psi4 skip both messages)
            if source and (_count(out, NO_ORBITALS) > before
                           or _count(out, READ_ORBITALS) <= read_before):
                raise SystemExit(
                    f"[mcpb] F307: the step '{step['nombre']}' of the SCF of "
                    f"{what} did not read the orbitals {source} and started "
                    f"from SAD: see {out}.")
            steps.append({"escalon": step["nombre"], "opciones": shown,
                          "desde": origin, "convergio": True,
                          "iteraciones": _iterations(psi4),
                          "segundos": round(time.time() - t0, 1)})
            print(f"[mcpb] F307: the SCF of {what} converged with "
                  f"'{step['nombre']}' {shown}; its state is checked like any "
                  "other SCF (stability, Fe spins).", flush=True)
            return result, steps
    finally:
        _restore_scf(psi4, state)                              # F309
    print(f"[mcpb] F307: no step of the ladder converged the SCF of {what}: "
          f"{[s['escalon'] for s in steps]}. The aids can be turned off with "
          "--mcpb-no-scf-aids and tuned with psi4_scf_options. See F307 in "
          "ANALISIS.md.", flush=True)
    raise first


#: where Psi4 1.11 leaves the eigenvalues of the stability analysis
#: (subclass_methods.py, _UHF_stability_analysis: wfn.set_variable)
STABILITY_VAR = "SCF STABILITY EIGENVALUES"


def _wants_stability(t: dict) -> bool:
    """F132: the stability analysis of Psi4 1.11 runs for UHF/UKS (functionals
    that are neither meta-GGA nor VV10); for RKS with an XC functional it raises
    ValidationError (scf_iterator.py). molechestra uses UKS/UHF with multiplicity
    != 1 (`_prepare`), so it is asked for in exactly that case."""
    # F260: broken symmetry is UKS with any multiplicity (also 1)
    return int(t["mult"]) != 1 or bool(t.get("bs"))


def _stability_eigenvalues(wfn) -> list[float]:
    if not wfn.has_variable(STABILITY_VAR):
        raise SystemExit(
            f"[mcpb] stability_analysis check was asked for and Psi4 did not "
            f"leave '{STABILITY_VAR}' in the wavefunction: the state of the "
            "SCF was not kept under control (F132).")
    m = wfn.variable(STABILITY_VAR)
    return [float(m.get(h, i, 0)) for h in range(m.nirrep())
            for i in range(m.rows(h))]


class StabilityNotConverged(Exception):
    """F295: the Davidson of the stability analysis ended without converging
    (the SCF had converged). Psi4 1.11 cannot even raise its own error there:
    `SCFConvergenceError(...)` is called with 4 of its 5 arguments and becomes
    `TypeError: ... missing 1 required positional argument: 'd_conv'`
    (subclass_methods.py:173 against p4util/exceptions.py)."""


#: F296: the module whose `davidson_solver` `_UHF_stability_analysis` calls
#: (psi4 1.11, scf_proc/subclass_methods.py: `from ...p4util import solvers`)
SOLVERS_MODULE = "psi4.driver.p4util.solvers"

#: F295: how the Psi4 1.11 failure of the Davidson shows up (see above)
PSI4_DAVIDSON_TYPEERROR = "SCFConvergenceError.__init__()"

#: F132/F295: converged reference orbitals whose stability analysis did not
#: finish (`ref_orbitales` + this); mcpb.scf_reference resumes from them
ASIDE_SUFFIX = "_sin_estabilidad.npy"


@contextlib.contextmanager
def _stability_davidson(psi4, t: dict):
    """F296: Psi4 1.11 calls `davidson_solver` from `_UHF_stability_analysis`
    WITHOUT maxiter, so it stops at the fixed default of 60 iterations
    (p4util/solvers.py) although Psi4 names SOLVER_MAXITER as the limit in the
    error it means to raise. While this is active the Davidson gets
    SOLVER_MAXITER: `t['estabilidad_maxiter']` (--mcpb-stability-maxiter) or the
    Psi4 value of the option (default 100 in Psi4 1.11, `core.get_option`). It
    also gets verbose >= 2, so its iteration table (subspace size, and the
    eigenvalue, its change and the residual of each root, solvers.py
    `_diag_print_info`) goes to the .out; it only prints. An unconverged run
    raises StabilityNotConverged with its last iteration instead of the
    TypeError."""
    import importlib
    try:
        solvers = importlib.import_module(SOLVERS_MODULE)
        original = solvers.davidson_solver
    except (ImportError, AttributeError) as err:
        print(f"[mcpb] WARNING: {SOLVERS_MODULE}.davidson_solver not found "
              f"({err}); the stability analysis runs with the Psi4 limits "
              "(F296).", flush=True)
        yield
        return
    user = t.get("estabilidad_maxiter")

    def davidson(*args, **kw):
        maxiter = int(user) if user else int(
            psi4.core.get_option("SCF", "SOLVER_MAXITER"))
        kw["maxiter"] = maxiter
        kw["verbose"] = max(2, int(kw.get("verbose", 0) or 0))
        ret = original(*args, **kw)
        last = (ret.get("stats") or [{}])[-1]
        if not last.get("done"):
            err = StabilityNotConverged(_davidson_summary(
                last, maxiter, kw.get("r_convergence")))
            err.maxiter = maxiter
            err.residual = _floats(last.get("res_norm"))
            raise err
        return ret
    solvers.davidson_solver = davidson
    try:
        yield
    finally:
        solvers.davidson_solver = original


def _floats(v):
    try:
        return [float(x) for x in v]
    except TypeError:
        return v


def _davidson_summary(last: dict, maxiter: int, r_conv) -> str:
    return (f"{last.get('count', '?')} iterations of {maxiter} "
            f"(SOLVER_MAXITER), last residual norm "
            f"{_floats(last.get('res_norm'))} against {r_conv} "
            f"(SOLVER_CONVERGENCE), eigenvalue estimate "
            f"{_floats(last.get('val'))}")


def aside_meta(aside: Path) -> Path:
    """F295 (review): what is known about the orbitals left aside: the SCF
    energy and, if the Davidson failed, its limit and last residual."""
    return aside.with_suffix(".json")


@contextlib.contextmanager
def _orbitals_before_stability(psi4, path: Path):
    """F295: saves the converged SCF orbitals in `path` right BEFORE the
    stability analysis (scf_finalize_energy calls it after convergence). If
    the Davidson fails, or the process dies during it, the hours of SCF are
    not lost: resuming starts the reference from them."""
    original = psi4.core.UHF.stability_analysis

    def saving(self):
        self.to_file(str(path))
        aside_meta(path).write_text(json.dumps(
            {"energia": float(self.energy())}), encoding="utf-8")
        return original(self)
    psi4.core.UHF.stability_analysis = saving
    try:
        yield
    finally:
        psi4.core.UHF.stability_analysis = original


def _keep_aside(err, aside: Path, what: str) -> str:
    """F295/F297: after a Davidson that did not converge, the converged
    orbitals stay in `aside` (saved by _orbitals_before_stability; an older
    Psi4 error still carries the wavefunction) with the limit that failed next
    to them. Returns the sentence for the message."""
    if not aside.exists() and getattr(err, "wfn", None) is not None:
        err.wfn.to_file(str(aside))
    if not aside.exists():
        return "The converged orbitals could not be saved."
    # F295 (review): with which limit it failed, so that resuming with the
    # same one (the Davidson guess is deterministic) is refused
    meta = aside_meta(aside)
    info = (json.loads(meta.read_text(encoding="utf-8"))
            if meta.exists() else {})
    info.update(maxiter=getattr(err, "maxiter", None),
                residuo=getattr(err, "residual", None))
    meta.write_text(json.dumps(info), encoding="utf-8")
    return (f"The converged orbitals were left in {aside}; resuming "
            f"(molechestra all --from param ...) starts {what} from them and "
            "repeats only the SCF iterations it needs and the analysis.")


def _stability_failure(psi4, err) -> bool:
    """F295: whether `err` is the Davidson of the analysis not converging, in
    any of its three forms."""
    if isinstance(err, StabilityNotConverged):
        return True
    if isinstance(err, TypeError):
        return PSI4_DAVIDSON_TYPEERROR in str(err)
    cls = getattr(psi4, "SCFConvergenceError", None)
    return (cls is not None and isinstance(err, cls)
            and "hessian eigenvectors" in str(err))


def _check_stability(wfn, t: dict, out: Path, what: str) -> list | None:
    """F132: the eigenvalues of the analysis (None if it was not asked for), or
    it aborts if one is negative, the Psi4 criterion ("Wavefunction
    unstable!")."""
    if not _wants_stability(t):
        return None
    eigenvalues = _stability_eigenvalues(wfn)
    if min(eigenvalues) < 0:
        raise SystemExit(
            f"[mcpb] the SCF of {what} is UNSTABLE: the Psi4 stability "
            f"analysis gave the eigenvalue {min(eigenvalues):.6g} (< 0; "
            f"all of them: {eigenvalues}). There is an orbital rotation that lowers "
            "the energy: the converged state is not a minimum and whatever is "
            "computed on it (Hessian, ESP) would be of that state. Psi4 only "
            "follows the instability for UHF (stability_analysis follow), not "
            f"for UKS. Check {out} (multiplicity, charge, spin state of the "
            "metal) before resuming with --from param. See F132 in "
            "ANALISIS.md.")
    return eigenvalues


def task_ref(t: dict, tmp: Path) -> dict:
    """F131: SCF on the UNdisplaced geometry; its orbitals (.npy) are the
    starting point of every Hessian displacement.

    F132: `guess read` inherits the state of the reference, whether or not it is
    a minimum with respect to orbital rotations. For UKS/UHF
    `stability_analysis check` is asked for (Psi4 manual, SCF > Stability
    Analysis) and it aborts with the Psi4 criterion (eigenvalue < 0,
    "Wavefunction unstable!"): `check` only reports, it neither aborts nor
    corrects, and `follow` is only for UHF (proc.py), so there is no automatic
    correction for UKS. With `guess` (orbitals of an earlier reference) the SCF
    starts from them."""
    import psi4
    name = t.get("nombre", "ref")
    _prepare(psi4, t, tmp, name)
    if _wants_stability(t):
        psi4.set_options({"stability_analysis": "check"})
    out = tmp / f"{name}.psi4.out"
    if not t.get("guess") and t.get("bs"):
        t = dict(t, guess=_bs_guess(psi4, t, tmp, name))     # F260
    mol = _molecule(psi4, t["simbolos"], t["xyz"], t["carga"], t["mult"])
    if t.get("guess"):
        psi4.set_options({"guess": "read"})
        _orbitals_to_scratch(psi4, mol, t["guess"])
        before = _count(out, NO_ORBITALS)
    t0 = time.time()
    orb = Path(t["orbitales"])
    aside = orb.with_name(orb.stem + ASIDE_SUFFIX)
    try:
        with _stability_davidson(psi4, t), \
                _orbitals_before_stability(psi4, aside):
            (e, wfn), aids = _scf_with_aids(                        # F307
                psi4, t, tmp, name, "the reference",
                lambda: psi4.energy(t["metodo"], molecule=mol,
                                    return_wfn=True),
                mol, start=t.get("guess"))
    except Exception as err:
        if not _stability_failure(psi4, err):
            raise
        kept = _keep_aside(err, aside, "the reference")
        raise SystemExit(
            f"[mcpb] the SCF of the reference converged but the Davidson of "
            f"its stability analysis did not converge ({err}). {kept} The "
            "orbitals are not used for the Hessian until the analysis says "
            "the state is stable. The Davidson limit is SOLVER_MAXITER, which "
            "Psi4 1.11 does not pass to it (fixed 60) and molechestra does: raise "
            f"it with --mcpb-stability-maxiter. Its iteration table is in "
            f"{out}. See F295 and F296 in ANALISIS.md.") from err
    # the analysis finished: its verdict decides, the copy is not resumed from
    # (an unstable state is redone from SAD, F132)
    aside.unlink(missing_ok=True)
    aside_meta(aside).unlink(missing_ok=True)
    if t.get("guess") and _count(out, NO_ORBITALS) > before:
        raise SystemExit(f"[mcpb] Psi4 did not read the orbitals {t['guess']} "
                         f"and started from SAD: see {out}.")
    eigenvalues = _check_stability(wfn, t, out, "the reference")
    fe_spins = _bs_check(wfn, t, "the reference")
    wfn.to_file(t["orbitales"])
    txt = out.read_text(errors="replace") if out.exists() else ""
    return {"energia": float(e), "iteraciones": _iterations(psi4),
            "espines_fe": fe_spins, "ayudas_scf": aids,
            "s2": _last_value(txt, "@S^2 Observed:"),
            "s2_esperado": _last_value(txt, "@S^2 Expected:"),
            "estabilidad": eigenvalues,
            "orbitales": t["orbitales"], "psi4": psi4.__version__,
            "segundos": round(time.time() - t0, 1)}


def _last_value(txt: str, label: str) -> float | None:
    """The last value Psi4 prints after `rotulo` (e.g. '@S^2 Observed:', which
    a UHF/UKS SCF writes); None if it is not there (closed shell)."""
    v = None
    for line in txt.splitlines():
        if label in line:
            v = float(line.split(label)[1].split()[0])
    return v


def task_grads(t: dict, tmp: Path) -> dict:
    import psi4
    name = t.get("nombre", "grads")
    _prepare(psi4, t, tmp, name)
    orbitals = t.get("orbitales")
    if orbitals:
        # F131: with SAD every displacement of a high-spin Fe(III) took 106-197
        # iterations and one did not converge in 200 (DIIS oscillating 3
        # kcal/mol above the state of its neighbours). The orbitals of the
        # reference put them in the SAME electronic state, which is what finite
        # differences call for. GUESS READ: "useful ... after small geometry
        # changes" (Psi4 manual, SCF > Initial Guess).
        psi4.set_options({"guess": "read"})
    out_path = tmp / f"{name}.psi4.out"
    out = []
    for k, xyz in enumerate(t["geometrias"]):
        t0 = time.time()
        mol = _molecule(psi4, t["simbolos"], xyz, t["carga"], t["mult"])
        if orbitals:
            _orbitals_to_scratch(psi4, mol, orbitals)
            before = _count(out_path, NO_ORBITALS)
        what = f"the displacement {t['indices'][k]}"
        # F307: a displacement rescued by convergence aids is the one that
        # could have slid to another state: it (and only it) gets the Psi4
        # stability analysis, with the Davidson limit of F296
        check = ({"stability_analysis": "check"} if _wants_stability(t)
                 else None)
        try:
            with _stability_davidson(psi4, t):
                (g, wfn), aids = _scf_with_aids(
                    psi4, t, tmp, name, what,
                    lambda: psi4.gradient(t["metodo"], molecule=mol,
                                          return_wfn=True),
                    mol, start=orbitals, extra=check)
        except Exception as err:
            if not _stability_failure(psi4, err):
                raise
            raise SystemExit(
                f"[mcpb] the SCF of {what} converged with convergence aids "
                f"(F307) but the Davidson of its stability analysis did not "
                f"converge ({err}); its state could not be checked. Raise "
                f"--mcpb-stability-maxiter (F296) or turn the aids off with "
                f"--mcpb-no-scf-aids. See {out_path}.") from err
        if orbitals and _count(out_path, NO_ORBITALS) > before:
            raise SystemExit(
                f"[mcpb] Psi4 did not read the orbitals of the reference "
                f"({orbitals}) for the geometry {t['indices'][k]} and started "
                f"from SAD: see {out_path}.")
        _bs_check(wfn, t, what)                                     # F260
        row = {"i": t["indices"][k], "energia": float(wfn.energy()),
               "iteraciones": _iterations(psi4),
               "grad": [float(v) for v in g.np.reshape(-1)],
               "segundos": round(time.time() - t0, 1)}
        if aids:
            row["ayudas_scf"] = aids
            row["estabilidad"] = _check_stability(
                wfn, t, out_path, f"{what} (rescued by convergence aids, "
                "F307)")
            txt = out_path.read_text(errors="replace") \
                if out_path.exists() else ""
            row["s2"] = _last_value(txt, "@S^2 Observed:")
            row["espines_fe"] = _same_valences(wfn, t, what)
        out.append(row)
        psi4.core.clean()
    return {"resultados": out, "psi4": psi4.__version__}


def _same_valences(wfn, t: dict, what: str) -> dict | None:
    """F307 (review): a rescued displacement of a broken-symmetry site has to
    keep the valence assignment of the reference: the Fe with the largest and
    the smallest |spin| (Fe(III) and Fe(II) of a mixed-valence pair, F260)
    must be the same ones. The signs (_bs_check) do not see an electron that
    moved to the other Fe; no threshold is needed, only the ordering."""
    fe = _bs_check(wfn, t, what)
    ref = t.get("espines_ref")
    if not fe or not ref:
        return fe

    def ends(spins):
        order = sorted(spins, key=lambda k: abs(float(spins[k])))
        return order[0], order[-1]
    if set(fe) == set(ref) and ends(fe) != ends(ref):
        raise SystemExit(
            f"[mcpb] {what} was rescued by convergence aids (F307) and its Fe "
            f"spins {fe} do not keep the assignment of the reference {ref} "
            f"(Fe with the smallest/largest |spin|): the SCF converged to "
            f"another valence state. Set the aids by hand with "
            f"psi4_scf_options or turn them off with --mcpb-no-scf-aids. See "
            f"F307 in ANALISIS.md.")
    return fe


def _count(f: Path, text: str) -> int:
    try:
        return f.read_text(errors="replace").count(text)
    except FileNotFoundError:
        return 0


def task_opt(t: dict, tmp: Path) -> dict:
    import psi4
    _prepare(psi4, t, tmp, "opt")
    # The MCPB small model is floppy (chains cut with free caps). With the
    # optking defaults (no backsteps, steps of 0.5 bohr) in 5CPA one step
    # folded the Glu (+23 kcal/mol), it was ACCEPTED, and the optimisation
    # stayed stuck until the iterations ran out. Criterion 'gau': the Gaussian
    # one, the one the MCPB protocol assumes. Coordinates 'both' (internal +
    # cartesian): with internals only, in 5CPA the Max Force stayed pinned at
    # 1.2e-3 on a coordinate of the bidentate Zn-Glu ring for 145 steps, with
    # the cartesian gradient already at 1.5e-4; with 'both' it closes in 1.
    op = {"geom_maxiter": int(t.get("max_pasos", 200)),
          "g_convergence": "gau", "consecutive_backsteps": 2,
          "intrafrag_step_limit": 0.2, "dynamic_level": 1,
          "opt_coordinates": "both"}
    op.update(t.get("opciones_opt") or {})
    psi4.set_options(op)
    t0 = time.time()
    # F260: the first step starts from the broken-symmetry guess; optking
    # reads the orbitals of the previous step from the second one on
    guess = _bs_guess(psi4, t, tmp, "opt")
    mol = _molecule(psi4, t["simbolos"], t["xyz"], t["carga"], t["mult"])
    if guess:
        # no stability analysis on every step (the opt never had one); the
        # reference SCF of the Hessian checks the final geometry
        psi4.set_options({"guess": "read", "stability_analysis": "none"})
        _orbitals_to_scratch(psi4, mol, guess)
    # 5CPA from scratch (2026-10-01): at 200 steps the forces already met 'gau'
    # but the geometry kept sliding along a soft mode (dE ~1e-5 Ha and Max Disp
    # ~0.05 bohr per step). Optking drags an updated Hessian that is no longer
    # any use; it is restarted from the LAST geometry (optking leaves it in
    # `mol` even when it fails) with a fresh Hessian. The convergence criterion
    # is NOT loosened.
    restarts = int(t.get("reinicios", 2))
    aid_log = []
    for attempt in range(restarts + 1):
        try:
            # F307: an SCF of any step that does not converge goes through
            # the ladder; the aid stays on for the rest of THAT optimisation
            # (the final geometry is checked by the reference SCF)
            if t.get("bs"):          # F260: its spins are checked at the end
                (e, wfn), aids = _scf_with_aids(
                    psi4, t, tmp, "opt", "a step of the optimisation",
                    lambda: psi4.optimize(t["metodo"], molecule=mol,
                                          return_wfn=True), mol, start=guess)
            else:
                e, aids = _scf_with_aids(
                    psi4, t, tmp, "opt", "a step of the optimisation",
                    lambda: psi4.optimize(t["metodo"], molecule=mol), mol,
                    start=guess)
                wfn = None
            if aids:
                aid_log.append(aids)
            break
        except psi4.OptimizationConvergenceError:
            if attempt == restarts:
                raise
            print(f"opt: not converged in {op['geom_maxiter']} steps; restart "
                  f"{attempt + 1}/{restarts} from the last geometry",
                  file=sys.stderr, flush=True)
            psi4.core.clean()
    xyz = [[v * BOHR for v in row] for row in mol.geometry().to_array()]
    fe_spins = _bs_check(wfn, t, "the optimised small model")      # F260
    return {"xyz": xyz, "energia": float(e), "psi4": psi4.__version__,
            "espines_fe": fe_spins, "ayudas_scf": aid_log or None,
            "reinicios": attempt,
            "segundos": round(time.time() - t0, 1)}


def task_esp(t: dict, tmp: Path) -> dict:
    import numpy as np
    import psi4

    from molechestra.resp_worker import MK_RADII, _subsample, mk_grid
    _prepare(psi4, t, tmp, "esp")
    # F132: another UKS SCF from SAD (it cannot read the orbitals of the small
    # model: other atoms, another basis); it is checked like the reference.
    # F297: `guess` are its OWN converged orbitals, left aside by an earlier
    # attempt whose stability analysis did not finish (mcpb.large_esp)
    if _wants_stability(t):
        psi4.set_options({"stability_analysis": "check"})
    t0 = time.time()
    out = tmp / "esp.psi4.out"
    guess = t.get("guess") or _bs_guess(psi4, t, tmp, "esp")       # F260
    mol = _molecule(psi4, t["simbolos"], t["xyz"], t["carga"], t["mult"])
    if guess:
        psi4.set_options({"guess": "read"})
        _orbitals_to_scratch(psi4, mol, guess)
        before = _count(out, NO_ORBITALS)
    aside = tmp / ("esp_orbitales" + ASIDE_SUFFIX)                 # F297
    try:
        with _stability_davidson(psi4, t), \
                _orbitals_before_stability(psi4, aside):            # F296/F297
            (e, wfn), aids = _scf_with_aids(                        # F307
                psi4, t, tmp, "esp", "the ESP of the large model",
                lambda: psi4.energy(t["metodo"], molecule=mol,
                                    return_wfn=True), mol, start=guess)
    except Exception as err:
        if not _stability_failure(psi4, err):
            raise
        kept = _keep_aside(err, aside, "the ESP of the large model")
        raise SystemExit(
            f"[mcpb] the SCF of the ESP of the large model converged but the "
            f"Davidson of its stability analysis did not converge ({err}). "
            f"{kept} The Davidson limit is SOLVER_MAXITER, which Psi4 1.11 "
            "does not pass to it (fixed 60) and molechestra does: raise it with "
            f"--mcpb-stability-maxiter. Its iteration table is in {out}. See "
            "F296 and F297 in ANALISIS.md.") from err
    # the analysis finished: its verdict decides (F295, as in the reference)
    aside.unlink(missing_ok=True)
    aside_meta(aside).unlink(missing_ok=True)
    if guess and _count(out, NO_ORBITALS) > before:
        raise SystemExit(f"[mcpb] Psi4 did not read the orbitals {guess} "
                         f"and started from SAD: see {out}.")
    t_scf = time.time() - t0
    eigenvalues = _check_stability(wfn, t, out, "the ESP of the large model")
    fe_spins = _bs_check(wfn, t, "the ESP of the large model")
    txt = out.read_text(errors="replace") if out.exists() else ""
    # the radii MCPB declares for the metal (ReadRadii) are added to the MK ones
    radii = dict(MK_RADII)
    radii.update({k.upper(): float(v) for k, v in t.get("radios", {}).items()})
    old_radii = dict(MK_RADII)
    MK_RADII.clear()
    MK_RADII.update(radii)
    try:
        if t.get("puntos"):
            # given points (e.g. those of a reference run)
            points = [tuple(x) for x in t["puntos"]]
        else:
            points = mk_grid(t["simbolos"], t["xyz"],
                               tuple(t.get("capas", (1.4, 1.6, 1.8, 2.0))),
                               float(t.get("densidad", 1.0)))
    finally:
        MK_RADII.clear()
        MK_RADII.update(old_radii)
    points, step = _subsample(points, int(t.get("max_puntos", 120000)))
    (tmp / "grid.dat").write_text(
        "\n".join("{:.10f} {:.10f} {:.10f}".format(*p) for p in points) + "\n",
        encoding="utf-8")
    t1 = time.time()
    # F402: Mulliken goes in the SAME call as the ESP. The wavefunction is
    # already converged, so it costs no new SCF. It is needed to be able to
    # follow the protocol of Henriques et al. 2013, which imposes the metal
    # charge (Mulliken) inside the RESP fit because the ESP determines it
    # poorly (measured in F400: moving the haem Fe by 1.14 e changes the fit
    # by 1 %).
    psi4.oeprop(wfn, "GRID_ESP", "MULLIKEN_CHARGES")
    try:
        mulliken = [float(x) for x in
                    np.asarray(wfn.variable("MULLIKEN_CHARGES")).reshape(-1)]
    except Exception as err:                        # noqa: BLE001
        # it does not abort: Mulliken is an extra, the ESP is what matters
        print(f"[mcpb] Psi4 did not return the Mulliken charges: {err}",
              file=sys.stderr)
        mulliken = []
    esp = np.loadtxt(tmp / "grid_esp.dat").reshape(-1)
    if len(esp) != len(points):
        raise SystemExit(f"[mcpb] Psi4 returned {len(esp)} ESP values for "
                         f"{len(points)} points.")
    # the potential AT each nucleus is not used by resp; MCPB reads and drops it
    return {"energia": float(e), "puntos": [list(p) for p in points],
            "esp": [float(v) for v in esp], "submuestreo": step,
            "mulliken": mulliken,                              # F402
            "estabilidad": eigenvalues, "espines_fe": fe_spins,
            "ayudas_scf": aids,
            "s2": _last_value(txt, "@S^2 Observed:"),
            "s2_esperado": _last_value(txt, "@S^2 Expected:"),
            "psi4": psi4.__version__,
            "segundos": {"scf": round(t_scf, 1),
                         "esp": round(time.time() - t1, 1)}}


TASKS = {"grads": task_grads, "ref": task_ref, "opt": task_opt,
          "esp": task_esp}


def write_result(out_path, res) -> None:
    """F362: the result of a task, written ATOMICALLY.

    A plain `write_text` leaves a truncated `_res.json` if the process dies in
    the middle (the SIGTERM of F360, Ctrl-C, an OOM), and on resume the host
    gets a raw JSONDecodeError instead of a clear error -for a result that
    cost hours of QM. The temporary goes in the SAME directory, because
    `os.replace` is only atomic within one filesystem.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".partial")
    try:
        tmp.write_text(json.dumps(res), encoding="utf-8")
        os.replace(tmp, out_path)
    finally:
        # if the replace did not happen (a crash, a failure), the partial file
        # is not left behind pretending to be a result
        with contextlib.suppress(OSError):
            if tmp.exists():
                tmp.unlink()


def main(argv):
    if len(argv) != 2:
        print(__doc__)
        return 2
    job_file = Path(argv[1]).resolve()
    t = json.loads(job_file.read_text(encoding="utf-8"))
    tmp = Path(t.get("carpeta", job_file.parent)).resolve()
    tmp.mkdir(parents=True, exist_ok=True)
    res = TASKS[t["tarea"]](t, tmp)
    out_path = Path(t.get("salida", str(job_file.with_suffix("")) + "_res.json"))
    write_result(out_path, res)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
