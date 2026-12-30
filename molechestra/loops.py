"""loops.py - rebuilding chain gaps with PDBFixer.

A crystal almost always has loops without electron density. If those residues
are missing, there are three bad ways out and one good one:

  * leave them: tleap joins the ends with a ~10 A stretched peptide bond and
    the minimisation deforms the whole protein to close it;
  * `--on-gaps ter`: two chains are left with charged termini IN THE MIDDLE of
    the protein, which is an electrostatic artefact in the middle of the system;
  * `--on-gaps abort`: correct but it solves nothing;
  * model the loop, which is what this module does.

Criterion (the usual one in the system preparation literature): the
**internal** gaps of up to `max_len` residues (default 10) are modelled. The
terminal stretches and the long gaps are NOT modelled: they are usually
intrinsically disordered regions, unexpressed domains or purification tags, and
a model of 30 invented residues is worse than not having them.

What is modelled is a MODEL, not experimental data: it is recorded in
state.json and warned about on the console.

PDBFixer does NOT impose the chirality or the trans omega when building a loop
(2026-10-06, 3ZDN 32-39: in 12 out of 12 attempts between 1 and 5 D residues
and at least 2 cis bonds without a proline came out). The AMBER minimisation
does not fix it -huge barriers would have to be crossed- and the system dies at
step 0 of the MD. That is why each model is REFINED with OpenMM (which comes
with PDBFixer) and REVIEWED (geometry.py); of several attempts, the one with
the lowest energy that passes is kept.

One loop per system (F555): the chosen model is kept in the work dir with its
provenance and every later run of 'separate' reuses it. PDBFixer and the H
placement of the refinement get a fixed seed and OpenMM runs on one CPU thread
(F556), which makes the model
repeatable on one machine but not across machines or OpenMM versions: keeping
the model is what guarantees that a system always has the same loop.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from . import geometry
from .errors import PreflightError, StageError
from .resnames import is_water
from .shell import file_sha256
from .defaults import value

LOG = logging.getLogger("molechestra")

#: how many residues in a row are rebuilt at most
DEFAULT_MAX_GAP = value("max_gap")   # F413: the registry
#: how many models of the loop are built and refined to choose the best one
DEFAULT_ATTEMPTS = 8
#: F556: PDBFixer seed of attempt 0 (attempt i uses LOOP_SEED + i)
LOOP_SEED = value("loops_seed")
#: F556: threads of the OpenMM CPU platform for the loop. Not a physical
#: parameter, a reproducibility one: the result depends on the thread count,
#: and with more than one thread the NonbondedForce minimisations of the
#: refinement (addHydrogens' own included) gave different results from the
#: SAME input in two processes (3ZDN, 4 threads); with 1, identical bit for
#: bit. One thread is slower, but a system models its loop once (F555).
LOOP_CPU_THREADS = 1
#: two non-bonded heavy atoms (beyond 1-3) closer than this clash.
#: An N-O hydrogen bond measures >= 2.6 A.
CLASH_CUTOFF = 2.2
#: the same counting hydrogens, over the refined model (already minimised): an
#: H...O of a hydrogen bond measures >= 1.8 A. In 3ZDN an attempt without
#: clashes between heavy atoms sat at 4e8 kJ/mol because of an H closer than
#: this.
CLASH_CUTOFF_H = 1.5


def select_gaps_to_model(missing: dict, chain_lengths: dict,
                         max_len: int = DEFAULT_MAX_GAP) -> tuple[dict, list]:
    """Filter PDBFixer's `missingResidues`: only internal and short gaps.

    `missing` is {(chain_idx, residue_idx_in_the_chain): [resnames]} just as
    `fixer.findMissingResidues()` leaves it. Index 0 means "before the first
    resolved residue" (N terminus) and `len(chain)` "after the last one"
    (C terminus).

    `chain_lengths` is {chain_idx: how many resolved residues it has}.

    Returns (the_ones_that_are_modelled, [(reason, key, n) of the ones that are
    not]).
    """
    if max_len < 0:
        raise PreflightError(
            f"[loops] --max-gap has to be >= 0 ({max_len} was asked for).")
    to_model, dropped = {}, []
    for key, resnames in sorted(missing.items()):
        chain_idx, res_idx = key
        n = len(resnames)
        length = chain_lengths.get(chain_idx, 0)
        if res_idx == 0:
            dropped.append(("N terminus", key, n))
        elif res_idx >= length:
            dropped.append(("C terminus", key, n))
        elif n > max_len:
            dropped.append((f"more than {max_len} residues", key, n))
        else:
            to_model[key] = resnames
    return to_model, dropped


def _heavy_for_clashes(atoms) -> list[int]:
    """Indices of the heavy atoms the loop clash check looks at: no H and no
    water. F365: every crystal water name counts (resnames.is_water); with
    only HOH/WAT a DOD water of a neutron structure was a heavy atom that could
    reject a good loop model."""
    return [a.index for a in atoms
            if a.element is not None and a.element.symbol != "H"
            and not is_water(a.residue.name)]


def _cpu_platform(platform_cls):
    """OpenMM's CPU platform with a FIXED number of threads (F556).

    The CPU platform splits the force sums among its threads, and its default
    is one thread per core (or OPENMM_CPU_THREADS): with the same seed, 1, 2
    and 4 threads gave three different loops for 3ZDN, and with 4 the
    refinement was not even repeatable (ANALISIS.md F556). The number is
    fixed (LOOP_CPU_THREADS) so the model does not depend on the machine's
    core count or on the environment."""
    platform = platform_cls.getPlatformByName("CPU")
    platform.setPropertyDefaultValue("Threads", str(LOOP_CPU_THREADS))
    return platform


def _key(r) -> tuple:
    return (r.chain.id, r.id, r.insertionCode)


def _build(input_pdb: Path, max_len: int, seed: int | None = None):
    """One PDBFixer model: (fixer, to_model, dropped, new_residues,
    added_atoms).

    `added_atoms` are ALL the atoms PDBFixer put in, {(residue key, name)}:
    those of the loop and also the truncated side chains of the crystal and the
    terminal OXT, which `addMissingAtoms` completes all over the protein and at
    random (3ZDN: a CE of Lys448 1.07 A from the N of His449).

    F556: `seed` goes to `addMissingAtoms(seed=)`, the seed of the Langevin
    integrator PDBFixer steps when two new atoms are closer than 1.3 A after
    its first minimisation. Without it OpenMM draws a seed per Context and the
    loop changes from run to run (3ZDN 32-39: 10 different models in 10 runs;
    with seed 42, 10 identical ones, ANALISIS.md F556).
    """
    import inspect
    import os

    from openmm import Platform
    from pdbfixer import PDBFixer

    # addMissingAtoms minimises with an OpenMM Context, and without a platform
    # OpenMM picks CUDA: it disputes the GPU with the production MD and,
    # besides, starting CUDA leaves the encoding of the process in ASCII, so
    # the next subprocess with UTF-8 output blows up (campaign 2026-10-08:
    # 1M17 --max-gap 12, UnicodeDecodeError on importing scipy). Always CPU.
    os.environ.setdefault("OPENMM_DEFAULT_PLATFORM", "CPU")
    try:
        fixer = PDBFixer(filename=str(input_pdb),
                         platform=_cpu_platform(Platform))
    except TypeError:                            # old PDBFixer, without platform
        fixer = PDBFixer(filename=str(input_pdb))
    fixer.findMissingResidues()
    if not fixer.missingResidues:
        return fixer, {}, [], set(), set()
    lengths = {i: len(list(c.residues()))
               for i, c in enumerate(fixer.topology.chains())}
    to_model, dropped = select_gaps_to_model(fixer.missingResidues, lengths,
                                             max_len)
    fixer.missingResidues = to_model
    if not to_model:
        return fixer, to_model, dropped, set(), set()
    before = {_key(r) for r in fixer.topology.residues()}
    atoms_before = {(_key(a.residue), a.name) for a in fixer.topology.atoms()}
    fixer.findMissingAtoms()
    if seed is not None and "seed" in inspect.signature(
            fixer.addMissingAtoms).parameters:
        fixer.addMissingAtoms(seed=int(seed))
    else:
        if seed is not None:
            LOG.warning("loops: this PDBFixer has no 'seed' in "
                        "addMissingAtoms: the loop model is NOT reproducible "
                        "(the one kept in the work dir is still reused). "
                        "Update it: conda install -c conda-forge pdbfixer")
        fixer.addMissingAtoms()
    new = {_key(r) for r in fixer.topology.residues()} - before
    added = {(_key(a.residue), a.name)
             for a in fixer.topology.atoms()} - atoms_before
    return fixer, to_model, dropped, new, added


def _pdbfixer_takes_seed() -> bool:
    """Whether the installed PDBFixer's addMissingAtoms takes `seed` (F556;
    the same test _build makes before passing it)."""
    import inspect

    from pdbfixer import PDBFixer
    try:
        return "seed" in inspect.signature(PDBFixer.addMissingAtoms).parameters
    except (TypeError, ValueError):                     # pragma: no cover
        return False


def _label(atom) -> str:
    r = atom.residue
    return f"{r.name}{r.id}{r.chain.id}:{atom.name}"


def _angstrom(positions) -> np.ndarray:
    from openmm import unit
    return np.array(positions.value_in_unit(unit.angstrom))


def check_model(topology, xyz: np.ndarray, new_keys: set,
                   added_keys: set = frozenset()) -> dict:
    """Chirality, omega and clashes of the `new_keys` residues (and their
    junctions); the clashes also for the loose `added_keys` ones (side chains).

    `xyz` in A. Returns {"d", "cis", "estereo", "metilos", "peptide",
    "choques"} (lists, see geometry.check_residues); the model is good if
    `_is_sound()`. "peptide" (F881) is the length of the junction bonds: it
    only rejects the model when the bond is strained by
    `geometry.MAX_BOND_STRAIN` or more (see `_strained_peptide`).
    """
    residues = list(topology.residues())
    bonded: dict[int, set] = {}
    for b in topology.bonds():
        bonded.setdefault(b[0].index, set()).add(b[1].index)
        bonded.setdefault(b[1].index, set()).add(b[0].index)

    # the new ones and one residue on each side: the omega of the junction
    # counts too
    idx_new = [k for k, r in enumerate(residues) if _key(r) in new_keys]
    with_omega = {j for k in idx_new for j in (k - 1, k, k + 1)
                  if 0 <= j < len(residues)}
    # the side chains completed outside the loop: only their chirality
    # (3ZDN: a Leu228 with the methyls swapped); their omega is from the crystal
    with_added = {k for k, r in enumerate(residues)
                  if any((_key(r), a.name) in added_keys for a in r.atoms())}
    items, previous = [], None
    for k in sorted(with_omega | with_added):
        r = residues[k]
        at = {a.name: a.index for a in r.atoms()}
        joined = False
        if (k in with_omega and previous is not None
                and previous.chain is r.chain and "N" in at):
            c_prev = next((a.index for a in previous.atoms() if a.name == "C"),
                          None)
            joined = c_prev is not None and c_prev in bonded.get(at["N"], ())
        items.append({"etiqueta": f"{r.name}{r.id}{r.chain.id}",
                      "resname": r.name, "unido_al_anterior": joined,
                      "atomos": {n: xyz[i] for n, i in at.items()}})
        previous = r
    qc = geometry.check_residues(items)

    # clashes: heavy atoms put in by PDBFixer against any heavy atom
    atoms = list(topology.atoms())
    heavy = _heavy_for_clashes(atoms)
    of_the_loop = {a.index for a in atoms if _key(a.residue) in new_keys
                   or (_key(a.residue), a.name) in added_keys}
    clashes = []
    for i, j in geometry.close_pairs(xyz[heavy], CLASH_CUTOFF):
        a, b = heavy[i], heavy[j]
        if a not in of_the_loop and b not in of_the_loop:
            continue
        nb_a = bonded.get(a, set())
        if b in nb_a or any(b in bonded.get(v, ()) for v in nb_a):
            continue                                   # 1-2 or 1-3
        ra, rb = atoms[a].residue, atoms[b].residue
        clashes.append((f"{ra.name}{ra.id}{ra.chain.id}:{atoms[a].name}",
                        f"{rb.name}{rb.id}{rb.chain.id}:{atoms[b].name}",
                        round(float(np.linalg.norm(xyz[a] - xyz[b])), 2)))
    qc["choques"] = clashes
    return qc


def fix_methyls(fixer) -> list[str]:
    """Un-swap the methyls of the Leu/Val that PDBFixer named the wrong way
    round (it exchanges the positions of CD1/CD2 or CG1/CG2 and of their H). It
    is only a change of names: the geometry is the same. Returns the labels."""
    from openmm import unit

    nm = unit.nanometer
    positions = [p.value_in_unit(nm) for p in fixer.positions]
    xyz = np.array(positions) * 10.0
    touched = []
    for r in fixer.topology.residues():
        if r.name not in geometry.PROCHIRAL:
            continue
        at = {a.name: a.index for a in r.atoms()}
        if not geometry.swapped_methyls(r.name,
                                           {n: xyz[i] for n, i in at.items()}):
            continue
        for a, b in geometry.pairs_to_swap(r.name, at):
            positions[at[a]], positions[at[b]] = (positions[at[b]],
                                                  positions[at[a]])
        touched.append(f"{r.name}{r.id}{r.chain.id}")
    if touched:
        fixer.positions = unit.Quantity(positions, nm)
    return touched


def _strained_peptide(qc: dict) -> list[dict]:
    """The peptide bonds of the model that are a defect, not just a rarity.

    F881: `geometry.check_residues` lists every C-N that fails EITHER
    criterion, and the two mean different things here. The bonds of a model
    are built by the force field and then minimised, so one that still costs
    `geometry.MAX_BOND_STRAIN` means the minimisation did not close the
    junction: the model is broken and the next attempt is taken. Being more
    than 5 sigma from the crystallographic value is weaker evidence - the
    value the force field relaxes to, 1.335 A, is itself +0.43 sigma off that
    mean - so it is reported and the model is kept. Rejecting on it would risk
    aborting runs that work today, and how often PDBFixer leaves a junction in
    that band has not been measured.
    """
    return [b for b in qc.get("peptide") or () if b.get("strained")]


def _is_sound(qc: dict) -> bool:
    return not (qc["d"] or qc["cis"] or qc.get("estereo") or qc.get("metilos")
                or qc["choques"] or _strained_peptide(qc))


def _seeded_add_hydrogens(modeller, forcefield, seed: int | None,
                          platform=None) -> None:
    """`Modeller.addHydrogens` with Python's `random` seeded (F556).

    OpenMM's Modeller puts each new H at a position drawn from the GLOBAL
    `random` module before a 50-step minimisation (openmm/app/modeller.py,
    8.2, lines 1011-1013): with the PDBFixer model already identical, four
    processes gave four different refined loops. The caller's random state is
    restored afterwards. `platform` is where its minimisation runs (the
    loop's CPU platform, with its fixed threads)."""
    import random

    if seed is None:
        modeller.addHydrogens(forcefield, pH=7.0, platform=platform)
        return
    outside = random.getstate()
    random.seed(int(seed))
    try:
        modeller.addHydrogens(forcefield, pH=7.0, platform=platform)
    finally:
        random.setstate(outside)


def _refine(fixer, new_keys: set, added_keys: set = frozenset(),
            seed: int | None = None) -> tuple[float, list]:
    """Refine the `new_keys` residues of `fixer` with OpenMM and write the new
    positions back into it. Returns (final energy in kJ/mol, overlaps with H).
    `seed` seeds the H placement of Modeller (F556).

    The overlaps are measured WITH hydrogens (the PDBFixer model has none): in
    3ZDN an attempt without defects in the heavy atoms sat at 6.7e7 kJ/mol.

    The atoms PDBFixer put in (the loop and the completed side chains) and all
    the H are moved; the heavy atoms of the crystal stay fixed. The free H
    matter: the ones Modeller adds used to stay fixed and sometimes overlapping,
    and they inflated the energy of an attempt through no fault of the loop.
      1. bonded terms + L chirality and trans omega restraints + a SOFT
         repulsion (finite at r=0): the loop can pass through itself to
         disentangle without getting inside the rest of the protein;
      2. full amber14 (cutoff 10 A) with the same restraints.
    """
    from openmm import (
        Context,
        CustomNonbondedForce,
        CustomTorsionForce,
        LocalEnergyMinimizer,
        Platform,
        VerletIntegrator,
        unit,
    )
    from openmm.app import CutoffNonPeriodic, ForceField, Modeller

    try:
        platform = _cpu_platform(Platform)               # the GPU is the MD's
    except Exception:                                    # pragma: no cover  # noqa: BLE001
        platform = None
    m = Modeller(fixer.topology, fixer.positions)
    m.delete([r for r in m.topology.residues()
              if r.name not in geometry.AMINO_ACIDS])
    ff = ForceField("amber14-all.xml")
    _seeded_add_hydrogens(m, ff, seed, platform)
    top = m.topology
    residues = list(top.residues())
    of_the_model = {a.index for a in top.atoms()
                    if _key(a.residue) in new_keys
                    or (_key(a.residue), a.name) in added_keys}
    free = of_the_model | {a.index for a in top.atoms()
                           if a.element.symbol == "H"}

    # the CA-N-C-CB improper of an L, measured over the experimental part
    x0 = _angstrom(m.positions)
    impropers = []
    for r in residues:
        at = {a.name: a.index for a in r.atoms()}
        if _key(r) not in new_keys and all(k in at for k in ("CA", "N", "C", "CB")):
            impropers.append(geometry.dihedral(x0[at["CA"]], x0[at["N"]],
                                             x0[at["C"]], x0[at["CB"]]))
    l_target = np.radians(float(np.median(impropers)) if impropers else 34.0)

    def restraints():
        t = CustomTorsionForce("k*(1-cos(theta-t0))")
        t.addPerTorsionParameter("k")
        t.addPerTorsionParameter("t0")
        is_new = [_key(r) in new_keys for r in residues]
        for k, r in enumerate(residues):
            a = {z.name: z.index for z in r.atoms()}
            if is_new[k] and "CB" in a:
                t.addTorsion(a["CA"], a["N"], a["C"], a["CB"], [500.0, l_target])
            # the chiral CB of Ile/Thr, if PDBFixer built it
            q = geometry.CB_CHIRAL.get(r.name)
            if q and all(n in a for n in q[0]) and any(
                    a[n] in of_the_model for n in q[0]):
                t.addTorsion(*(a[n] for n in q[0]),
                             [500.0, q[1] * np.radians(34.0)])
            # omega between k-1 and k, if either of the two is from the loop
            if k == 0 or residues[k - 1].chain is not r.chain:
                continue
            if not (is_new[k - 1] or is_new[k]):
                continue
            if not is_new[k] and r.name in geometry.CIS_ALLOWED:
                continue                      # an experimental X-Pro is honoured
            p = {z.name: z.index for z in residues[k - 1].atoms()}
            if all(n in p for n in ("CA", "C")) and all(n in a for n in ("N", "CA")):
                t.addTorsion(p["CA"], p["C"], a["N"], a["CA"], [500.0, np.pi])
        return t

    def system(full: bool):
        s = ff.createSystem(top, nonbondedMethod=CutoffNonPeriodic,
                            nonbondedCutoff=1.0 * unit.nanometer,
                            constraints=None)
        if not full:
            for i in reversed(range(s.getNumForces())):
                if type(s.getForce(i)).__name__ == "NonbondedForce":
                    s.removeForce(i)
            rep = CustomNonbondedForce("kr*step(sg-r)*(sg-r)^2; sg=0.5*(s1+s2)")
            rep.addGlobalParameter("kr", 5e4)
            rep.addPerParticleParameter("s")
            rep.setNonbondedMethod(CustomNonbondedForce.CutoffNonPeriodic)
            rep.setCutoffDistance(0.6)
            for a in top.atoms():
                rep.addParticle([0.12 if a.element.symbol == "H" else 0.30])
            rep.createExclusionsFromBonds(
                [(b[0].index, b[1].index) for b in top.bonds()], 3)
            rep.addInteractionGroup(free, set(range(top.getNumAtoms())))
            s.addForce(rep)
        for a in top.atoms():
            if a.index not in free:
                s.setParticleMass(a.index, 0)      # mass 0 = fixed in OpenMM
        s.addForce(restraints())
        return s

    pos, energy = m.positions, float("inf")
    for full in (False, True):
        s = system(full)
        integ = VerletIntegrator(0.001)
        ctx = (Context(s, integ, platform) if platform
               else Context(s, integ))
        ctx.setPositions(pos)
        LocalEnergyMinimizer.minimize(ctx, 1.0, 5000)
        st = ctx.getState(getPositions=True, getEnergy=True)
        pos = st.getPositions()
        energy = st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        del ctx, integ

    xf = _angstrom(pos)
    atoms = list(top.atoms())
    neighbours: dict[int, set] = {}
    for b in top.bonds():
        neighbours.setdefault(b[0].index, set()).add(b[1].index)
        neighbours.setdefault(b[1].index, set()).add(b[0].index)
    # what PDBFixer built and its H are watched; a rub between two H of the
    # crystal (pdb2pqr rebuilds them) is not this model's business
    watched = of_the_model | {h for h in free - of_the_model
                              if neighbours.get(h, set()) & of_the_model}
    overlaps = []
    for i, j in geometry.close_pairs(xf, CLASH_CUTOFF_H):
        i, j = int(i), int(j)
        if i not in watched and j not in watched:
            continue
        near = neighbours.get(i, set())
        if j in near or any(j in neighbours.get(v, ()) for v in near):
            continue                                   # 1-2 or 1-3
        overlaps.append((_label(atoms[i]), _label(atoms[j]),
                         round(float(np.linalg.norm(xf[i] - xf[j])), 2)))

    # back to the PDBFixer model (without H, with heteroatoms): only the loop
    new_pos = {(_key(a.residue), a.name): p
               for a, p in zip(top.atoms(), pos) if a.index in of_the_model}
    nm = unit.nanometer
    positions = [p.value_in_unit(nm) for p in fixer.positions]
    for a in fixer.topology.atoms():
        k = (_key(a.residue), a.name)
        if k in new_pos:
            positions[a.index] = new_pos[k].value_in_unit(nm)
    fixer.positions = unit.Quantity(positions, nm)
    return float(energy), overlaps


def _defects(qc: dict) -> str:
    parts = []
    if qc["d"]:
        parts.append(f"{len(qc['d'])} D residue(s) ({', '.join(qc['d'][:4])})")
    if qc["cis"]:
        parts.append(f"{len(qc['cis'])} cis peptide bond(s) without Pro "
                     f"({', '.join(f'{a}-{b}' for a, b, _ in qc['cis'][:3])})")
    if qc.get("estereo"):
        parts.append(f"{len(qc['estereo'])} Ile/Thr with the CB inverted "
                     f"({', '.join(qc['estereo'][:4])})")
    if qc.get("metilos"):
        parts.append(f"{len(qc['metilos'])} Leu/Val with the methyls swapped "
                     f"({', '.join(qc['metilos'][:4])})")
    if qc.get("peptide"):
        bad = _strained_peptide(qc)
        b = (bad or qc["peptide"])[0]
        parts.append(
            f"{len(qc['peptide'])} peptide bond(s) of an abnormal length, "
            f"{len(bad)} of them strained by "
            f"{geometry.MAX_BOND_STRAIN:.0f} kcal/mol or more (the worst "
            f"{b['a']}-{b['b']} {b['dist']:.3f} A, {b['sigmas']:+.1f} sigma, "
            f"{b['strain']:.1f} kcal/mol)")
    if qc["choques"]:
        a, b, d = qc["choques"][0]
        parts.append(f"{len(qc['choques'])} clash(es) (the worst {a}-{b} "
                     f"{d:.2f} A)")
    return "; ".join(parts) or "no defects"


def _abort_if_internal_left(fixer, dropped_gaps: list, max_len: int,
                                chains: set | None) -> None:
    """An INTERNAL gap that is not modelled (longer than --max-gap) is left
    open, and with --on-gaps model nothing stops it: tleap sews it with a
    stretched bond and only 'validate' stops it (campaign 2026-10-06: 1M17, 12
    residues after His292; six minutes of preparation thrown away). It is
    stopped here.

    `chains` are those of --chains (None = all of them): a gap in a chain that
    is going to be dropped does not matter. The N/C termini do not count: there
    is nothing to sew there."""
    abort_on_open_gaps(internal_open_gaps(fixer, dropped_gaps), max_len,
                       chains)


def internal_open_gaps(fixer, dropped_gaps: list) -> list:
    """The internal gaps left open, of ALL chains, as [chain, after, n]
    ('after' = the residue before the gap, e.g. 'HIS292'). It goes into the
    loop provenance (F557): a reused model must run the same check against
    the --chains of the current run, and the dropped gaps alone carry only a
    chain INDEX of the PDBFixer topology."""
    internal = [d for d in dropped_gaps if not d[0].endswith("terminus")]
    if not internal:
        return []
    names = [c.id for c in fixer.topology.chains()]
    residues = [list(c.residues()) for c in fixer.topology.chains()]
    out = []
    for _reason, (ic, ir), n in internal:
        chain = names[ic] if ic < len(names) else str(ic)
        prev = residues[ic][ir - 1] if ic < len(residues) else None
        after = f"{prev.name}{prev.id}" if prev is not None else f"#{ir}"
        out.append([chain, after, int(n)])
    return out


def abort_on_open_gaps(open_gaps: list, max_len: int,
                       chains: set | None) -> None:
    """Abort if an internal gap of `open_gaps` ([chain, after, n], see
    internal_open_gaps) is in one of `chains` (None = all of them)."""
    open_gaps = [(c, t, n) for c, t, n in open_gaps
                 if not chains or c in chains]
    if not open_gaps:
        return
    detail = "\n".join(f"    chain {c}: {n} residues missing after {t}"
                       for c, t, n in open_gaps)
    longest = max(n for _, _, n in open_gaps)
    raise PreflightError(
        f"[loops] --on-gaps model cannot close {len(open_gaps)} internal "
        f"gap(s) of more than {max_len} residues:\n{detail}\n"
        "  Without closing them, tleap joins the ends with a stretched bond "
        "and 'validate' aborts at the end of the preparation.\n"
        "  Options:\n"
        f"    * model them anyway (a long loop is a poor model: look at "
        f"it):  --max-gap {longest}\n"
        "    * cut the chain there (charged termini):  --on-gaps ter\n"
        "    * model them with another tool (MODELLER, AlphaFold) and pass "
        "that structure")


def model_missing_loops(input_pdb: Path, output_pdb: Path,
                        max_len: int = DEFAULT_MAX_GAP,
                        attempts: int = DEFAULT_ATTEMPTS,
                        chains: set | None = None,
                        seed: int | None = LOOP_SEED) -> dict:
    """Rebuild the short internal gaps of `input_pdb` and write `output_pdb`.

    It builds `attempts` models, refines each one and keeps the one with the
    lowest energy that has no D residues, no cis peptide bonds without Pro and
    no clashes. If none passes, it aborts: better to stop in 'separate' than at
    step 0 of the MD.

    F556: attempt i (0-based) builds with PDBFixer seed `seed + i`: the
    attempts still differ from each other and the whole set is the same on
    every run. `seed=None` leaves OpenMM drawing one (not reproducible).

    `cadenas` are the chains of --chains (None = all of them); the parameter
    keeps its name because 'separate' passes it by keyword.

    Returns {"modelados": [...], "descartados": [...], "n_residuos": N,
    "qc": {...}} (keys kept as they are: they go into state.json). It touches neither hydrogens (that is 'protonate's business)
    nor heteroatoms.
    """
    try:
        from pdbfixer import PDBFixer  # noqa: F401
    except ImportError as e:
        raise PreflightError(
            "--on-gaps model needs PDBFixer, which is not installed.\n"
            "  Install it with:  conda install -c conda-forge pdbfixer\n"
            "  (or run 'molechestra install', which already includes it)\n"
            "  Alternatives without PDBFixer: --on-gaps ter (treats the gaps "
            "as separate chains) or model the loops by hand beforehand.") from e
    try:
        from openmm.app import PDBFile
    except ImportError as e:                                  # pragma: no cover
        raise PreflightError(
            "PDBFixer is there but OpenMM is not: 'conda install -c "
            "conda-forge openmm'.") from e

    def seed_of(i: int) -> int | None:
        return None if seed is None else int(seed) + i

    fixer, to_model, dropped, new, added = _build(input_pdb, max_len,
                                                  seed=seed_of(0))
    if not to_model and not dropped:
        LOG.info("loops: %s declares no missing residues (or the file does not "
                 "carry the complete sequence: without SEQRES/entity_poly_seq "
                 "there is nothing to compare against).", input_pdb.name)
        return {"modelados": [], "descartados": [], "n_residuos": 0,
                "seed": seed}

    for reason, key, n in dropped:
        LOG.info("loops: the gap %s (%d residues) is NOT modelled: %s",
                 key, n, reason)
    open_gaps = internal_open_gaps(fixer, dropped)
    abort_on_open_gaps(open_gaps, max_len, chains)

    if not to_model:
        LOG.info("loops: no internal gap of <= %d residues is left to model.",
                 max_len)
        return {"modelados": [], "descartados": dropped,
                "open_gaps": open_gaps, "n_residuos": 0, "seed": seed}

    attempts = max(1, int(attempts))
    best, log_entries = None, []
    for i in range(attempts):
        if i:
            fixer, _, _, new, added = _build(input_pdb, max_len,
                                             seed=seed_of(i))
        raw = check_model(fixer.topology, _angstrom(fixer.positions),
                             new, added)
        if raw.get("metilos"):
            LOG.info("loops: attempt %d: the methyls of %s are un-swapped "
                     "(names only; otherwise tleap puts the H in the wrong "
                     "place)", i + 1, ", ".join(fix_methyls(fixer)))
        try:
            energy, h_overlaps = _refine(fixer, new, added, seed=seed_of(i))
            refined = True
        except Exception as e:                           # noqa: BLE001
            # e.g. a residue without a template in amber14: the raw model is
            # judged, which almost never passes, but the check decides all the
            # same
            LOG.warning("loops: could not refine the model with OpenMM (%s); "
                        "the PDBFixer model is reviewed as it is.", e)
            energy, refined, h_overlaps = float("inf"), False, []
        qc = check_model(fixer.topology, _angstrom(fixer.positions), new,
                            added)
        qc["choques"] += h_overlaps
        ok = _is_sound(qc)
        log_entries.append({"intento": i + 1, "seed": seed_of(i),
                            "refinado": refined,
                            "energia_kJ": None if energy == float("inf")
                            else round(energy, 1),
                            "antes": _defects(raw), "despues": _defects(qc),
                            "ok": ok})
        LOG.info("loops: attempt %d/%d: PDBFixer -> %s | refined -> %s%s",
                 i + 1, attempts, _defects(raw), _defects(qc),
                 f" (E={energy:.0f} kJ/mol)" if refined else "")
        if ok and (best is None or energy < best[0]):
            best = (energy, i + 1, fixer.topology, fixer.positions)
        if ok and not refined:
            break                     # without OpenMM there is no energy to compare

    if best is None:
        raise StageError(
            f"[loops] none of the {attempts} models of the loop came out "
            f"sound: {log_entries[-1]['despues']}.\n"
            "  A loop with D amino acids, cis peptide bonds, overlapping "
            "atoms or a junction peptide bond the minimisation could not "
            "close (F881) is NOT fixed by the minimisation: the MD dies at "
            "the first step.\n"
            "  Options: --on-gaps ter (cut the chain at the gap), model the "
            "loop with another tool (MODELLER, AlphaFold) and pass that "
            "structure, or lower --max-gap so this gap is not modelled.")

    energy, chosen, topology, positions = best
    with open(output_pdb, "w", encoding="utf-8") as fh:
        PDBFile.writeFile(topology, positions, fh, keepIds=True)
    if not output_pdb.exists() or output_pdb.stat().st_size == 0:     # pragma: no cover
        raise StageError(f"[loops] PDBFixer did not generate {output_pdb.name}")

    total = sum(len(v) for v in to_model.values())
    detail = ", ".join(f"chain {k[0]} after residue {k[1]}: {len(v)} res"
                       for k, v in sorted(to_model.items()))
    LOG.warning("loops: %d residue(s) were MODELLED in %d gap(s) (%s). They are "
                "a MODEL, not experimental data: declare it in the methods and "
                "look at the result before trusting it.",
                total, len(to_model), detail)
    LOG.info("loops: attempt %d is used (no D residues, no cis without Pro, "
             "no clashes, no strained junction)%s.", chosen,
             "" if energy == float("inf") else f", E={energy:.0f} kJ/mol")
    return {"modelados": [[list(k), len(v)] for k, v in sorted(to_model.items())],
            "descartados": [[m, list(k), n] for m, k, n in dropped],
            "open_gaps": open_gaps,
            "n_residuos": total, "seed": seed,
            # F558: whether the seed reached PDBFixer (an old one takes none)
            "pdbfixer_seeded": seed is not None and _pdbfixer_takes_seed(),
            "qc": {"intentos": log_entries, "elegido": chosen}}


# --------------------------------------------------------------------------- #
# F555: one loop model per system                                              #
# --------------------------------------------------------------------------- #
#: what each field of the reuse key means, for the message that says why a
#: loop is re-modelled
_KEY_FIELDS = {
    "input_sha256": "the input structure (full.pdb before the loops)",
    "max_gap": "--max-gap",
    "attempts": "the number of attempts",
    "seed": "the PDBFixer seed",
}


def reuse_key(input_pdb: Path, max_len: int,
              attempts: int = DEFAULT_ATTEMPTS,
              seed: int | None = LOOP_SEED) -> dict:
    """What a loop model depends on. Same key, same system: the model on disk
    is reused. The PDBFixer/OpenMM versions are recorded but are NOT part of
    the key: updating the stack must not change the loop of a system that
    already has one (project decision, 2026-12-07)."""
    return {"input_sha256": file_sha256(input_pdb), "max_gap": int(max_len),
            "attempts": int(attempts), "seed": seed}


def _versions() -> dict:
    out = {}
    for dist in ("pdbfixer", "openmm"):
        try:
            from importlib.metadata import version
            out[dist] = version(dist)
        except Exception:                                # noqa: BLE001
            out[dist] = None
    return out


def reusable_model(model_pdb: Path, provenance_json: Path, key: dict,
                   remodel: bool = False) -> dict | None:
    """The provenance of the loop model of this system if it can be reused,
    else None (and the reason is logged: nothing silent).

    Aborts if the model on disk is not the one the provenance describes (it
    was edited or replaced by hand): reusing it would carry an unrecorded
    structure into the system, and replacing it would throw away someone's
    work without asking.
    """
    import json

    have_model, have_prov = model_pdb.is_file(), provenance_json.is_file()
    if not have_model and not have_prov:
        return None
    if remodel:
        LOG.warning("loops: --remodel-loops: the loop model of this system "
                    "(%s) is replaced by a new one.", model_pdb.name)
        return None
    if not (have_model and have_prov):
        LOG.warning("loops: %s is there without %s (an interrupted run?): the "
                    "loop is modelled again.",
                    (model_pdb if have_model else provenance_json).name,
                    (provenance_json if have_model else model_pdb).name)
        return None
    try:
        prov = json.loads(provenance_json.read_text(encoding="utf-8"))
        recorded = prov["model_sha256"]
        old_key = prov["key"]
    except (ValueError, KeyError, TypeError) as e:
        raise PreflightError(
            f"[loops] {provenance_json.name} cannot be read ({e}): the "
            f"provenance of the loop model of this system is lost.\n"
            "  To model the loop again:  --remodel-loops") from e
    if file_sha256(model_pdb) != recorded:
        raise PreflightError(
            f"[loops] {model_pdb.name} is not the loop model that was made "
            f"for this system (its sha256 is not the one in "
            f"{provenance_json.name}): it was edited or replaced.\n"
            "  * to throw it away and model the loop again:  --remodel-loops\n"
            "  * to use an edited structure, pass it as --structure (complete, "
            "with the loop) and do not use --on-gaps model")
    changed = [k for k in key if old_key.get(k) != key[k]]
    if changed:
        detail = "; ".join(
            f"{_KEY_FIELDS.get(k, k)} [{k}]"
            + ("" if k == "input_sha256" else f": {old_key.get(k)} -> {key[k]}")
            for k in changed)
        LOG.warning("loops: the loop of this system is re-modelled because "
                    "%s changed since it was made. The previous model (%s) "
                    "is replaced.", detail, model_pdb.name)
        return None
    info = prov.get("info") or {}
    if "open_gaps" not in info and any(
            not str(d[0]).endswith("terminus")
            for d in info.get("descartados") or []):
        # F557: kept before the open gaps were recorded by chain; without
        # them the long-gap check cannot be run against the current --chains
        LOG.warning("loops: the loop of this system is re-modelled because "
                    "its provenance (%s) does not say in which chain its "
                    "unmodelled internal gaps are, and the long-gap check "
                    "has to run against the current --chains. The previous "
                    "model (%s) is replaced.", provenance_json.name,
                    model_pdb.name)
        return None
    return prov


def stack_differences(prov: dict) -> list[str]:
    """F559: what of the stack that made a kept loop model differs from the
    current one (PDBFixer/OpenMM versions, CPU threads). The versions are NOT
    part of the reuse key (project decision, 2026-12-07): this is only said, so whoever
    reads the log knows the model would not be rebuilt bit for bit here."""
    out = []
    then = prov.get("versions") or {}
    now = _versions()
    for dist in sorted(set(then) | set(now)):
        if then.get(dist) != now.get(dist):
            out.append(f"{dist} {then.get(dist)} (now {now.get(dist)})")
    threads = prov.get("cpu_threads")
    if threads != LOOP_CPU_THREADS:
        out.append(f"{threads} CPU thread(s) (now {LOOP_CPU_THREADS})")
    return out


def keep_model(model_out: Path, model_pdb: Path, provenance_json: Path,
               key: dict, info: dict) -> dict:
    """Keep the model just made as THE loop model of the system, with its
    provenance. Returns the provenance (without the copy of `info`)."""
    import json
    import os
    from datetime import datetime

    from .shell import copy_file

    copy_file(model_out, model_pdb)
    prov = {"key": key, "model_sha256": file_sha256(model_pdb),
            "created": datetime.now().isoformat(timespec="seconds"),
            "versions": _versions(), "cpu_threads": LOOP_CPU_THREADS}
    tmp = provenance_json.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({**prov, "info": info}, indent=1),
                   encoding="utf-8")
    os.replace(tmp, provenance_json)
    return prov


def drop_model(model_pdb: Path, provenance_json: Path) -> None:
    """The input changed and now there is no loop to model: the old model is
    not this system's any more."""
    for p in (model_pdb, provenance_json):
        if p.exists():
            p.unlink()
            LOG.warning("loops: %s removed: the current input has no loop to "
                        "model.", p.name)
