#!/usr/bin/env python3
"""Single-point energy by components with OpenMM (PROJECT.md §14.3, export).

Evaluates an AMBER (prmtop) or GROMACS (topol.top, via
openmm.app.GromacsTopFile) topology with the coordinates passed in, and splits the
terms as sander reports them: BOND, ANGLE, DIHED (proper + improper),
1-4 VDW, 1-4 EEL, VDWAALS, EEL (kcal/mol).

OpenMM's NonbondedForce lumps together everything non-bonded (the 1-4 are
"exceptions"), so it is split by re-evaluating with parameters zeroed:
  no LJ (eps=0 in particles and exceptions)  -> EEL + 1-4 EEL
  no q  (q=0 and chargeProd=0)               -> VDWAALS + 1-4 VDW (+ dispersion corr.)
  exceptions only (particles q=0, eps=0)     -> 1-4 total; with eps=0 in exceptions -> 1-4 EEL
With PME, alpha and the grid are set by hand (--alpha in 1/A, --nfft nx,ny,nz)
to use the same ones as sander; OpenMM uses order-5 B-splines (fixed).

Usage:
  engine_energies.py --prmtop SYS.prmtop --coords SYS.inpcrd --mode vac|pme [--alpha 0.3488 --nfft 60,60,60]
  engine_energies.py --top topol.top --coords conf.gro --mode pme ...
--coords takes .inpcrd/.rst7 (AMBER) or .gro. Prints one JSON line.
(--modo, --plataforma and --etiqueta are kept as aliases of --mode, --platform and --label.)
The JSON keys ("etiqueta", "modo", "OTRAS", "chequeo_NB", ...) are kept as they were: they are
read back from omm.jsonl and energias.json files already on disk.
"""
import argparse
import json
import sys

import openmm as mm
import openmm.app as app
import openmm.unit as u

KCAL = 4.184


def load(a):
    if a.coords.endswith(".gro"):
        g = app.GromacsGroFile(a.coords)
        pos, box = g.getPositions(), g.getPeriodicBoxVectors()
    else:
        c = app.AmberInpcrdFile(a.coords)
        pos = c.getPositions()
        try:
            box = c.getBoxVectors()
        except AttributeError:  # rst7 without a box (vacuum)
            box = None
    method = app.NoCutoff if a.mode == "vac" else app.PME
    kw = dict(nonbondedMethod=method, constraints=None, rigidWater=False, removeCMMotion=False)
    if a.mode == "pme":
        kw["nonbondedCutoff"] = a.cut / 10.0 * u.nanometer
    if a.prmtop:
        top = app.AmberPrmtopFile(a.prmtop)
        system = top.createSystem(**kw)
        names = [at.name for at in top.topology.atoms()]
    else:
        top = app.GromacsTopFile(a.top, periodicBoxVectors=box)
        system = top.createSystem(**kw)
        names = [at.name for at in top.topology.atoms()]
    if len(pos) != system.getNumParticles():
        sys.exit(f"coordinates ({len(pos)}) and topology ({system.getNumParticles()}) do not match")
    return system, pos, box, names


def prepare(system, a):
    others = []
    for i, f in enumerate(system.getForces()):
        n = type(f).__name__
        group = {"HarmonicBondForce": 1, "HarmonicAngleForce": 2, "PeriodicTorsionForce": 3,
                 "NonbondedForce": 4}.get(n)
        if group is None:
            if n != "CMMotionRemover":
                others.append(n)
            group = 5
        f.setForceGroup(group)
        if n == "NonbondedForce" and a.mode == "pme":
            f.setUseDispersionCorrection(True)
            f.setUseSwitchingFunction(False)
            if a.alpha:
                nx, ny, nz = (int(x) for x in a.nfft.split(","))
                f.setPMEParameters(a.alpha * 10.0, nx, ny, nz)  # 1/A -> 1/nm
    return others


def evaluate(system, pos, box, nb_mode, platform):
    s = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
    nb = [f for f in s.getForces() if isinstance(f, mm.NonbondedForce)][0]
    if nb_mode:
        for i in range(nb.getNumParticles()):
            q, sg, ep = nb.getParticleParameters(i)
            if nb_mode in ("no_lj",):
                nb.setParticleParameters(i, q, sg, 0.0)
            elif nb_mode == "no_q":
                nb.setParticleParameters(i, 0.0, sg, ep)
            else:  # only14, only14_q
                nb.setParticleParameters(i, 0.0, sg, 0.0)
        for k in range(nb.getNumExceptions()):
            i, j, qq, sg, ep = nb.getExceptionParameters(k)
            if nb_mode in ("no_lj", "only14_q"):
                nb.setExceptionParameters(k, i, j, qq, sg, 0.0)
            elif nb_mode == "no_q":
                nb.setExceptionParameters(k, i, j, 0.0, sg, ep)
    integ = mm.VerletIntegrator(0.001)
    ctx = mm.Context(s, integ, mm.Platform.getPlatformByName(platform))
    if box is not None and nb.usesPeriodicBoundaryConditions():
        ctx.setPeriodicBoxVectors(*box)
    ctx.setPositions(pos)
    out = {}
    for g in (1, 2, 3, 4, 5):
        e = ctx.getState(getEnergy=True, groups={g}).getPotentialEnergy()
        out[g] = e.value_in_unit(u.kilojoule_per_mole) / KCAL
    tot = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole) / KCAL
    pme = nb.getPMEParametersInContext(ctx) if nb.getNonbondedMethod() == mm.NonbondedForce.PME else None
    return out, tot, pme


def main():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--prmtop")
    g.add_argument("--top")
    p.add_argument("--coords", required=True)
    p.add_argument("--mode", "--modo", dest="mode", choices=["vac", "pme"], required=True)
    p.add_argument("--cut", type=float, default=9.0, help="cutoff in A (PME)")
    p.add_argument("--alpha", type=float, default=None, help="Ewald coefficient in 1/A (sander's)")
    p.add_argument("--nfft", default=None, help="PME grid nx,ny,nz (sander's)")
    p.add_argument("--platform", "--plataforma", dest="platform", default="Reference")
    p.add_argument("--label", "--etiqueta", dest="label", default="")
    a = p.parse_args()
    system, pos, box, names = load(a)
    others = prepare(system, a)
    full, tot, pme = evaluate(system, pos, box, None, a.platform)
    elec = evaluate(system, pos, box, "no_lj", a.platform)[0][4]
    lj = evaluate(system, pos, box, "no_q", a.platform)[0][4]
    e14 = evaluate(system, pos, box, "only14", a.platform)[0][4]
    e14q = evaluate(system, pos, box, "only14_q", a.platform)[0][4]
    res = {
        "etiqueta": a.label, "modo": a.mode, "natom": system.getNumParticles(),
        "BOND": full[1], "ANGLE": full[2], "DIHED": full[3],
        "1-4 VDW": e14 - e14q, "1-4 EEL": e14q,
        "VDWAALS": lj - (e14 - e14q), "EEL": elec - e14q,
        "NB_total": full[4], "OTRAS": full[5], "TOTAL": tot,
        "chequeo_NB": full[4] - (elec + lj),  # ~0 if the split is additive
        "fuerzas_no_mapeadas": others,
        "pme_en_contexto": None if pme is None else [pme[0] / 10.0] + list(pme[1:]),
        "primeros_nombres": names[:3],
    }
    print(json.dumps(res))


if __name__ == "__main__":
    main()
