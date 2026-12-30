#!/usr/bin/env python3
"""F568: preferred area per molecule of a leaflet composition, from a symmetric
protein-free bilayer run with molechestra's run_replicas.sh (rep1..repN, eq stages and
production chunks md.NNN.nc or md.nc).

Per replica: the xy area of the box of every production frame (`analysis.bilayer.series`),
the F567 plateau verdict on the second half of the last eq stage and on the production,
and the molecules per leaflet counted in the restart of the last eq stage
(`analysis.bilayer.count_from_restart`). Area per molecule = mean production area /
molecules of the leaflet (no protein: it is the area per molecule of the mixture).
Across replicas: mean and sample sd (n = replicas).

Usage: symmetric_apl.py SYSTEM_DIR LAST_EQ_STAGE OUT.json
"""
import json
import math
import sys
from pathlib import Path


def per_replica(rep: Path, prmtop: Path, eq: str) -> dict:
    from molechestra.analysis.bilayer import (count_from_restart, plateau, series,
                                         stage_files)
    chunks = sorted(rep.glob("md.[0-9][0-9][0-9].nc")) or (
        [rep / "md.nc"] if (rep / "md.nc").is_file() else [])
    if not chunks:
        return {"replica": rep.name, "error": "no production trajectory"}
    t, a = series(chunks)
    te, ae = series(stage_files(rep, eq))
    h = len(ae) // 2
    counts = count_from_restart(prmtop, rep / f"{eq}.rst") or {}
    mean_a = sum(a) / len(a)
    out = {"replica": rep.name, "frames": len(a),
           "production_ns": round((t[-1] - t[0]) / 1000.0, 2),
           "area_mean": round(mean_a, 1),
           "plateau_eq_second_half": plateau(te[h:], ae[h:]),
           "plateau_production": plateau(t, a), "counts": counts}
    for leaf in ("upper", "lower"):
        if counts.get(leaf):
            out[f"apm_{leaf}"] = round(mean_a / counts[leaf], 2)
    return out


def main(argv):
    sysdir, eq, outp = Path(argv[1]), argv[2], Path(argv[3])
    prmtop = next(sysdir.glob("*.prmtop"))
    reps = [per_replica(r, prmtop, eq) for r in sorted(sysdir.glob("rep*"))
            if r.is_dir()]
    # one value per replica: the mean of its two leaflets (symmetric bilayer)
    per_rep = [(r["apm_upper"] + r["apm_lower"]) / 2 for r in reps
               if "apm_upper" in r and "apm_lower" in r]
    n = len(per_rep)
    res = {"system": str(sysdir), "replicas": reps, "n": n}
    if n:
        m = sum(per_rep) / n
        sd = math.sqrt(sum((v - m) ** 2 for v in per_rep) / (n - 1)) if n > 1 else None
        res.update(apm_mean=round(m, 2), apm_sd=None if sd is None else round(sd, 2),
                   apm_per_replica=[round(v, 2) for v in per_rep],
                   verdicts=[r["plateau_production"]["verdict"] for r in reps
                             if "plateau_production" in r])
    outp.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res.get(k) for k in ("system", "n", "apm_mean", "apm_sd",
                                               "apm_per_replica", "verdicts")}))


if __name__ == "__main__":
    main(sys.argv)
