"""Does the starting orientation change the answer? (F745)

Usage: python compare_starts.py RESULTS_A RESULTS_B

RESULTS_A and RESULTS_B hold the same entries run from two different random
input rotations (run_entry.py --input-seed). For PPM3 (deterministic) and
for pymemembed seed 42 it prints, per entry, the angle to OPM in each run and
the angle between the two placements, then n / median / max.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_entry import heavy_coords, placement_vs  # noqa: E402
from summarize import describe  # noqa: E402


def _placed(r: dict, method: str):
    if method == "ppm3":
        p = r.get("ppm3") or {}
        return p.get("oriented_pdb"), (p.get("vs_opm") or {}).get("tilt_deg")
    for m in r.get("memembed") or []:
        if m.get("seed") == 42:
            return m.get("oriented_pdb"), (m.get("vs_opm") or {}).get(
                "tilt_deg")
    return None, None


def main(argv=None) -> int:
    a_dir, b_dir = (Path(p) for p in (argv or sys.argv[1:]))
    out = {"ppm3": [], "memembed_s42": []}
    print("pdbid\tmethod\tangle_opm_A\tangle_opm_B\tangle_A_vs_B")
    for ra in sorted(a_dir.glob("*/result.json")):
        rb = b_dir / ra.parent.name / "result.json"
        if not rb.is_file():
            continue
        A = json.loads(ra.read_text(encoding="utf-8"))
        B = json.loads(rb.read_text(encoding="utf-8"))
        for method, key in (("ppm3", "ppm3"), ("memembed", "memembed_s42")):
            pa, ta = _placed(A, method)
            pb, tb = _placed(B, method)
            if not pa or not pb:
                continue
            # the oriented files hold the same atoms (same OPM entry)
            v = placement_vs(heavy_coords(Path(pa)), heavy_coords(Path(pb)))
            out[key].append(v["tilt_deg"])
            print(f"{A['pdbid']}\t{key}\t{ta}\t{tb}\t{v['tilt_deg']}")
    for k, xs in out.items():
        print(f"# {k}: angle between the two starts:", describe(xs, 5.0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
