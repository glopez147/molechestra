#!/usr/bin/env python3
"""F568: molecules of the adjusted leaflet that match the area of the fixed one
(the "SA" recipe: equal leaflet areas from the area per molecule of each leaflet
composition measured in symmetric bilayers; Chaisson, Heberle & Doktorova 2023,
Membranes 13, 629, doi 10.3390/membranes13070629).

    N_up * a_up + A_p,up = N_low * a_low + A_p,low

Here "up" is the ADJUSTED leaflet and "low" the FIXED one (names kept from the
balance; they are NOT z sides). The adjusted leaflet is the FIRST '//' group of
--membrane, which packmol-memgen packs in the LOWER half (z < 0, F526): its A_p
is the 'lower' key of protein_area.py, and the fixed leaflet (second group,
z > 0) takes the 'upper' key (`ap_by_leaflet`; crossed before 2026-12-08, found
by the revisor-cientifico).
a_up, a_low: area per molecule of each composition (symmetric_apl.py, mean and sd
over replicas); A_p: protein cross-section per leaflet (protein_area.py, mean and
sem). The fixed leaflet is kept as given; N_up is rounded to an integer and split
by its ratio (largest remainder). The uncertainty of N_up is propagated to first
order from the sd of a_up/a_low and the sem of A_p, and reported.

Usage: sa_counts.py ADJ_APL.json FIXED_APL.json AP.json N_FIXED ADJ_RATIO OUT.json
  ADJ_APL.json: symmetric run of the FIRST '//' group (e.g. POPC:CHL1)
  N_FIXED: counts of the second '//' group in --membrane order, e.g. 59:30:30
  ADJ_RATIO: ratio of the first '//' group in --membrane order, e.g. 4:1
  The output membrane_count is "adjusted//fixed", the --membrane order.
"""
import json
import math
import sys
from pathlib import Path


def split(n: int, ratio: list[int]) -> list[int]:
    """Integer counts summing to n in the given ratio (largest remainder)."""
    tot = sum(ratio)
    raw = [n * r / tot for r in ratio]
    out = [int(math.floor(x)) for x in raw]
    rest = sorted(range(len(raw)), key=lambda i: raw[i] - out[i], reverse=True)
    for i in rest[: n - sum(out)]:
        out[i] += 1
    return out


def n_upper(a_up, sd_up, a_low, sd_low, n_low, ap_up, se_up, ap_low, se_low):
    """(N_up, sigma) from the area balance, first-order error propagation."""
    target = n_low * a_low + ap_low - ap_up
    n = target / a_up
    var = ((n_low * sd_low) ** 2 + se_low ** 2 + se_up ** 2) / a_up ** 2 \
        + (n * sd_up / a_up) ** 2
    return n, math.sqrt(var)


def ap_by_leaflet(ap: dict) -> tuple[tuple, tuple]:
    """((mean, sem) of the adjusted leaflet, (mean, sem) of the fixed one).
    Adjusted = first '//' group = packed at z < 0 = protein_area 'lower'."""
    return ((ap["lower"]["mean"], ap["lower"]["sem"]),
            (ap["upper"]["mean"], ap["upper"]["sem"]))


def main(argv):
    up = json.loads(Path(argv[1]).read_text())
    low = json.loads(Path(argv[2]).read_text())
    ap = json.loads(Path(argv[3]).read_text())
    low_counts = [int(x) for x in argv[4].split(":")]
    ratio = [int(x) for x in argv[5].split(":")]
    n_low = sum(low_counts)
    (ap_adj, se_adj), (ap_fix, se_fix) = ap_by_leaflet(ap)
    n, sig = n_upper(up["apm_mean"], up["apm_sd"] or 0.0,
                     low["apm_mean"], low["apm_sd"] or 0.0, n_low,
                     ap_adj, se_adj, ap_fix, se_fix)
    n_int = int(round(n))
    counts = split(n_int, ratio)
    res = {"n_up_exact": round(n, 2), "n_up_sigma": round(sig, 2),
           "n_up": n_int, "adjusted_counts": counts, "fixed_counts": low_counts,
           "membrane_count": ":".join(map(str, counts)) + "//"
           + ":".join(map(str, low_counts)),
           "inputs": {"a_up": [up["apm_mean"], up["apm_sd"]],
                      "a_low": [low["apm_mean"], low["apm_sd"]],
                      "ap_adjusted_leaflet_zlow": [ap_adj, se_adj],
                      "ap_fixed_leaflet_zhigh": [ap_fix, se_fix],
                      "verdicts_up": up.get("verdicts"),
                      "verdicts_low": low.get("verdicts")}}
    Path(argv[6]).write_text(json.dumps(res, indent=1))
    print(json.dumps(res))


if __name__ == "__main__":
    main(sys.argv)
