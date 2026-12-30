"""P6: spread between ligands and the tau-b ceiling set by replica noise.

Usage: python p6_ceiling.py resultados.json
- SD between ligands of the MM/GBSA means; median and range of the SEM.
- Bootstrap over replicas (seed 42, 10000): tau-b(resampled means, original means).
- Halves: the 10 partitions 2 vs 3 of the 5 replicas: tau-b(mean of 2, mean of 3).
"""
import itertools
import json
import sys

import numpy as np
from scipy import stats

d = json.load(open(sys.argv[1]))
V = np.array([x["vals"] for x in d])          # (12, 5)
m = V.mean(axis=1)
sem = V.std(axis=1, ddof=1) / np.sqrt(V.shape[1])
print(f"n ligands {len(d)}, replicas {V.shape[1]}")
print(f"SD between ligands of the means: {m.std(ddof=1):.2f} kcal/mol "
      f"(range {m.min():.2f} to {m.max():.2f})")
print(f"SEM median {np.median(sem):.2f} (range {sem.min():.2f}-{sem.max():.2f})")

rng = np.random.default_rng(42)
taus = []
for _ in range(10000):
    idx = rng.integers(0, V.shape[1], size=V.shape)
    mb = np.take_along_axis(V, idx, axis=1).mean(axis=1)
    taus.append(stats.kendalltau(mb, m).statistic)
taus = np.array(taus)
print(f"bootstrap replicas: tau-b(boot, original) median {np.median(taus):.3f}, "
      f"95% CI [{np.percentile(taus, 2.5):.3f}; {np.percentile(taus, 97.5):.3f}], n=10000")

halves = []
for a in itertools.combinations(range(5), 2):
    b = [i for i in range(5) if i not in a]
    halves.append(stats.kendalltau(V[:, list(a)].mean(1), V[:, b].mean(1)).statistic)
print("halves 2 vs 3 (10 partitions): tau-b " + " ".join(f"{t:.3f}" for t in halves)
      + f" | mean {np.mean(halves):.3f}, min {min(halves):.3f}, max {max(halves):.3f}")
