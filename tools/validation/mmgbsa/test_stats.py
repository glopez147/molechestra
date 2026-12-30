"""Checks kendall_tau_b / spearman / pearson of summary_p6.py against scipy.

Not part of the pipeline: it is the control that the statistics about to be
reported are not wrongly implemented. Runs in the molechestra env of the lab server (scipy).
"""
import random
import sys

sys.path.insert(0, ".")
from summary_p6 import kendall_tau_b, pearson, spearman   # noqa: E402

from scipy import stats                                    # noqa: E402

rng = random.Random(7)
worst = {"tau": 0.0, "rho": 0.0, "r": 0.0}
for case in range(200):
    n = rng.randrange(5, 15)
    x = [round(rng.gauss(0, 1), 2) for _ in range(n)]
    y = [round(0.5 * a + rng.gauss(0, 1), 2) for a in x]
    if case % 7 == 0:                      # with ties on purpose
        y = [round(v) for v in y]
    d = {
        "tau": abs(kendall_tau_b(x, y) - stats.kendalltau(x, y).statistic),
        "rho": abs(spearman(x, y) - stats.spearmanr(x, y).statistic),
        "r": abs(pearson(x, y) - stats.pearsonr(x, y).statistic),
    }
    for k, v in d.items():
        worst[k] = max(worst[k], v)
print("maximum difference against scipy in 200 cases (n 5-15, with ties):")
for k, v in worst.items():
    print("  %-4s %.2e" % (k, v))
print("OK" if max(worst.values()) < 1e-9 else "CHECK")
