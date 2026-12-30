"""From redock.json: the pose with the LOWEST RMSD to the reference pose.

Prints "pose<TAB>rmsd". If the best pose exceeds the threshold (2.0 A, that of
Hartshorn 2007 and of molechestra.crossdock.SUCCESS_THRESHOLD) it prints pose 0: the
ligand is excluded from the set, because an MD that starts from another binding
mode does not measure the affinity of the crystallographic mode.

Usage: choose_pose.py <redock.json> [threshold]
"""
import json
import sys

THRESHOLD = 2.0


def main():
    d = json.load(open(sys.argv[1]))
    threshold = float(sys.argv[2]) if len(sys.argv) > 2 else THRESHOLD
    rows = d.get("poses") or d.get("filas") or []
    if not rows:
        # formats seen: a list in 'poses'/'filas', or loose keys
        if "mejor_pose" in d:
            pose, rmsd = int(d["mejor_pose"]), float(d["mejor_rmsd"])
            print("%d\t%.3f" % (pose if rmsd <= threshold else 0, rmsd))
            return
        raise SystemExit("cannot parse %s: keys %s" % (
            sys.argv[1], sorted(d)))
    best = min(rows, key=lambda f: f["rmsd"])
    pose = int(best["pose"]) if best["rmsd"] <= threshold else 0
    print("%d\t%.3f" % (pose, best["rmsd"]))


if __name__ == "__main__":
    main()
