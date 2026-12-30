"""Summarises the targets of the OpenFF protein-ligand-benchmark to choose one.

Per target: n ligands, measurement type, DOI(s) of the measurement, affinity range
in kcal/mol (if it is ic50/ki/kd at 300 K), receptor PDB and the PDB HETATM.
It decides nothing: it prints so that the criterion is written down before running.
"""
import math
import re
import urllib.request

RAW = ("https://raw.githubusercontent.com/openforcefield/"
       "protein-ligand-benchmark/main/data/%s/00_data/%s")
RT = 0.001987204 * 300.0  # kcal/mol/K * K


def download(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read().decode()


def dg(value, unit):
    """ic50/ki/kd -> kcal/mol. IC50~Kd approximation, which is what the
    benchmark source does; it is reported as such."""
    f = {"uM": 1e-6, "nM": 1e-9, "mM": 1e-3, "M": 1.0}[unit]
    return RT * math.log(value * f)


targets = ["cdk2", "cdk8", "cmet", "eg5", "hif2a", "mcl1", "p38", "pde2",
           "pfkfb3", "ptp1b", "shp2", "syk", "thrombin", "tnks2", "tyk2"]

for b in targets:
    try:
        lig = download(RAW % (b, "ligands.yml"))
        tgt = download(RAW % (b, "target.yml"))
    except Exception as e:                                  # noqa: BLE001
        print("%-9s ERROR %s" % (b, e))
        continue
    blocks = [x for x in re.split(r"\n(?=\S)", lig) if x.strip()]
    types, dois, dgs, units = set(), set(), [], set()
    for x in blocks:
        t = re.search(r"type: (\S+)", x)
        v = re.search(r"value: ([-\d.]+)", x)
        u = re.search(r"unit: (\S+)", x)
        d = re.search(r"doi: (\S+)", x)
        if t:
            types.add(t.group(1))
        if d:
            dois.add(d.group(1))
        if t and v and u and t.group(1) in ("ic50", "ki", "kd"):
            units.add(u.group(1))
            dgs.append(dg(float(v.group(1)), u.group(1)))
    pdb = (re.search(r"^pdb: (\S+)", tgt, re.M) or
           re.search(r"pdb: (\S+)", tgt)).group(1)
    charge = re.search(r"netcharge: (\S+)", tgt)
    span = "%.2f..%.2f (%.2f)" % (min(dgs), max(dgs), max(dgs) - min(dgs)) \
        if dgs else "-"
    print("%-9s n=%-3d types=%-12s dG kcal/mol %-24s pdb=%-6s q=%-4s dois=%s"
          % (b, len(blocks), ",".join(sorted(types)), span, pdb,
             charge.group(1) if charge else "?", ",".join(sorted(dois))))
