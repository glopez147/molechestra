"""Builds the P6 set (p38alpha) from the OpenFF protein-ligand-benchmark.

Inputs (already downloaded into descargas/):
  p38_ligands.yml   IC50 +/- error measurements, a single DOI (10.1021/jm101423y)
  p38_ligands.sdf   reference poses of the 29 ligands, in the 3FLY frame
  p38_protein.pdb   benchmark receptor: 3FLY with the 184-185 loop modelled,
                    ACE/NME caps and H (3FLY has an internal 2-residue chain gap)

Outputs in set/:
  lista.tsv         name, smiles, ic50, unidad (unit), err, dG_exp kcal/mol
  ref/<name>.sdf    reference pose of each chosen ligand
  centro.txt        centre of the docking box (centroid of the poses)
  receptor.pdb      copy of the receptor
  SELECCION.md      the criterion and the selection, written BEFORE running

Selection: 12 of the 29, spread over the experimental dG range (the two
extremes + 10 quantiles), so as not to lose dynamic range when trimming for
the GPU budget.
"""
import math
import os
import re
import shutil

RT = 0.001987204 * 300.0
DEST = "set"
N_CHOSEN = 12


#: factor to molar for each unit the benchmark uses
TO_MOLAR = {"M": 1.0, "mM": 1e-3, "uM": 1e-6, "nM": 1e-9, "pM": 1e-12}


def dg_kcal(value, unit):
    """IC50 -> apparent dG. It is the IC50 ~ Kd approximation, the same one the
    benchmark source uses; it is reported as apparent, not as a binding dG."""
    return RT * math.log(value * TO_MOLAR[unit])


def read_yml(path):
    txt = open(path).read()
    out = []
    for b in [x for x in re.split(r"\n(?=\S)", txt) if x.strip()]:
        name = re.match(r"(\S+):", b).group(1)
        get = lambda k, p=r"(\S+)": re.search(k + r": " + p, b)   # noqa: E731
        v = float(get("value", r"([-\d.]+)").group(1))
        err = get("error", r"([-\d.]+)")
        out.append({
            "name": name,
            "ic50": v,
            "err": float(err.group(1)) if err else float("nan"),
            "tipo": get("type").group(1),
            "unidad": get("unit").group(1),
            "doi": get("doi").group(1),
            "comment": re.search(r"comment: (.+)", b).group(1).strip(),
            "smiles": re.search(r"smiles: '(.+)'", b).group(1),
            "dG_exp": dg_kcal(v, get("unit").group(1)),
        })
    return out


def read_sdf(path):
    blocks = [b for b in open(path).read().split("$$$$\n") if b.strip()]
    d = {}
    for b in blocks:
        label = b.split("\n", 1)[0].strip()
        d[label] = b.rstrip("\n") + "\n$$$$\n"
    return d


def centroid(block):
    lines = block.split("\n")
    nat = int(lines[3][0:3])
    xs = []
    for ln in lines[4:4 + nat]:
        x, y, z, el = ln[0:10], ln[10:20], ln[20:30], ln[31:34].strip()
        if el == "H":
            continue
        xs.append((float(x), float(y), float(z)))
    n = len(xs)
    return [sum(c[i] for c in xs) / n for i in range(3)], n


def choose(ligs, k):
    """The two dG extremes plus k-2 spread by quantiles."""
    order = sorted(ligs, key=lambda x: x["dG_exp"])
    idx = sorted({0, len(order) - 1} | {
        round(i * (len(order) - 1) / (k - 1)) for i in range(k)})
    while len(idx) > k:
        idx.pop(len(idx) // 2)
    return [order[i] for i in idx]


def main():
    ligs = read_yml("descargas/p38_ligands.yml")
    sdf = read_sdf("descargas/p38_ligands.sdf")
    missing = [x["name"] for x in ligs if x["name"] not in sdf]
    if missing:
        raise SystemExit("ligands without a pose in the SDF: %s" % missing)
    sel = choose(ligs, N_CHOSEN)

    os.makedirs(DEST + "/ref", exist_ok=True)
    cen_sum, nat_tot = [0.0, 0.0, 0.0], 0
    with open(DEST + "/lista.tsv", "w", newline="\n") as f:
        f.write("name\tsmiles\tic50\tunidad\terr\tdG_exp\n")
        for x in sel:
            open("%s/ref/%s.sdf" % (DEST, x["name"]), "w", newline="\n").write(
                sdf[x["name"]])
            c, nat = centroid(sdf[x["name"]])
            cen_sum = [a + b for a, b in zip(cen_sum, c)]
            nat_tot += 1
            f.write("%s\t%s\t%.4g\t%s\t%.4g\t%.3f\n" % (
                x["name"], x["smiles"], x["ic50"], x["unidad"], x["err"],
                x["dG_exp"]))
    centre = [c / nat_tot for c in cen_sum]
    open(DEST + "/centro.txt", "w", newline="\n").write(
        "%.3f,%.3f,%.3f\n" % tuple(centre))
    shutil.copyfile("descargas/p38_protein.pdb", DEST + "/receptor.pdb")
    shutil.copyfile("descargas/p38_ligands.yml", DEST + "/p38_ligands.yml")

    dgs = [x["dG_exp"] for x in sel]
    with open(DEST + "/SELECCION.md", "w", newline="\n") as f:
        f.write(TEMPLATE % {
            "n": len(sel), "ntot": len(ligs),
            "centre": "%.3f,%.3f,%.3f" % tuple(centre),
            "span": "%.2f to %.2f (%.2f kcal/mol)" % (
                min(dgs), max(dgs), max(dgs) - min(dgs)),
            "table": "\n".join(
                "| %-16s | %8.4g %s | %8.4g | %7.2f | %s |" % (
                    x["name"], x["ic50"], x["unidad"], x["err"], x["dG_exp"],
                    x["comment"])
                for x in sorted(sel, key=lambda y: y["dG_exp"]))})
    print("chosen %d of %d; centre %s; dG range %.2f kcal/mol" % (
        len(sel), len(ligs), open(DEST + "/centro.txt").read().strip(),
        max(dgs) - min(dgs)))


TEMPLATE = """# P6: set chosen BEFORE running (p38alpha)

**Target:** p38alpha MAP kinase (MAPK14). Receptor: the one in the OpenFF
protein-ligand-benchmark for `p38`, derived from the **3FLY** crystal
(1.80 A, a single chain, 347 residues 16-364), with the internal 2-residue
chain gap (184-185) already modelled and ACE/NME caps. Checked against
`files.rcsb.org/download/3FLY.cif`: the CA match the crystal within
~0.1 A, so the reference poses are in the crystal frame.

**Why this target** (criteria fixed before running):
1. >= 10 ligands with experimental affinity from **a single** publication and **a
   single** assay type: IC50 +/- error from doi:10.1021/jm101423y, %(ntot)d
   ligands in the OpenFF set. Mixing papers or assays would make the
   correlation measure the spread between assays.
2. **No metals** anywhere in the entry and **no cofactor** (3FLY only has the
   FLY ligand and waters): no ion model to choose and no cofactor to
   parameterise.
3. **A single protein chain** (the other candidates with >= 10 ligands and a
   single DOI were left out for this or for metals: cdk2/1H1Q is CDK2+cyclin
   A2, cdk8/5HNB is CDK8+cyclin C, thrombin/2ZFF is 3 chains + Na+,
   eg5/3L9H has ADP, pde2/6EZF has Zn and Mg, pfkfb3/6HVI has F6P and POP).
4. **Neutral ligands**: all 29 have formal charge 0 (in ptp1b and mcl1 the 22 and
   25 ligands are anionic, the case where MM/GBSA does worst).
5. Manageable size: 347 residues, ~46k solvated atoms.
6. There is a **reference pose** for each ligand in the receptor frame.

**What it is NOT:** the poses in `02_ligands/ligands.sdf` come from Glide with
a core restraint (`s_glide_core_constrain_type`, `r_i_glide_rmsd` in the
SDF), not experimental coordinates ligand by ligand. The common core IS
in the crystallographic position of 3FLY. molechestra does not accept an external
pose (closed decision: the docking ligand always comes from the SMILES), so the
pose is chosen **by docking and keeping the one with the lowest RMSD to that
reference** (`molechestra redock --redock-ref`), and the ligand is **discarded** if
none of the 20 poses is within <= 2.0 A (the Hartshorn 2007 threshold, that of
`molechestra.crossdock.SUCCESS_THRESHOLD`): without the right pose, MM/GBSA does not
measure what we want to compare.

**Selection:** %(n)d of the %(ntot)d, the two dG extremes plus intermediate
quantiles, to keep the dynamic range within the GPU budget.
Apparent dG range: %(span)s.

**Experimental dG:** dG = RT ln(IC50), RT at 300 K, which is the IC50 ~ Kd
approximation that the benchmark source itself uses. It is reported as
**apparent**: the ranking (Kendall tau, Spearman) does not change with that
approximation because it is monotonic in IC50.

**Docking box centre:** %(centre)s (centroid of the heavy atoms
of the %(n)d reference poses; the same for all, so the box does not change
between ligands).

| ligand | IC50 | err | dG (kcal/mol) | source |
|---------|-----------|-----|---------------|--------|
%(table)s
"""

if __name__ == "__main__":
    main()
