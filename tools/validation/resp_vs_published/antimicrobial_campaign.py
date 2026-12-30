"""RESP campaign: our charges against the published ones from Cagliari.

What it measures. The campaign (`resp_campaign.sh`, persisted next to this
script) runs molechestra's WHOLE PROTOCOL from the SMILES for the imported
antimicrobials, with `--refresh-params` so that it does NOT reuse the published
charges (otherwise the comparison would be circular). This script compares,
compound by compound, the charges that came out against those of Malloci et al.
2015.

WHAT CAN BE CONCLUDED, and what cannot. Both sets are at the same level (RESP
HF/6-31G(d), Merz-Kollman ESP), but they differ in FOUR things at once:

  1. the program (their Gaussian09 against our Psi4);
  2. the geometry (their B3LYP/6-31G(d,p)+PCM against the RDKit/MMFF one used
     by the default `--resp-geometry none`);
  3. the CONFORMER, which is different on each side and which the project
     itself points out as the dominant error of a single-conformation ESP
     (PROJECT.md 5.19: the buried atoms are the ones that come out worst);
  4. the RESP fitting scheme (stages, restraint weight, equivalencing of
     topologically equivalent atoms).

So what comes out is an UPPER BOUND on the total spread between two
independent implementations of RESP HF/6-31G(d) with different geometries.
It does NOT say that Psi4 and Gaussian09 agree to that number (that would need
variant A: our RESP on the geometry they publish), nor that one set is better
than the other (neither is the reference truth), nor anything about MD
observables.

Method, the same as NADPH vs Ryde (PROJECT.md 5.19) and as `cmp_published.py`,
whose functions are reused:

  * UNITED ATOM: the charge of each heavy atom + that of its H, so neither the
    names of the H nor their order matter;
  * published -> ours mapping by ISOMORPHISM of the heavy-atom graph with
    elements (RDKit). Among the isomorphisms, those that do NOT keep the number
    of H per heavy atom are discarded first (they would be chemically
    impossible mappings), and only among the remaining ones is the lowest-RMS
    one taken, so that the protonation verdict does not depend on the order;
  * if NO isomorphism keeps the protonation, the compound does not enter the
    aggregate: it would be another species.

Output: one row per compound (n of united atoms, RMS, max |dq| and where) and
the aggregate over the comparable compounds: median and range of the RMS, not
an average of averages. It also reports in how many compounds the choice of
isomorphism moves the RMS (`rms_max_iso` - `rms`): if that were large, part of
what is measured would be the symmetry and not the charges.

Usage:
  python antimicrobial_campaign.py --campaign ~/resp_campana_54 \
      --repo ~/Escritorio/mdprep [--json output.json]
(--campana is accepted as an alias.)
"""
import argparse
import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import cmp_published as C  # noqa: E402
import pubread  # noqa: E402

# The antimicrobials carry halogens, which the Z of cmp_published (meant for
# cofactors) does not have. The GAFF type is read whole, not by its first letter:
# 'cl'/'br' are halogens but 'ca' is aromatic carbon and 'ni' nitrogen.
Z = {"H": 1, "C": 6, "N": 7, "O": 8, "F": 9, "P": 15, "S": 16, "CL": 17,
     "BR": 35, "I": 53}


def _element(atype):
    t = atype.upper()
    if t[:2] in ("CL", "BR"):
        return Z[t[:2]]
    if t[0] == "I":
        return Z["I"]
    if t[0] not in Z:
        raise ValueError(f"unknown atom type: {atype}")
    return Z[t[0]]


def read_mol2(path):
    """atoms [(name, charge, Z)], bonds [(i, j)] 0-based."""
    atoms, bonds, sec = [], [], None
    for line in Path(path).read_text().splitlines():
        if line.startswith("@<TRIPOS>"):
            sec = line.strip()
            continue
        f = line.split()
        if sec == "@<TRIPOS>ATOM" and len(f) >= 9:
            atoms.append((f[1], float(f[8]), _element(f[5])))
        elif sec == "@<TRIPOS>BOND" and len(f) >= 4:
            bonds.append((int(f[1]) - 1, int(f[2]) - 1))
    return atoms, bonds


def read_prep(path, unit):
    at, en = pubread.read_prep(Path(path))[unit]
    atoms = []
    for name, atype, q, el in at:
        if atype.upper() == "DU":
            continue
        atoms.append((name, q, el if el is not None else _element(atype)))
    return atoms, en


def compare(mol2, prep, unit="MOL"):
    """dict with the result of ONE compound, or {'error': ...}.

    The keys stay in Spanish: they are the schema of the JSON files already
    written by the campaign."""
    am, em = read_mol2(mol2)
    ap, ep = read_prep(prep, unit)
    pm, qm, gm = C.united(am, em)
    pp, qp, gp = C.united(ap, ep)
    mm, im = C.heavy_mol(am, pm, gm)
    mp, ip = C.heavy_mol(ap, pp, gp)
    inv_m = {v: k for k, v in im.items()}
    inv_p = {v: k for k, v in ip.items()}
    if mm.GetNumAtoms() != mp.GetNumAtoms() or len(gm) != len(gp):
        return {"error": f"different graph: heavy {mm.GetNumAtoms()} vs "
                         f"{mp.GetNumAtoms()}, bonds {len(gm)} vs {len(gp)}"}
    matches = mm.GetSubstructMatches(mp, uniquify=False, useChirality=False,
                                     maxMatches=200000)
    if not matches:
        return {"error": "no isomorphism of the heavy-atom graph"}

    def rms_of(m):
        d = [qm[inv_m[kj]][0] - qp[inv_p[ki]][0] for ki, kj in enumerate(m)]
        return math.sqrt(sum(x * x for x in d) / len(d))

    def difH_of(m):
        return [(ap[inv_p[ki]][0], qp[inv_p[ki]][1],
                 am[inv_m[kj]][0], qm[inv_m[kj]][1])
                for ki, kj in enumerate(m)
                if qp[inv_p[ki]][1] != qm[inv_m[kj]][1]]

    # first the chemical filter (same protonation), then the lowest RMS:
    # that way the protonation verdict does not depend on the isomorphism order
    consistent = [m for m in matches if not difH_of(m)]
    usable = consistent or list(matches)
    rmss = [rms_of(m) for m in usable]
    k = min(range(len(usable)), key=lambda i: rmss[i])
    M = {inv_p[ki]: inv_m[kj] for ki, kj in enumerate(usable[k])}

    difH = difH_of(usable[k])
    d = {i: qm[j][0] - qp[i][0] for i, j in M.items()}
    worst = max(d.items(), key=lambda kv: abs(kv[1]))
    return {
        "n_unidos": len(d),
        "n_atomos": len(am),
        "carga_mdprep": round(sum(x[1] for x in am), 4),
        "carga_pub": round(sum(x[1] for x in ap), 4),
        # the reported RMS is that of the chosen isomorphism; rms_max_iso is
        # the worst of the usable ones, i.e. how much the choice could move it
        "rms": rmss[k],
        "rms_max_iso": max(rmss),
        "n_isomorfismos": len(matches),
        "n_isomorfismos_coherentes": len(consistent),
        "max_dq": abs(worst[1]),
        "max_en": f"{ap[worst[0]][0]}/{am[M[worst[0]]][0]}",
        "protonacion_igual": not difH,
        "difH": difH,
    }


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--campaign", "--campana", dest="campaign", required=True,
                     help="folder with <compound>/LIG.mol2")
    ap_.add_argument("--repo", required=True, help="root of the molechestra repo")
    ap_.add_argument("--json", default=None)
    a = ap_.parse_args()

    repo = Path(a.repo)
    csv = repo / "tools/antimicrobial_library/compuestos.csv"
    orig = repo / "tools/antimicrobial_library/original"
    rows, skipped = [], []
    for line in csv.read_text(encoding="utf-8").splitlines()[1:]:
        if not line.strip():
            continue
        comp = line.split(",")[0]
        mol2 = Path(a.campaign) / comp / "LIG.mol2"
        prep = orig / f"{comp}_mk_hf.prep"
        if not mol2.is_file():
            skipped.append((comp, "no LIG.mol2 in the campaign"))
            continue
        if not prep.is_file():
            skipped.append((comp, "no published .prep"))
            continue
        r = compare(str(mol2), str(prep))
        r["compuesto"] = comp
        if "error" in r:
            skipped.append((comp, r["error"]))
            continue          # goes to `skipped`, not to `rows`: not counted twice
        rows.append(r)

    ok = [f for f in rows if f["protonacion_igual"]]
    print(f"with .mol2 and .prep: {len(rows) + len(skipped)}; comparable: "
          f"{len(ok)} ({len(rows) - len(ok)} with another protonation, "
          f"{len(skipped)} could not be compared)")
    print()
    print(f"{'compound':<22} {'n':>4} {'RMS':>7} {'max|dq|':>8}  where")
    for f in sorted(rows, key=lambda x: x["rms"]):
        mark = "" if f["protonacion_igual"] else "  [OTHER PROTONATION]"
        print(f"{f['compuesto']:<22} {f['n_unidos']:>4} {f['rms']:>7.3f} "
              f"{f['max_dq']:>8.3f}  {f['max_en']}{mark}")
    if ok:
        rs = [f["rms"] for f in ok]
        ms = [f["max_dq"] for f in ok]
        print()
        print(f"AGGREGATE (n = {len(ok)} compounds, "
              f"{sum(f['n_unidos'] for f in ok)} united atoms)")
        print(f"  RMS per compound: median {statistics.median(rs):.3f} e, "
              f"range {min(rs):.3f}-{max(rs):.3f} e")
        print(f"  max |dq| per compound: median "
              f"{statistics.median(ms):.3f} e, range {min(ms):.3f}-"
              f"{max(ms):.3f} e")
        worst = max(ok, key=lambda f: f["rms"])
        print(f"  the worst compound: {worst['compuesto']} "
              f"(RMS {worst['rms']:.3f} e)")
        # how much of what is measured could be the choice of isomorphism and
        # not the charges: if this were large, the number above would not hold
        moves = [f for f in ok if f["rms_max_iso"] - f["rms"] > 0.01]
        print(f"  the choice of isomorphism moves the RMS by more than 0.01 e in "
              f"{len(moves)} of {len(ok)} compounds"
              + (f" (the largest: {max(moves, key=lambda f: f['rms_max_iso'] - f['rms'])['compuesto']}, "
                 f"{max(f['rms_max_iso'] - f['rms'] for f in moves):.3f} e)"
                 if moves else ""))
    for comp, why in skipped:
        print(f"  left out: {comp}: {why}")
    if a.json:
        Path(a.json).write_text(json.dumps(
            {"filas": rows, "saltados": skipped}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
