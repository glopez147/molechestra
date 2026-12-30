"""State assigned by `molechestra protonate` against the experimental pKa of PKAD-R.

Usage:  python3 analyse_pkad.py BASE      (BASE holds sel/ and runs/)
Outputs in BASE: residuos.tsv, discrepancias.tsv, RESUMEN.txt (names and TSV column
headers kept as they were: there are results on disk with them)

Per residue of sel/seleccion.tsv:
  * final molechestra state: residue name in runs/PDB/protein_amber.pdb
    (what goes into tleap). For Tyr, which has no deprotonated state in
    molechestra/ff14SB, it also checks whether pdb2pqr left HH in protein_H_pdb2pqr.pdb.
  * PROPKA pKa: "SUMMARY OF THIS PREDICTION" block of the protonate log
    (PROPKA run by pdb2pqr on protein_raw.pdb).
  * protonated(1)/deprotonated(0):
      ASP: ASH=1 ASP=0 | GLU: GLH=1 GLU=0 | HIS: HIP=1 HID/HIE=0
      LYS: LYS=1 LYN=0 | CYS: CYS=1 CYM=0 (CYX = disulphide, separately)
      TYR: TYR=1 (there is no TYM)
    expected from experiment: pKa_exp > pH (7.4); implied by PROPKA:
    pKa_PROPKA > pH.
Metrics: confusion matrix per type, agreement and Cohen's kappa with 95% CI
bootstrapping PROTEINS (resampling whole PDB entries, B=2000, seed 42,
percentiles); RMSD(PROPKA - exp) per type with the same bootstrap.
Published reference (Olsson et al. 2011, JCTC 7:525, doi 10.1021/ct100578z,
abstract in PubMed 26596171): PROPKA3 rmsd = 0.79 Asp+Glu, 0.75 Tyr,
0.65 Lys, 1.00 His (another data set: an indicative comparison).

The "variante=" token of the run logs is read as written by run_one.sh (logs on disk).
"""
from __future__ import annotations

import collections
import csv
import json
import math
import random
import re
import sys
from pathlib import Path

PH = 7.4
B = 2000
SEED = 42
TYPES = ("ASP", "GLU", "HIS", "LYS", "TYR", "CYS")
PROT = {"ASH": 1, "ASP": 0, "GLH": 1, "GLU": 0, "HIP": 1, "HID": 0, "HIE": 0,
        "LYS": 1, "LYN": 0, "CYS": 1, "CYM": 0, "TYR": 1}
FAMILY = {"ASP": "ASP", "ASH": "ASP", "GLU": "GLU", "GLH": "GLU",
           "HIS": "HIS", "HID": "HIS", "HIE": "HIS", "HIP": "HIS",
           "LYS": "LYS", "LYN": "LYS", "CYS": "CYS", "CYM": "CYS",
           "CYX": "CYS", "TYR": "TYR"}
PUBLISHED = {"ASP+GLU": 0.79, "TYR": 0.75, "LYS": 0.65, "HIS": 1.00}
RE_PROPKA = re.compile(r"\[pdb2pqr\]\s+([A-Z]{3})\s+(-?\d+)\s+(\S)\s+"
                       r"(-?\d+\.\d+)\s+(-?\d+\.\d+)\s*$")


def pdb_residues(path: Path) -> dict:
    """{(chain, resseq_str_with_icode): (resname, set(atom names))}"""
    out: dict = {}
    if not path.exists():
        return out
    for ln in path.read_text().splitlines():
        if ln.startswith(("ATOM", "HETATM")):
            k = (ln[21], ln[22:27].strip())
            rn = ln[17:21].strip()
            name = ln[12:16].strip()
            if k not in out:
                out[k] = (rn, set())
            out[k][1].add(name)
    return out


def propka_of(run: Path) -> dict:
    """{(chain, resseq_str, resname): pKa} from the last protonate log."""
    logs = sorted((run / "logs").glob("mdprep_protonate_*.log"))
    if not logs:
        return {}
    out, inside = {}, False
    for ln in logs[-1].read_text(errors="replace").splitlines():
        if "SUMMARY OF THIS PREDICTION" in ln:
            inside, out = True, {}
            continue
        if inside:
            m = RE_PROPKA.search(ln)
            if m:
                out[(m.group(3), m.group(2), m.group(1))] = float(m.group(4))
            elif "-----" in ln or "Free energy" in ln:
                inside = False
    return out


def kappa(pairs):
    n = len(pairs)
    if n == 0:
        return float("nan")
    po = sum(1 for a, b in pairs if a == b) / n
    pa1 = sum(a for a, _ in pairs) / n
    pb1 = sum(b for _, b in pairs) / n
    pe = pa1 * pb1 + (1 - pa1) * (1 - pb1)
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def rmsd(diff):
    return math.sqrt(sum(d * d for d in diff) / len(diff)) if diff else float("nan")


def boot(rows, f, rng):
    """Percentile 95% CI resampling PROTEINS (cluster bootstrap)."""
    by = collections.defaultdict(list)
    for r in rows:
        by[r["pdb"]].append(r)
    keys = list(by)
    vals = []
    for _ in range(B):
        sample = [r for k in rng.choices(keys, k=len(keys)) for r in by[k]]
        v = f(sample)
        if not math.isnan(v):
            vals.append(v)
    if len(vals) < B * 0.5:
        return (float("nan"), float("nan"))
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


def fmt(x, d=2):
    return "nan" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{d}f}"


def main() -> None:
    base = Path(sys.argv[1])
    sel = list(csv.DictReader(open(base / "sel/seleccion.tsv"), delimiter="\t"))
    runs = {}
    for log in (base / "runs").glob("*.log"):
        last = log.read_text(errors="replace").strip().splitlines()
        last = [x for x in last if " rc_sep=" in x]
        if last:
            runs[log.stem] = last[-1]

    rows = []
    cache = {}
    for s in sel:
        pdb = s["pdb"]
        run = base / "runs" / pdb
        r = dict(pdb=pdb, chain=s["chain"], resid=s["resid"], type=s["resname"],
                 pka_exp=float(s["pka_exp"]), run=runs.get(pdb, "did not run"))
        if pdb not in cache:
            st = {}
            if (run / "state.json").exists():
                st = json.loads((run / "state.json").read_text())
            extra = st.get("stages", {}).get("protonate", {}).get("extra", {})
            forced = {f.split(":")[0] for f in extra.get("forced", [])}
            cache[pdb] = dict(final=pdb_residues(run / "protein_amber.pdb"),
                              h=pdb_residues(run / "protein_H_pdb2pqr.pdb"),
                              raw=pdb_residues(run / "protein_raw.pdb"),
                              pk=propka_of(run), forced=forced)
        c = cache[pdb]
        k = (s["chain"], s["resid"])
        final = c["final"].get(k)
        r["state"] = final[0] if final else ""
        r["pka_propka"] = c["pk"].get((s["chain"], s["resid"], s["resname"]))
        r["in_raw"] = c["raw"].get(k, ("", set()))[0]
        r["hh_tyr"] = ("HH" in c["h"].get(k, ("", set()))[1]) if s["resname"] == "TYR" else None
        r["forced"] = f"{s['chain']}{s['resid']}" in c["forced"]
        r["exp"] = int(r["pka_exp"] > PH)
        # classification of the row
        if "rc_prot=0" not in r["run"]:
            r["class"] = "mdprep_failure"
        elif not r["in_raw"]:
            r["class"] = "absent_from_structure"
        elif FAMILY.get(r["in_raw"], r["in_raw"]) != s["resname"]:
            r["class"] = "PKAD_numbering_mismatch"
        elif not final:
            r["class"] = "lost_by_mdprep"
        elif r["state"] == "CYX":
            r["class"] = "disulphide"
        elif r["state"] not in PROT:
            r["class"] = f"odd_state_{r['state']}"
        else:
            r["class"] = "ok"
        if r["class"] == "ok":
            r["mdp"] = PROT[r["state"]]
            r["ppk"] = None if r["pka_propka"] is None else int(r["pka_propka"] > PH)
        rows.append(r)

    ok = [r for r in rows if r["class"] == "ok"]
    rng = random.Random(SEED)
    L = []
    w = L.append
    w("P4 - molechestra protonation against experimental pKa (PKAD-R)")
    w("=" * 64)
    w((base / "sel/criterio.txt").read_text().split("\n\n")[-1].strip()
      if (base / "sel/criterio.txt").exists() else "")
    w("")
    nprot = len({r["pdb"] for r in rows})
    var = collections.Counter(re.search(r"variante=(\S+)", v).group(1)
                              for v in runs.values() if "variante=" in v)
    rc_ok = sum(1 for v in runs.values() if "rc_prot=0" in v)
    w(f"molechestra runs: {len(runs)} PDB, {rc_ok} with separate+protonate rc=0; "
      f"variants {dict(var)}")
    w("Row classes (n residues): " + ", ".join(
        f"{k} {v}" for k, v in collections.Counter(r["class"] for r in rows).most_common()))
    w(f"Analysed (class ok): n = {len(ok)} residues from "
      f"{len({r['pdb'] for r in ok})} proteins (of {len(rows)} in {nprot}).")
    w("95% CI: bootstrap over proteins, B=2000, seed 42, percentiles.")
    w("")

    # (d) molechestra vs PROPKA consistency: the direct check of the mapping
    w("(0) Mapping: molechestra state against the one implied by the PROPKA pKa (pKa > 7.4)")
    con = [r for r in ok if r["ppk"] is not None and r["type"] != "TYR"]
    dis = [r for r in con if r["ppk"] != r["mdp"]]
    no_pk = [r for r in ok if r["pka_propka"] is None]
    w(f"  n = {len(con)} (without Tyr); disagree {len(dis)}; no PROPKA pKa {len(no_pk)}")
    for r in dis:
        w(f"    {r['pdb']} {r['chain']}{r['resid']} {r['type']} PROPKA {fmt(r['pka_propka'])} "
          f"-> molechestra {r['state']}{' (forced by molechestra)' if r['forced'] else ''}")
    tyr = [r for r in ok if r["type"] == "TYR"]
    if tyr:
        no_hh = [r for r in tyr if r["hh_tyr"] is False]
        w(f"  Tyr: {len(tyr)}; pdb2pqr removed HH in {len(no_hh)}; molechestra leaves them "
          "all as TYR (ff14SB has no tyrosinate).")
    w("")

    # (a) state vs experiment
    w("(a) molechestra state against the one expected from the experimental pKa (protonated if > 7.4)")
    w(f"  {'type':8s} {'n':>4s}  {'TP':>3s} {'FN':>3s} {'FP':>3s} {'TN':>3s}  "
      f"{'agreement [CI95]':22s} {'kappa [CI95]':22s}")
    groups = [(t, [r for r in ok if r["type"] == t]) for t in TYPES] + [("ALL", ok)]
    for t, g in groups:
        if not g:
            continue
        tp = sum(1 for r in g if r["exp"] == 1 and r["mdp"] == 1)
        fn = sum(1 for r in g if r["exp"] == 1 and r["mdp"] == 0)
        fp = sum(1 for r in g if r["exp"] == 0 and r["mdp"] == 1)
        tn = sum(1 for r in g if r["exp"] == 0 and r["mdp"] == 0)
        ac = (tp + tn) / len(g)
        aci = boot(g, lambda m: sum(r["exp"] == r["mdp"] for r in m) / len(m), rng)
        k = kappa([(r["exp"], r["mdp"]) for r in g])
        ki = boot(g, lambda m: kappa([(r["exp"], r["mdp"]) for r in m]), rng)
        w(f"  {t:8s} {len(g):4d}  {tp:3d} {fn:3d} {fp:3d} {tn:3d}  "
          f"{fmt(ac):5s} [{fmt(aci[0])}; {fmt(aci[1])}]     "
          f"{fmt(k):5s} [{fmt(ki[0])}; {fmt(ki[1])}]")
    w("  (TP: exp protonated and molechestra protonated; FN: exp protonated, molechestra not; "
      "kappa nan = a single class)")
    unamb = [r for r in ok if abs(r["pka_exp"] - PH) > 1]
    if unamb:
        ac = sum(r["exp"] == r["mdp"] for r in unamb) / len(unamb)
        aci = boot(unamb, lambda m: sum(r["exp"] == r["mdp"] for r in m) / len(m), rng)
        w(f"  Unambiguous (|pKa_exp - 7.4| > 1): n = {len(unamb)}, agreement "
          f"{fmt(ac)} [{fmt(aci[0])}; {fmt(aci[1])}]")
    for v in sorted({re.search(r"variante=(\S+)", r["run"]).group(1) for r in ok}):
        g = [r for r in ok if f"variante={v} " in r["run"]]
        ac = sum(r["exp"] == r["mdp"] for r in g) / len(g)
        aci = boot(g, lambda m: sum(r["exp"] == r["mdp"] for r in m) / len(m), rng)
        w(f"  variant {v:10s}: n = {len(g):3d} from {len({r['pdb'] for r in g}):2d} "
          f"proteins, agreement {fmt(ac)} [{fmt(aci[0])}; {fmt(aci[1])}]"
          + ("  (HETATM discarded: haem, etc.)" if v == "ignore-het" else ""))
    w("")

    # (b) RMSD PROPKA vs exp
    w("(b) RMSD(pKa PROPKA - pKa exp), the PROPKA that ran inside molechestra")
    w(f"  {'type':8s} {'n':>4s}  {'RMSD [CI95]':22s} {'mean bias':>11s}  published PROPKA3")
    withpk = [r for r in ok if r["pka_propka"] is not None]
    for t, g in [(t, [r for r in withpk if r["type"] == t]) for t in TYPES] + [
            ("ASP+GLU", [r for r in withpk if r["type"] in ("ASP", "GLU")]),
            ("ALL", withpk)]:
        if not g:
            continue
        diff = [r["pka_propka"] - r["pka_exp"] for r in g]
        ci = boot(g, lambda m: rmsd([r["pka_propka"] - r["pka_exp"] for r in m]), rng)
        w(f"  {t:8s} {len(g):4d}  {fmt(rmsd(diff)):5s} [{fmt(ci[0])}; {fmt(ci[1])}]     "
          f"{fmt(sum(diff) / len(diff)):>8s}     {PUBLISHED.get(t, '-')}")
    w("  Published: Olsson et al. 2011 JCTC 7:525 (abstract, PubMed 26596171); "
      "another data set.")
    w("")

    # (c) unambiguous discrepancies
    w("(c) Discrepancies with |pKa_exp - 7.4| > 1 (unambiguous) and their cause")
    disc = []
    for r in unamb:
        if r["exp"] == r["mdp"]:
            continue
        if r["type"] == "TYR":
            cause = "molechestra/ff14SB: Tyr has no deprotonated state" + (
                " (pdb2pqr DID deprotonate it)" if r["hh_tyr"] is False else "")
        elif r["forced"]:
            cause = "molechestra rule (forced state: metal F114 or override)"
        elif r["ppk"] is None:
            cause = "no PROPKA pKa"
        elif r["ppk"] != r["mdp"]:
            cause = "MOLECHESTRA: the state does not follow the PROPKA pKa"
        else:
            cause = "PROPKA: pKa predicted on the other side of 7.4"
        r["cause"] = cause
        disc.append(r)
    w(f"  n = {len(disc)} of {len(unamb)}. Causes: " + ", ".join(
        f"{k} {v}" for k, v in collections.Counter(r["cause"] for r in disc).most_common()))
    for r in sorted(disc, key=lambda r: (r["cause"], r["type"], r["pdb"])):
        w(f"    {r['pdb']} {r['chain']}{r['resid']:>5s} {r['type']} exp {r['pka_exp']:5.2f} "
          f"PROPKA {fmt(r['pka_propka']):>5s} molechestra {r['state']:4s} | {r['cause']}")
    w("")
    w("Rows not analysed:")
    for r in rows:
        if r["class"] != "ok":
            w(f"    {r['pdb']} {r['chain']}{r['resid']} {r['type']} exp {r['pka_exp']} -> "
              f"{r['class']} (structure: '{r['in_raw']}', molechestra: '{r['state']}'; "
              f"{r['run']})")

    # TSV column headers kept as in the files already on disk: (row key, header).
    cols = [("pdb", "pdb"), ("chain", "chain"), ("resid", "resid"), ("type", "tipo"),
            ("pka_exp", "pka_exp"), ("pka_propka", "pka_propka"), ("state", "estado"),
            ("in_raw", "en_crudo"), ("hh_tyr", "hh_tyr"), ("forced", "forzado"),
            ("class", "clase"), ("exp", "exp"), ("run", "corrida")]
    with open(base / "residuos.tsv", "w") as f:
        f.write("\t".join(h for _, h in cols) + "\n")
        for r in rows:
            f.write("\t".join(str(r.get(c, "")) for c, _ in cols) + "\n")
    dcols = cols + [("cause", "causa")]
    with open(base / "discrepancias.tsv", "w") as f:
        f.write("\t".join(h for _, h in dcols) + "\n")
        for r in disc:
            f.write("\t".join(str(r.get(c, "")) for c, _ in dcols) + "\n")
    (base / "RESUMEN.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
