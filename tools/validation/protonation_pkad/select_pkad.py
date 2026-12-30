"""Reproducible PKAD-R subset to validate the `protonate` stage.

Usage:  python3 select_pkad.py PKAD-R-250211.json OUTPUT_DIR

Criterion (all explicit, nothing by eye):
  1. pKa_Classification == "Main" (the main value of the entry; "Alt. pKa",
     "(mutant)" and "(state)" are discarded).
  2. Wild-type protein: empty Mut_Pos.
  3. Empty Warning (out: "pKa: range or ~", "ResID NOT exist", "C/N-term",
     "approx. WT").
  4. ResName in ASP, GLU, HIS, LYS, TYR, CYS.
  5. Expt_pKa is a single number (the censored ones, "<2.0", ">12", go to a
     separate file, only for the state metric).
  6. The structure of the PDB field comes from X-ray diffraction with resolution
     <= 2.5 A (metadata from the RCSB data API).
If a (PDB, chain, resid) appears more than once, it is averaged and noted.

Outputs: seleccion.tsv (exact), censurados.tsv, pdbs.txt, criterio.txt,
         rcsb_meta.json (metadata cache). File names, TSV headers and the step
         labels of criterio.txt are kept as they were (results on disk).
"""
from __future__ import annotations

import collections
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

TYPES = ("ASP", "GLU", "HIS", "LYS", "TYR", "CYS")
RES_MAX = 2.5


def rcsb_meta(pdb: str) -> dict:
    url = f"https://data.rcsb.org/rest/v1/core/entry/{pdb}"
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                d = json.load(r)
            info = d.get("rcsb_entry_info", {})
            return {"method": info.get("experimental_method"),
                    "resolution": (info.get("resolution_combined") or [None])[0]}
        except Exception as e:                       # noqa: BLE001
            err = str(e)
            time.sleep(2 * (attempt + 1))
    return {"method": None, "resolution": None, "error": err}


def main() -> None:
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    data = json.loads(src.read_text(encoding="utf-8-sig"))
    # The step labels below end up in criterio.txt: kept as in the file on disk.
    step = collections.OrderedDict()
    rows = data
    step["total PKAD-R"] = len(rows)
    rows = [x for x in rows if x["pKa_Classification"].strip() == "Main"]
    step["Main"] = len(rows)
    rows = [x for x in rows if not x["Mut_Pos"].strip()]
    step["salvaje"] = len(rows)
    rows = [x for x in rows if not x["Warning"].strip()]
    step["sin Warning"] = len(rows)
    rows = [x for x in rows if x["ResName"].strip().upper() in TYPES]
    step["tipo titulable"] = len(rows)

    cache = out / "rcsb_meta.json"
    meta = json.loads(cache.read_text()) if cache.exists() else {}
    for pdb in sorted({x["PDB"].strip().upper() for x in rows}):
        if pdb not in meta or meta[pdb].get("method") is None:
            meta[pdb] = rcsb_meta(pdb)
    cache.write_text(json.dumps(meta, indent=1))

    def xray_ok(pdb):
        m = meta.get(pdb, {})
        return (m.get("method") == "X-ray" and m.get("resolution") is not None
                and float(m["resolution"]) <= RES_MAX)

    rows = [x for x in rows if xray_ok(x["PDB"].strip().upper())]
    step[f"rayos X <= {RES_MAX} A"] = len(rows)

    exact, censored = collections.defaultdict(list), []
    for x in rows:
        v = x["Expt_pKa"].strip()
        key = (x["PDB"].strip().upper(), x["Chain"].strip(),
               x["ResID_in_PDB"].strip(), x["ResName"].strip().upper())
        if re.fullmatch(r"-?\d+(\.\d+)?", v):
            exact[key].append((float(v), x["Index"], x["Protein_Name"]))
        else:
            m = re.fullmatch(r"([<>])\s*(-?\d+(\.\d+)?)", v)
            if m:
                censored.append((*key, m.group(1), float(m.group(2)),
                                 x["Index"], x["Protein_Name"]))
    step["pKa exacto (residuos unicos)"] = len(exact)
    step["pKa censurado < o >"] = len(censored)

    with open(out / "seleccion.tsv", "w") as f:
        f.write("pdb\tchain\tresid\tresname\tpka_exp\tn_entradas\tindex\tproteina\n")
        for (pdb, ch, rid, rn), vals in sorted(exact.items()):
            pk = sum(v for v, _, _ in vals) / len(vals)
            f.write(f"{pdb}\t{ch}\t{rid}\t{rn}\t{pk:.3f}\t{len(vals)}\t"
                    f"{'|'.join(i for _, i, _ in vals)}\t{vals[0][2]}\n")
    with open(out / "censurados.tsv", "w") as f:
        f.write("pdb\tchain\tresid\tresname\tsigno\tvalor\tindex\tproteina\n")
        for c in censored:
            f.write("\t".join(map(str, c)) + "\n")
    pdbs = sorted({k[0] for k in exact} | {c[0] for c in censored})
    (out / "pdbs.txt").write_text("\n".join(pdbs) + "\n")
    per_type = collections.Counter(k[3] for k in exact)
    with open(out / "criterio.txt", "w") as f:
        f.write(__doc__ + "\n")
        for k, v in step.items():
            f.write(f"{k:32s} {v}\n")
        f.write(f"proteinas (PDB) con exactos      {len({k[0] for k in exact})}\n")
        f.write(f"PDB a correr (exactos+censurados) {len(pdbs)}\n")
        f.write("por tipo (exactos): " + ", ".join(
            f"{t} {per_type[t]}" for t in TYPES) + "\n")
        dup = {k: v for k, v in exact.items() if len(v) > 1}
        f.write(f"residuos con >1 entrada Main (promediados): {len(dup)}\n")
    print((out / "criterio.txt").read_text())


if __name__ == "__main__":
    main()
