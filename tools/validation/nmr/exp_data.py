"""Builds the experimental tables of P7 (NMR) from the original sources.

Usage:
  python3 -I exp_data.py --wangbax-si-txt si.txt --bmrb6470 bmr6470.str \
      --gb3-cco GB3.cco --out DIR

Sources (see LEEME.md):
  * ubiquitin 3J(HN,HA): Wang & Bax, JACS 118:2483 (1996), Supplementary Table 3,
    CT-HMQC-J column (the same as the 3J_HNHA column of Table 2 of the SI).
    The SI is a scanned PDF: it goes through `pdftotext -layout` and is parsed here.
    Residue labels with broken OCR ('13' = I3, '113' = I13...) are corrected
    and CHECKED against the human ubiquitin sequence; on a mismatch, it aborts.
    The ACS SI is not redistributed: the generated table does NOT go into the repo.
  * ubiquitin N-H S2: BMRB 6470 (Tjandra, Feller, Pastor & Bax, JACS 117:12562, 1995).
  * GB3 3J(HN,HA): GB3.cco from Vogeli et al., Data in Brief 5:99 (2015), CC BY,
    doi 10.1016/j.dib.2015.08.020 (values from Vogeli et al. JACS 129:9377, 2007).
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

UBQ = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"
TRES = {"A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS", "Q": "GLN",
        "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE", "L": "LEU", "K": "LYS",
        "M": "MET", "F": "PHE", "P": "PRO", "S": "SER", "T": "THR", "W": "TRP",
        "Y": "TYR", "V": "VAL"}


def wangbax_table3(txt: Path) -> list[tuple[int, str, float]]:
    lines = txt.read_text(encoding="utf-8", errors="replace").splitlines()
    i0 = next(i for i, l in enumerate(lines) if "Supplementary Table 3" in l)
    i1 = next(i for i, l in enumerate(lines) if "Supplementary Table 4" in l)
    rows = []
    for l in lines[i0:i1]:
        m = re.match(r"^([A-Z1][0-9]{1,2})\s+(\d+\.\d\d)", l)
        if not m:
            continue
        label, val = m.group(1), float(m.group(2))
        # the HMQC column starts before column 12; a lone value further to the
        # right belongs to another column (e.g. Q31 only has E.COSY)
        if m.start(2) >= 12:
            continue
        if label[0] == "1":                     # OCR: 'I' read as '1'
            label = "I" + label[1:]
        aa, n = label[0], int(label[1:])
        if UBQ[n - 1] != aa:
            sys.exit(f"[exp_data] Wang&Bax: label {label} does not match the "
                     f"sequence ({UBQ[n - 1]}{n}); check the OCR")
        rows.append((n, TRES[aa], val))
    if len({f[0] for f in rows}) != len(rows):
        sys.exit("[exp_data] Wang&Bax: repeated residues")
    return rows


def bmrb_s2(star: Path) -> list[tuple[int, str, float, float]]:
    lines = star.read_text(encoding="utf-8").splitlines()
    tags, rows, in_loop = [], [], False
    for l in lines:
        s = l.strip()
        if s.startswith("_Order_param.ID"):
            in_loop, tags = True, [s]
            continue
        if in_loop and s.startswith("_Order_param."):
            tags.append(s)
            continue
        if in_loop and tags and not s.startswith("_"):
            if s == "stop_":
                break
            if not s:
                continue
            t = s.split()
            d = dict(zip(tags, t))
            if d["_Order_param.Atom_ID"] != "N":
                continue
            err = d["_Order_param.Order_param_val_fit_err"]
            rows.append((int(d["_Order_param.Seq_ID"]), d["_Order_param.Comp_ID"],
                          float(d["_Order_param.Order_param_val"]),
                          float(err) if err not in (".", "?") else float("nan")))
    for n, res, _, _ in rows:
        if TRES[UBQ[n - 1]] != res:
            sys.exit(f"[exp_data] BMRB 6470: {res}{n} does not match the sequence")
    return rows


def gb3_cco(cco: Path) -> list[tuple[int, str, float, float, tuple]]:
    rows = []
    for l in cco.read_text(encoding="utf-8").splitlines():
        t = l.split()
        if len(t) >= 10 and t[2] == "H" and t[5] == "HA" and t[0] == t[3]:
            # CYANA .cco: res name at res name at J err weight C B A
            rows.append((int(t[0]), t[1], float(t[6]), float(t[7]),
                          (float(t[11]), float(t[10]), float(t[9]))))
    coef = {f[4] for f in rows}
    if len(coef) != 1:
        sys.exit(f"[exp_data] GB3.cco: more than one HN-HA Karplus set: {coef}")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wangbax-si-txt", type=Path, required=True)
    ap.add_argument("--bmrb6470", type=Path, required=True)
    ap.add_argument("--gb3-cco", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    wb = wangbax_table3(a.wangbax_si_txt)
    with open(a.out / "ubq_3j_hnha.tsv", "w", encoding="utf-8") as f:
        f.write("# Wang & Bax JACS 118:2483 (1996), SI Table 3, CT-HMQC-J (Hz); "
                "pH 4.7, 30 C\nresid\tresname\tJ_exp\n")
        for n, r, v in wb:
            f.write(f"{n}\t{r}\t{v:.2f}\n")
    s2 = bmrb_s2(a.bmrb6470)
    with open(a.out / "ubq_s2.tsv", "w", encoding="utf-8") as f:
        f.write("# BMRB 6470, Tjandra et al. JACS 117:12562 (1995); pH 4.7, 300 K\n"
                "resid\tresname\tS2_exp\tS2_err\n")
        for n, r, v, e in s2:
            f.write(f"{n}\t{r}\t{v:.3f}\t{e:.3f}\n")
    g = gb3_cco(a.gb3_cco)
    A, B, C = g[0][4]
    with open(a.out / "gb3_3j_hnha.tsv", "w", encoding="utf-8") as f:
        f.write(f"# GB3.cco, Vogeli et al. Data in Brief 5:99 (2015), CC BY; "
                f"Karplus from the file A={A} B={B} C={C}\n"
                "resid\tresname\tJ_exp\tJ_err\n")
        for n, r, v, e, _ in g:
            f.write(f"{n}\t{r}\t{v:.2f}\t{e:.2f}\n")
    print(f"ubq 3J n={len(wb)} | ubq S2 n={len(s2)} | GB3 3J n={len(g)} "
          f"(Karplus GB3.cco A={A} B={B} C={C})")


if __name__ == "__main__":
    main()
