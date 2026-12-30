"""Measures whether the ESP determines the charge of the metals of an MCPB site.

It redoes ONLY the two-stage RESP fit that MCPB already ran -the quantum ESP is
not recomputed- fixing the charge of each metal with a CHARGE CONSTRAINT, which
is the same mechanism MCPB already uses to pin the residue backbones to ff14SB.
It then compares the quality of the fit (`ESP relative RMS`) and how much the
rest rearranges.

The question it answers: if moving the metal charge by more than one electron
barely worsens the fit, then the data does NOT determine that charge and the
free value is not a statement about the system (that is what F400 measured for
the haem c, and the reason why Henriques et al. 2013 impose Mulliken charges).

Mandatory control: the first run uses the free charges and has to reproduce the
original fit bit for bit; if it does not, the rest is worth nothing.

Usage:
  python3 metal_charge_scan.py <site dir> <output dir> [scales]

  <site dir>  the one MCPB left (resp1.in, resp2.in, resp2.chg,
              *_large_mk.esp and the PDB of the large model)
  [scales]    factors on the free charge of EACH metal, comma separated
              (default "1,0.8,0.6,0.5,0.4"). Scale 1 is the control.

CAREFUL: the input ESP is the one from espgen (`*_large_mk.esp`). The
`resp*_calc.esp` files are OUTPUTS of the fit (`ioutopt = 1`) and passing them
to `resp` kills it with "Fortran runtime error: Bad value during floating point
read".
"""
import json
import pathlib
import re
import shutil
import subprocess
import sys

RRMS = re.compile(r"ESP relative RMS[^\d]*([\d.]+)")
#: atomic numbers treated as "metal" for this scan
METALS = {26: "Fe", 30: "Zn", 25: "Mn", 27: "Co", 29: "Cu", 28: "Ni"}


def split_input(path):
    """(header through the 'charge natoms' line, [(Z, ivary)], tail with the
    constraints MCPB already writes)."""
    lines = path.read_text().splitlines()
    start = None
    for i, line in enumerate(lines):
        p = line.split()
        if (len(p) == 2 and p[0].lstrip("-").isdigit() and p[1].isdigit()
                and int(p[1]) > 10):
            start = i
            break
    if start is None:
        raise SystemExit(f"[scan] the 'charge natoms' line was not found in {path}")
    natoms = int(lines[start].split()[1])
    atoms, j = [], start + 1
    while j < len(lines) and len(atoms) < natoms:
        q = lines[j].split()
        if len(q) == 2:
            atoms.append((int(q[0]), int(q[1])))
        j += 1
    return lines[:start + 1], atoms, lines[j:]


def write_input(path, head, atoms, tail, frozen):
    """`frozen` = {0-based index: charge}. The constraints go in Fortran
    I5,F10.5 format and the member list in pairs of I5, just like the ones
    MCPB already writes."""
    txt = list(head) + [f"{z:5d}{iv:5d}" for z, iv in atoms]
    for idx, q in sorted(frozen.items()):
        txt.append(f"{1:5d}{q:10.5f}")
        txt.append(f"{1:5d}{idx + 1:5d}")
    txt += tail
    path.write_text("\n".join(txt) + "\n")


def read_chg(path):
    return [float(x) for x in path.read_text().split()]


def rrms(path):
    vals = RRMS.findall(path.read_text())
    return float(vals[-1]) if vals else None


def atom_labels(src, n):
    for cand in ("SITE_large.pdb", "SITE_large_mk.pdb"):
        f = src / cand
        if not f.is_file():
            continue
        out = []
        for line in f.read_text().splitlines():
            if line.startswith(("ATOM", "HETATM")):
                out.append(f"{line[12:16].strip()}({line[17:20].strip()}"
                           f"{line[22:26].strip()})")
        if len(out) == n:
            return out
    return [f"#{i + 1}" for i in range(n)]


def main(src, out, scales):
    src, out = pathlib.Path(src).resolve(), pathlib.Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    esp = next((p for p in src.glob("*_large_mk.esp")), None)
    if esp is None:
        raise SystemExit(f"[scan] there is no *_large_mk.esp in {src}")

    head1, atoms1, tail1 = split_input(src / "resp1.in")
    head2, atoms2, tail2 = split_input(src / "resp2.in")
    n = len(atoms1)
    if n != len(atoms2):
        raise SystemExit(f"[scan] resp1.in has {n} atoms and resp2.in "
                         f"{len(atoms2)}")
    labels = atom_labels(src, n)
    metals = [i for i, (z, _) in enumerate(atoms1) if z in METALS]
    if not metals:
        raise SystemExit("[scan] the site has no metal from the list")

    free = read_chg(src / "resp2.chg")
    print(f"{src.name}: {n} atoms, {len(metals)} metal(s) | ESP {esp.name}")
    for i in metals:
        print(f"  {labels[i]:16s} free charge {free[i]:+.4f}")
    print(f"  original rel.RMS: stage1 {rrms(src / 'resp1.out')} "
          f"stage2 {rrms(src / 'resp2.out')}")

    rows = []
    for s in scales:
        tag = f"s{s:.2f}".replace(".", "p")
        d = out / tag
        d.mkdir(exist_ok=True)
        shutil.copy(esp, d / "calc.esp")
        frozen = {i: free[i] * s for i in metals}

        ok = True
        for stage, (head, atoms, tail, qin) in enumerate(
                ((head1, atoms1, tail1, None),
                 (head2, atoms2, tail2, "r1.chg")), start=1):
            write_input(d / f"r{stage}.in", head, atoms, tail, frozen)
            cmd = ["resp", "-O", "-i", f"r{stage}.in", "-o", f"r{stage}.out",
                   "-p", f"r{stage}.pch", "-t", f"r{stage}.chg",
                   "-e", "calc.esp"]
            if qin:
                cmd += ["-q", qin]
            r = subprocess.run(cmd, cwd=d, capture_output=True, text=True)
            if not (d / f"r{stage}.chg").exists():
                print(f"  scale {s}: stage {stage} FAILED rc={r.returncode} "
                      f"{(r.stdout or r.stderr)[-200:]}")
                ok = False
                break
        if not ok:
            continue

        q = read_chg(d / "r2.chg")
        bad = [labels[i] for i in metals if abs(q[i] - frozen[i]) > 2e-4]
        if bad:
            print(f"  scale {s}: the metals were NOT pinned ({bad})")
            continue

        dq = [b - a for a, b in zip(free, q)]
        others = [x for i, x in enumerate(dq) if i not in metals]
        rms_others = (sum(x * x for x in others) / len(others)) ** 0.5
        biggest = max((i for i in range(n) if i not in metals),
                      key=lambda i: abs(dq[i]))
        rows.append({
            "scale": s, "metals": {labels[i]: q[i] for i in metals},
            "rrms1": rrms(d / "r1.out"), "rrms2": rrms(d / "r2.out"),
            "rms_others": rms_others, "max_other": dq[biggest],
            "max_label": labels[biggest], "total": sum(q), "charges": q})
        metal_txt = " ".join(f"{q[i]:+.3f}" for i in metals)
        print(f"  scale {s:<5} metals {metal_txt} | rel.RMS "
              f"{rows[-1]['rrms1']}/{rows[-1]['rrms2']} | dq(rest) RMS "
              f"{rms_others:.4f} e | largest {dq[biggest]:+.4f} "
              f"({labels[biggest]}) | sum {sum(q):+.4f}")

    if rows and abs(rows[0]["scale"] - 1.0) < 1e-9:
        ctrl = max(abs(a - b) for a, b in zip(free, rows[0]["charges"]))
        print(f"  CONTROL (scale 1): largest difference against the original "
              f"fit = {ctrl:.2e}")
        if ctrl > 1e-5:
            print("  CAREFUL: the control does NOT reproduce the original; the "
                  "rest of the scan is not trustworthy.")
    (out / "scan.json").write_text(json.dumps(rows, indent=1))
    print(f"  saved in {out / 'scan.json'}\n")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    sc = ([float(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3
          else [1.0, 0.8, 0.6, 0.5, 0.4])
    main(sys.argv[1], sys.argv[2], sc)
