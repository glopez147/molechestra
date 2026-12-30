"""P7: NMR observables (3J(HN,HA) and N-H S2) of a system prepared by molechestra.

Subcommands:
  control  --pdb X.pdb --exp table.tsv --karplus SET   J computed on the static
           structure (tests the data parser and the phi convention: with 1UBQ
           and 'wangbax1996_xray' it gives 0.745 Hz, which is the floor: the free
           fit of A, B and C on the crystal phi recovers the Table 1 coefficients
           with a minimum rms of 0.744 over n = 63 (F164). Without 2, 73 and 74
           (the ones Wang & Bax exclude, n = 60): rms 0.708 and mean absolute
           error 0.531, which is the paper's "0.53 Hz").
  system   --dir SYSTEM --name N --j-exp T [--s2-exp T] --fit-res 1-70
           (alias: sistema) extracts N/CA/C/H with cpptraj (autoimage + CA fit)
           per replica and computes <J> and S2; prints the summary block.

Karplus: J = A cos^2(th) + B cos(th) + C, th = phi - 60 degrees (3J(HN,HA)).
  vogeli2007   A=8.754 B=-1.222 C=0.111  GB3.cco (Vogeli et al., Data in Brief
               5:99, 2015, fit with phi fluctuations of 10 degrees; the
               coefficients are in the file itself). Main set: it is the Vogeli
               2007 set cited by Lindorff-Larsen 2012 [36].
  wangbax1996  A=6.98 B=-1.38 C=1.72   Wang & Bax JACS 118:2483 (1996) Table 1, NMR/X-ray.
  wangbax1996_xray A=6.64 B=-1.43 C=1.86  same, X-ray phi (control only).
S2: S2 = 3/2 sum_ab <u_a u_b>^2 - 1/2 over fixed-length windows (Lipari-Szabo
  plateau limit; Henry & Szabo, J Chem Phys 82:4753, 1985), after fitting the
  CA of --fit-res. Windows of 2, 5, 10 ns and the whole replica: it is a
  sensitivity sweep, no tau_c is chosen.
Uncertainty: mean and SD across replicas, 95% CI with Student's t (n-1 dof).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy import stats

KARPLUS = {"vogeli2007": (8.754, -1.222, 0.111),
           "wangbax1996": (6.98, -1.38, 1.72),
           "wangbax1996_xray": (6.64, -1.43, 1.86)}
WINDOWS_NS = (2.0, 5.0, 10.0, None)


def karplus(phi_deg, kset):
    A, B, C = KARPLUS[kset]
    th = np.radians(np.asarray(phi_deg) - 60.0)
    return A * np.cos(th) ** 2 + B * np.cos(th) + C


def dihedral(p0, p1, p2, p3):
    """Dihedral in degrees (IUPAC convention), vectorised over the first axis."""
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1n = b1 / np.linalg.norm(b1, axis=-1, keepdims=True)
    v = b0 - np.sum(b0 * b1n, axis=-1, keepdims=True) * b1n
    w = b2 - np.sum(b2 * b1n, axis=-1, keepdims=True) * b1n
    x = np.sum(v * w, axis=-1)
    y = np.sum(np.cross(b1n, v) * w, axis=-1)
    return np.degrees(np.arctan2(y, x))


def read_tsv(p: Path):
    rows = [l.split("\t") for l in p.read_text(encoding="utf-8").splitlines()
             if l and not l.startswith("#")]
    head = rows[0]
    return [dict(zip(head, f)) for f in rows[1:]]


def pdb_atoms(pdb: Path):
    """[(resid, resname, atom)] in file order (first MODEL)."""
    out = []
    for l in pdb.read_text().splitlines():
        if l.startswith("ENDMDL"):
            break
        if l.startswith(("ATOM", "HETATM")):
            out.append((int(l[22:26]), l[17:20].strip(), l[12:16].strip(),
                        float(l[30:38]), float(l[38:46]), float(l[46:54])))
    return out


def phi_per_residue(at, xyz):
    """xyz: (nframes, natom, 3). Returns {resid: phi[nframes]}."""
    idx = {(r, a): i for i, (r, _, a, *_) in enumerate(at)}
    res = sorted({r for r, *_ in at})
    phis = {}
    for r in res:
        k = [(r - 1, "C"), (r, "N"), (r, "CA"), (r, "C")]
        if all(x in idx for x in k):
            i = [idx[x] for x in k]
            phis[r] = dihedral(xyz[:, i[0]], xyz[:, i[1]], xyz[:, i[2]], xyz[:, i[3]])
    return phis


def s2_windows(u, nwin):
    """u: (nframes, 3) unit vectors. Mean S2 over windows of nwin frames."""
    vals = []
    for k in range(0, u.shape[0] - nwin + 1, nwin):
        w = u[k:k + nwin]
        m = np.einsum("fa,fb->ab", w, w) / w.shape[0]
        vals.append(1.5 * np.sum(m * m) - 0.5)
    return float(np.mean(vals)) if vals else float("nan")


def ci95(x):
    x = np.asarray(x, float)
    n = len(x)
    if n < 2:
        return float(np.mean(x)), float("nan"), float("nan")
    sd = float(np.std(x, ddof=1))
    h = float(stats.t.ppf(0.975, n - 1)) * sd / math.sqrt(n)
    return float(np.mean(x)), sd, h


def fmt(x, d=3):
    m, sd, h = ci95(x)
    return f"{m:.{d}f} +- {sd:.{d}f} (SD), IC95 [{m - h:.{d}f}; {m + h:.{d}f}], n={len(x)}"


# --------------------------------------------------------------- control
def control(a):
    at = pdb_atoms(a.pdb)
    xyz = np.array([[x[3:6] for x in at]])
    phis = phi_per_residue(at, xyz)
    exp = read_tsv(a.exp)
    excluded = {int(x) for x in a.exclude.split(",") if x} if a.exclude else set()
    diff, details = [], []
    for f in exp:
        r = int(f["resid"])
        if r in phis and r not in excluded:
            d = float(karplus(phis[r][0], a.karplus)) - float(f["J_exp"])
            diff.append(d)
            details.append((abs(d), r, f["resname"], float(phis[r][0]), d))
    diff = np.array(diff)
    print(f"control {a.pdb.name} Karplus={a.karplus} excluded={sorted(excluded)}: "
          f"rms(Jcalc-Jexp) = {math.sqrt(np.mean(diff ** 2)):.3f} Hz, n={len(diff)}")
    if a.detail:
        for _, r, n, p, d in sorted(details, reverse=True)[:a.detail]:
            print(f"   {n}{r} phi {p:7.1f}  dJ {d:+.2f}")


# --------------------------------------------------------------- system
def extract(S: Path, rep: Path, fit: str):
    ncs = sorted(rep.glob("md.[0-9][0-9][0-9].nc")) or sorted(rep.glob("md.nc"))
    if not ncs:
        sys.exit(f"[nmr] {rep}: no production trajectories")
    out = rep / "rmn"
    out.mkdir(exist_ok=True)
    crd, pdb = out / "bb.crd", out / "bb_first.pdb"
    if not crd.exists() or crd.stat().st_mtime < ncs[-1].stat().st_mtime:
        inp = [f"parm {S / 'SYS.prmtop'}"] + [f"trajin {n}" for n in ncs] + [
            "autoimage", f"rms first @CA&:{fit}",
            "strip !(@N,CA,C,H)",
            f"trajout {pdb} pdb onlyframes 1",
            f"trajout {crd} crd nobox", "run", "quit"]
        (out / "bb.cpptraj").write_text("\n".join(inp) + "\n")
        r = subprocess.run(["cpptraj", "-i", str(out / "bb.cpptraj")],
                           capture_output=True, text=True)
        (out / "bb.cpptraj.log").write_text(r.stdout + r.stderr)
        if r.returncode != 0 or "Error" in r.stdout + r.stderr:
            sys.exit(f"[nmr] cpptraj failed in {rep} (see {out / 'bb.cpptraj.log'})")
    at = pdb_atoms(pdb)
    v = _read_crd(crd)
    nf = v.size // (3 * len(at))
    xyz = v[: nf * 3 * len(at)].reshape(nf, len(at), 3)
    return at, xyz, len(ncs)


def _read_crd(crd: Path):
    txt = crd.read_text().splitlines()[1:]
    # 10F8.3 format: fixed-width fields (they can run together when negative)
    vals = []
    for l in txt:
        for k in range(0, len(l), 8):
            c = l[k:k + 8].strip()
            if c:
                vals.append(float(c))
    return np.array(vals)


def dt_frame_ns(S: Path) -> float:
    md = (S / "md.in").read_text()
    dt = float(re.search(r"dt\s*=\s*([0-9.]+)", md).group(1))
    ntwx = int(re.search(r"ntwx\s*=\s*(\d+)", md).group(1))
    return dt * ntwx / 1000.0


def system(a):
    S = a.dir
    reps = sorted(p for p in S.glob("rep[0-9]*") if p.is_dir())
    dtf = dt_frame_ns(S)
    jexp = {int(f["resid"]): (f["resname"], float(f["J_exp"])) for f in read_tsv(a.j_exp)}
    sexp = ({int(f["resid"]): (f["resname"], float(f["S2_exp"]))
             for f in read_tsv(a.s2_exp)} if a.s2_exp else {})
    rmsd_j = {k: [] for k in KARPLUS if k != "wangbax1996_xray"}
    rmsd_s2 = {w: [] for w in WINDOWS_NS}
    jres = {}
    s2res = {}
    print(f"== {a.name} ({S})  replicas={len(reps)}  one frame every {dtf:.3f} ns")
    for rep in reps:
        at, xyz, ntr = extract(S, rep, a.fit_res)
        names = {r: n for r, n, *_ in at}
        for r, (rn, _) in list(jexp.items()) + list(sexp.items()):
            top = names.get(r)
            if top is None:
                continue
            if top[:2] != rn[:2]:      # HIS/HIP/HIE, GLU/GLH, ASP/ASH
                sys.exit(f"[nmr] {a.name}: residue {r} is {top} in the topology and "
                         f"{rn} in the data: different numbering, aborting")
        phis = phi_per_residue(at, xyz)
        print(f"  {rep.name}: {xyz.shape[0]} frames ({xyz.shape[0] * dtf:.1f} ns, "
              f"{ntr} segments)")
        for k in rmsd_j:
            d = [float(np.mean(karplus(phis[r], k))) - je
                 for r, (_, je) in jexp.items() if r in phis]
            rmsd_j[k].append(math.sqrt(np.mean(np.square(d))))
            if k == "vogeli2007":
                for r, (_, je) in jexp.items():
                    if r in phis:
                        jres.setdefault(r, []).append(float(np.mean(karplus(phis[r], k))))
        if sexp:
            idx = {(r, n): i for i, (r, _, n, *_) in enumerate(at)}
            for w in WINDOWS_NS:
                nwin = xyz.shape[0] if w is None else max(2, int(round(w / dtf)))
                d = []
                for r, (_, se) in sexp.items():
                    if (r, "N") in idx and (r, "H") in idx:
                        u = xyz[:, idx[(r, "H")]] - xyz[:, idx[(r, "N")]]
                        u /= np.linalg.norm(u, axis=1, keepdims=True)
                        s = s2_windows(u, nwin)
                        d.append(s - se)
                        s2res.setdefault((w, r), []).append(s)
                rmsd_s2[w].append(math.sqrt(np.mean(np.square(d))))
    nj = sum(1 for r in jexp if r in jres)
    print(f"  3J(HN,HA) RMSD (Hz), n_res={nj}:")
    for k, v in rmsd_j.items():
        print(f"    Karplus {k:12s}: {fmt(v)}")
    worst = sorted(jres, key=lambda r: -abs(np.mean(jres[r]) - jexp[r][1]))[:6]
    print("    worst residues (vogeli2007): " + ", ".join(
        f"{jexp[r][0]}{r} calc {np.mean(jres[r]):.2f}/exp {jexp[r][1]:.2f}" for r in worst))
    if sexp:
        ns = len({r for (w, r) in s2res})
        print(f"  S2 N-H RMSD, n_res={ns}:")
        for w, v in rmsd_s2.items():
            et = "whole replica" if w is None else f"window {w:g} ns"
            print(f"    {et:15s}: {fmt(v)}")
        w5 = 5.0
        worst = sorted({r for (w, r) in s2res if w == w5},
                        key=lambda r: -abs(np.mean(s2res[(w5, r)]) - sexp[r][1]))[:6]
        print("    worst residues (5 ns window): " + ", ".join(
            f"{sexp[r][0]}{r} calc {np.mean(s2res[(w5, r)]):.3f}/exp {sexp[r][1]:.3f}"
            for r in worst))
    _preparation(S)
    table = {"jres": {r: v for r, v in jres.items()},
             "s2res": {f"{w}|{r}": v for (w, r), v in s2res.items()},
             "rmsd_j": rmsd_j, "rmsd_s2": {str(w): v for w, v in rmsd_s2.items()}}
    (S / f"rmn_{a.name}.json").write_text(json.dumps(table, indent=1))


def _preparation(S: Path):
    """What molechestra left: protonation, salt, box (to look for preparation errors)."""
    st = json.loads((S / "state.json").read_text())["stages"]
    pr = st.get("protonate", {}).get("extra", {})
    tl = st.get("tleap", {}).get("extra", {})
    print(f"  preparation: pH {pr.get('ph')}, reassignments {pr.get('reassignments')}, "
          f"disulfides {pr.get('disulfides')}; box {tl.get('box_shape')} buffer "
          f"{tl.get('buffer')} A, waters {tl.get('n_waters')}, pairs "
          f"{tl.get('salt_cation')}/{tl.get('salt_anion')} {tl.get('nacl_pairs')} "
          f"({tl.get('salt_mM')} mM), ff {tl.get('protein_ff')}/{tl.get('water')}, hmr {tl.get('hmr')}")
    unusual = sorted({l[17:20] + l[22:26].strip() for l in
                    (S / "protein_amber.pdb").read_text().splitlines()
                    if l.startswith("ATOM") and l[17:20] in
                    ("HIP", "HID", "HIE", "ASH", "GLH", "LYN", "CYM", "CYX")})
    print(f"  non-standard titratable residues in protein_amber.pdb: {unusual}")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("control")
    c.add_argument("--pdb", type=Path, required=True)
    c.add_argument("--exp", type=Path, required=True)
    c.add_argument("--karplus", choices=list(KARPLUS), required=True)
    c.add_argument("--exclude", "--excluir", default="", help="comma-separated resids")
    c.add_argument("--detail", "--detalle", type=int, default=0, help="list the N worst")
    s = sp.add_parser("system", aliases=["sistema"])
    s.add_argument("--dir", type=Path, required=True)
    s.add_argument("--name", "--nombre", required=True)
    s.add_argument("--j-exp", type=Path, required=True)
    s.add_argument("--s2-exp", type=Path, default=None)
    s.add_argument("--fit-res", required=True, help="residue range for the CA fit, e.g. 1-70")
    a = ap.parse_args()
    control(a) if a.cmd == "control" else system(a)


if __name__ == "__main__":
    main()
