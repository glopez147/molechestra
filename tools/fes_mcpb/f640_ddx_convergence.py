"""f640_ddx_convergence.py - F610/F640: the two charge-convergence criteria
adopted by the project (2026-12-10) for the ddCOSMO discretisation, evaluated
between a base variant and a finer one of f341_pcm_esp.py.

    python3 f640_ddx_convergence.py RUN_DIR OUT_DIR BASE FINE

(1) ESP: RMS of the difference of the two ESP files (same grid) against the
    fit quality that `resp` prints for the base variant. Reported both ways:
    absolute (au) against "std err of estimate (sqrt(chipot/N))" and relative
    (sqrt(sum dV^2 / sum V^2)) against "ESP relative RMS (SQRT(chipot/ssvpot))".
(2) charges: max |dq| over the free package atoms and |d(Fe + its SG)| (united
    atoms, as f341_compare.py) between BASE and FINE, against the vacuum ->
    eps 4 shift of F341: 0.16 e per Fe and 0.29 e for Fe + SG (ANALISIS.md
    F610). The quotients are printed; no threshold is applied here (the
    criteria say "well below" / "small against", n = 1 per variant).
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
# F341 vacuum -> eps 4 shifts the criterion (2) compares against (ANALISIS F610)
SHIFT_FE, SHIFT_FE_SG = 0.16, 0.29


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def resp_fit_stats(resp_out: Path) -> dict:
    txt = resp_out.read_text()
    se = re.search(r"std err of estimate \(sqrt\(chipot/N\)\)\s+(\S+)", txt)
    rr = re.search(r"ESP relative RMS \(SQRT\(chipot/ssvpot\)\)\s+(\S+)", txt)
    if not (se and rr):
        raise SystemExit(f"{resp_out}: fit statistics not found")
    return {"std_err_au": float(se.group(1)), "rrms": float(rr.group(1))}


def esp_criterion(base_esp: np.ndarray, fine_esp: np.ndarray, fit: dict) -> dict:
    """Arrays are the MK point rows (esp, x, y, z); same grid required."""
    if base_esp.shape != fine_esp.shape or \
            np.abs(base_esp[:, 1:] - fine_esp[:, 1:]).max() > 1e-6:
        raise SystemExit("the two ESP files are not on the same grid")
    dv = fine_esp[:, 0] - base_esp[:, 0]
    rms = float(np.sqrt((dv ** 2).mean()))
    rel = float(np.sqrt((dv ** 2).sum() / (base_esp[:, 0] ** 2).sum()))
    return {"npoints": int(len(dv)), "rms_desp_au": rms,
            "max_abs_desp_au": float(np.abs(dv).max()), "rel_rms_desp": rel,
            "fit_std_err_au": fit["std_err_au"], "fit_rrms": fit["rrms"],
            "ratio_abs": rms / fit["std_err_au"],
            "ratio_rel": rel / fit["rrms"]}


def charge_criterion(cmp_base: dict, cmp_fine: dict) -> dict:
    """From f341_compare reports (per_atom, fe_plus_sg_delta vs gas)."""
    qb = {k: v[1] for k, v in cmp_base["per_atom"].items()}
    qf = {k: v[1] for k, v in cmp_fine["per_atom"].items()}
    dq = {k: qf[k] - qb[k] for k in qb}
    worst = max(dq, key=lambda k: abs(dq[k]))
    fe = {k: cmp_fine["fe"][k][1] - cmp_base["fe"][k][1]
          for k in cmp_base["fe"]}
    fsg = {k: cmp_fine["fe_plus_sg_delta"][k] - cmp_base["fe_plus_sg_delta"][k]
           for k in cmp_base["fe_plus_sg_delta"]}
    max_fe = max(abs(v) for v in fe.values())
    max_fsg = max(abs(v) for v in fsg.values())
    return {"n_free": len(dq), "max_abs_dq": abs(dq[worst]), "atom_max": worst,
            "rms_dq": float(np.sqrt(np.mean([v * v for v in dq.values()]))),
            "dq_fe": {k: round(v, 4) for k, v in fe.items()},
            "d_fe_plus_sg": {k: round(v, 4) for k, v in fsg.items()},
            "ratio_fe": max_fe / SHIFT_FE, "ratio_fe_sg": max_fsg / SHIFT_FE_SG,
            "ratio_max_atom_vs_fe_shift": abs(dq[worst]) / SHIFT_FE}


def main(run_dir: str, out_dir: str, base: str, fine: str) -> int:
    import contextlib
    import io

    pcm, cmp = _load("f341_pcm_esp"), _load("f341_compare")
    out = Path(out_dir)
    _, eb = pcm.read_mk_esp(out / base / "site.esp")
    _, ef = pcm.read_mk_esp(out / fine / "site.esp")
    fit = resp_fit_stats(out / base / "resp" / "resp2.out")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        cmp.main(run_dir, out_dir, [base, fine])
    rep = json.loads(buf.getvalue())
    print(json.dumps({"base": base, "fine": fine,
                      "esp": esp_criterion(eb, ef, fit),
                      "charges": charge_criterion(rep[base], rep[fine])},
                     indent=1))
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 5:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(*sys.argv[1:]))
