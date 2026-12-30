"""tools/validation/freesolv/analysis.py: the P5 summary has to fail (rc != 0)
when results of the required sets are missing (F135: 114/114 molecules with rc=1 and the
queue still reported rc=0)."""
import importlib.util
import json
from pathlib import Path

import pytest

pytest.importorskip("numpy")

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "validation" / "freesolv" / "analysis.py"


def _load():
    spec = importlib.util.spec_from_file_location("freesolv_analisis", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _base(tmp_path, ids, with_results):
    rows = ["id\tsmiles\tnombre\tgrupos\texpt\texpt_u\tfs\tfs_u"]
    for k, i in enumerate(ids):
        rows.append(f"{i}\tC\tmol{k}\t-\t{-1.0 - k}\t0.6\t{-1.2 - k}\t0.02")
    (tmp_path / "seleccion.tsv").write_text("\n".join(rows) + "\n")
    for set_name, mol_ids in with_results.items():
        for k, i in enumerate(mol_ids):
            d = tmp_path / "fe" / set_name / i
            d.mkdir(parents=True)
            (d / "dG.json").write_text(json.dumps({
                "dG_hid": -1.1 - k, "err": 0.05, "dG_mitad1": -1.1 - k, "dG_mitad2": -1.1 - k,
                "overlap_min": 0.1}))
    return tmp_path


IDS = ["mobley_1", "mobley_2", "mobley_3"]


def test_p5_without_any_result_returns_nonzero_rc_f135(tmp_path):
    a = _load()
    base = _base(tmp_path, IDS, {})
    assert a.main([str(base), "--exigir", "resp,abcg2"]) != 0
    assert (base / "RESUMEN_PARCIAL.txt").exists()


def test_p5_incomplete_results_of_a_required_set_fail_f135(tmp_path):
    a = _load()
    base = _base(tmp_path, IDS, {"resp": IDS, "abcg2": IDS[:2]})
    assert a.main([str(base), "--exigir", "resp,abcg2"]) != 0


def test_p5_complete_returns_zero_f135(tmp_path):
    a = _load()
    base = _base(tmp_path, IDS, {"resp": IDS, "abcg2": IDS})
    assert a.main([str(base), "--exigir", "resp,abcg2"]) == 0
    assert (base / "RESUMEN.txt").exists()


def test_p5_without_require_keeps_the_partial_summary_with_rc_zero_f135(tmp_path):
    # Without --exigir (run cut by the wall-time limit, resumable) the partial summary is legitimate.
    a = _load()
    base = _base(tmp_path, IDS, {"resp": IDS[:1]})
    assert a.main([str(base)]) == 0


def test_p5_requiring_an_unknown_set_is_an_error_f135(tmp_path):
    a = _load()
    base = _base(tmp_path, IDS, {"resp": IDS})
    with pytest.raises(SystemExit):
        a.main([str(base), "--exigir", "resp,nada"])


# --- F199: the P5 harvest has to compare the THREE charge levels and not throw away the MBAR
#     sigma. Before the fix analisis.py compared only resp-abcg2 and the sigma of each dG was
#     only printed as median/maximum, without entering any interval.

def _base3(tmp_path, sigma):
    """The same 3 molecules in the 3 sets, each dG with the requested MBAR sigma."""
    base = _base(tmp_path, IDS, {j: IDS for j in ("resp", "abcg2", "bcc")})
    for set_name in ("resp", "abcg2", "bcc"):
        for k, i in enumerate(IDS):
            p = base / "fe" / set_name / i / "dG.json"
            d = json.loads(p.read_text())
            d["err"] = sigma
            p.write_text(json.dumps(d))
    return base


def _fast(a):
    """The real 10000 resamples are for the run, not for the test."""
    a.NBOOT = 400
    return a


def test_p5_compares_the_three_charge_levels_paired_f199(tmp_path):
    a = _fast(_load())
    base = _base3(tmp_path, 0.05)
    assert a.main([str(base), "--exigir", "resp,abcg2,bcc"]) == 0
    txt = (base / "RESUMEN.txt").read_text()
    # The P5 question is RESP and ABCG2 *versus AM1-BCC*, not just RESP versus ABCG2.
    for ja, jb in (("resp", "bcc"), ("abcg2", "bcc"), ("resp", "abcg2")):
        assert f"{ja} - {jb}" in txt, f"the paired {ja} - {jb} is missing"
    assert "same molecules" in txt.lower() or "SAME molecules" in txt


def test_p5_the_mbar_sigma_enters_the_interval_f199(tmp_path):
    """With a large sigma the CI has to widen: if it were thrown away, nothing would change."""
    import numpy as np
    a = _fast(_load())
    x = np.array([-1.0, -2.0, -3.0, -4.0, -5.0])
    y = np.array([-1.2, -1.9, -3.4, -3.8, -5.3])
    small = a.boot_mbar(x, np.full(5, 1e-9), y, np.random.default_rng(7))["RMSE"]
    large = a.boot_mbar(x, np.full(5, 2.0), y, np.random.default_rng(7))["RMSE"]
    assert large[1] - large[0] > 2 * (small[1] - small[0])
    # With sigma ~ 0 it has to stay where the usual bootstrap is. It does NOT come out identical even
    # with the same seed: boot_mbar also draws one normal per resample, so the index stream
    # diverges. The width is compared, which is what the estimator has to preserve.
    plain = a.boot(x, y, np.random.default_rng(7))["RMSE"]
    assert abs((small[1] - small[0]) - (plain[1] - plain[0])) < 0.2 * (plain[1] - plain[0])


def test_p5_the_paired_comparison_uses_the_same_indices_in_both_sets_f199(tmp_path):
    """Two IDENTICAL sets have to give difference 0 with CI [0; 0]: if the bootstrap
    resampled each set separately, the difference would not cancel."""
    a = _fast(_load())
    base = _base3(tmp_path, 0.0)
    rows = [ln.rstrip().split("\t") for ln in open(base / "seleccion.tsv")][1:]
    mol = {f[0]: {"nombre": f[2], "expt": float(f[4]), "expt_u": float(f[5]),
                  "fs": float(f[6]), "fs_u": float(f[7]), "grupos": ""} for f in rows}
    res = {j: {i: json.loads((base / "fe" / j / i / "dG.json").read_text()) for i in IDS}
           for j in ("resp", "bcc")}
    import numpy as np
    line = a.paired(IDS, res, mol, "resp", "bcc", np.random.default_rng(3))
    assert "dRMSE +0.00 [+0.00; +0.00]" in line, line


FE_MOLECULE = ROOT / "tools" / "validation" / "freesolv" / "fe_molecule.sh"


def _bash_function(text, name):
    """Body of the bash function `name() { ... }` (one line or several, closed at col 0
    or at the end of the same line)."""
    import re
    m = re.search(rf"^{name}\(\)\s*\{{(.*?)^\}}|^{name}\(\)\s*\{{(.*?)\}};?\s*$",
                  text, re.M | re.S)
    assert m, f"cannot find the function {name}() in {FE_MOLECULE.name}"
    return m.group(1) if m.group(1) is not None else m.group(2)


def test_fe_molecule_does_not_rotate_checkpoints_on_ntfs_f163():
    # F163: on the lab server's NTFS (ntfs-3g), GROMACS 2026.3 cannot rename prod.cpt to prod_prev.cpt
    # once it has written a periodic checkpoint (mdrun > 15 min) or when there is an old .cpt:
    # rc=1 and no .gro. Measured on the lab server: -cpt 100000 gives rc=0 with .gro; -cpt -1 gives
    # rc=0 but NO .gro (and fe_molecule.sh resumes from prod.gro).
    import re
    text = FE_MOLECULE.read_text()
    body = _bash_function(text, "mdrun")
    m = re.search(r"-cpt\s+(-?\d+)", body)
    assert m, "mdrun() does not pass -cpt: the periodic 15 min checkpoint breaks on NTFS"
    assert int(m.group(1)) >= 100000, f"-cpt {m.group(1)}: an interval that is never reached is needed"

    step = _bash_function(text, "run_step")
    i_grompp = step.find("gmx grompp")
    assert i_grompp >= 0
    before = step[:i_grompp]
    rm = re.search(r"rm -f ([^\n;&|]*)", before)
    assert rm, "run_step() does not delete the old .cpt files before grompp"
    deleted = rm.group(1).split()
    for pattern in ("$1.cpt", "$1_prev.cpt", "$1_step*.cpt"):
        assert pattern in deleted, f"run_step() does not delete {pattern}"
