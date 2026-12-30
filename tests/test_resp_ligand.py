"""RESP as the default level for the ligand and the cofactor (2026-09-28).

What is pinned here:
  * the default is RESP and `--am1bcc` goes back to AM1-BCC;
  * RESP and AM1-BCC live under DIFFERENT keys in the library;
  * if Psi4 is missing, the fallback is reused/computed and nothing aborts;
  * if RESP fails, what is stored carries the key of the REAL level;
  * a ligand fit goes without restraints (no -a and no QIN).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from molechestra import resp, s06_param
from molechestra.errors import StageError


class _Args:
    def __init__(self, **kw):
        self.__dict__.update(kw)


# methanol: the same atoms as the SMILES 'CO' with which these tests store
# the library entry (since F238 they have to be the same species)
MOL2 = """@<TRIPOS>MOLECULE
LIG
 6 5 1 0 0
SMALL
bcc

@<TRIPOS>ATOM
      1 C1         0.0000    0.0000    0.0000 c3         1 LIG      -0.100000
      2 O1         1.4000    0.0000    0.0000 oh         1 LIG      -0.600000
      3 H1         1.8000    0.9000    0.0000 ho         1 LIG       0.700000
      4 H2        -0.4000    1.0000    0.0000 h1         1 LIG       0.000000
      5 H3        -0.4000   -0.5000    0.9000 h1         1 LIG       0.000000
      6 H4        -0.4000   -0.5000   -0.9000 h1         1 LIG       0.000000
@<TRIPOS>BOND
     1     1     2 1
     2     2     3 1
     3     1     4 1
     4     1     5 1
     5     1     6 1
"""


# --------------------------------------------------------------------------- #
# Levels and keys                                                              #
# --------------------------------------------------------------------------- #
def test_default_is_resp_with_semiempirical_fallback():
    assert s06_param.charge_levels(_Args(), "abcg2") == ["resp", "abcg2"]


def test_am1bcc_does_not_attempt_resp():
    assert s06_param.charge_levels(_Args(am1bcc=True), "bcc") == ["bcc"]


@pytest.mark.parametrize("geom, tok", [(None, "gaff2-resp"),
                                       ("none", "gaff2-resp"),
                                       ("full", "gaff2-resp-gfull"),
                                       ("h-only", "gaff2-resp-ghonly")])
def test_esp_geometry_is_part_of_the_key(geom, tok):
    assert s06_param.level_token(_Args(resp_geometry=geom), "gaff2",
                                 "resp") == tok


def test_fallback_keeps_the_usual_key():
    """AM1-BCC/ABCG2 entries already stored must keep working."""
    a = _Args(resp_geometry="full")
    assert s06_param.level_token(a, "gaff2", "abcg2") == "gaff2-abcg2"
    assert s06_param.level_token(a, "gaff", "bcc") == "gaff"


def test_stored_resp_is_used_even_without_psi4(monkeypatch):
    monkeypatch.setattr(s06_param, "resp_possible",
                        lambda a: pytest.fail("there was no need to ask"))
    stored = {"resp": "E-resp", "abcg2": "E-abcg2"}
    assert s06_param.find_by_levels(stored.get, ["resp", "abcg2"],
                                        _Args()) == ("E-resp", "resp")


def test_with_psi4_a_stored_fallback_is_not_enough(monkeypatch):
    """The requested default is RESP: if it can be computed, it is."""
    monkeypatch.setattr(s06_param, "resp_possible", lambda a: True)
    stored = {"abcg2": "E-abcg2"}
    assert s06_param.find_by_levels(stored.get, ["resp", "abcg2"],
                                        _Args()) == (None, None)
    assert s06_param.level_to_compute(["resp", "abcg2"], _Args()) == "resp"


def test_without_psi4_the_stored_fallback_is_reused():
    stored = {"abcg2": "E-abcg2"}
    assert s06_param.find_by_levels(stored.get, ["resp", "abcg2"],
                                        _Args()) == ("E-abcg2", "abcg2")
    assert s06_param.level_to_compute(["resp", "abcg2"], _Args()) == "abcg2"


def test_availability_is_cached_per_interpreter(monkeypatch, tmp_path):
    """Importing Psi4 is slow: a batch must not pay for it per ligand."""
    calls = []
    py = tmp_path / "python"
    py.write_text("", encoding="utf-8")

    class _R:
        returncode, stdout, stderr = 0, "1.11\n", ""

    monkeypatch.setattr(resp.subprocess, "run",
                        lambda *a, **k: (calls.append(a), _R())[1])
    resp._available.cache_clear()
    try:
        a = _Args(resp_python=str(py))
        assert resp.available(a)[0] and resp.available(a)[0]
        assert len(calls) == 1
    finally:
        resp._available.cache_clear()


# --------------------------------------------------------------------------- #
# mol2                                                                         #
# --------------------------------------------------------------------------- #
def test_rewrite_charges_touches_only_the_charge_column(tmp_path):
    f = tmp_path / "x.mol2"
    f.write_text(MOL2, encoding="utf-8")
    s06_param._rewrite_charges(f, [0.1, -0.5, 0.4, 0.0, 0.0, 0.0])
    from molechestra.modres_param import read_mol2
    atoms, bonds = read_mol2(f)
    assert [a["charge"] for a in atoms] == [0.1, -0.5, 0.4, 0.0, 0.0, 0.0]
    assert [a["type"] for a in atoms][:3] == ["c3", "oh", "ho"]
    assert atoms[1]["x"] == 1.4 and len(bonds) == 5


def test_rewrite_charges_requires_one_per_atom(tmp_path):
    f = tmp_path / "x.mol2"
    f.write_text(MOL2, encoding="utf-8")
    with pytest.raises(StageError):
        s06_param._rewrite_charges(f, [0.1, -0.1])


def test_elements_come_from_the_input_not_the_name(tmp_path):
    """'SI1' deduced from the name would be sulfur; the PDB column says Si."""
    pdb = tmp_path / "lig.pdb"
    pdb.write_text(
        "HETATM    1 SI1  LIG A   1       0.000   0.000   0.000  1.00  0.00"
        "          Si\n"
        "HETATM    2 CL1  LIG A   1       1.000   0.000   0.000  1.00  0.00"
        "          Cl\n", encoding="utf-8")
    el = s06_param._elements(pdb, "pdb")
    assert el == {"SI1": "Si", "CL1": "Cl"}
    assert resp._element({"name": "SI1", "element": el["SI1"]}) == "Si"

    mol2 = tmp_path / "cof.mol2"
    mol2.write_text(MOL2.replace(" c3 ", " C.3").replace(" oh ", " O  ")
                    .replace(" ho ", " H  "), encoding="utf-8")
    el_mol2 = s06_param._elements(mol2, "mol2")
    assert {k: el_mol2[k] for k in ("C1", "O1", "H1")} == {"C1": "C",
                                                           "O1": "O",
                                                           "H1": "H"}


# --------------------------------------------------------------------------- #
# _run_antechamber: the fallback is real                                       #
# --------------------------------------------------------------------------- #
def _ctx(tmp_path, **kw):
    from molechestra.context import Ctx
    from molechestra.paths import Paths
    from molechestra.state import State
    work = tmp_path / "work"
    work.mkdir(parents=True, exist_ok=True)
    return Ctx(args=_Args(**kw), paths=Paths(work), state=State(work),
               work=work)


def _fake_run_script(calls):
    def run(script, *, stage, work, name, amber, tag):
        calls.append(name)
        w = Path(work)
        if name.startswith("antechamber"):
            (w / "LIG.mol2").write_text(MOL2, encoding="utf-8")
        elif name.startswith("parmchk2"):
            (w / "LIG.frcmod").write_text("remark\n", encoding="utf-8")
        elif name.startswith("saveoff"):
            (w / "LIG.lib").write_text("!!index\n", encoding="utf-8")
    return run


def _run(ctx, resp_on):
    p = ctx.paths
    ref = ctx.work / "lig_ref.pdb"
    ref.write_text("", encoding="utf-8")
    return s06_param._run_antechamber(
        ctx, ref=ref, out_mol2=p.lig_mol2, out_frcmod=p.lig_frcmod,
        out_lib=p.lig_lib, resname="LIG", charge=0, gaff="gaff2",
        charge_model="abcg2", tag="ligand LIG", resp=resp_on)


def test_if_resp_fails_the_fallback_charges_remain(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(s06_param, "run_script", _fake_run_script(calls))

    def _fail(*a, **k):
        raise StageError("[resp] the SCF did not converge")

    monkeypatch.setattr(s06_param, "_apply_resp", _fail)
    ctx = _ctx(tmp_path)
    level, meta = _run(ctx, True)
    assert (level, meta) == ("abcg2", None)
    # and the rest of the recipe went on: frcmod and lib exist
    assert ctx.paths.lig_lib.exists() and ctx.paths.lig_frcmod.exists()


def test_resp_overwrites_the_charges_before_parmchk2_and_saveoff(tmp_path,
                                                             monkeypatch):
    calls = []
    monkeypatch.setattr(s06_param, "run_script", _fake_run_script(calls))

    def _resp_ok(ctx, *, unit, mol2, **k):
        calls.append("RESP")
        s06_param._rewrite_charges(mol2, [0.2, -0.7, 0.5, 0.0, 0.0, 0.0])
        return {"resp_metodo": "hf", "resp_base": "6-31G*"}

    monkeypatch.setattr(s06_param, "_apply_resp", _resp_ok)
    ctx = _ctx(tmp_path)
    level, meta = _run(ctx, True)
    assert level == "resp" and meta["resp_base"] == "6-31G*"
    assert calls == ["antechamber_LIG", "RESP", "parmchk2_LIG",
                        "saveoff_LIG"]


def test_with_am1bcc_resp_is_not_called(tmp_path, monkeypatch):
    monkeypatch.setattr(s06_param, "run_script", _fake_run_script([]))
    monkeypatch.setattr(s06_param, "_apply_resp",
                        lambda *a, **k: pytest.fail("--am1bcc was requested"))
    assert _run(_ctx(tmp_path), False) == ("abcg2", None)


# --------------------------------------------------------------------------- #
# Full stage: library with one key per level                                 #
# --------------------------------------------------------------------------- #
def _param_ctx(tmp_path, lib=None, **kw):
    ctx = _ctx(tmp_path, resname="LIG", ref_pdb=None, charge=None,
               smiles="CO", no_param_cache=False, refresh_params=False,
               params_dir=str(lib or tmp_path / "lib"), system_name="SYS",
               no_cofactor=True, cofactor_resname=None, **kw)
    (ctx.work / "lig_ref.pdb").write_text("HETATM    1  C1  LIG A 901\n",
                                          encoding="utf-8")
    (ctx.work / "cof_chains.json").write_text("[]", encoding="utf-8")
    ctx.state.set_meta(ligand_formal_charge=0, ligand_smiles="CO")
    return ctx


def _fake_antechamber(returned_level, calls):
    def fake(ctx_, *, out_mol2, out_frcmod, out_lib, charge_model, resp,
             **kw):
        calls.append(resp)
        out_mol2.write_text(MOL2, encoding="utf-8")
        out_frcmod.write_text("remark\n", encoding="utf-8")
        out_lib.write_text("!!index\n", encoding="utf-8")
        n = returned_level if resp else charge_model
        meta = ({"resp_metodo": "hf", "resp_base": "6-31G*",
                 "resp_qm": {"n_puntos": 1234, "geometria": "none"}}
                if n == "resp" else None)
        return n, meta
    return fake


def test_ligand_is_computed_with_resp_and_reused_the_second_time(
        tmp_path, monkeypatch):
    pytest.importorskip("rdkit")
    monkeypatch.setattr(s06_param, "resp_possible", lambda a: True)
    monkeypatch.setattr(s06_param, "_param_modres", lambda ctx: None)
    calls = []
    monkeypatch.setattr(s06_param, "_run_antechamber",
                        _fake_antechamber("resp", calls))
    ctx = _param_ctx(tmp_path)
    s06_param.param(ctx)
    meta = ctx.state.data["meta"]
    assert calls == [True]
    assert meta["ligand_charge_model"] == "resp"
    assert meta["param_key"].endswith("-gaff2-resp")
    assert ctx.state.data["stages"]["param"]["extra"]["resp_qm"][
        "n_puntos"] == 1234

    # second run in another work dir: it comes from the library, nothing computed
    monkeypatch.setattr(s06_param, "_run_antechamber",
                        lambda *a, **k: pytest.fail("it was stored"))
    ctx2 = _param_ctx(tmp_path / "other", lib=tmp_path / "lib")
    s06_param.param(ctx2)
    assert ctx2.state.data["meta"]["param_reused"] is True
    assert ctx2.state.data["meta"]["ligand_charge_model"] == "resp"


def test_if_resp_fails_it_is_stored_under_the_fallback_key(tmp_path,
                                                              monkeypatch):
    """Otherwise the next run would believe it has RESP when it does not."""
    pytest.importorskip("rdkit")
    monkeypatch.setattr(s06_param, "resp_possible", lambda a: True)
    monkeypatch.setattr(s06_param, "_param_modres", lambda ctx: None)
    monkeypatch.setattr(s06_param, "_run_antechamber",
                        _fake_antechamber("abcg2", []))
    ctx = _param_ctx(tmp_path)
    s06_param.param(ctx)
    meta = ctx.state.data["meta"]
    assert meta["ligand_charge_model"] == "abcg2"
    assert meta["param_key"].endswith("-gaff2-abcg2")


def test_am1bcc_uses_and_stores_the_semiempirical_key(tmp_path, monkeypatch):
    pytest.importorskip("rdkit")
    monkeypatch.setattr(s06_param, "resp_possible",
                        lambda a: pytest.fail("--am1bcc does not ask for Psi4"))
    monkeypatch.setattr(s06_param, "_param_modres", lambda ctx: None)
    calls = []
    monkeypatch.setattr(s06_param, "_run_antechamber",
                        _fake_antechamber("resp", calls))
    ctx = _param_ctx(tmp_path, am1bcc=True)
    s06_param.param(ctx)
    assert calls == [False]
    assert ctx.state.data["meta"]["param_key"].endswith("-gaff2-abcg2")


# --------------------------------------------------------------------------- #
# resp.charges without restraints                                              #
# --------------------------------------------------------------------------- #
def test_a_ligand_is_fitted_without_restraints(tmp_path, monkeypatch):
    """No caps and no fixed backbone: neither -a nor QIN, and stage 1 without -q."""
    from molechestra import shell

    ctx = _ctx(tmp_path)
    w = ctx.work
    (w / "LIG.mol2").write_text(MOL2, encoding="utf-8")
    monkeypatch.setattr(resp, "interpreter", lambda a: Path("python-qm"))

    class _R:
        returncode, stdout, stderr = 0, "", ""

    def fake_sub(cmd, **k):
        job = json.loads(Path(cmd[-1]).read_text(encoding="utf-8"))
        pre = job["prefijo"]
        assert [x[0] for x in job["atomos"]] == ["C", "O", "H"]
        Path(pre + ".esp").write_text("x\n", encoding="utf-8")
        Path(pre + "_qm.json").write_text(json.dumps(
            {"n_puntos": 10, "segundos": {"total": 1.0}}), encoding="utf-8")
        return _R()

    scripts = []

    def fake_run_script(script, *, work, name, **k):
        scripts.append(script)
        if name.startswith("resp_"):
            (Path(work) / "LIG.qout2").write_text(
                "  0.100000 -0.600000  0.500000\n", encoding="utf-8")

    monkeypatch.setattr(resp.subprocess, "run", fake_sub)
    monkeypatch.setattr(shell, "run_script", fake_run_script)
    atoms = [{"name": "C1", "element": "C", "x": 0, "y": 0, "z": 0},
              {"name": "O1", "element": "O", "x": 1.4, "y": 0, "z": 0},
              {"name": "H1", "element": "H", "x": 1.8, "y": .9, "z": 0}]
    q, meta = resp.charges(ctx, "LIG", atoms, 0, set(), {}, "gaff2",
                          w / "LIG.mol2")
    assert q == {"C1": 0.1, "O1": -0.6, "H1": 0.5}
    script = scripts[-1]
    assert " -a " not in script and "QIN" not in script
    first = next(l for l in script.splitlines() if "respin1 -o" in l)
    assert " -q " not in first
    assert not (w / "LIG_resp.add").exists()
    assert meta["resp_fijas"] == [] and meta["resp_grupos"] == []


# --------------------------------------------------------------------------- #
# Methods                                                                      #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("spanish", [True, False])
def test_ligand_resp_methods(spanish):
    from molechestra.methods import CITATIONS, _ligand_resp_paragraph, _resp_citations
    t = _ligand_resp_paragraph("gaff2", {"metodo": "hf", "base": "6-31G*",
                                        "n_puntos": 4321}, True, spanish)
    assert "RESP" in t and "HF/6-31G*" in t and "Psi4" in t and "4321" in t
    assert ("cofactor" in t)
    assert all(k in CITATIONS for k in _resp_citations())
