"""Tests for modified amino acids (modres.py + modres_param.py).

What is protected:
  * that a modified residue of the chain is NEVER silently dropped (the
    original defect: the LLP of a transaminase disappeared and left a gap in
    the chain, right in the active site);
  * the policy of each family: MSE -> MET, phosphorylated ones with the
    AmberTools library, artefacts reverted, the rest parameterised;
  * that an INCOMPLETE residue or one without chemistry aborts with the options;
  * that the parmchk2 frcmod does NOT override ff14SB terms (without the filter,
    the peptide bond of the WHOLE protein became C-N 317 kcal/mol 1.397 A);
  * that the default LLP protonation state is the one seen by neutrons in
    aspartate aminotransferase (Dajnowicz 2017): -2;
  * that caps are typed like the real CA of the neighbour (CX), which is what
    broke the MIO of 3CZO.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import pytest

from molechestra import modres, pdbio
from molechestra.errors import StageError

FIX = Path(__file__).parent / "fixtures"


def _at(record, name, resname, chain, resseq, x, y=0.0, z=0.0, el=""):
    return pdbio.Atom(record, 0, name, resname, chain, resseq, x, y, z,
                      el or name[:1])


def _chain_with(resname="LLP", extra=()):
    """ALA 1 - <resname> 2 - ALA 3 with real peptide bonds (1.33 A)."""
    ats = [_at("ATOM", "N", "ALA", "A", 1, 0.0), _at("ATOM", "CA", "ALA", "A", 1, 1.4),
           _at("ATOM", "C", "ALA", "A", 1, 2.5),
           _at("HETATM", "N", resname, "A", 2, 3.83), _at("HETATM", "CA", resname, "A", 2, 5.2),
           _at("HETATM", "C", resname, "A", 2, 6.4)]
    ats += [_at("HETATM", n, resname, "A", 2, 5.2, 1.5 + i) for i, n in enumerate(extra)]
    ats += [_at("ATOM", "N", "ALA", "A", 3, 7.73), _at("ATOM", "CA", "ALA", "A", 3, 9.1),
            _at("ATOM", "C", "ALA", "A", 3, 10.2)]
    return ats


def _args(**kw):
    base = {"modres_revert": None, "modres_keep": None, "modres_variant": None,
                "mse": None}
    base.update(kw)
    return SimpleNamespace(**base)


# --------------------------------------------------------------------------- #
# Detection                                                                    #
# --------------------------------------------------------------------------- #
def test_detects_modified_residue_by_geometry_even_if_not_in_catalogue():
    h = modres.detect(_chain_with("XYZ"))
    assert [x.code for x in h] == ["XYZ"]
    assert "peptide bond" in h[0].reason


def test_detects_by_catalogue_and_does_not_confuse_free_ligands():
    ats = _chain_with("LLP")
    ats.append(_at("HETATM", "C1", "LIG", "A", 900, 40.0))   # distant ligand
    ats.append(_at("HETATM", "O", "HOH", "A", 901, 3.8))     # adjacent water
    assert [x.code for x in modres.detect(ats)] == ["LLP"]


def test_excludes_the_requested_cofactor():
    assert modres.detect(_chain_with("FAD"), exclude={"FAD"}) == []


def test_ccd_hip_without_phosphorus_is_not_phosphohistidine():
    """F41: without P it is not phospho-His, but it CANNOT be dropped either: it
    is in the chain. It goes in as standard HIS ('protonate' decides the state)."""
    ats = _chain_with("HIP", extra=("CB",))    # without P
    h = modres.detect(ats)
    assert [(x.code, x.reason) for x in h] == [("HIS", "estandar")]
    assert all(a.resname == "HIS" for a in h[0].atoms)
    plan = modres.plan(h, _args())[0]
    assert plan["policy"] == "estandar"
    out = modres.apply(h[0], plan)
    assert {a.record for a in out} == {"ATOM"}
    assert {a.resname for a in out} == {"HIS"}


def test_free_hip_without_phosphorus_is_not_touched():
    """A HIP without P that is NOT in the chain is not a chain residue."""
    ats = [_at("HETATM", "N", "HIP", "A", 50, 40.0),
           _at("HETATM", "CA", "HIP", "A", 50, 41.4)]
    assert modres.detect(ats) == []


# --------------------------------------------------------------------------- #
# Plan / policies                                                              #
# --------------------------------------------------------------------------- #
def _plan(code, extra=(), **kw):
    h = modres.detect(_chain_with(code, extra))
    return modres.plan(h, _args(**kw)), h


def test_mse_is_converted_to_met_by_default():
    plans, h = _plan("MSE", extra=("CB", "CG", "SE", "CE"))
    assert plans[0]["policy"] == "convertir"
    out = modres.apply(h[0], plans[0])
    assert {a.resname for a in out} == {"MET"}
    assert "SD" in {a.name for a in out} and "SE" not in {a.name for a in out}
    assert all(a.record == "ATOM" for a in out)


def test_mse_keep_uses_the_modaa_library():
    plans, _ = _plan("MSE", extra=("CB", "CG", "SE", "CE"), mse="keep")
    assert plans[0]["policy"] == "amber"
    assert modres.leaprcs(plans, "ff14SB") == ["leaprc.protein.ff14SB_modAA"]
    assert modres.leaprcs(plans, "ff19SB") == ["leaprc.protein.ff19SB_modAA"]


def test_phosphoserine_uses_phosaa_and_charge_minus_2():
    plans, _ = _plan("SEP", extra=("CB", "OG", "P", "O1P", "O2P", "O3P"))
    p = plans[0]
    assert (p["policy"], p["unit"], p["carga"]) == ("amber", "SEP", -2)
    assert modres.leaprcs(plans, "ff14SB") == ["leaprc.phosaa14SB"]
    assert modres.leaprcs(plans, "ff19SB") == ["leaprc.phosaa19SB"]


def test_ccd_phosphohistidine_gets_an_amber_unit_name():
    """CCD 'HIP' is phospho-His: it must reach pdb2pqr as H2E/H2D,
    never as HIP (which pdb2pqr and AMBER read as protonated His)."""
    ats = _chain_with("HIP")
    ats += [_at("HETATM", "ND1", "HIP", "A", 2, 5.0, 2.0),
            _at("HETATM", "NE2", "HIP", "A", 2, 5.0, 4.0),
            _at("HETATM", "P", "HIP", "A", 2, 5.0, 5.5, el="P")]
    h = modres.detect(ats)
    plans = modres.plan(h, _args())
    assert plans[0]["unit"] == "H2E"
    assert {a.resname for a in modres.apply(h[0], plans[0])} == {"H2E"}


def test_artefact_is_reverted_by_default_and_keep_preserves_it(monkeypatch):
    plans, h = _plan("CME", extra=("CB", "SG", "SD", "CE", "CZ", "OH"))
    assert plans[0]["policy"] == "revertir"
    out = modres.apply(h[0], plans[0])
    assert {a.resname for a in out} == {"CYS"}
    assert {a.name for a in out} <= set(modres.PARENT_HEAVY["CYS"])
    from molechestra import ccd
    monkeypatch.setattr(ccd, "component_bonds", lambda cif, comp: [
        {"a1": "N", "a2": "CA", "order": 1}, {"a1": "CA", "a2": "CB", "order": 1},
        {"a1": "CA", "a2": "C", "order": 1}])
    h2 = modres.detect(_chain_with("CME", extra=("CB",)))
    plans2 = modres.plan(h2, _args(modres_keep="CME"), cif=Path("x.cif"))
    assert plans2[0]["policy"] == "parametrizar"


def test_explicit_per_residue_revert():
    plans, _ = _plan("LLP", modres_revert="A:2")
    assert plans[0]["policy"] == "revertir" and plans[0]["unit"] == "LYS"


def test_selenocysteine_aborts_with_options():
    with pytest.raises(StageError, match="SEC"):
        _plan("SEC", extra=("CB", "SE"))


def test_parameterising_without_chemistry_aborts_asking_for_the_mmcif():
    with pytest.raises(StageError, match="_chem_comp_bond"):
        _plan("LLP")        # no cif -> no bonds


def test_incomplete_residue_aborts(monkeypatch):
    """The FGL of 1AUK comes with only N/CA/C/O: it cannot be parameterised."""
    from molechestra import ccd
    monkeypatch.setattr(ccd, "component_bonds", lambda cif, comp: [
        {"a1": "N", "a2": "CA", "order": 1}, {"a1": "CA", "a2": "CB", "order": 1},
        {"a1": "CB", "a2": "OG1", "order": 2}])
    h = modres.detect(_chain_with("FGL"))
    with pytest.raises(StageError, match="INCOMPLETE.*CB"):
        modres.plan(h, _args(), cif=Path("x.cif"))


def test_unknown_variant_is_rejected_when_parsing():
    with pytest.raises(StageError, match="tipo-I"):
        modres.parse_variants("LLP=inventada")
    assert modres.parse_variants("LLP=tipo-II") == {"LLP": "tipo-II"}


def test_parse_list_mixes_codes_residues_and_all():
    codes, res = modres.parse_list("CME, A:112, B:12A, all")
    assert codes == {"CME", "*"}
    assert res == {("A", 112, ""), ("B", 12, "A")}


# --------------------------------------------------------------------------- #
# Catalogue and literature                                                     #
# --------------------------------------------------------------------------- #
def test_llp_default_is_the_neutron_tipo_I():
    e = modres.lookup("LLP")
    v = e.variant()
    assert v.name == "tipo-I" and v.charge == -2
    changes = {a: (nh, q) for a, nh, q in v.changes}
    assert changes["N1"] == (1, 1)       # N1 protonated (Asp on N1)
    assert changes["NZ"] == (0, 0)       # NEUTRAL Schiff base
    assert changes["O3"] == (0, -1)      # O3' phenolate
    assert v.citation == "dajnowicz2017"


def test_all_catalogue_citations_exist():
    for e in modres.CATALOGUE:
        if e.citation:
            assert e.citation in modres.CITATIONS, e.code
        for v in e.variants:
            if v.citation:
                assert v.citation in modres.CITATIONS, (e.code, v.name)


def test_unique_codes_and_valid_policies():
    codes = [e.code for e in modres.CATALOGUE]
    assert len(codes) == len(set(codes))
    for e in modres.CATALOGUE:
        assert e.policy in ("amber", "convertir", "revertir",
                              "parametrizar", "manual")
        if e.policy == "amber":
            assert e.library in ("phosaa", "modaa", "xfp", "nativo")


def test_protein_resnames_include_amber_variants():
    for r in ("LLP", "SEP", "S1P", "H2E", "MDO", "CRO"):
        assert r in modres.PROTEIN_RESNAMES


def test_changing_state_renames_the_y1p_oxygen():
    ats = [_at("ATOM", n, "PTR", "A", 5, 0) for n in ("N", "OH", "P")]
    modres.change_state(ats, "Y1P")
    assert [a.name for a in ats] == ["N", "OG", "P"]
    modres.change_state(ats, "PTR")
    assert [a.name for a in ats] == ["N", "OH", "P"]


# --------------------------------------------------------------------------- #
# frcmod filter (the most expensive risk)                                      #
# --------------------------------------------------------------------------- #
FRCMOD = """Remark line goes here
MASS
N  14.010        0.530               same as n
c3 12.010        0.878

BOND
C -N   317.46   1.397       same as  c- n, penalty score=  0.0
CX-c3  228.89   1.535       same as c3-c3, penalty score=  0.0
c3-c3  228.89   1.535

ANGLE
C -CX-N    65.390     111.940   same as c -c3-n , penalty score=  0.0
N -CX-c3   64.950     112.780   same as c3-c3-n , penalty score=  0.0

DIHE
X -CX-N -X    4    0.000   180.000   2.000
ca-ca-ce-n2   1    0.820       180.000           1.000      same as X -c2-ca-X , penalty score=551.0

IMPROPER

NONBON
"""


def test_frcmod_filter_drops_pure_ff14sb_terms():
    text, st = modres_param_mod().filter_frcmod(FRCMOD)
    assert "C -N   317.46" not in text          # the peptide bond, safe
    assert "C -CX-N" not in text
    assert "X -CX-N -X" not in text
    assert "N  14.010" not in text
    assert "CX-c3" in text and "N -CX-c3" in text and "c3-c3" in text
    assert st["descartados"] == 4
    assert st["penalidades"] and st["penalidades"][0][1] == 551.0


def modres_param_mod():
    from molechestra import modres_param
    return modres_param


def test_lib_charges_reads_one_unit(tmp_path):
    lib = tmp_path / "x.lib"
    lib.write_text('!!index array str\n "LYS"\n'
                   '!entry.LYS.unit.atoms table  str name  str type  int typex'
                   '  int resx  int flags  int seq  int elmnt  dbl chg\n'
                   ' "N" "N" 0 1 131072 1 7 -0.3479\n'
                   ' "H" "H" 0 1 131072 2 1 0.2747\n'
                   '!entry.LYS.unit.atomspertinfo table\n')
    assert modres_param_mod().lib_charges(lib, "LYS") == {"N": -0.3479,
                                                          "H": 0.2747}


def test_caps_typed_as_the_real_neighbour_ca():
    mp = modres_param_mod()
    assert mp.CAP_TYPE["CAY"] == "CX" and mp.CAP_TYPE["CAT"] == "CX"


# --------------------------------------------------------------------------- #
# Building the real LLP of 7XG6 (needs RDKit)                                  #
# --------------------------------------------------------------------------- #
@pytest.fixture
def llp_real():
    pytest.importorskip("rdkit")
    ats = list(pdbio.iter_atoms(FIX / "llp_7xg6.pdb"))
    bonds = json.loads((FIX / "llp_bonds.json").read_text())
    return ats, bonds


@pytest.mark.parametrize("variant,charge", [("tipo-I", -2), ("tipo-II", -2),
                                            ("cetoenamina", -1),
                                            ("reglas", -2)])
def test_llp_7xg6_charge_per_variant(llp_real, variant, charge):
    mp = modres_param_mod()
    ats, bonds = llp_real
    res, prev, nxt = mp.neighbours_of(ats, ("A", 180, ""))
    v = modres.lookup("LLP").variant(variant)
    c = mp.build(res, prev, nxt, bonds, head="N", tail="C", variant=v,
                     label="LLP A:180")
    assert c.charge == charge
    names = [h["name"] for h in c.hydrogens]
    assert len(names) == len(set(names))                 # unique H
    assert "H" in names and "HA" in names
    # the ACE cap comes from the real previous residue, not invented
    cay = next(p for p in c.heavy if p["name"] == "CAY")
    ca_prev = next(a for a in prev if a.name == "CA")
    assert (cay["x"], cay["y"], cay["z"]) == (ca_prev.x, ca_prev.y, ca_prev.z)


def test_llp_at_the_chain_end_aborts(llp_real):
    mp = modres_param_mod()
    ats, bonds = llp_real
    res, _prev, nxt = mp.neighbours_of(ats, ("A", 180, ""))
    with pytest.raises(StageError, match="N end"):
        mp.build(res, None, nxt, bonds, head="N", tail="C",
                     variant=None, label="LLP")


def test_library_key_carries_the_recipe_version(llp_real):
    mp = modres_param_mod()
    ats, bonds = llp_real
    res, prev, nxt = mp.neighbours_of(ats, ("A", 180, ""))
    c = mp.build(res, prev, nxt, bonds, head="N", tail="C",
                     variant=modres.lookup("LLP").variant(), label="LLP")
    k = mp.library_key("LLP", "tipo-I", c.charge, "gaff2-abcg2", "ff14SB",
                            c)
    assert k.startswith("LLP-tipo-I-qm2-") and k.endswith(f"-r{mp.RECIPE}")


# --------------------------------------------------------------------------- #
# Residues that ship parameterised with the package                            #
# --------------------------------------------------------------------------- #
def test_published_index_is_consistent():
    """Every entry must say WHAT it was parameterised with: without that,
    publishing parameters we computed would be opaque."""
    mp = modres_param_mod()
    for r in mp.published():
        for field in ("key", "unidad", "carga", "ff", "charge_model",
                      "protein_ff", "sqm", "parametrizado_por"):
            assert field in r, (r.get("key"), field)
        assert r["parametrizado_por"] == "mdprep"
        assert r["key"].endswith(f"-r{mp.RECIPE}"), (
            f"{r['key']} is from an old recipe: it should not be published")
        level = mp.level_of(r)
        assert level in mp.LEVELS, (r["key"], level)
        if level == "resp":
            # on the RESP path the sqm charges are DISCARDED: the geometry
            # that matters is the ESP one and it goes in the 'qm' block
            assert r["sqm"] is None, r["key"]
            qm = r.get("qm") or {}
            for field in ("nivel_teoria", "ajuste", "geometria", "grilla"):
                assert qm.get(field), (r["key"], field)
            # `esqueleto_fijado` may legitimately be EMPTY: MIO (MDO) is
            # cyclised Ala-Ser-Gly, its ring IS the three-residue backbone and
            # it has no standard N-CA-C-O to match to ff14SB.
            assert "esqueleto_fijado" in qm, r["key"]
            assert "HF/6-31G" in qm["nivel_teoria"]
        else:
            assert r["sqm"] in ("opt", "sp"), r["key"]


def test_two_levels_of_the_same_residue_do_not_coexist_in_published():
    """If they coexisted, `param` would always pick the higher one and the lower
    one would only serve to confuse whoever looks at the folder."""
    mp = modres_param_mod()
    outranked = mp.superseded(mp.published())
    assert not outranked, [(v["key"], m["key"]) for v, m in outranked]


def test_retired_entries_say_how_to_recover_them():
    mp = modres_param_mod()
    keys = {r["key"] for r in mp.published()}
    for b in mp.retired():
        assert b["key"] not in keys, b["key"]
        assert b.get("reemplazada_por") in keys, b["key"]
        assert "--modres-charges" in (b.get("como_recuperarla") or "")
        assert b.get("nivel") and b["nivel"] != "None"


def test_published_entries_carry_their_three_files():
    mp = modres_param_mod()
    base = mp.published_dir()
    for r in mp.published():
        for relpath in r["files"].values():
            f = base / relpath
            assert f.exists() and f.stat().st_size, f


def test_package_is_preferred_over_the_local_library(tmp_path,
                                                          monkeypatch):
    mp = modres_param_mod()
    pub, loc = tmp_path / "pub", tmp_path / "loc"
    for d, marker in ((pub / "K", "paquete"), (loc / "K", "local")):
        d.mkdir(parents=True)
        for suf in (".mol2", ".frcmod", ".lib"):
            (d / f"U{suf}").write_text(marker)
    monkeypatch.setattr(mp, "published_dir", lambda: pub)
    monkeypatch.setattr(mp, "_residues_dir", lambda a: loc)
    args = SimpleNamespace(no_param_cache=False, params_dir=None)
    folder, origin = mp.find_stored("K", "U", args)
    assert origin == "paquete" and folder == pub / "K"


def test_without_cache_not_even_the_package_is_used(tmp_path, monkeypatch):
    mp = modres_param_mod()
    pub = tmp_path / "pub" / "K"
    pub.mkdir(parents=True)
    for suf in (".mol2", ".frcmod", ".lib"):
        (pub / f"U{suf}").write_text("x")
    monkeypatch.setattr(mp, "published_dir", lambda: tmp_path / "pub")
    args = SimpleNamespace(no_param_cache=True, params_dir=None)
    assert mp.find_stored("K", "U", args) == (None, None)


def test_publish_builds_the_index(tmp_path, monkeypatch):
    import json
    mp = modres_param_mod()
    loc, pub = tmp_path / "loc", tmp_path / "pub"
    d = loc / "LLP-tipo-I-qm2-gaff2-abcg2-ff14sb-abc-r3"
    d.mkdir(parents=True)
    for suf in (".mol2", ".frcmod", ".lib"):
        (d / f"LLP{suf}").write_text("x")
    (d / "meta.json").write_text(json.dumps({
        "unidad": "LLP", "codigo": "HIS", "variante": "tipo-I", "carga": -2,
        "ff": "gaff2", "charge_model": "abcg2", "protein_ff": "ff14SB",
        "sqm_optimizado": False, "correccion_carga": -0.06}))
    monkeypatch.setattr(mp, "published_dir", lambda: pub)
    monkeypatch.setattr(mp, "_residues_dir", lambda a: loc)
    published = mp.publish(SimpleNamespace(no_param_cache=False,
                                         params_dir=None))
    assert published == [d.name]
    idx = json.loads((pub / "index.json").read_text())["residues"]
    assert len(idx) == 1
    e = idx[0]
    assert e["sqm"] == "sp" and e["parametrizado_por"] == "mdprep"
    # the LLP has a better published set and the index must say so
    assert "Chen" in e["mejor_publicado"]


def test_publishing_a_nonexistent_key_aborts(tmp_path, monkeypatch):
    mp = modres_param_mod()
    loc = tmp_path / "loc"
    loc.mkdir()
    monkeypatch.setattr(mp, "_residues_dir", lambda a: loc)
    with pytest.raises(StageError, match="not in the local library"):
        mp.publish(SimpleNamespace(no_param_cache=False, params_dir=None),
                    ["no-existe"])


# --------------------------------------------------------------------------- #
# F46/F47: what cost 26 h of GPU on the 3ZDN modes                             #
# --------------------------------------------------------------------------- #
def test_validate_rejects_an_impossible_covalent_bond():
    """The 32-39 chain gap of 3ZDN joined by tleap gives a 12.8 A 'peptide
    bond'. tleap warns, but in an unattended run nobody reads the warning:
    'validate' must ABORT."""
    from molechestra import s10_validate as v
    assert v.MAX_BOND == 2.5          # the S-S of a disulfide is ~2.05


def test_stretched_bonds_without_parmed_does_not_break(tmp_path, monkeypatch):
    """If parmed is missing, the check is skipped instead of killing the run; and
    it returns None ("not checked"), not [] ("none"): F104."""
    import builtins

    from molechestra import s10_validate as v
    real = builtins.__import__

    def without_parmed(name, *a, **k):
        if name == "parmed":
            raise ImportError("no parmed")
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", without_parmed)
    assert v._stretched_bonds(tmp_path / "x.prmtop",
                                tmp_path / "x.inpcrd") is None


def test_inherit_args_fills_what_is_missing_and_respects_the_command_line():
    """The root cause: on re-entry with --from placepose, --on-gaps silently
    went back to the default."""
    from molechestra.pipeline import inherit_args

    class _S:
        data: ClassVar[dict] = {"stages": {"tleap": {"args": {"on_gaps": "ter",
                                              "protein_ff": "ff19SB",
                                              "water": None}}}}

    class _Ctx:
        state = _S()
        args = SimpleNamespace(on_gaps=None, protein_ff="ff14SB", water=None)

    ctx = _Ctx()
    inherit_args(ctx, ["tleap"])
    assert ctx.args.on_gaps == "ter"        # recovered
    assert ctx.args.protein_ff == "ff14SB"  # the command line wins
    assert ctx.args.water is None           # nothing was stored


def test_inherit_args_a_false_boolean_is_not_turned_on():
    """In state.json a false flag is stored as the STRING 'False', and
    bool('False') is True: that is why it is compared against the string."""
    from molechestra.pipeline import inherit_args

    class _S:
        data: ClassVar[dict] = {"stages": {"tleap": {"args": {"hmr": "False"}}}}

    class _Ctx:
        state = _S()
        args = SimpleNamespace(hmr=False)

    ctx = _Ctx()
    inherit_args(ctx, ["tleap"])
    assert ctx.args.hmr is False


def test_inherit_args_recovers_a_true_boolean():
    """A store_true is False when NOT passed, which is the same as None for
    the rest: if the system already ran with --hmr, it must be recovered or the
    prmtop comes out without repartitioning and the MD runs at dt=0.002 silently."""
    from molechestra.pipeline import inherit_args

    class _S:
        data: ClassVar[dict] = {"stages": {"tleap": {"args": {"hmr": "True"}},
                           "md-inputs": {"args": {"hmr": True}}}}

    class _Ctx:
        state = _S()
        args = SimpleNamespace(hmr=False)

    ctx = _Ctx()
    inherit_args(ctx, ["tleap", "md-inputs"])
    assert ctx.args.hmr is True


def test_inherit_args_returns_types_not_strings():
    """state.json stores everything with str(): if returned as is, a string
    goes where the code expects a number. With --replicas="3", md-inputs
    died at `len(seeds) < replicas`."""
    from molechestra.pipeline import inherit_args

    class _S:
        data: ClassVar[dict] = {"stages": {"md-inputs": {"args": {"replicas": "3",
                                                  "prod_ns": "50.0",
                                                  "chunk_ns": "10.0"}},
                           "dock": {"args": {"exhaustiveness": "64"}}}}

    class _Ctx:
        state = _S()
        args = SimpleNamespace(replicas=None, prod_ns=None, chunk_ns=None,
                               exhaustiveness=None)

    ctx = _Ctx()
    inherit_args(ctx, ["md-inputs"])
    assert ctx.args.replicas == 3 and isinstance(ctx.args.replicas, int)
    assert ctx.args.prod_ns == 50.0 and isinstance(ctx.args.prod_ns, float)
    assert ctx.args.chunk_ns == 10.0
    assert ctx.args.exhaustiveness == 64


def test_coerce_an_unconvertible_value_aborts_with_the_flag():
    """F374 (was: `_untype` kept the raw string, which broke later far from
    the cause). The shared coercer aborts naming the flag and the origin."""
    from molechestra.config import coerce, parser_actions
    from molechestra.errors import PreflightError

    acts = parser_actions()
    assert coerce(acts["ntwprt"], "auto", origin="t") == "auto"  # no type
    assert coerce(acts["replicas"], 7, origin="t") == 7      # already typed
    with pytest.raises(PreflightError, match="--replicas"):
        coerce(acts["replicas"], "not-a-number", origin="state.json")


def test_parser_types_cover_the_numeric_ones():
    from molechestra.config import parser_actions

    acts = parser_actions()
    for dest, expected in (("replicas", int), ("prod_ns", float),
                           ("chunk_ns", float), ("exhaustiveness", int)):
        assert acts[dest].type is expected, dest


def test_md_inputs_records_ntwprt_and_chunk_ns():
    """F48: they were missing from STAGE_ARGS, so they were not stored in
    state.json and could not be inherited. Without ntwprt the trajectory is 8x
    larger and without chunk_ns the production is a single block."""
    from molechestra.state import STAGE_ARGS

    for flag in ("ntwprt", "chunk_ns", "gamd", "slurm"):
        assert flag in STAGE_ARGS["md-inputs"], flag


def test_stage_args_covers_what_md_inputs_reads():
    """Generic guard: every `getattr(a, "x")` in s11_mdinputs.py must be in
    STAGE_ARGS, or F48 happens again."""
    import re
    from pathlib import Path

    from molechestra.state import STAGE_ARGS

    source = (Path(__file__).resolve().parents[1] / "molechestra"
              / "s11_mdinputs.py").read_text(encoding="utf-8")
    read_names = set(re.findall(r'getattr\(a, "([a-z_]+)"', source))
    # not stage arguments: they say WHERE to write, not WHAT to write
    read_names -= {"output", "system_name", "systems"}
    # F446: `exclude_ligand` is read ONLY to warn that it no longer reaches
    # the restraints (since the split it decides what `analyze` measures and
    # nothing else). It changes no .in file, so putting it in STAGE_ARGS would
    # re-run `md-inputs` -and rewrite the protocol- every time the user
    # re-decides what to measure. The flag that DOES change the .in files is
    # `unrestrained_ligand`, and that one is in STAGE_ARGS.
    read_names -= {"exclude_ligand"}
    missing = sorted(read_names - set(STAGE_ARGS["md-inputs"]))
    assert not missing, f"missing from STAGE_ARGS['md-inputs']: {missing}"


def test_inherit_args_without_state_does_nothing():
    from molechestra.pipeline import inherit_args

    class _S:
        data: ClassVar[dict] = {}

    class _Ctx:
        state = _S()
        args = SimpleNamespace(on_gaps=None)

    ctx = _Ctx()
    inherit_args(ctx, ["tleap"])
    assert ctx.args.on_gaps is None



# --------------------------------------------------------------------------- #
# Charge accuracy levels (2026-09-28)                                          #
# --------------------------------------------------------------------------- #
def test_level_order_puts_the_most_accurate_first():
    from molechestra.modres_param import level_order

    assert level_order("abcg2", None) == ["resp", "abcg2"]
    assert level_order("bcc", "auto") == ["resp", "bcc"]


def test_requesting_an_explicit_level_does_not_allow_another():
    """Asking for 'resp' and silently getting AM1-BCC is worse than failing: the
    meta.json would state one level and the charges would be from another."""
    from molechestra.modres_param import level_order

    assert level_order("abcg2", "resp") == ["resp"]
    assert level_order("abcg2", "bcc") == ["bcc"]


def test_key_distinguishes_levels_and_geometry():
    from types import SimpleNamespace as NS

    from molechestra.modres_param import keys_per_level

    c = NS(bonds=[{"a1": "CA", "a2": "CB", "order": "1"}])
    geom = {"resp": "gsp", "abcg2": "sp"}
    keys = dict(keys_per_level("CSD", "sulfinato", -1, "gaff2", "ff14SB",
                                   c, ["resp", "abcg2"], geom))
    assert "gaff2-resp" in keys["resp"] and keys["resp"].endswith("-gsp-r3")
    assert "gaff2-abcg2" in keys["abcg2"]
    assert keys["resp"] != keys["abcg2"]


@pytest.mark.parametrize("key,expected", [
    ("LLP-tipo-I-qm2-gaff2-abcg2-ff14sb-c9c590761e-r3",
     {"unidad": "LLP", "variante": "tipo-I", "carga": -2, "nivel": "abcg2",
      "geom": "", "conectividad": "c9c590761e", "receta": 3}),
    ("CSD-sulfinato-qm1-gaff2-resp-ff14sb-c5c13aed7c-gsp-r3",
     {"unidad": "CSD", "variante": "sulfinato", "carga": -1, "nivel": "resp",
      "geom": "gsp", "conectividad": "c5c13aed7c", "receta": 3}),
    ("FHI-covalente-qm2-gaff2-abcg2-ff14sb-3da7a42c14-sp-r3",
     {"unidad": "FHI", "variante": "covalente", "carga": -2,
      "nivel": "abcg2", "geom": "sp", "conectividad": "3da7a42c14",
      "receta": 3}),
    ("XXX-var-qp0-gaff-ff14sb-0123456789-r3",
     {"unidad": "XXX", "variante": "var", "carga": 0, "nivel": "bcc",
      "geom": "", "conectividad": "0123456789", "receta": 3}),
])
def test_key_parts_reads_from_the_right(key, expected):
    """The variant contains hyphens ('tipo-I'), so splitting from the left does
    not work. It is read from the right: -rN, optional geometry token, and the
    connectivity fingerprint, which is exactly 10 hex digits."""
    from molechestra.modres_param import key_parts

    p = key_parts(key)
    for k, v in expected.items():
        assert p[k] == v, k


def test_identity_ignores_level_and_geometry():
    from molechestra.modres_param import identity

    a = "CSD-sulfinato-qm1-gaff2-resp-ff14sb-c5c13aed7c-gsp-r3"
    b = "CSD-sulfinato-qm1-gaff2-abcg2-ff14sb-c5c13aed7c-r3"
    assert identity(a) == identity(b)


def test_two_different_connectivities_are_not_the_same_residue():
    """The two FHI are the same kind of adduct but NOT the same molecule (one
    via NE2 and the other via ND1): they must not supersede each other."""
    from molechestra.modres_param import identity

    a = "FHI-covalente-qm2-gaff2-abcg2-ff14sb-3da7a42c14-sp-r3"
    b = "FHI-covalente-qm2-gaff2-abcg2-ff14sb-ab82839923-sp-r3"
    assert identity(a) != identity(b)


def test_superseded_marks_the_lower_level_entry():
    from molechestra.modres_param import superseded

    resp_e = {"key": "CSD-sulfinato-qm1-gaff2-resp-ff14sb-c5c13aed7c-gsp-r3",
              "nivel": "resp"}
    bcc_e = {"key": "CSD-sulfinato-qm1-gaff2-abcg2-ff14sb-c5c13aed7c-r3",
             "nivel": "abcg2"}
    other = {"key": "TPQ-anion-qm1-gaff2-abcg2-ff14sb-7b965ff0dc-r3",
            "nivel": "abcg2"}
    outranked = superseded([bcc_e, resp_e, other])
    assert len(outranked) == 1
    assert outranked[0][0]["key"] == bcc_e["key"]
    assert outranked[0][1]["key"] == resp_e["key"]


def test_superseded_touches_nothing_with_a_single_level():
    from molechestra.modres_param import superseded

    e = {"key": "TPQ-anion-qm1-gaff2-abcg2-ff14sb-7b965ff0dc-r3",
         "nivel": "abcg2"}
    assert superseded([e]) == []


def test_param_records_the_charge_level():
    """F48 again: if --modres-charges is not in STAGE_ARGS, --skip-existing
    does not notice the charges changed."""
    from molechestra.state import STAGE_ARGS

    for flag in ("modres_charges", "resp_geometry", "resp_density"):
        assert flag in STAGE_ARGS["param"], flag


def test_level_comes_from_the_key_for_old_entries():
    """Entries older than 2026-09-28 carry no 'nivel'. Without this fallback,
    the retirement record said level 'None' and the command to recover it
    came out wrong."""
    from molechestra.modres_param import level_of

    stale = {"key": "TPQ-anion-qm1-gaff2-abcg2-ff14sb-7b965ff0dc-r3"}
    assert level_of(stale) == "abcg2"
    assert level_of({"key": "X-v-qp0-gaff-ff14sb-0123456789-r3"}) == "bcc"
    assert level_of({"key": "loquesea", "nivel": "resp"}) == "resp"
    assert level_of({"key": "loquesea", "charge_model": "abcg2"}) == "abcg2"


def test_superseded_orders_correctly_with_old_entries_without_level():
    from molechestra.modres_param import superseded

    new_entry = {"key": "TPQ-anion-qm1-gaff2-resp-ff14sb-7b965ff0dc-gsp-r3"}
    old_entry = {"key": "TPQ-anion-qm1-gaff2-abcg2-ff14sb-7b965ff0dc-r3"}
    outranked = superseded([old_entry, new_entry])
    assert len(outranked) == 1 and outranked[0][0]["key"] == old_entry["key"]


def test_every_published_entry_states_its_level():
    """The index must not show 'None' for something the key does state."""
    mp = modres_param_mod()
    for r in mp.published():
        assert r.get("nivel") in mp.LEVELS, (r["key"], r.get("nivel"))


def test_retirement_history_has_no_repeated_keys():
    """Republishing must not duplicate rows: the history is indexed by key."""
    mp = modres_param_mod()
    keys = [b["key"] for b in mp.retired()]
    assert len(keys) == len(set(keys)), keys
