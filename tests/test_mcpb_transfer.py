"""Transferable library of MCPB sites (`--mcpb-reuse-similar`).

A site built with MCPB.py + Psi4 means hours of QM. The library stored it
under a key that includes the crystal COORDINATES: it was only reused in the
same system. Now a TEMPLATE with the site chemistry is also stored (metal,
charge, multiplicity, each ligand with its class and atoms, waters), and with
the explicit flag it is reused in another protein with the same site, in the
style of ZAFF. What is protected:
  * that the chemical key distinguishes what is another species (bidentate vs
    monodentate Glu, one extra water, another charge or multiplicity);
  * that the MCPB units are re-mapped onto the NEW residues, with the peptide
    bonds MCPB declares towards the neighbours;
  * that a different protonation state aborts instead of being transferred.
"""
from __future__ import annotations

import json

import pytest

from molechestra import metal_mcpb
from molechestra.errors import StageError


def _site(his=(69, 196), glu=72, water=True, glu_atoms=("OE1", "OE2"),
           charge=2, mult=1, zn=(0.0, 0.0, 0.0)):
    residues = [{"resname": "ZN", "atoms": [{"name": "ZN", "element": "ZN",
                                             "x": zn[0], "y": zn[1], "z": zn[2]}],
                 "carga_metal": charge, "multiplicidad": mult,
                 "chain": "M", "resseq": 9001, "icode": ""}]
    lig = [{"chain": "A", "resseq": h, "icode": "", "clase": "HE",
            "atom": "ND1", "resname_cristal": "HIS"} for h in his]
    lig += [{"chain": "A", "resseq": glu, "icode": "", "clase": "E",
             "atom": a, "resname_cristal": "GLU"} for a in glu_atoms]
    if water:
        residues.append({"resname": "WAT", "atoms": [
            {"name": "O", "element": "O", "x": zn[0] - 2.05, "y": zn[1],
             "z": zn[2]}], "chain": "M", "resseq": 9002, "icode": ""})
        lig.append({"clase": "W", "atom": "O", "residuo_extra": 1})
    return [{"paquete": "mcpb", "residuos": residues, "ligandos": lig}]


def _order(his=(69, 196), glu=72, his_name="HIE"):
    """Protein with the neighbours of each ligand."""
    out = []
    for r in sorted({*his, glu, *(x - 1 for x in (*his, glu)),
                     *(x + 1 for x in (*his, glu))}):
        rn = his_name if r in his else ("GLU" if r == glu else "ALA")
        out.append({"chain": "A", "resseq": r, "icode": "", "resname": rn})
    return out


def _data_5cpa():
    """What traducir() leaves for 5CPA (real shape, trimmed)."""
    def r(resseq, resname):
        return {"chain": "A", "resseq": resseq, "icode": "", "resname": resname}
    return {
        "unidades": [dict(r(69, "HIE"), unidad="HE1"),
                     dict(r(72, "GLU"), unidad="GU1"),
                     dict(r(196, "HIE"), unidad="HE2")],
        "extra": [{"chain": "M", "resseq": 9001, "icode": "", "resname": "ZN1",
                   "atoms": [{"name": "ZN", "element": "ZN", "x": 0, "y": 0,
                              "z": 0}]},
                  {"chain": "M", "resseq": 9002, "icode": "", "resname": "WT1",
                   "atoms": [{"name": n, "element": n[0], "x": 0, "y": 0,
                              "z": 0} for n in ("O", "H1", "H2")]}],
        "tipos": [["M1", "Zn", "sp3"], ["Y1", "N", "sp3"]],
        "mol2": [["HE1", "mcpb/HE1.mol2"], ["GU1", "mcpb/GU1.mol2"],
                 ["HE2", "mcpb/HE2.mol2"], ["ZN1", "mcpb/ZN1.mol2"],
                 ["WT1", "mcpb/WT1.mol2"]],
        "frcmod": ["mcpb/SITE_mcpbpy.frcmod"],
        "bonds": [
            {"a": dict(r(69, "HE1"), atom="ND1"),
             "b": {"chain": "M", "resseq": 9001, "icode": "", "resname": "ZN1",
                   "atom": "ZN"}},
            {"a": dict(r(72, "GU1"), atom="OE1"),
             "b": {"chain": "M", "resseq": 9001, "icode": "", "resname": "ZN1",
                   "atom": "ZN"}},
            {"a": {"chain": "M", "resseq": 9001, "icode": "", "resname": "ZN1",
                   "atom": "ZN"},
             "b": {"chain": "M", "resseq": 9002, "icode": "", "resname": "WT1",
                   "atom": "O"}},
            {"a": dict(r(68, "ALA"), atom="C"), "b": dict(r(69, "HE1"), atom="N")},
            {"a": dict(r(69, "HE1"), atom="C"), "b": dict(r(70, "ALA"), atom="N")},
        ]}


# --------------------------------------------------------------------------- #
# Chemical key                                                                 #
# --------------------------------------------------------------------------- #
def test_chemical_key_depends_neither_on_coordinates_nor_numbering():
    a = metal_mcpb.chemical_key(_site(), "ff14SB", "TIP3P", False)
    b = metal_mcpb.chemical_key(_site(his=(70, 197), glu=73, zn=(5, 5, 5)),
                                 "ff14SB", "TIP3P", False)
    assert a is not None and a[0] == b[0]
    assert "E:OE1+OE2" in a[1] and "HE:ND1" in a[1] and "W" in a[1]


@pytest.mark.parametrize("change", [
    {"glu_atoms": ("OE1",)},          # monodentate: another species
    {"water": False},                 # without the water
    {"charge": 3},
    {"mult": 3},
])
def test_chemical_key_distinguishes_another_species(change):
    a = metal_mcpb.chemical_key(_site(), "ff14SB", "TIP3P", False)[0]
    b = metal_mcpb.chemical_key(_site(**change), "ff14SB", "TIP3P", False)[0]
    assert a != b


def test_chemical_key_depends_on_force_field_and_opt():
    base = metal_mcpb.chemical_key(_site(), "ff14SB", "TIP3P", False)[0]
    assert base != metal_mcpb.chemical_key(_site(), "ff19SB", "TIP3P",
                                            False)[0]
    assert base != metal_mcpb.chemical_key(_site(), "ff14SB", "OPC",
                                            False)[0]
    assert base != metal_mcpb.chemical_key(_site(), "ff14SB", "TIP3P",
                                            True)[0]


def test_two_sites_have_no_transferable_key():
    s = _site() + _site()
    assert metal_mcpb.chemical_key(s, "ff14SB", "TIP3P", False) is None


# --------------------------------------------------------------------------- #
# Template and transfer                                                        #
# --------------------------------------------------------------------------- #
def _template():
    return metal_mcpb.template(_data_5cpa(), _order(), _site(), "CLAVE",
                                "5CPA_mcpb")


def test_template_stores_roles_not_numbers():
    p = _template()
    json.dumps(p)
    assert [(x["firma"], x["unidad"], x["resname"]) for x in p["ligandos"]] == \
        [("HE:ND1", "HE1", "HIE"), ("E:OE1+OE2", "GU1", "GLU"),
         ("HE:ND1", "HE2", "HIE")]
    roles = {(tuple(a), xa, tuple(b), xb) for a, xa, b, xb in p["bonds"]}
    assert (("lig", 0), "ND1", ("extra", 0), "ZN") in roles
    assert (("prev", 0), "C", ("lig", 0), "N") in roles        # ALA68-HIS69
    assert (("lig", 0), "C", ("next", 0), "N") in roles
    assert p["extra"] == [{"unidad": "ZN1", "atoms": ["ZN"]},
                          {"unidad": "WT1", "atoms": ["O", "H1", "H2"]}]


def test_transfer_to_a_homologue_with_other_numbering():
    new_site = _site(his=(70, 197), glu=73, zn=(10.0, 0.0, 0.0))
    d = metal_mcpb.transfer(_template(), new_site,
                              _order(his=(70, 197), glu=73))
    assert {(u["resseq"], u["unidad"], u["resname"]) for u in d["unidades"]} \
        == {(70, "HE1", "HIE"), (73, "GU1", "GLU"), (197, "HE2", "HIE")}
    b = {(x["a"]["resseq"], x["a"]["resname"], x["a"]["atom"],
          x["b"]["resseq"], x["b"]["resname"], x["b"]["atom"])
         for x in d["bonds"]}
    assert (70, "HE1", "ND1", 9001, "ZN1", "ZN") in b
    assert (69, "ALA", "C", 70, "HE1", "N") in b               # NEW neighbour
    assert (70, "HE1", "C", 71, "ALA", "N") in b
    zn = d["extra"][0]
    assert zn["resname"] == "ZN1" and zn["atoms"][0]["x"] == 10.0  # from the new crystal
    wat = d["extra"][1]
    assert [a["name"] for a in wat["atoms"]] == ["O", "H1", "H2"]
    assert d["mol2"] == _data_5cpa()["mol2"] and d["tipos"]


def test_different_protonation_state_aborts():
    """HID instead of HIE: the ligand has the H on another N; the template
    charges do not correspond to it."""
    new_site = _site(his=(70, 197), glu=73)
    with pytest.raises(StageError, match="HID"):
        metal_mcpb.transfer(_template(), new_site,
                              _order(his=(70, 197), glu=73, his_name="HID"))


def test_transfer_to_other_chemistry_aborts():
    new_site = _site(glu_atoms=("OE1",))
    with pytest.raises(StageError, match="E:OE1"):
        metal_mcpb.transfer(_template(), new_site, _order())


def test_find_similar_picks_the_entry_with_the_same_key(tmp_path):
    for name, key in (("aaa", "OTRA"), ("bbb", "CLAVE")):
        d = tmp_path / name
        d.mkdir()
        (d / "listo.json").write_text("{}")
        (d / "plantilla.json").write_text(json.dumps(
            {"clave_quimica": key, "origen": name}))
    assert metal_mcpb.find_similar(tmp_path, "CLAVE") == tmp_path / "bbb"
    assert metal_mcpb.find_similar(tmp_path, "NADA") is None


# --------------------------------------------------------------------------- #
# Methods                                                                      #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("lang,computed,transferred", [
    ("es", "MCPB.py", "se transfirieron de '5CPA_mcpb'"),
    ("en", "MCPB.py", "transferred from '5CPA_mcpb'")])
def test_methods_states_the_site_and_the_transfer(tmp_path, lang, computed,
                                                     transferred):
    from molechestra.methods import Data, _text
    site = {"paquete": "mcpb", "descripcion": "ZN +2 (MCPB.py + Psi4)"}
    state = {"stages": {"separate": {"extra": {"metal_sites": [site]}}},
             "meta": {"mcpb_sitio": {"especie": "ZN +2: E:OE1+OE2, HE:ND1",
                                     "transferido_de": None}}}
    text = " ".join(_text(Data(tmp_path, state, lang), lang)[0])
    assert computed in text and transferred not in text
    state["meta"]["mcpb_sitio"]["transferido_de"] = {"origen": "5CPA_mcpb"}
    text = " ".join(_text(Data(tmp_path, state, lang), lang)[0])
    assert transferred in text


@pytest.mark.parametrize("lang,empirical", [
    ("es", "constantes empiricas de MCPB"),
    ("en", "empirical force constants of MCPB")])
def test_methods_states_the_empirical_constants(tmp_path, lang, empirical):
    """5CPA (2026-10-14): if the metal constants are MCPB's empirical ones
    (-s 2e) and not Seminario's, the text says so."""
    from molechestra.methods import Data, _text
    site = {"paquete": "mcpb", "descripcion": "ZN +2 (MCPB.py + Psi4)"}
    state = {"stages": {"separate": {"extra": {"metal_sites": [site]}}},
             "meta": {"mcpb_sitio": {"especie": "ZN +2", "transferido_de": None}}}
    text = " ".join(_text(Data(tmp_path, state, lang), lang)[0])
    assert empirical not in text
    state["meta"]["mcpb_sitio"]["constantes"] = "2e"
    text = " ".join(_text(Data(tmp_path, state, lang), lang)[0])
    assert empirical in text


# --------------------------------------------------------------------------- #
# Review of F86: empirical constants (EZAFF)                                   #
# --------------------------------------------------------------------------- #
def test_chemical_key_separates_seminario_from_empirical():
    """With --mcpb-reuse-similar a Seminario site is not transferred to an
    empirical run nor vice versa; the Seminario key does not change."""
    base = metal_mcpb.chemical_key(_site(), "ff14SB", "TIP3P", False)[0]
    assert base == metal_mcpb.chemical_key(_site(), "ff14SB", "TIP3P", False,
                                            constants="2")[0]
    assert base != metal_mcpb.chemical_key(_site(), "ff14SB", "TIP3P", False,
                                            constants="2e")[0]


def test_empirical_with_a_non_zn_metal_stops_before_the_qm():
    """EZAFF (MCPB's -s 2e) only has Zn: pymsmt failed after hours of QM."""
    from types import SimpleNamespace

    from molechestra.errors import PreflightError
    s = _site()
    s[0]["residuos"][0]["atoms"][0]["element"] = "CU"
    with pytest.raises(PreflightError, match="Zn"):
        metal_mcpb.check_method(s, SimpleNamespace(mcpb_fc="empirical"))
    metal_mcpb.check_method(s, SimpleNamespace(mcpb_fc=None))      # Seminario
    metal_mcpb.check_method(_site(), SimpleNamespace(mcpb_fc="empirical"))


@pytest.mark.parametrize("lang,no_opt,ezaff,outside", [
    ("es", "sin optimizar", "EZAFF", "fuera del rango"),
    ("en", "without optimisation", "EZAFF", "outside the range")])
def test_methods_describes_what_was_done_with_empirical(tmp_path, lang, no_opt,
                                                       ezaff, outside):
    """The F86 review: the text always said 'optimizacion del modelo chico'
    and 'Seminario' even when there was no opt and the constants were empirical."""
    from molechestra.methods import Data, _text
    site = {"paquete": "mcpb", "descripcion": "ZN +2 (MCPB.py + Psi4)"}
    # a site with a ligand water, like 5CPA: without water there is no H-O-H (F98)
    info = {"especie": "ZN +2, 1 W", "transferido_de": None}
    state = {"stages": {"separate": {"extra": {"metal_sites": [site]}}},
             "meta": {"mcpb_sitio": info}}
    text = " ".join(_text(Data(tmp_path, state, lang), lang)[0])
    assert no_opt not in text and ezaff not in text
    info.update(optimizado=False, constantes="2e",
                ezaff_fuera=[{"enlace": "Y3-M1", "r0": 2.31, "elemento": "O",
                              "rango": [1.86, 2.112]}])
    text = " ".join(_text(Data(tmp_path, state, lang), lang)[0])
    assert no_opt in text and ezaff in text and outside in text
    assert "Seminario" in text        # the water angle still comes out that way


# --------------------------------------------------------------------------- #
# F87: H-O-H angle of the ligand water from gaff2.dat                          #
# --------------------------------------------------------------------------- #
def test_chemical_key_separates_water_angle_only_with_seminario():
    """With Seminario the WHOLE frcmod is transferred, so the donor's water
    angle method matters and separates the key. In empirical mode (F96) only
    the charges are taken from the donor and the whole frcmod is recomputed,
    angle included: which method the donor used is irrelevant and must NOT
    enter the key, or the 5CPA site (stored with Seminario) would stop being
    transferable when the default changed to gaff2."""
    def k(**kw):
        return metal_mcpb.chemical_key(_site(), "ff14SB", "TIP3P", False,
                                        **kw)[0]
    assert k(constants="2") == k(constants="2",
                                 water_angle_method="seminario")
    assert k(constants="2") != k(constants="2", water_angle_method="gaff2")
    assert k(constants="2e") == k(constants="2e",
                                  water_angle_method="gaff2") \
        == k(constants="2e", water_angle_method="seminario")


@pytest.mark.parametrize("lang,gaff2", [
    ("es", "de gaff2.dat (hw-ow-hw)"), ("en", "from gaff2.dat (hw-ow-hw)")])
def test_methods_states_the_gaff2_water_angle(tmp_path, lang, gaff2):
    from molechestra.methods import Data, _text
    site = {"paquete": "mcpb", "descripcion": "ZN +2 (MCPB.py + Psi4)"}
    info = {"especie": "ZN +2, 1 W", "transferido_de": None,
            "optimizado": False, "constantes": "2e"}
    state = {"stages": {"separate": {"extra": {"metal_sites": [site]}}},
             "meta": {"mcpb_sitio": info}}
    text = " ".join(_text(Data(tmp_path, state, lang), lang)[0])
    assert gaff2 not in text and "Seminario" in text
    info["angulo_agua"] = "gaff2"
    text = " ".join(_text(Data(tmp_path, state, lang), lang)[0])
    assert gaff2 in text and "Seminario" not in text


# --------------------------------------------------------------------------- #
# F88: the pipeline MCPB flags were not stored in state.json                   #
# --------------------------------------------------------------------------- #
def test_stage_args_stores_the_pipeline_mcpb_flags():
    """F88: --mcpb-no-opt and --mcpb-fc were not in STAGE_ARGS['param']: a
    re-entry with --from param (or --skip-existing) neither inherited nor
    compared them, and the QM was redone with opt and Seminario without warning.
    Every mcpb_* flag of `all` must be in separate or param."""
    from molechestra.cli import build_parser
    from molechestra.state import STAGE_ARGS
    p = build_parser()
    sub = next(a for a in p._actions if a.__class__.__name__ ==
               "_SubParsersAction").choices["all"]
    flags = {a.dest for a in sub._actions if a.dest.startswith("mcpb_")}
    assert {"mcpb_no_opt", "mcpb_fc", "mcpb_water_angle"} <= flags
    stored = set(STAGE_ARGS["separate"]) | set(STAGE_ARGS["param"])
    assert not sorted(flags - stored), sorted(flags - stored)


def test_new_key_at_its_default_does_not_rerun_the_stage(tmp_path):
    """F88: a state.json written before a flag existed does not have that
    key; if today the flag is at its default (None, or "False" for a
    store_true) the stage did not change. If it is passed, it did change."""
    from types import SimpleNamespace

    from molechestra.state import STAGE_ARGS, State, stage_args
    st = State(tmp_path)
    a = SimpleNamespace(mcpb_no_opt=False, mcpb_fc=None)
    old_args = {k: v for k, v in stage_args("param", a).items()
              if k not in ("mcpb_no_opt", "mcpb_fc", "mcpb_water_angle")}
    assert "mcpb_no_opt" in STAGE_ARGS["param"]
    st.data["stages"]["param"] = {"args": old_args}
    assert st.args_unchanged("param", a)[0]
    assert not st.args_unchanged("param", SimpleNamespace(
        mcpb_no_opt=True, mcpb_fc=None))[0]
    assert not st.args_unchanged("param", SimpleNamespace(
        mcpb_no_opt=False, mcpb_fc="empirical"))[0]


def test_reusing_an_empirical_site_recomputes_the_ezaff_extrapolation(
        tmp_path, monkeypatch):
    """F90: when reusing the 5CPA site from the library (exact or with
    --mcpb-reuse-similar) the summary came from listo.json, which does not always
    have 'ezaff_fuera': 'methods' did not state that the Zn-OE2 k is an
    extrapolation. It is recomputed from the frcmod."""
    from types import SimpleNamespace
    calls = []
    monkeypatch.setattr(metal_mcpb.mcpb, "outside_ezaff",
                        lambda d, e: calls.append(1) or [{"enlace": "Y3-M1"}])
    emp = SimpleNamespace(mcpb_fc="empirical")
    r = metal_mcpb.complete_summary({"minutos": 57.4}, tmp_path,
                                     tmp_path / "SITE.in", emp)
    assert r["ezaff_fuera"] == [{"enlace": "Y3-M1"}] and r["minutos"] == 57.4
    assert metal_mcpb.complete_summary({}, tmp_path, tmp_path / "SITE.in",
                                        SimpleNamespace()) == {}
    assert len(calls) == 1                  # with Seminario it is not looked at


# --------------------------------------------------------------------------- #
# F91: 'methods' faithful for a transferred site and for what EZAFF really   #
# does (scientific review of F87-F90)                                          #
# --------------------------------------------------------------------------- #
def _mcpb_text(tmp_path, lang, info):
    from molechestra.methods import Data, _text
    site = {"paquete": "mcpb", "descripcion": "ZN +2 (MCPB.py + Psi4)"}
    state = {"stages": {"separate": {"extra": {"metal_sites": [site]}}},
             "meta": {"mcpb_sitio": info}}
    return " ".join(_text(Data(tmp_path, state, lang), lang)[0])


@pytest.mark.parametrize("lang,marker,psi4", [
    ("es", "en ese sistema", "se hizo con Psi4"),
    ("en", "in that system", "was run with Psi4")])
def test_methods_does_not_attribute_the_qm_to_the_reusing_system(
        tmp_path, lang, marker, psi4):
    """F91-A: on 1M4L (site transferred from 5CPA) Psi4 did not run, and METHODS
    said 'the quantum chemistry ... was run with Psi4' and AFTERWARDS that the
    parameters were transferred: it contradicted itself. The QM is the donor's."""
    info = {"especie": "ZN +2", "optimizado": False, "constantes": "2e",
            "transferido_de": None}
    own = _mcpb_text(tmp_path, lang, info)
    assert psi4 in own and marker not in own

    info["transferido_de"] = {"origen": "w_5CPA_mcpb"}
    tr = _mcpb_text(tmp_path, lang, info)
    assert "w_5CPA_mcpb" in tr
    # the QM is attributed to the donor, and before naming it the text says the
    # site is transferred
    assert marker in tr
    assert tr.index("w_5CPA_mcpb") < tr.index(psi4)


@pytest.mark.parametrize("lang,ideal,wrong", [
    ("es", "idealiza", "y angulos del cristal"),
    ("en", "idealises", "distances and angles")])
def test_methods_does_not_say_ezaff_uses_crystal_angles(
        tmp_path, lang, ideal, wrong):
    """F91-B: 'con las distancias y angulos del cristal' is not faithful. EZAFF
    (pymsmt's gene_by_empirical_way) takes the M-L distances and the L-M-L
    angles from the crystal, but IDEALISES the M-O-H to the coordination-number
    value (120 with three ligands) if they deviate by more than 5 degrees: in
    5CPA the crystal Zn-O-H is 127.73 and the frcmod says 120.00."""
    info = {"especie": "ZN +2", "optimizado": False, "constantes": "2e",
            "transferido_de": None}
    t = _mcpb_text(tmp_path, lang, info)
    assert wrong not in t
    assert ideal in t                       # says it idealises the M-O-H
    assert "120" in t                       # with the value it sets


def test_null_ezaff_fuera_is_recomputed_as_if_missing(
        tmp_path, monkeypatch):
    """F93: the F90 guard was `"ezaff_fuera" in resumen`, so a key that was
    PRESENT with a null value was not recomputed. The 'verified' 5CPA ended up
    with `ezaff_fuera: null` in its state.json (its prmtop predates F90) and for
    that directory 'methods' would not have stated the extrapolation."""
    from types import SimpleNamespace
    monkeypatch.setattr(metal_mcpb.mcpb, "outside_ezaff",
                        lambda d, e: [{"enlace": "Y3-M1"}])
    emp = SimpleNamespace(mcpb_fc="empirical")
    r = metal_mcpb.complete_summary({"ezaff_fuera": None, "minutos": 57.4},
                                     tmp_path, tmp_path / "SITE.in", emp)
    assert r["ezaff_fuera"] == [{"enlace": "Y3-M1"}] and r["minutos"] == 57.4
    # an empty list IS data (it was checked and nothing is outside): not redone
    r2 = metal_mcpb.complete_summary({"ezaff_fuera": []}, tmp_path,
                                      tmp_path / "SITE.in", emp)
    assert r2["ezaff_fuera"] == []


def test_unrecorded_empirical_site_does_not_pass_as_default(tmp_path):
    """F94: F88 made a key absent from the old state with the flag at its
    default not count as a change, for ALL keys. That hides the reverse case:
    a directory prepared BEFORE F88 with `--mcpb-fc empirical` (which was not
    recorded) and re-entered today without flags was 'unchanged', and the QM
    would have been redone with Seminario. The truth is in meta.mcpb_sitio."""
    from types import SimpleNamespace

    from molechestra.state import State, stage_args
    st = State(tmp_path)
    bare = SimpleNamespace(mcpb_no_opt=False, mcpb_fc=None,
                          mcpb_water_angle=None)
    old_args = {k: v for k, v in stage_args("param", bare).items()
              if k not in ("mcpb_no_opt", "mcpb_fc", "mcpb_water_angle")}
    st.data["stages"]["param"] = {"args": old_args}

    # with nothing in meta: F88 still holds (the flag did not exist, default today)
    assert st.args_unchanged("param", bare)[0]

    # meta says the site was built with empirical constants and no opt:
    # re-entering without flags is NOT the same
    st.data["meta"]["mcpb_sitio"] = {"constantes": "2e", "optimizado": False}
    same, reason = st.args_unchanged("param", bare)
    assert not same
    assert "mcpb_fc" in reason and "mcpb_no_opt" in reason

    # and if the same ones are passed today, no change
    assert st.args_unchanged("param", SimpleNamespace(
        mcpb_no_opt=True, mcpb_fc="empirical", mcpb_water_angle=None))[0]


def test_reentry_keeps_the_water_angle_that_was_used(tmp_path):
    """F99 (class F46): state.json stores the RAW flag (None without a flag). A
    site built with empirical + no-opt before the F87 amendment used Seminario;
    on re-entry with --from param with the same flags, the new default silently
    gave gaff2 (it changes the H-O-H and the exact key). Inheritance must use
    the method that WAS USED, from meta.mcpb_sitio."""
    from types import SimpleNamespace

    from molechestra import mcpb as M
    from molechestra.pipeline import inherit_args
    from molechestra.state import State, stage_args

    st = State(tmp_path)
    used = SimpleNamespace(mcpb_no_opt=True, mcpb_fc="empirical",
                             mcpb_water_angle=None)
    st.data["stages"]["param"] = {"args": stage_args("param", used)}
    assert st.data["stages"]["param"]["args"]["mcpb_water_angle"] is None
    st.data["meta"]["mcpb_sitio"] = {"constantes": "2e", "optimizado": False,
                                     "angulo_agua": "seminario"}

    class _Ctx:
        state = st
        args = SimpleNamespace(mcpb_no_opt=True, mcpb_fc="empirical",
                               mcpb_water_angle=None)

    ctx = _Ctx()
    inherit_args(ctx, ["param"])
    assert ctx.args.mcpb_water_angle == "seminario"
    assert M.water_angle(ctx.args) == "seminario"
    # and it does not count as a change from what was run
    assert st.args_unchanged("param", ctx.args)[0]
    # a site from before F87 (meta without angulo_agua) was also Seminario
    del st.data["meta"]["mcpb_sitio"]["angulo_agua"]
    ctx.args.mcpb_water_angle = None
    inherit_args(ctx, ["param"])
    assert ctx.args.mcpb_water_angle == "seminario"
    # the command line still wins
    ctx.args.mcpb_water_angle = "gaff2"
    inherit_args(ctx, ["param"])
    assert ctx.args.mcpb_water_angle == "gaff2"
    assert not st.args_unchanged("param", ctx.args)[0]


# --------------------------------------------------------------------------- #
# F96: EZAFF constants are a function of the geometry and are not transferred #
# (finding C of the scientific review of F87-F90)                              #
# --------------------------------------------------------------------------- #
#: the fingerprint `MCPB.py -s 1` writes (5CPA, trimmed to the atoms MCPB
#: retypes, in file order: the protein and then the metal/water)
FINGERPRINT = """\
69-HIE-N 1089 N  -> N
69-HIE-CA 1091 CX -> CX
69-HIE-ND1 1097 NB -> Y1
69-HIE-NE2 1100 NA -> NA
72-GLU-CD 1151 CO -> CO
72-GLU-OE1 1152 O2 -> Y2
72-GLU-OE2 1153 O2 -> Y3
196-HIE-ND1 3046 NB -> Y4
308-ZN-ZN 4792 ZN -> M1
309-WAT-O 4793 OW -> Y5
309-WAT-H1 4794 HW -> HW
LINK 4792-ZN 1097-ND1
LINK 4792-ZN 4793-O
"""


def _mol2(path, atoms):
    """An MCPB .mol2 with the real format of the ATOM section."""
    L = ["@<TRIPOS>MOLECULE", path.stem, "", "SMALL", "", "", "",
         "@<TRIPOS>ATOM"]
    for i, (name, atom_type) in enumerate(atoms, 1):
        L.append(f"{i:7d} {name:<4} 0.0000 0.0000 0.0000 {atom_type:<4} "
                 f"1 {path.stem:<4} 0.100000")
    L += ["@<TRIPOS>BOND", "@<TRIPOS>SUBSTRUCTURE"]
    path.write_text("\n".join(L) + "\n")


def _frcmod(path, bonds):
    """The BOND section of an MCPB frcmod, with its columns."""
    L = ["remark", "MASS", "", "BOND"]
    for pair, (k, r0) in bonds.items():
        L.append(f"{pair:<5}{k:7.1f}{r0:11.4f}      Created by empirical method")
    L += ["", "ANGL", "HW-Y5-HW   48.09      104.54", "", "NONB", ""]
    path.write_text("\n".join(L) + "\n")


DONOR_BONDS = {"Y1-M1": (39.4, 2.1260), "Y2-M1": (32.2, 2.1760),
               "Y3-M1": (22.0, 2.3070), "Y4-M1": (54.0, 2.0730),
               "M1-Y5": (56.5, 2.0490)}
#: what EZAFF gives the SAME site in 1M4L, with its geometry (measured)
ACCEPTOR_BONDS = {"Y1-M1": (67.5, 2.0350), "Y2-M1": (24.0, 2.2700),
               "Y3-M1": (25.6, 2.2460), "Y4-M1": (63.7, 2.0450),
               "M1-Y5": (91.5, 1.9610)}


def _donor(tmp_path):
    """A library entry like the 5CPA one: charges (.mol2), frcmod,
    listo.json and plantilla.json."""
    d = tmp_path / "donor"
    d.mkdir()
    _mol2(d / "HE1.mol2", [("N", "N"), ("ND1", "Y1")])
    _mol2(d / "GU1.mol2", [("CD", "CO"), ("OE1", "Y2"), ("OE2", "Y3")])
    _mol2(d / "HE2.mol2", [("ND1", "Y4")])
    _mol2(d / "ZN1.mol2", [("ZN", "M1")])
    _mol2(d / "WT1.mol2", [("O", "Y5"), ("H1", "HW"), ("H2", "HW")])
    _frcmod(d / "SITE_mcpbpy.frcmod", DONOR_BONDS)
    (d / "SITE_mcpbpy_pre.frcmod").write_text("donor pre\n")
    (d / "listo.json").write_text(json.dumps(
        {"metodo": "B3LYP/6-31G*", "minutos": 57.4, "optimizado": False,
         "ezaff_fuera": [{"enlace": "Y2-M1"}, {"enlace": "Y3-M1"}]}))
    pl = {"clave_quimica": "abc", "origen": "w_5CPA_mcpb", "receta": "r1",
          "ligandos": [{"firma": "HE:ND1", "unidad": "HE1", "resname": "HIE"},
                       {"firma": "E:OE1+OE2", "unidad": "GU1",
                        "resname": "GLU"},
                       {"firma": "HE:ND1", "unidad": "HE2", "resname": "HIE"}],
          "extra": [{"unidad": "ZN1", "atoms": ["ZN"]},
                    {"unidad": "WT1", "atoms": ["O", "H1", "H2"]}],
          "bonds": [], "tipos": [], "mol2": [], "frcmod": []}
    (d / "plantilla.json").write_text(json.dumps(pl))
    return d, pl


def _acceptor(tmp_path, fingerprint=FINGERPRINT):
    d = tmp_path / "mcpb"
    d.mkdir()
    (d / "SITE.in").write_text("group_name SITE\nion_ids 1\ncut_off 2.8\n")
    (d / "SITE_standard.fingerprint").write_text(fingerprint)
    _frcmod(d / "SITE_mcpbpy.frcmod", ACCEPTOR_BONDS)
    return d


def test_donor_frcmod_is_not_copied_in_empirical_mode(tmp_path,
                                                            monkeypatch):
    """F96: the EZAFF frcmod has the DONOR's r0 and its k are a function of
    those distances. In empirical mode it is recomputed with `-s 1`/`-s 2e` on
    the geometry of THIS system (they use no QM) and only the charges come from
    the donor (the step-3 .mol2 files, which are the expensive part)."""
    from types import SimpleNamespace
    don, pl = _donor(tmp_path)
    d = _acceptor(tmp_path)
    own = (d / "SITE_mcpbpy.frcmod").read_text()
    steps = []
    monkeypatch.setattr(
        metal_mcpb.mcpb, "run_qm",
        lambda c, e, a, p=None: steps.append(p) or {
            "ezaff_fuera": [{"enlace": "Y2-M1"}]})
    summary, what = metal_mcpb.apply_transfer(
        d, don, d / "SITE.in",
        SimpleNamespace(mcpb_fc="empirical", mcpb_no_opt=True), pl,
        has_water=True)
    assert steps == [("1", "2")]                 # without the QM
    assert what == "cargas"
    # the charges do come from the donor
    assert (d / "GU1.mol2").exists() and (d / "ZN1.mol2").exists()
    # the frcmod was NOT overwritten by the donor's
    assert (d / "SITE_mcpbpy.frcmod").read_text() == own
    assert "2.1760" not in (d / "SITE_mcpbpy.frcmod").read_text()
    assert not (d / "SITE_mcpbpy_pre.frcmod").exists()
    # the summary combines the donor's QM with the extrapolation of THIS site
    assert summary["minutos"] == 57.4
    assert summary["ezaff_fuera"] == [{"enlace": "Y2-M1"}]


def test_seminario_site_does_transfer_the_frcmod(tmp_path, monkeypatch):
    """With Seminario the constants come from the donor's Hessian and there is
    no way to recompute them without QM: the whole frcmod is transferred, which
    is the ZAFF paradigm. Unchanged by F96."""
    from types import SimpleNamespace
    don, pl = _donor(tmp_path)
    d = _acceptor(tmp_path)
    monkeypatch.setattr(metal_mcpb.mcpb, "run_qm",
                        lambda *a, **k: pytest.fail("nothing is recomputed"))
    monkeypatch.setattr(metal_mcpb.mcpb, "complete_water_angles",
                        lambda *a, **k: [])
    monkeypatch.setattr(metal_mcpb.mcpb, "check_metal_constants",
                        lambda *a, **k: None)
    summary, what = metal_mcpb.apply_transfer(
        d, don, d / "SITE.in", SimpleNamespace(), pl, has_water=True)
    assert what == "todo"
    assert "2.1760" in (d / "SITE_mcpbpy.frcmod").read_text()
    assert (d / "SITE_mcpbpy_pre.frcmod").exists()
    assert summary["ezaff_fuera"] == [{"enlace": "Y2-M1"}, {"enlace": "Y3-M1"}]


def test_transferring_empirical_with_seminario_angle_stops_early(tmp_path):
    """The Seminario H-O-H needs the Hessian of THIS system, which is not
    computed in a transfer. It warns before touching anything, not with the
    'site stored before F80' message."""
    from types import SimpleNamespace

    from molechestra.errors import PreflightError
    don, pl = _donor(tmp_path)
    d = _acceptor(tmp_path)
    a = SimpleNamespace(mcpb_fc="empirical", mcpb_water_angle="seminario")
    with pytest.raises(PreflightError, match="gaff2"):
        metal_mcpb.apply_transfer(d, don, d / "SITE.in", a, pl,
                                         has_water=True)
    assert not (d / "GU1.mol2").exists()        # stops before copying


def test_transfer_aborts_if_mcpb_retypes_differently(tmp_path, monkeypatch):
    """The donor charges go by TYPE (Y2 is the Glu OE1): if MCPB numbers
    differently in the new system, each charge would land on another atom. The
    acceptor fingerprint is compared with the donor .mol2 files and it aborts."""
    from types import SimpleNamespace
    don, pl = _donor(tmp_path)
    # the Glu comes out swapped: OE1 -> Y3 and OE2 -> Y2
    changed = (FINGERPRINT.replace("OE1 1152 O2 -> Y2", "OE1 1152 O2 -> Yx")
                .replace("OE2 1153 O2 -> Y3", "OE2 1153 O2 -> Y2")
                .replace("OE1 1152 O2 -> Yx", "OE1 1152 O2 -> Y3"))
    d = _acceptor(tmp_path, fingerprint=changed)
    monkeypatch.setattr(metal_mcpb.mcpb, "run_qm", lambda *a, **k: {})
    with pytest.raises(StageError, match="GU1"):
        metal_mcpb.apply_transfer(
            d, don, d / "SITE.in",
            SimpleNamespace(mcpb_fc="empirical", mcpb_no_opt=True), pl,
            has_water=True)


def test_donor_and_new_distances_are_warned(tmp_path,
                                                           monkeypatch,
                                                           caplog):
    """The charges were fitted on the donor geometry and the constants are from
    the new one: the difference between the two first shells is MEASURED from
    the two frcmod files and warned about (no published threshold justifies a cut)."""
    from types import SimpleNamespace
    don, pl = _donor(tmp_path)
    d = _acceptor(tmp_path)
    monkeypatch.setattr(metal_mcpb.mcpb, "run_qm", lambda *a, **k: {})
    with caplog.at_level("WARNING"):
        summary, what = metal_mcpb.apply_transfer(
            d, don, d / "SITE.in",
            SimpleNamespace(mcpb_fc="empirical", mcpb_no_opt=True), pl,
            has_water=True)
    t = caplog.text
    assert "2.176" in t and "2.270" in t          # Y2-M1 donor -> new
    assert "w_5CPA_mcpb" in t
    # F101: the measurement does not stay only in the log: it goes to the summary
    # (and from there to meta.mcpb_sitio.transferido_de) so that 'methods' states it
    assert what == "cargas"
    dist = {x["enlace"]: (x["donante"], x["este"])
            for x in summary["distancias_transferencia"]}
    assert dist["Y2-M1"] == (2.176, 2.27)


@pytest.mark.parametrize("lang,phrase", [
    ("es", "Y2-M1 2.176 -> 2.270"), ("en", "Y2-M1 2.176 -> 2.270")])
def test_methods_states_the_donor_and_current_distances(tmp_path, lang,
                                                              phrase):
    """F101: the log said 'methods' states the distance difference between
    donor and acceptor, but it did not."""
    info = {"especie": "ZN +2, 1 W", "optimizado": False, "constantes": "2e",
            "angulo_agua": "gaff2",
            "transferido_de": {"origen": "w_5CPA_mcpb", "que": "cargas",
                               "distancias": [
                                   {"enlace": "Y2-M1", "donante": 2.176,
                                    "este": 2.27}]}}
    assert phrase in _mcpb_text(tmp_path, lang, info)


def test_metal_distances_come_from_the_frcmod(tmp_path):
    from molechestra import mcpb as M
    f = tmp_path / "f.frcmod"
    _frcmod(f, {"Y1-M1": (39.4, 2.1260), "M1-Y5": (56.5, 2.0490)})
    assert M.metal_distances(f) == {"Y1-M1": 2.126, "M1-Y5": 2.049}


@pytest.mark.parametrize("lang,charges,recalc", [
    ("es", "cargas", "se recalcularon"),
    ("en", "charges", "were recalculated")])
def test_methods_distinguishes_transferred_charges_from_constants(
        tmp_path, lang, charges, recalc):
    """F96: with a transferred empirical site, ONLY the charges come from that
    site; the constants are from this system's geometry. 'methods' must not
    say that 'the parameters' were transferred."""
    info = {"especie": "ZN +2", "optimizado": False, "constantes": "2e",
            "angulo_agua": "gaff2",
            "transferido_de": {"origen": "w_5CPA_mcpb", "que": "cargas"}}
    t = _mcpb_text(tmp_path, lang, info)
    assert charges in t and recalc in t
    assert "w_5CPA_mcpb" in t
    # an old entry (without 'que') describes the old behaviour: everything transferred
    info["transferido_de"] = {"origen": "w_5CPA_mcpb"}
    assert recalc not in _mcpb_text(tmp_path, lang, info)


@pytest.mark.parametrize("lang,opt,hess,esp", [
    ("es", "optimizacion del modelo chico", "Hessiano", "ESP de Merz-Kollman"),
    ("en", "small-model optimisation", "Hessian", "Merz-Kollman ESP")])
def test_methods_with_transferred_charges_reduces_the_qm_to_the_esp(
        tmp_path, lang, opt, hess, esp):
    """F98: with transferred charges, the only thing that arrives from the donor
    is its ESP. On a site WITHOUT water, empirical and with opt (default angle
    seminario), it said 'optimizacion del modelo chico; ESP' for the donor and
    then 'se recalcularon ... sin QM ... y Hessiano (Seminario) para el H-O-H de
    esas aguas', waters that do not exist."""
    info = {"especie": "ZN +2 (multiplicidad 1): C:SG, C:SG, H:NE2",
            "optimizado": True, "constantes": "2e",
            "angulo_agua": "seminario",
            "transferido_de": {"origen": "w_donante", "que": "cargas"}}
    t = _mcpb_text(tmp_path, lang, info)
    assert esp in t
    assert opt not in t and hess not in t
    # own site (not transferred) without water: no H-O-H to state either
    info["transferido_de"] = None
    assert hess not in _mcpb_text(tmp_path, lang, info)
    # with water and Seminario, on an own site, the phrase is included
    info["especie"] += ", 1 W"
    assert hess in _mcpb_text(tmp_path, lang, info)


# --------------------------------------------------------------------------- #
# F87 (amendment): the water angle default follows the mode                    #
# --------------------------------------------------------------------------- #
def test_water_angle_default_follows_the_mode():
    """Without --mcpb-no-opt the small model is optimised, the Hessian is at a
    stationary point and Seminario is legitimate (it also covers the Zn). With
    --mcpb-fc empirical AND --mcpb-no-opt the Hessian would be at a NON
    stationary point (on 5CPA that same Hessian gave a negative Zn-O k) and
    EZAFF does not need it: there the default is the hw-ow-hw of gaff2.dat."""
    from types import SimpleNamespace

    from molechestra import mcpb as M

    def a(**kw):
        return SimpleNamespace(**{"mcpb_fc": None, "mcpb_no_opt": False,
                                  "mcpb_water_angle": None, **kw})

    assert M.water_angle(a()) == "seminario"
    assert M.water_angle(a(mcpb_fc="empirical")) == "seminario"
    assert M.water_angle(a(mcpb_no_opt=True)) == "seminario"
    assert M.water_angle(a(mcpb_fc="empirical",
                           mcpb_no_opt=True)) == "gaff2"
    # the explicit flag wins in both modes
    assert M.water_angle(a(mcpb_water_angle="gaff2")) == "gaff2"
    assert M.water_angle(a(mcpb_fc="empirical", mcpb_no_opt=True,
                           mcpb_water_angle="seminario")) == "seminario"
    assert M.water_angle(None) == "seminario"


def test_chemical_key_with_seminario_separates_gaff2():
    """With Seminario (constants '2') the whole frcmod is transferred, so the
    water angle method separates the chemical key."""
    sem = metal_mcpb.chemical_key(_site(), "ff14SB", "TIP3P", True,
                                   constants="2")[0]
    g = metal_mcpb.chemical_key(_site(), "ff14SB", "TIP3P", True,
                                 constants="2", water_angle_method="gaff2")[0]
    assert sem != g


def test_exact_key_records_the_method_used_not_the_default(tmp_path):
    """F100: the EXACT key (`metal_mcpb.clave_exacta`, now `exact_key`, the one
    for the full artefact) records the method that WAS USED with the literal
    value: absence == Seminario, presence == gaff2. An empirical + no-opt run
    without the flag resolves to gaff2 today and has the same key as explicit
    gaff2; with explicit Seminario it has the old key (unchanged for entries
    already stored)."""
    import hashlib
    from types import SimpleNamespace
    d = tmp_path
    (d / f"{metal_mcpb.GROUP}.pdb").write_text("ATOM\n")
    input_file = d / f"{metal_mcpb.GROUP}.in"
    input_file.write_text("group_name SITE\n")
    (d / "ZN.mol2").write_text("@<TRIPOS>MOLECULE\nZN\n")
    sites = _site()

    def k(**kw):
        a = SimpleNamespace(**{"mcpb_fc": None, "mcpb_no_opt": False,
                               "mcpb_water_angle": None, **kw})
        return metal_mcpb.exact_key(d, input_file, sites, a)

    # the usual recipe, written by hand: Seminario adds nothing
    h = hashlib.sha256()
    for f in (d / f"{metal_mcpb.GROUP}.pdb", input_file, d / "ZN.mol2"):
        h.update(f.read_bytes())
    h.update(metal_mcpb.RECIPE.encode())
    h.update(b"True")
    h.update(b"constantes=2e")
    old_key = h.hexdigest()[:16]
    assert k(mcpb_fc="empirical", mcpb_no_opt=True,
             mcpb_water_angle="seminario") == old_key
    # today's default (gaff2) and explicit gaff2: same key, different
    today = k(mcpb_fc="empirical", mcpb_no_opt=True)
    assert today == k(mcpb_fc="empirical", mcpb_no_opt=True,
                    mcpb_water_angle="gaff2")
    assert today != old_key
    # with opt the default is Seminario: equal to explicit Seminario
    assert k() == k(mcpb_water_angle="seminario") != k(mcpb_water_angle="gaff2")


def test_qm_with_hessian_serves_a_site_that_does_not_need_it(tmp_path):
    """The QM fingerprint marked 'sin_hessiano', so a folder with the Hessian
    AND the ESP was not usable for a run that only needs the ESP: the 57 min of
    ESP were repeated. What decides is whether the files are there."""
    from types import SimpleNamespace

    from molechestra import mcpb as M
    (tmp_path / "SITE_small_opt.com").write_text("x")
    (tmp_path / "SITE_large_mk.com").write_text("y")
    input_file = tmp_path / "SITE.in"
    input_file.write_text("group_name SITE\n")
    sem = SimpleNamespace(mcpb_fc=None, mcpb_no_opt=False,
                          mcpb_water_angle=None)
    gaff = SimpleNamespace(mcpb_fc="empirical", mcpb_no_opt=True,
                           mcpb_water_angle=None)
    assert M.needs_hessian(sem) and not M.needs_hessian(gaff)
    assert M._qm_fingerprint(tmp_path, input_file, sem) \
        != M._qm_fingerprint(tmp_path, input_file, gaff)      # no_opt changes
    gaff2_opt = SimpleNamespace(mcpb_fc="empirical", mcpb_no_opt=False,
                                mcpb_water_angle="gaff2")
    sem_opt = SimpleNamespace(mcpb_fc="empirical", mcpb_no_opt=False,
                              mcpb_water_angle="seminario")
    # the only difference is whether the Hessian is needed: the fingerprint does NOT change
    assert M._qm_fingerprint(tmp_path, input_file, gaff2_opt) \
        == M._qm_fingerprint(tmp_path, input_file, sem_opt)
