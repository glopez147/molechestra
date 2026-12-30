"""Heme c (HEC) through MCPB.py + Psi4 (2026-11-23, PROJECT §5.27 bis).

The site of 1HRC (horse heart cytochrome c): HEC 105 with the thioethers
Cys14@SG-CAB and Cys17@SG-CAC, His18@NE2 and Met80@SD on the Fe
(tests/fixtures/hec_1hrc_site.pdb, the PDB entry's own atoms).
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from molechestra import metalsites as ms
from molechestra import pdbio
from molechestra.errors import StageError

FIXTURE = Path(__file__).parent / "fixtures" / "hec_1hrc_site.pdb"
#: the _struct_conn covalent bonds of 1HRC.cif (auth numbering), as
#: modres.covalent_bonds returns them
COVALENT_1HRC = [
    {"chain1": "A", "res1": "CYS", "num1": 14, "atom1": "SG",
     "chain2": "A", "res2": "HEC", "num2": 105, "atom2": "CAB"},
    {"chain1": "A", "res1": "CYS", "num1": 17, "atom1": "SG",
     "chain2": "A", "res2": "HEC", "num2": 105, "atom2": "CAC"},
]


def _atoms():
    return list(pdbio.iter_atoms(FIXTURE))


def _detect(**kw):
    args = dict(keep_ions=False, zn_water=None, heme_state="fe3-ls",
                mcpb=True, covalent=COVALENT_1HRC)
    args.update(kw)
    return ms.detect(_atoms(), **args)


def test_thioethers_come_from_struct_conn():
    ats = _atoms()
    hec = [a for a in ats if a.resname == "HEC"]
    prot = [a for a in ats if a.record == "ATOM"]
    t = ms.heme_c_thioethers(hec, prot, COVALENT_1HRC)
    assert [(x["heme_atom"], x["resseq"]) for x in t] == [("CAB", 14),
                                                         ("CAC", 17)]
    assert 1.7 < t[0]["dist"] < 1.9 and 1.7 < t[1]["dist"] < 1.95


def test_heme_c_without_struct_conn_stops():
    with pytest.raises(StageError, match="_struct_conn"):
        _detect(covalent=[])


def test_heme_c_without_mcpb_says_there_is_no_package():
    # F901: see the note in tests/test_heme.py
    with pytest.raises(StageError, match="ships NO parameter package"):
        _detect(mcpb=False)


def test_heme_c_without_state_asks_for_it():
    with pytest.raises(StageError, match="--heme-state"):
        _detect(heme_state=None)


def test_heme_c_with_ignore_het_and_no_state_is_skipped_with_warning():
    sites, warnings = _detect(heme_state=None, ignore_het=True)
    assert sites == [] and "HEC" in warnings[0]


def test_thioether_to_a_non_cys_stops():
    bad = [dict(COVALENT_1HRC[0]), dict(COVALENT_1HRC[1], res1="HIS",
                                         atom1="NE2")]
    with pytest.raises(StageError, match="CAC-SG"):
        _detect(covalent=bad)


def test_heme_c_site_for_mcpb():
    (s,), _ = _detect()
    d = s.to_dict()
    assert d["paquete"] == "mcpb"
    fe, heme = d["residuos"]
    assert fe["carga_metal"] == 3 and fe["multiplicidad"] == 2
    assert heme["resname"] == "HEC" and heme["naa"] == "hemo_c"
    assert heme["carga_naa"] == -4
    names = [a["name"] for a in heme["atoms"]]
    # only the crystal heavy atoms of the heme, without the Fe: the Cys stay
    # whole in the chain (F78 partition; review of 2026-11-23)
    assert "FE" not in names and "SG" not in names and len(names) == 42
    t = heme["tioeteres"]
    assert [(x["resseq"], x["heme_atom"], x["link_h"]) for x in t] == [
        (14, "CAB", "HLB"), (17, "CAC", "HLC")]
    assert t[0]["sg_xyz"] == pytest.approx([48.096, 26.751, 0.185])
    # Fe(III) + heme -4 + His 0 + Met 0
    assert d["carga"] == -1
    classes = sorted(l["clase"] for l in d["ligandos"])
    assert classes == ["HD", "M", "P", "P", "P", "P", "T", "T"]
    assert "heme c" in d["descripcion"] and "Cys14/Cys17" in d["descripcion"]


def test_thioether_cys_are_forced_to_cyx_not_to_a_metal_bond():
    (s,), _ = _detect()
    ren = ms.protein_renames([s.to_dict()])
    t = [l for l in ren.values() if l["clase"] == "T"]
    assert {l["resseq"] for l in t} == {14, 17}
    assert ms.CLASS_STATE["T"] == "CYX"
    assert all(l["metal_atom"] is None and l["unidad"] is None for l in t)
    # the MCPB site gives its bonds in 'param', not here
    assert ms.bonds_of([s.to_dict()]) == []


def test_insertion_code_on_a_thioether_cys_stops():
    ats = _atoms()
    extra = [a for a in ats if a.resseq == 14 and a.name in ("N", "CA")]
    for a in extra:
        b = pdbio.Atom(a.record, 0, a.name, a.resname, a.chain, a.resseq,
                       a.x + 3.0, a.y, a.z, a.element)
        b.icode = "A"
        ats.append(b)
    with pytest.raises(StageError, match="insertion codes"):
        ms.detect(ats, keep_ions=False, zn_water=None, heme_state="fe3-ls",
                  mcpb=True, covalent=COVALENT_1HRC)


def test_strip_link_h_folds_charge_and_retypes(tmp_path):
    from molechestra import metal_mcpb, mol2io
    heme = [{"name": "C3B", "type": "cc", "charge": 0.05},
            {"name": "CAB", "type": "c3", "charge": 0.10},
            {"name": "CBB", "type": "c3", "charge": -0.30},
            {"name": "HAB", "type": "hc", "charge": 0.10},
            {"name": "HLB", "type": "hc", "charge": 0.12},
            {"name": "HBB1", "type": "hc", "charge": 0.10}]
    bonds = [(1, 2, "1"), (2, 3, "1"), (2, 4, "1"), (2, 5, "1"), (3, 6, "1")]
    f = tmp_path / "HEC.mol2"
    _mol2(f, heme, bonds, "HEC")
    metal_mcpb.strip_link_h(f, {"HLB": "CAB"})
    atoms, b = mol2io.read(f)
    q = {a["name"]: a["charge"] for a in atoms}
    ty = {a["name"]: a["type"] for a in atoms}
    assert "HLB" not in q and q["CAB"] == pytest.approx(0.22)
    assert sum(q.values()) == pytest.approx(sum(a["charge"] for a in heme))
    # the H of CAB (bonded to the S in the real molecule) is h1; the methyl
    # H of CBB is not touched
    assert ty["HAB"] == "h1" and ty["HBB1"] == "hc"
    assert len(b) == 4


def test_input_text_carries_the_additional_residues():
    from molechestra import metal_mcpb
    txt = metal_mcpb.input_text([100], ["FE.mol2"], ["HEC.mol2"], "ff14SB",
                                "TIP3P", 2, frcmods=["HEC.frcmod"],
                                additional=[15, 18])
    assert "additional_resids 15 18" in txt
    assert "additional_resids" not in metal_mcpb.input_text(
        [100], ["FE.mol2"], [], "ff14SB", "TIP3P", 2)


# --------------------------------------------------------------------------- #
# After MCPB: SG-heme bonds and their junction terms                          #
# --------------------------------------------------------------------------- #
def _mol2(path: Path, atoms: list, bonds: list, name: str) -> None:
    from molechestra import mol2io
    mol2io.write(path, [dict(id=i, x=0.0, y=0.0, z=0.0, **a)
                        for i, a in enumerate(atoms, 1)], bonds, name)


def test_heme_c_finish(tmp_path, monkeypatch):
    from molechestra import metal_mcpb
    import molechestra.shell as shell
    (s,), _ = _detect()
    site = s.to_dict()
    d = tmp_path / "mcpb"
    d.mkdir()
    heme = [{"name": "C3B", "type": "cc", "charge": 0.05},
            {"name": "CAB", "type": "c3", "charge": 0.10},
            {"name": "CBB", "type": "c3", "charge": -0.30},
            {"name": "HAB", "type": "h1", "charge": 0.10},
            {"name": "C3C", "type": "cc", "charge": 0.05},
            {"name": "CAC", "type": "c3", "charge": 0.10},
            {"name": "CBC", "type": "c3", "charge": -0.30},
            {"name": "HAC", "type": "h1", "charge": 0.10}]
    bonds = [(1, 2, "1"), (2, 3, "1"), (2, 4, "1"),
             (5, 6, "1"), (6, 7, "1"), (6, 8, "1")]
    _mol2(d / "HC1.mol2", heme, bonds, "HC1")
    # the Cys as MCPB units (RESP charges, same ff14SB types)
    cys = [{"name": n, "type": t, "charge": 0.0} for n, t in (
        ("CA", "CX"), ("CB", "2C"), ("HB2", "H1"), ("HB3", "H1"),
        ("SG", "S"))]
    _mol2(d / "CY1.mol2", cys, [], "CY1")
    _mol2(d / "CY2.mol2", cys, [], "CY2")
    seen = {}

    def fake_run(script, **kw):
        seen["frag"] = (d / "hemo_c_junction.mol2").read_text()
        (d / "hemo_c_junction_raw.frcmod").write_text(
            "remark\nMASS\n\nBOND\nS -c3  250.0  1.81\nCT-S   227.0  1.81\n\n"
            "ANGLE\n\nDIHE\n\nIMPROPER\n\nNONBON\n\n")
    monkeypatch.setattr(shell, "run_script", fake_run)
    # the CYX types of amino12.lib (AmberTools 26; read by _cyx_types)
    monkeypatch.setattr(metal_mcpb, "_cyx_types", lambda ff: {
        "CA": "CX", "CB": "2C", "HB2": "H1", "HB3": "H1", "SG": "S"})
    data = {"unidades": [
        {"chain": "A", "resseq": 14, "icode": "", "resname": "CYX",
         "unidad": "CY1"},
        {"chain": "A", "resseq": 17, "icode": "", "resname": "CYX",
         "unidad": "CY2"},
        {"chain": "A", "resseq": 18, "icode": "", "resname": "HID",
         "unidad": "HD1"}],
        "extra": [{"chain": "M", "resseq": 900, "icode": "", "resname": "FE1",
                   "atoms": [{"name": "FE"}]},
                  {"chain": "M", "resseq": 901, "icode": "", "resname": "HC1",
                   "atoms": [{"name": a["name"]} for a in heme]}],
        "mol2": [["HC1", "mcpb/HC1.mol2"], ["CY1", "mcpb/CY1.mol2"],
                 ["CY2", "mcpb/CY2.mol2"]], "frcmod": [], "bonds": [],
        "tipos": []}
    ctx = SimpleNamespace(work=tmp_path, args=SimpleNamespace())
    out = metal_mcpb.heme_c_finish(ctx, d, data, [site])
    # the fragment carries the Cys types and CAB's neighbours (two shells)
    for t in (" CX ", " 2C ", " H1 ", " S ", " cc ", " h1 "):
        assert t in seen["frag"]
    # only terms with a GAFF type are kept
    jf = (tmp_path / out["frcmod"][-1]).read_text()
    assert "S -c3" in jf and "CT-S " not in jf
    # the two SG-heme bonds, with the MCPB unit names
    assert sorted((b["a"]["resseq"], b["a"]["resname"], b["a"]["atom"],
                   b["b"]["resname"], b["b"]["atom"]) for b in out["bonds"]) \
        == [(14, "CY1", "SG", "HC1", "CAB"), (17, "CY2", "SG", "HC1", "CAC")]
    assert out["mol2"][0] == ["HC1", "mcpb/HC1.mol2"]


def test_heme_c_finish_does_nothing_without_heme_c(tmp_path):
    from molechestra import metal_mcpb
    data = {"unidades": [], "extra": [], "mol2": [], "frcmod": [],
            "bonds": []}
    ctx = SimpleNamespace(work=tmp_path, args=SimpleNamespace())
    assert metal_mcpb.heme_c_finish(ctx, tmp_path, data, [
        {"residuos": [{"resname": "FE"}]}]) == data


@pytest.mark.parametrize("lang,text", [
    ("es", "entraron a los modelos QM"),
    ("en", "entered the QM models")])
def test_methods_says_what_the_heme_c_model_is(tmp_path, lang, text):
    from molechestra.methods import Data, _text
    site = {"paquete": "mcpb", "descripcion": "heme c Fe(III) low spin "
            "(S = 1/2), axis His by NE2/Met by SD, thioethers Cys14/Cys17 "
            "(MCPB.py + Psi4)"}
    state = {"stages": {"separate": {"extra": {"metal_sites": [site]}}},
             "meta": {"mcpb_sitio": {"transferido_de": None}}}
    out = " ".join(_text(Data(tmp_path, state, lang), lang)[0])
    assert text in out and "parmchk2" in out
    site["descripcion"] = "heme b Fe(III) high spin (MCPB.py + Psi4)"
    out = " ".join(_text(Data(tmp_path, state, lang), lang)[0])
    assert text not in out


# --------------------------------------------------------------------------- #
# Multiheme: one heme computed, the equivalent ones receive its parameters    #
# --------------------------------------------------------------------------- #
def _two_hemes():
    import copy
    (s,), _ = _detect()
    a = s.to_dict()
    b = copy.deepcopy(a)
    for lig in b["ligandos"]:
        if "chain" in lig:
            lig["resseq"] += 100
    for r in b["residuos"]:
        r["resseq"] += 2
        for t in r.get("tioeteres", []):
            t["resseq"] += 100
    b["consume"] = [[c[0], c[1] + 100, c[2], c[3]] for c in b["consume"]]
    return a, b


def test_split_heme_c_keeps_one_for_the_qm():
    from molechestra import metal_mcpb
    a, b = _two_hemes()
    sites, clones = metal_mcpb.split_heme_c([a, b])
    assert sites == [a] and clones == [b]
    assert metal_mcpb.split_heme_c([a]) == ([a], [])


def test_split_heme_c_refuses_non_equivalent_hemes():
    from molechestra import metal_mcpb
    a, b = _two_hemes()
    b["residuos"][0]["multiplicidad"] = 6            # high spin
    with pytest.raises(StageError, match="not all equivalent"):
        metal_mcpb.split_heme_c([a, b])


def test_clone_heme_c_translates_units_residues_and_bonds(tmp_path):
    from molechestra import metal_mcpb
    a, b = _two_hemes()
    prot = []
    for off in (0, 100):
        for r, rn in ((13, "LYS"), (14, "CYX"), (15, "ALA"), (16, "GLN"),
                      (17, "CYX"), (18, "HID"), (19, "THR"), (79, "LYS"),
                      (80, "MET"), (81, "ILE")):
            n = len(prot) + 1
            prot.append(pdbio.format_atom(pdbio.Atom(
                "ATOM", n, "CA", rn, "A", r + off, 0.0, 0.0, 0.0, "C"),
                serial=n))
    (tmp_path / "protein_amber.pdb").write_text("\n".join(prot) + "\nEND\n")
    ctx = SimpleNamespace(work=tmp_path, args=SimpleNamespace(),
                          paths=SimpleNamespace(
                              protein_amber=tmp_path / "protein_amber.pdb"))

    def e(c, r, rn, at):
        return {"chain": c, "resseq": r, "icode": "", "resname": rn,
                "atom": at}
    fe0, hem0 = a["residuos"][0]["resseq"], a["residuos"][1]["resseq"]
    data = {"unidades": [
        {"chain": "A", "resseq": r, "icode": "", "resname": rn, "unidad": u}
        for r, rn, u in ((14, "CYX", "CX1"), (17, "CYX", "CX2"),
                         (18, "HID", "HD1"), (80, "MET", "MT1"))],
        "extra": [{"chain": "M", "resseq": fe0, "icode": "",
                   "resname": "FE1", "atoms": []},
                  {"chain": "M", "resseq": hem0, "icode": "",
                   "resname": "HC1", "atoms": []}],
        "bonds": [{"a": e("M", fe0, "FE1", "FE"), "b": e("A", 18, "HD1",
                                                         "NE2")},
                  {"a": e("A", 14, "CX1", "SG"), "b": e("M", hem0, "HC1",
                                                        "CAB")},
                  {"a": e("A", 13, "LYS", "C"), "b": e("A", 14, "CX1",
                                                       "N")},
                  {"a": e("A", 17, "CX2", "C"), "b": e("A", 18, "HD1",
                                                       "N")}],
        "mol2": [], "frcmod": []}
    out = metal_mcpb.clone_heme_c(ctx, data, a, [b])
    units = {(u["resseq"], u["unidad"]) for u in out["unidades"]}
    assert {(114, "CX1"), (117, "CX2"), (118, "HD1"), (180, "MT1")} <= units
    extra = {(x["resseq"], x["resname"]) for x in out["extra"]}
    assert {(fe0 + 2, "FE1"), (hem0 + 2, "HC1")} <= extra
    assert all(at["element"] != "H" for x in out["extra"][2:]
               for at in x["atoms"])

    def bond_set(bs):
        return {frozenset((x["resseq"], x["resname"], x["atom"])
                          for x in (bb["a"], bb["b"])) for bb in bs}
    new = bond_set(out["bonds"][4:])
    assert new == bond_set([
        {"a": e("M", fe0 + 2, "FE1", "FE"), "b": e("A", 118, "HD1", "NE2")},
        {"a": e("A", 114, "CX1", "SG"), "b": e("M", hem0 + 2, "HC1", "CAB")},
        {"a": e("A", 113, "LYS", "C"), "b": e("A", 114, "CX1", "N")},
        {"a": e("A", 117, "CX2", "C"), "b": e("A", 118, "HD1", "N")}])
    assert out["hemos_transferidos"]["a"][0]["hemo"] == "A:205"
    assert out["hemos_transferidos"]["origen"] == "A:105"


@pytest.mark.parametrize("lang,text", [("es", "se transfirieron a 3 hemo"),
                                       ("en", "were transferred to 3 heme")])
def test_methods_declares_the_transferred_hemes(tmp_path, lang, text):
    from molechestra.methods import Data, _text
    site = {"paquete": "mcpb", "descripcion": "heme c Fe(III) low spin "
            "(MCPB.py + Psi4)"}
    state = {"stages": {"separate": {"extra": {"metal_sites": [site]}}},
             "meta": {"mcpb_sitio": {"transferido_de": None,
                                     "hemos_transferidos": {
                                         "origen": "M9002",
                                         "a": [{}, {}, {}]}}}}
    out = " ".join(_text(Data(tmp_path, state, lang), lang)[0])
    assert text in out and "M9002" in out


def test_heme_reference_picks_the_computed_heme():
    from molechestra import metal_mcpb
    a, b = _two_hemes()
    sites, clones = metal_mcpb.split_heme_c([a, b], "A:205")
    assert sites == [b] and clones == [a]
    assert metal_mcpb.split_heme_c([a, b], None) == ([a], [b])


def test_heme_reference_must_be_one_of_the_hemes():
    from molechestra import metal_mcpb
    a, b = _two_hemes()
    with pytest.raises(StageError, match="not one of the hemes c"):
        metal_mcpb.split_heme_c([a, b], "A:999")
    with pytest.raises(StageError, match="is not the heme c"):
        metal_mcpb.split_heme_c([a], "A:205")
    with pytest.raises(StageError, match="no heme c"):
        metal_mcpb.split_heme_c([], "A:105")


def test_heme_reference_still_requires_equivalence():
    from molechestra import metal_mcpb
    a, b = _two_hemes()
    b["residuos"][0]["multiplicidad"] = 6
    with pytest.raises(StageError, match="not all equivalent"):
        metal_mcpb.split_heme_c([a, b], "A:205")


def test_heme_reference_is_a_param_stage_arg():
    from molechestra.state import STAGE_ARGS
    assert "heme_reference" in STAGE_ARGS["param"]


def test_methods_says_who_chose_the_computed_heme(tmp_path):
    from molechestra.methods import Data, _text
    site = {"paquete": "mcpb", "descripcion": "heme c (MCPB.py + Psi4)"}
    hc = {"origen": "A:110", "a": [{}], "elegido_por": "heme_reference"}
    state = {"stages": {"separate": {"extra": {"metal_sites": [site]}}},
             "meta": {"mcpb_sitio": {"hemos_transferidos": hc}}}
    assert "chosen by the user" in " ".join(
        _text(Data(tmp_path, state, "en"), "en")[0])
    hc["elegido_por"] = "primero"
    assert "first in the order" in " ".join(
        _text(Data(tmp_path, state, "en"), "en")[0])


def test_heme_reference_without_mcpb_heme_stops(tmp_path):
    """Review: --heme-reference with no MCPB site used to be ignored."""
    from molechestra import metal_mcpb
    paths = SimpleNamespace(metal_sites_json=tmp_path / "metal_sites.json",
                            bonds_json=tmp_path / "bonds.json")
    ctx = SimpleNamespace(paths=paths, work=tmp_path,
                          args=SimpleNamespace(heme_reference="A:105"))
    with pytest.raises(StageError, match="no heme c built with MCPB"):
        metal_mcpb.prepare(ctx)


def test_heme_sites_have_no_transferable_key():
    """Review: the --mcpb-reuse-similar branch cannot take a heme c (it would
    lose the transfer to the equivalent hemes): its chemical key is None."""
    from molechestra import metal_mcpb
    (s,), _ = _detect()
    assert metal_mcpb.chemical_key([s.to_dict()], "ff14SB", "TIP3P",
                                   True) is None
