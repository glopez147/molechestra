"""--lig-in-str RESNAME: the ligand already sits in the input structure
(F840 flow, F841 chemistry: --smiles > CCD > ask, F842 the chemistry on the
structure's heavy atoms). See ANALISIS.md F840-F842."""
from __future__ import annotations

import io
import json
import logging
from pathlib import Path

import pytest

from molechestra import cli, lig_in_str, pdbio, pipeline
from molechestra.errors import PreflightError, StageError, ValidationError

# benzamidine (BEN) of 3PTB (trypsin, Marquart et al. 1983), chain A 1,
# heavy atoms exactly as in the deposited mmCIF
BEN_XYZ = [
    ("C1", "C", -1.853, 14.311, 16.658), ("C2", "C", -2.107, 15.653, 16.758),
    ("C3", "C", -1.774, 16.341, 17.932), ("C4", "C", -1.175, 15.662, 19.005),
    ("C5", "C", -0.914, 14.295, 18.885), ("C6", "C", -1.257, 13.634, 17.708),
    ("C", "C", -2.193, 13.627, 15.496), ("N1", "N", -2.797, 14.235, 14.491),
    ("N2", "N", -1.762, 12.391, 15.309),
]
BEN_AMIDINIUM = "NC(=[NH2+])c1ccccc1"
BEN_NEUTRAL = "N=C(N)c1ccccc1"

#: the BEN definition as an RCSB entry mmCIF carries it (3PTB, abridged to
#: the columns molechestra reads)
BEN_CIF = """data_3PTB
#
loop_
_pdbx_audit_revision_history.ordinal
_pdbx_audit_revision_history.revision_date
1 1983-01-20
2 2024-11-20
#
loop_
_chem_comp.id
_chem_comp.type
_chem_comp.formula
BEN non-polymer 'C7 H8 N2'
#
loop_
_chem_comp_atom.comp_id
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.pdbx_aromatic_flag
BEN C1 C Y
BEN C2 C Y
BEN C3 C Y
BEN C4 C Y
BEN C5 C Y
BEN C6 C Y
BEN C C N
BEN N1 N N
BEN N2 N N
BEN H2 H N
BEN H3 H N
BEN H4 H N
BEN H5 H N
BEN H6 H N
BEN HN1 H N
BEN HN21 H N
BEN HN22 H N
#
loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
_chem_comp_bond.pdbx_aromatic_flag
BEN C1 C2 doub Y
BEN C1 C6 sing Y
BEN C1 C sing N
BEN C2 C3 sing Y
BEN C2 H2 sing N
BEN C3 C4 doub Y
BEN C3 H3 sing N
BEN C4 C5 sing Y
BEN C4 H4 sing N
BEN C5 C6 doub Y
BEN C5 H5 sing N
BEN C6 H6 sing N
BEN C N1 doub N
BEN C N2 sing N
BEN N1 HN1 sing N
BEN N2 HN21 sing N
BEN N2 HN22 sing N
#
"""


def _component(charged_n2: bool = False) -> str:
    """A CCD component file (files.rcsb.org/ligands), abridged, with the
    per-atom charge column."""
    atoms = [("C1", "C", 0), ("C2", "C", 0), ("C3", "C", 0), ("C4", "C", 0),
             ("C5", "C", 0), ("C6", "C", 0), ("C", "C", 0), ("N1", "N", 0),
             ("N2", "N", 0)]
    rows = "\n".join(f"BEN {n} {n} {e} {q}" for n, e, q in atoms)
    hs = "\n".join(f"BEN {h} {h} H 0" for h in
                   ("H2", "H3", "H4", "H5", "H6", "HN1", "HN21", "HN22"))
    bonds = BEN_CIF.split("_chem_comp_bond.pdbx_aromatic_flag\n")[1]
    return ("data_BEN\n#\n_chem_comp.id BEN\n"
            "_chem_comp.pdbx_modified_date 2011-06-04\n"
            "_chem_comp.formula 'C7 H8 N2'\n#\nloop_\n"
            "_chem_comp_atom.comp_id\n_chem_comp_atom.atom_id\n"
            "_chem_comp_atom.alt_atom_id\n_chem_comp_atom.type_symbol\n"
            "_chem_comp_atom.charge\n" + rows + "\n" + hs + "\n#\nloop_\n"
            "_chem_comp_bond.comp_id\n_chem_comp_bond.atom_id_1\n"
            "_chem_comp_bond.atom_id_2\n_chem_comp_bond.value_order\n"
            "_chem_comp_bond.pdbx_aromatic_flag\n" + bonds)


def _ctx(tmp_path: Path, *argv: str, cmd: str = "all"):
    args = cli.build_parser().parse_args([cmd, "-o", str(tmp_path), *argv])
    return pipeline.make_ctx(args)


def _atom(name, el, x, y, z, *, res="BEN", chain="A", num=1, rec="HETATM",
          alt=""):
    return pdbio.Atom(rec, 1, name, res, chain, num, x, y, z, el, altloc=alt)


def _protein_atoms():
    # two residues far from the ligand, only to have a receptor
    return [_atom("N", "N", 10.0, 0.0, 0.0, res="GLY", num=10, rec="ATOM"),
            _atom("CA", "C", 11.4, 0.0, 0.0, res="GLY", num=10, rec="ATOM"),
            _atom("C", "C", 12.0, 1.4, 0.0, res="GLY", num=10, rec="ATOM"),
            _atom("O", "O", 11.3, 2.4, 0.0, res="GLY", num=10, rec="ATOM")]


def _ben_atoms(chain="A", num=1, shift=0.0, alt=""):
    return [_atom(n, e, x + shift, y, z, chain=chain, num=num, alt=alt)
            for n, e, x, y, z in BEN_XYZ]


def _write_full(ctx, atoms):
    lines = []
    for i, a in enumerate(atoms, 1):
        line = pdbio.format_atom(a, serial=i)
        if a.altloc:
            line = line[:16] + a.altloc + line[17:]
        lines.append(line)
    ctx.paths.full_pdb.write_text("\n".join(lines) + "\nEND\n")
    return list(pdbio.iter_atoms(ctx.paths.full_pdb))


# =========================================================================== #
# F840 - the flag, its incompatibilities and the orchestration               #
# =========================================================================== #
def test_f840_cli_has_lig_in_str_and_no_long_alias():
    p = cli.build_parser()
    assert p.parse_args(["all", "--lig-in-str", "ben"]).lig_in_str == "ben"
    with pytest.raises(SystemExit):
        p.parse_args(["all", "--ligand-in-structure", "BEN"])


def test_f840_gui_offers_the_flag_and_activates_ligand_ref_copy():
    from molechestra import gui
    parser = cli.build_parser()
    cs = gui.fields(parser, "all")
    assert any(c.dest == "lig_in_str" for c in cs)
    v = {c.dest: c.initial for c in cs}
    assert not gui.active(cs, v)["ligand_ref_copy"]
    v["lig_in_str"] = "BEN"
    assert gui.active(cs, v)["ligand_ref_copy"]


@pytest.mark.parametrize("flags, name", [
    (["--extra-ligand", "CCO:ETH"], "--extra-ligand"),
    (["--use-pose", "2"], "--use-pose"),
    (["--select-by", "affinity"], "--select-by"),
    (["--n-lig-copies", "2"], "--n-lig-copies"),
    (["--flex-residues", "A:10"], "--flex-residues"),
    (["--no-ligand"], "--no-ligand"),
    (["--cofactor-resname", "BEN"], "--cofactor-resname"),
    (["--ligand-ref-resname", "NAP"], "--ligand-ref-resname"),
])
def test_f840_combinations_without_sense_abort(tmp_path, flags, name):
    ctx = _ctx(tmp_path, "--lig-in-str", "BEN", *flags)
    with pytest.raises(PreflightError, match=name):
        lig_in_str.check_options(ctx)


def test_f840_docking_parameters_only_warn(tmp_path, caplog):
    ctx = _ctx(tmp_path, "--lig-in-str", "BEN", "--exhaustiveness", "8",
               "--dock-engine", "vina-cpu")
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        lig_in_str.check_options(ctx)
    assert "--exhaustiveness" in caplog.text and "ignoring" in caplog.text


@pytest.mark.parametrize("stage", ["recprep", "dock"])
def test_f840_recprep_and_dock_are_skipped_and_recorded(tmp_path, monkeypatch,
                                                       caplog, stage):
    ctx = _ctx(tmp_path, "--lig-in-str", "BEN", "--smiles", BEN_AMIDINIUM)
    monkeypatch.setitem(pipeline.STAGE_FUNCS, stage,
                        lambda c: pytest.fail(f"{stage} must not run"))
    monkeypatch.setattr(pipeline, "for_stage", lambda *a, **k: pytest.fail(
        "no preflight (Vina/obabel) for a skipped stage"))
    with caplog.at_level(logging.INFO, logger="molechestra"):
        pipeline.run_stage(stage, ctx)
    assert "skipped" in caplog.text and "input structure" in caplog.text
    meta = json.loads((tmp_path / "state.json").read_text())["meta"]
    assert "--lig-in-str" in meta["skipped_stages"][stage]
    assert stage not in ctx.state.data["stages"]   # not a DONE stage


def test_f840_stale_docking_outputs_are_not_skip_existing(tmp_path):
    """A dock_out.pdbqt of an earlier docking in the same -o must not count
    as 'dock already done' once the pose comes from the structure."""
    ctx = _ctx(tmp_path, "--lig-in-str", "BEN", "--skip-existing")
    assert pipeline.should_skip("dock", ctx) is False


def test_f840_mode_survives_reentry_through_state(tmp_path):
    ctx = _ctx(tmp_path)
    assert not lig_in_str.active(ctx)
    ctx.state.set_meta(lig_in_str="BEN")
    assert lig_in_str.active(ctx)


@pytest.mark.parametrize("cmd", ["redock", "modes", "crossdock", "batch"])
def test_f840_docking_subcommands_are_rejected(tmp_path, cmd):
    ctx = _ctx(tmp_path, "--lig-in-str", "BEN")
    with pytest.raises(PreflightError, match="no docking"):
        lig_in_str.reject_command(ctx, cmd)


def test_f840_all_without_smiles_reaches_separate(tmp_path, monkeypatch):
    """F841: without --smiles 'all' no longer aborts before reading the
    structure: the CCD may give the chemistry, or it is asked for after
    'separate'."""
    ran = []
    ctx = _ctx(tmp_path, "--lig-in-str", "BEN", "--to", "separate")
    monkeypatch.setattr(pipeline, "run_stage",
                        lambda stage, c: ran.append(stage))
    pipeline.run_all(ctx)
    assert ran == ["separate"]


def test_f840_separate_does_not_ask_for_fpocket(tmp_path):
    """Found by the 3PTB e2e: an apo system with --lig-in-str and no
    --center-on was asked for fpocket, which only finds a cavity to dock."""
    from molechestra.preflight import needs_fpocket
    assert needs_fpocket(_ctx(tmp_path).args)              # apo, docking
    assert not needs_fpocket(_ctx(tmp_path, "--lig-in-str", "BEN").args)


def test_f840_ligprep_does_not_need_meeko(tmp_path, monkeypatch):
    from molechestra import preflight
    seen = []
    monkeypatch.setattr(preflight, "check_env", lambda strict=False: None)
    monkeypatch.setattr(preflight, "check_binaries", seen.extend)
    monkeypatch.setattr(preflight, "check_module", lambda *a, **k: None,
                        raising=False)
    try:
        preflight.for_stage("ligprep",
                            args=_ctx(tmp_path, "--lig-in-str", "BEN").args)
    except Exception:  # noqa: BLE001 - only the binary list matters here
        pass
    assert "mk_prepare_ligand.py" not in seen


def test_f840_center_defaults_to_the_ligand(tmp_path):
    from molechestra.s01_separate import _center_mode
    ctx = _ctx(tmp_path, "--lig-in-str", "BEN")
    assert _center_mode(ctx.args, apo=True) == "ligand"


def test_f840_extract_writes_heavy_atoms_and_provenance(tmp_path):
    ctx = _ctx(tmp_path, "--lig-in-str", "ben")
    hs = [_atom("H2", "H", -2.5, 16.1, 15.9), _atom("HN1", "H", -3.0,
                                                    15.2, 14.6)]
    atoms = _write_full(ctx, _protein_atoms() + _ben_atoms() + hs)
    info = lig_in_str.extract(ctx, atoms)
    assert info["resname"] == "BEN" and info["copy"] == "A:1"
    assert info["n_heavy"] == 9 and info["heavy_formula"] == "C7 N2"
    assert info["input_h_dropped"] == 2
    raw = list(pdbio.iter_atoms(ctx.paths.lig_struct_raw))
    assert [(a.name, a.x, a.y, a.z) for a in raw] == \
        [(n, x, y, z) for n, _e, x, y, z in BEN_XYZ]
    assert info["md5"] == lig_in_str.md5(ctx.paths.lig_struct_raw)


def test_f840_several_copies_abort_listing_them(tmp_path):
    ctx = _ctx(tmp_path, "--lig-in-str", "BEN")
    atoms = _write_full(ctx, _protein_atoms() + _ben_atoms()
                        + _ben_atoms(chain="B", num=2, shift=30.0))
    with pytest.raises(PreflightError, match="(?s)A:1, B:2.*--ligand-ref-copy"):
        lig_in_str.extract(ctx, atoms)


def test_f840_ligand_ref_copy_chooses_the_copy(tmp_path):
    ctx = _ctx(tmp_path, "--lig-in-str", "BEN", "--ligand-ref-copy", "B")
    atoms = _write_full(ctx, _protein_atoms() + _ben_atoms()
                        + _ben_atoms(chain="B", num=2, shift=30.0))
    info = lig_in_str.extract(ctx, atoms)
    assert info["copy"] == "B:2"
    raw = list(pdbio.iter_atoms(ctx.paths.lig_struct_raw))
    assert raw[0].x == pytest.approx(BEN_XYZ[0][2] + 30.0)


def test_f840_missing_resname_aborts_listing_hetatm(tmp_path):
    ctx = _ctx(tmp_path, "--lig-in-str", "XYZ")
    atoms = _write_full(ctx, _protein_atoms() + _ben_atoms())
    with pytest.raises(PreflightError, match="(?s)no residue 'XYZ'.*BEN"):
        lig_in_str.extract(ctx, atoms)


def test_f840_altloc_follows_f8_and_is_recorded(tmp_path, caplog):
    ctx = _ctx(tmp_path, "--lig-in-str", "BEN")
    _write_full(ctx, _protein_atoms() + _ben_atoms(alt="A")
                + _ben_atoms(alt="B", shift=0.5))
    atoms = list(pdbio.iter_atoms(ctx.paths.full_pdb))
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        info = lig_in_str.extract(ctx, atoms)
    # same occupancy in both: F8 keeps the first, and says it is arbitrary
    assert info["altloc"] == {"present": ["A", "B"], "kept": ["A"],
                              "chosen": "A", "tie": ["A", "B"]}
    assert info["n_heavy"] == 9
    assert "alternate conformations" in caplog.text
    assert "SAME mean occupancy" in caplog.text


def test_f843_partial_occupancy_is_warned_and_recorded(tmp_path, caplog):
    ctx = _ctx(tmp_path, "--lig-in-str", "BEN")
    _write_full(ctx, _protein_atoms() + _ben_atoms())
    txt = ctx.paths.full_pdb.read_text().splitlines()
    txt = [ln[:54] + "  0.60" + ln[60:] if " BEN " in ln else ln
           for ln in txt]
    ctx.paths.full_pdb.write_text("\n".join(txt) + "\n")
    atoms = list(pdbio.iter_atoms(ctx.paths.full_pdb))
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        info = lig_in_str.extract(ctx, atoms)
    assert info["occupancy"] == 0.6
    assert "occupancy of 0.60" in caplog.text


def _pdb_with_link(tmp_path, partner_res, partner_atom, partner_el):
    s = tmp_path / "in.pdb"
    # PDB v3.3 LINK columns: name 13-16, resName 18-20, chain 22,
    # resSeq 23-26; partner name 43-46, resName 48-50, chain 52, resSeq 53-56
    c = [" "] * 80
    for start, text in ((0, "LINK"), (13, "C"), (17, "BEN"), (21, "A"),
                        (25, "1"), (43, partner_atom), (47, partner_res),
                        (51, "A"), (54, "10")):
        c[start:start + len(text)] = text
    link = "".join(c).rstrip()
    body = [pdbio.format_atom(a, serial=i) for i, a in enumerate(
        _protein_atoms() + _ben_atoms()
        + [_atom(partner_atom, partner_el, -3.0, 12.0, 14.0, res=partner_res,
                 num=10, rec="ATOM")], 1)]
    s.write_text(link + "\n" + "\n".join(body) + "\nEND\n")
    return s


def test_f840_covalent_ligand_aborts(tmp_path):
    s = _pdb_with_link(tmp_path, "CYS", "SG", "S")
    ctx = _ctx(tmp_path, "--lig-in-str", "BEN", "--structure", str(s))
    atoms = _write_full(ctx, list(pdbio.iter_atoms(s)))
    with pytest.raises(PreflightError, match="(?s)COVALENTLY.*CYS A10"):
        lig_in_str.extract(ctx, atoms)


def test_f840_metal_coordination_link_is_not_covalent(tmp_path):
    s = _pdb_with_link(tmp_path, " ZN", "ZN", "ZN")
    assert lig_in_str._link_records(s)[0]["res2"] == "ZN"
    ctx = _ctx(tmp_path, "--lig-in-str", "BEN", "--structure", str(s))
    atoms = [a for a in _write_full(ctx, list(pdbio.iter_atoms(s)))]
    assert lig_in_str.extract(ctx, atoms)["n_heavy"] == 9


def test_f840_methods_say_no_docking_and_where_the_pose_came_from(tmp_path):
    from molechestra import methods
    state = {"meta": {"ligand_smiles": BEN_AMIDINIUM},
             "stages": {
                 "separate": {"extra": {"structure_original": "3PTB.cif"}},
                 "ligprep": {"extra": {"seed": 42, "pose_from_structure": {
                     "chemistry_source": "smiles", "resname": "BEN"}}},
                 "placepose": {"extra": {
                     "select_by": "input-structure",
                     "pose_source": {"resname": "BEN", "copy": "A:1"}}}}}
    for lang, words in (("en", ("No docking was performed",
                                "residue BEN (A:1)", "3PTB.cif",
                                "used only for the parameterisation")),
                        ("es", ("No se hizo docking", "BEN (A:1)"))):
        paragraphs, _ = methods._text(methods.Data(tmp_path, state, lang),
                                      lang)
        txt = "\n".join(paragraphs)
        for w in words:
            assert w in txt, (lang, w)
        assert "AutoDock Vina" not in txt


def test_f841_methods_declare_the_ccd_chemistry(tmp_path):
    from molechestra import methods
    state = {"meta": {"ligand_smiles": BEN_NEUTRAL, "ligand_chemistry": {
                 "source": "ccd", "ccd_code": "BEN", "ccd": {
                     "file": "3PTB.cif", "date": "2024-11-20",
                     "md5": "abc"}}},
             "stages": {"ligprep": {"extra": {"seed": 42,
                                              "pose_from_structure": {
                                                  "chemistry_source": "ccd"}}},
                        "placepose": {"extra": {
                            "select_by": "input-structure",
                            "pose_source": {"resname": "BEN"}}}}}
    paragraphs, _ = methods._text(methods.Data(tmp_path, state, "en"), "en")
    txt = "\n".join(paragraphs)
    assert "Chemical Component Dictionary (3PTB.cif, 2024-11-20, md5 abc)" \
        in txt
    assert "not necessarily the predominant species" in txt


# =========================================================================== #
# F841 - the chemistry: --smiles > CCD > ask                                  #
# =========================================================================== #
def _info():
    return {"resname": "BEN", "copy": "A:1", "n_heavy": 9,
            "heavy_formula": "C7 N2"}


def test_f841_ccd_readers_take_atoms_and_bonds_with_h(tmp_path):
    from molechestra import ccd
    f = tmp_path / "x.cif"
    f.write_text(BEN_CIF)
    d = ccd.component_definition(f, "ben")
    assert len(d["atoms"]) == 17 and len(d["bonds"]) == 17
    assert {a["element"] for a in d["atoms"]} == {"C", "N", "H"}
    assert d["atoms"][0]["charge"] is None      # the entry file has none
    assert ccd.read_loop(f, "_pdbx_audit_revision_history")[-1][
        "revision_date"] == "2024-11-20"


def test_f841_smiles_from_definition_follows_the_ccd_hydrogens():
    pytest.importorskip("rdkit")
    from rdkit import Chem

    from molechestra import ccd
    f = Path(__file__).parent / "_f841_tmp.cif"
    try:
        f.write_text(BEN_CIF)
        smi, q = lig_in_str.smiles_from_definition(
            ccd.component_definition(f, "BEN"))
    finally:
        f.unlink(missing_ok=True)
    assert q == 0
    assert Chem.CanonSmiles(smi) == Chem.CanonSmiles(BEN_NEUTRAL)
    # an extra H on N1 (amidinium) gives +1 by valence: the charge follows
    # the hydrogens of the definition, it is not assumed
    d = {"atoms": [{"name": "N", "element": "N", "charge": None}]
         + [{"name": f"H{i}", "element": "H", "charge": None}
            for i in range(4)],
         "bonds": [{"a1": "N", "a2": f"H{i}", "order": 1} for i in range(4)],
         "formula": "H4 N 1"}
    assert lig_in_str.smiles_from_definition(d)[1] == 1
    with pytest.raises(ValueError, match="no hydrogens"):
        lig_in_str.smiles_from_definition(
            {"atoms": [{"name": "C", "element": "C", "charge": None}],
             "bonds": []})


def test_f841_smiles_wins_over_a_ccd_definition(tmp_path, caplog):
    f = tmp_path / "in.cif"
    f.write_text(BEN_CIF)
    ctx = _ctx(tmp_path, "--lig-in-str", "BEN", "--structure", str(f),
               "--smiles", BEN_AMIDINIUM)
    with caplog.at_level(logging.INFO, logger="molechestra"):
        rec = lig_in_str.resolve_chemistry(
            ctx, _info(), urlopen=lambda *a, **k: pytest.fail("no network"))
    assert rec == {"source": "smiles", "smiles": BEN_AMIDINIUM}
    assert ctx.args.smiles == BEN_AMIDINIUM
    assert "priority" in caplog.text


def test_f841_ccd_definition_is_the_default_with_a_warning(tmp_path, caplog):
    pytest.importorskip("rdkit")
    from rdkit import Chem
    f = tmp_path / "in.cif"
    f.write_text(BEN_CIF)
    ctx = _ctx(tmp_path, "--lig-in-str", "BEN", "--structure", str(f))
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        rec = lig_in_str.resolve_chemistry(
            ctx, _info(), urlopen=lambda *a, **k: pytest.fail("no network"))
    assert rec["source"] == "ccd" and rec["formal_charge"] == 0
    assert Chem.CanonSmiles(ctx.args.smiles) == Chem.CanonSmiles(BEN_NEUTRAL)
    assert rec["ccd"]["md5"] == lig_in_str.md5(f)
    assert rec["ccd"]["date"] == "2024-11-20"
    assert "IDEAL component" in caplog.text and "pH 7.4" in caplog.text
    assert "--smiles" in caplog.text


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_f841_ccd_component_is_downloaded_once_and_cached(tmp_path):
    pytest.importorskip("rdkit")
    pdb = tmp_path / "in.pdb"                 # a .pdb carries no CCD
    pdb.write_text("END\n")
    calls = []

    def opener(url, timeout=None):
        calls.append(url)
        return _Resp(_component().encode())
    for _ in range(2):
        ctx = _ctx(tmp_path, "--lig-in-str", "BEN", "--structure", str(pdb))
        rec = lig_in_str.resolve_chemistry(ctx, _info(), urlopen=opener)
        assert rec["source"] == "ccd"
    assert calls == [lig_in_str.CCD_URL.format(code="BEN")]
    assert (tmp_path / "ccd" / "BEN.cif").exists()
    assert rec["ccd"]["date"] == "2011-06-04"
    assert rec["ccd"]["url"].endswith("/BEN.cif")


def test_f841_unknown_resname_non_interactive_says_what_it_read(
        tmp_path, monkeypatch, caplog):
    pdb = tmp_path / "in.pdb"
    pdb.write_text("END\n")
    monkeypatch.setattr(lig_in_str, "_is_interactive", lambda: False)

    def offline(url, timeout=None):
        raise OSError("network disabled in the tests")
    ctx = _ctx(tmp_path, "--lig-in-str", "BEN", "--structure", str(pdb))
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        with pytest.raises(PreflightError) as e:
            lig_in_str.resolve_chemistry(ctx, _info(), urlopen=offline)
    msg = str(e.value)
    assert "BEN A:1, 9 heavy atoms (C7 N2)" in msg
    assert "--smiles" in msg and "could not be downloaded" in msg
    assert "BEN.cif" in caplog.text            # where to put it by hand


def test_f841_unknown_resname_interactive_asks_after_reading(
        tmp_path, monkeypatch, capsys):
    pytest.importorskip("rdkit")
    pdb = tmp_path / "in.pdb"
    pdb.write_text("END\n")
    monkeypatch.setattr(lig_in_str, "_is_interactive", lambda: True)
    asked = []
    monkeypatch.setattr(lig_in_str, "_input",
                        lambda prompt: asked.append(prompt) or BEN_AMIDINIUM)
    ctx = _ctx(tmp_path, "--lig-in-str", "BEN", "--structure", str(pdb))
    rec = lig_in_str.resolve_chemistry(
        ctx, _info(), urlopen=lambda *a, **k: _Resp(b"<html>not found"))
    assert rec == {"source": "interactive", "smiles": BEN_AMIDINIUM}
    assert ctx.args.smiles == BEN_AMIDINIUM and asked
    assert "9 heavy atoms (C7 N2)" in capsys.readouterr().out


def test_f841_interactive_empty_answer_stops(tmp_path, monkeypatch):
    pdb = tmp_path / "in.pdb"
    pdb.write_text("END\n")
    monkeypatch.setattr(lig_in_str, "_is_interactive", lambda: True)
    monkeypatch.setattr(lig_in_str, "_input", lambda prompt: "")
    ctx = _ctx(tmp_path, "--lig-in-str", "BEN", "--structure", str(pdb))
    with pytest.raises(PreflightError, match="Add --smiles"):
        lig_in_str.resolve_chemistry(
            ctx, _info(), urlopen=lambda *a, **k: _Resp(b"nope"))


# =========================================================================== #
# F842 - the chemistry on the structure's heavy atoms                         #
# =========================================================================== #
def test_f842_heavy_atoms_are_kept_exactly(tmp_path):
    pytest.importorskip("rdkit")
    out = lig_in_str.build_pose(BEN_AMIDINIUM, _ben_atoms(), "BEN")
    m = out["mol"]
    conf = m.GetConformer()
    for i, (_n, _e, x, y, z) in enumerate(BEN_XYZ):
        p = conf.GetAtomPosition(i)
        assert (p.x, p.y, p.z) == pytest.approx((x, y, z), abs=1e-9)
    assert out["max_heavy_dev"] == 0.0
    assert out["formal_charge"] == 1 and out["n_h"] == 9
    rep = lig_in_str.heavy_dev_vs_structure(
        [(x, e, list(conf.GetAtomPosition(i)))
         for i, (x, (_n, e, *_r)) in enumerate(zip(_ben_atoms(), BEN_XYZ))])
    assert rep["max_dev"] == pytest.approx(0.0) and rep["n"] == 9
    assert rep["wrong_element"] == []


def test_f842_the_charge_and_h_come_from_the_smiles_not_the_geometry():
    pytest.importorskip("rdkit")
    neutral = lig_in_str.build_pose(BEN_NEUTRAL, _ben_atoms(), "BEN")
    charged = lig_in_str.build_pose(BEN_AMIDINIUM, _ben_atoms(), "BEN")
    assert (neutral["formal_charge"], neutral["n_h"]) == (0, 8)
    assert (charged["formal_charge"], charged["n_h"]) == (1, 9)


@pytest.mark.parametrize("smiles, why", [
    ("NC(=N)c1ccc(C)cc1", "not those of the chemistry"),   # one atom more
    ("N#Cc1ccccc1", "not those of the chemistry"),          # one fewer
    ("NC(=O)c1ccccc1", "not those of the chemistry"),       # O for N
])
def test_f842_heavy_atom_mismatch_aborts(smiles, why):
    pytest.importorskip("rdkit")
    with pytest.raises(StageError, match=why):
        lig_in_str.build_pose(smiles, _ben_atoms(), "BEN")


def test_f842_missing_atom_in_the_structure_aborts():
    pytest.importorskip("rdkit")
    with pytest.raises(StageError, match="missing atoms"):
        lig_in_str.build_pose(BEN_AMIDINIUM, _ben_atoms()[:-1], "BEN")


def test_f842_same_formula_other_isomer_aborts():
    """C7N2 with H: 2-aminobenzonitrile-like connectivity is not benzamidine
    (same heavy formula, other graph)."""
    pytest.importorskip("rdkit")
    with pytest.raises(StageError):
        lig_in_str.build_pose("Nc1ccccc1C#N", _ben_atoms(), "BEN")


def _chiral_atoms():
    """Alanine heavy atoms at an RDKit (S) geometry, as a 'crystal'."""
    from rdkit import Chem
    from rdkit.Chem import AllChem
    m = Chem.AddHs(Chem.MolFromSmiles("C[C@H](N)C(=O)O"))
    AllChem.EmbedMolecule(m, randomSeed=42)
    conf = m.GetConformer()
    out = []
    for a in m.GetAtoms():
        if a.GetAtomicNum() == 1:
            continue
        p = conf.GetAtomPosition(a.GetIdx())
        out.append(_atom(f"{a.GetSymbol()}{a.GetIdx() + 1}", a.GetSymbol(),
                         round(p.x, 3), round(p.y, 3), round(p.z, 3),
                         res="ALX"))
    return out


def test_f842_unspecified_stereo_is_taken_from_the_structure():
    pytest.importorskip("rdkit")
    from rdkit import Chem
    out = lig_in_str.build_pose("CC(N)C(=O)O", _chiral_atoms(), "ALX")
    assert out["adopted"] and out["adopted"][0].endswith("S")
    assert Chem.CanonSmiles(out["smiles"]) == \
        Chem.CanonSmiles("C[C@H](N)C(=O)O")


def test_f842_hydrogen_positions_decide_no_stereo():
    """Found in the 3PTB e2e (CCD route): the neutral amidine C=N-H got an
    E/Z in the effective SMILES from where AddHs put the imine H. Only the
    heavy atoms of the structure may fix stereo."""
    pytest.importorskip("rdkit")
    from rdkit import Chem
    out = lig_in_str.build_pose(BEN_NEUTRAL, _ben_atoms(), "BEN")
    assert "/" not in out["smiles"] and "\\" not in out["smiles"]
    assert Chem.CanonSmiles(out["smiles"]) == Chem.CanonSmiles(BEN_NEUTRAL)
    assert out["adopted"] == []


def test_f842_specified_stereo_against_the_structure_aborts():
    pytest.importorskip("rdkit")
    with pytest.raises(StageError, match="ANOTHER stereoisomer"):
        lig_in_str.build_pose("C[C@@H](N)C(=O)O", _chiral_atoms(), "ALX")


def test_f842_docked_hydrogens_are_dropped_and_rebuilt(tmp_path):
    """A docking output carries its own H (here a wrong count): they are
    dropped in 'separate' and the SMILES decides how many there are."""
    pytest.importorskip("rdkit")
    ctx = _ctx(tmp_path, "--lig-in-str", "BEN")
    hs = [_atom(f"H{i}", "H", -2.0 + 0.1 * i, 12.0, 15.0) for i in range(5)]
    atoms = _write_full(ctx, _ben_atoms() + hs)
    info = lig_in_str.extract(ctx, atoms)
    assert info["input_h_dropped"] == 5
    raw = list(pdbio.iter_atoms(ctx.paths.lig_struct_raw))
    out = lig_in_str.build_pose(BEN_AMIDINIUM, raw, "BEN")
    assert out["n_h"] == 9


# --------------------------------------------------------------------------- #
# ligprep + placepose on the structure's pose (RDKit, no AmberTools)          #
# --------------------------------------------------------------------------- #
def _mol2_from_smiles(path: Path, smiles: str, resname="LIG"):
    """A .mol2 like antechamber's (names = ELEMENT+index, GAFF-like types),
    from an ETKDG conformer: the parameterisation conformer of the pipeline,
    in ANOTHER atom order and geometry than the structure."""
    from rdkit import Chem
    from rdkit.Chem import AllChem
    m = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(m, randomSeed=7)
    conf = m.GetConformer()
    count: dict = {}
    names = []
    for a in m.GetAtoms():
        count[a.GetSymbol()] = count.get(a.GetSymbol(), 0) + 1
        names.append(f"{a.GetSymbol()}{count[a.GetSymbol()]}")
    lines = ["@<TRIPOS>MOLECULE", resname,
             f"{m.GetNumAtoms()} {m.GetNumBonds()} 1 0 0", "SMALL",
             "USER_CHARGES", "", "@<TRIPOS>ATOM"]
    for a in m.GetAtoms():
        p = conf.GetAtomPosition(a.GetIdx())
        lines.append(f"{a.GetIdx() + 1:>7} {names[a.GetIdx()]:<4} "
                     f"{p.x:10.4f} {p.y:10.4f} {p.z:10.4f} "
                     f"{a.GetSymbol().lower():<3} 1 {resname} 0.0000")
    lines.append("@<TRIPOS>BOND")
    for b in m.GetBonds():
        bt = {1.0: "1", 2.0: "2", 3.0: "3", 1.5: "ar"}[b.GetBondTypeAsDouble()]
        lines.append(f"{b.GetIdx() + 1:>6} {b.GetBeginAtomIdx() + 1:>5} "
                     f"{b.GetEndAtomIdx() + 1:>5} {bt}")
    path.write_text("\n".join(lines) + "\n")
    return names


def test_f840_placepose_writes_the_structure_pose_in_lib_order(tmp_path):
    pytest.importorskip("rdkit")
    pytest.importorskip("numpy")
    from molechestra import s07_placepose
    ctx = _ctx(tmp_path, "--lig-in-str", "BEN", "--smiles", BEN_AMIDINIUM)
    atoms = _write_full(ctx, _ben_atoms())
    lig_in_str.extract(ctx, atoms)
    built = lig_in_str.build_pose(BEN_AMIDINIUM, list(pdbio.iter_atoms(
        ctx.paths.lig_struct_raw)), "BEN")
    lig_in_str.write_pose(built["mol"], ctx.paths.lig_struct_sdf)
    names = _mol2_from_smiles(ctx.paths.lig_mol2, "c1ccc(cc1)C(N)=[NH2+]")
    ctx.state.record("ligprep", extra={"pose_from_structure": {
        "resname": "BEN", "copy": "A:1", "chemistry_source": "smiles"}})
    s07_placepose.placepose(ctx)
    placed = list(pdbio.iter_atoms(ctx.paths.lig_pose))
    assert [a.name for a in placed] == names          # names of the .lib
    heavy = {(round(a.x, 3), round(a.y, 3), round(a.z, 3))
             for a in placed if a.element != "H"}
    assert heavy == {(x, y, z) for _n, _e, x, y, z in BEN_XYZ}
    st = ctx.state.data["stages"]["placepose"]["extra"]
    assert st["select_by"] == "input-structure"
    assert st["heavy_rmsd_vs_structure_A"] == 0.0
    assert st["pose_source"]["copy"] == "A:1"
    table = json.loads(ctx.paths.pose_table.read_text())
    assert table["chosen_pose"] == 1 and table["rows"][0]["affinity"] is None


def test_f840_placepose_refuses_a_pose_that_is_not_the_structure(tmp_path):
    pytest.importorskip("rdkit")
    pytest.importorskip("numpy")
    from molechestra import s07_placepose
    ctx = _ctx(tmp_path, "--lig-in-str", "BEN", "--smiles", BEN_AMIDINIUM)
    _write_full(ctx, _ben_atoms())
    lig_in_str.extract(ctx, list(pdbio.iter_atoms(ctx.paths.full_pdb)))
    moved = _ben_atoms(shift=1.0)            # an sdf that is not the file's
    built = lig_in_str.build_pose(BEN_AMIDINIUM, moved, "BEN")
    lig_in_str.write_pose(built["mol"], ctx.paths.lig_struct_sdf)
    _mol2_from_smiles(ctx.paths.lig_mol2, BEN_AMIDINIUM)
    with pytest.raises(ValidationError, match="not the pose of the structure"):
        s07_placepose.placepose(ctx)


# =========================================================================== #
# F843 - the scientific review (revisor-cientifico, 17/12)                    #
# =========================================================================== #
def _atoms_from_rdkit(smiles, seed=42, res="LIG"):
    """Heavy atoms (pdbio.Atom, names El+index) of an ETKDG conformer."""
    from rdkit import Chem
    from rdkit.Chem import AllChem
    m = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(m, randomSeed=seed)
    c = m.GetConformer()
    out = []
    for a in m.GetAtoms():
        if a.GetAtomicNum() == 1:
            continue
        pos = c.GetAtomPosition(a.GetIdx())
        out.append(_atom(f"{a.GetSymbol()}{a.GetIdx() + 1}", a.GetSymbol(),
                         pos.x, pos.y, pos.z, res=res))
    return out


def test_f843_symmetric_cooh_h_goes_where_the_geometry_says(caplog):
    """Benzoic acid: which O carries the H was decided by the atom order
    (RDKit's first match, a warning only on stderr). Now the C-O single bond
    is the long one, and the choice is warned and returned."""
    pytest.importorskip("rdkit")
    atoms = _atoms_from_rdkit("OC(=O)c1ccccc1")     # O1 has the H here
    o_h, o_d = atoms[0], atoms[2]
    c = atoms[1]

    def dist(p, q):
        return ((p.x - q.x) ** 2 + (p.y - q.y) ** 2 + (p.z - q.z) ** 2) ** .5
    assert dist(c, o_h) > dist(c, o_d)
    # the SMILES written the other way round: the H must still go on O1
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        out = lig_in_str.build_pose("O=C(O)c1ccccc1", atoms, "BZA")
    mol = out["mol"]
    assert mol.GetAtomWithIdx(0).GetTotalNumHs(includeNeighbors=True) == 1
    assert mol.GetAtomWithIdx(2).GetTotalNumHs(includeNeighbors=True) == 0
    assert out["symmetric_choice"]["differs_at"] == ["O1", "O3"]
    assert "chemically different ways" in caplog.text


def test_f843_resonance_forms_are_not_a_choice(caplog):
    """A carboxylate or an amidinium: moving the charge with the H fixed is
    the same species, nothing to warn."""
    pytest.importorskip("rdkit")
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        out = lig_in_str.build_pose("[O-]C(=O)c1ccccc1",
                                    _atoms_from_rdkit("[O-]C(=O)c1ccccc1"))
        out2 = lig_in_str.build_pose(BEN_AMIDINIUM, _ben_atoms(), "BEN")
    assert out["symmetric_choice"] is None
    assert out2["symmetric_choice"] is None
    assert "chemically different" not in caplog.text


def _ccd_def_with_stereo(stereo):
    """L-alanine as an entry mmCIF carries it, with its R/S column."""
    atoms = [("N", "N", None), ("CA", "C", stereo), ("C", "C", None),
             ("O", "O", None), ("CB", "C", None), ("OXT", "O", None),
             ("H", "H", None), ("H2", "H", None), ("HA", "H", None),
             ("HB1", "H", None), ("HB2", "H", None), ("HB3", "H", None),
             ("HXT", "H", None)]
    bonds = [("N", "CA", 1), ("N", "H", 1), ("N", "H2", 1), ("CA", "C", 1),
             ("CA", "CB", 1), ("CA", "HA", 1), ("C", "O", 2),
             ("C", "OXT", 1), ("CB", "HB1", 1), ("CB", "HB2", 1),
             ("CB", "HB3", 1), ("OXT", "HXT", 1)]
    return {"atoms": [{"name": n, "element": e, "charge": None,
                       "stereo": st} for n, e, st in atoms],
            "bonds": [{"a1": a, "a2": b, "order": o, "stereo": None}
                      for a, b, o in bonds],
            "unreadable_bonds": [], "formula": "C3 H7 N O2"}


def test_f843_ccd_stereo_is_carried_and_checked():
    """The CCD route dropped the R/S the CCD declares: every centre was
    'adopted from the structure', so a docked pose with an inverted centre
    passed. The S of L-Ala is now in the SMILES, and D-Ala coordinates
    abort."""
    pytest.importorskip("rdkit")
    from rdkit import Chem
    smi, q = lig_in_str.smiles_from_definition(_ccd_def_with_stereo("S"))
    assert Chem.CanonSmiles(smi) == Chem.CanonSmiles("C[C@H](N)C(=O)O")
    assert q == 0
    l_ala = _atoms_from_rdkit("C[C@H](N)C(=O)O")
    d_ala = _atoms_from_rdkit("C[C@@H](N)C(=O)O")
    assert lig_in_str.build_pose(smi, l_ala, "ALA")["adopted"] == []
    with pytest.raises(StageError, match="ANOTHER stereoisomer"):
        lig_in_str.build_pose(smi, d_ala, "ALA")


def test_f843_ccd_stereo_of_a_drawing_is_not_carried():
    """The P of a neutral phosphate is 'chiral' only because the definition
    put the H on one O: that is not carried (the structure would decide it
    by an arbitrary H placement and abort for nothing)."""
    pytest.importorskip("rdkit")
    atoms = [("P", "P", "S"), ("O1", "O", None), ("O2", "O", None),
             ("O3", "O", None), ("O4", "O", None), ("C", "C", None),
             ("H1", "H", None), ("H2", "H", None)] + [
        (f"HC{i}", "H", None) for i in range(3)]
    bonds = [("P", "O1", 2), ("P", "O2", 1), ("P", "O3", 1), ("P", "O4", 1),
             ("O4", "C", 1), ("O2", "H1", 1), ("O3", "H2", 1)] + [
        ("C", f"HC{i}", 1) for i in range(3)]
    d = {"atoms": [{"name": n, "element": e, "charge": None, "stereo": st}
                   for n, e, st in atoms],
         "bonds": [{"a1": a, "a2": b, "order": o, "stereo": None}
                   for a, b, o in bonds],
         "unreadable_bonds": [], "formula": "C H5 O4 P"}
    smi, _ = lig_in_str.smiles_from_definition(d)
    assert "@" not in smi


def test_f843_a_definition_missing_an_h_is_not_turned_into_an_anion():
    """Without per-atom charges, an amine missing one H gave CC[NH-] by
    valence, silently. The formula of the definition now has to match."""
    pytest.importorskip("rdkit")
    d = _ccd_def_with_stereo(None)
    d["atoms"] = [x for x in d["atoms"] if x["name"] != "H2"]
    d["bonds"] = [b for b in d["bonds"] if b["a2"] != "H2"]
    with pytest.raises(ValueError, match="_chem_comp.formula"):
        lig_in_str.smiles_from_definition(d)
    d["formula"] = None
    with pytest.raises(ValueError, match="no _chem_comp.formula"):
        lig_in_str.smiles_from_definition(d)


def test_f843_unreadable_bond_order_makes_the_definition_unusable(tmp_path):
    from molechestra import ccd
    f = tmp_path / "x.cif"
    f.write_text(BEN_CIF.replace("BEN C1 C2 doub Y", "BEN C1 C2 arom Y"))
    d = ccd.component_definition(f, "BEN")
    assert d["unreadable_bonds"] == ["C1-C2 arom"]
    assert d["formula"] == "C7 H8 N2"
    with pytest.raises(ValueError, match="C1-C2"):
        lig_in_str.smiles_from_definition(d)


def test_f843_input_mmcif_definition_unusable_falls_back_to_component(
        tmp_path, caplog):
    f = tmp_path / "in.cif"
    f.write_text(BEN_CIF.replace("'C7 H8 N2'", "'C7 H7 N2'"))  # wrong H
    ctx = _ctx(tmp_path, "--lig-in-str", "BEN", "--structure", str(f))
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        rec = lig_in_str.resolve_chemistry(
            ctx, _info(), urlopen=lambda *a, **k: _Resp(_component().encode()))
    assert rec["source"] == "ccd"
    assert rec["ccd"]["url"].endswith("/BEN.cif")
    assert "do not reproduce its _chem_comp.formula" in caplog.text


def test_f843_docked_h_count_other_than_the_chemistry_is_warned(
        tmp_path, caplog):
    """A docking output with the H of the neutral amidine, simulated as the
    amidinium: the pose was made for another species. Said, recorded."""
    pytest.importorskip("rdkit")
    ctx = _ctx(tmp_path, "--lig-in-str", "BEN", "--smiles", BEN_AMIDINIUM)
    h = [_atom(f"H{i}", "H", 0.0 + i, 30.0, 30.0) for i in range(8)]
    atoms = _write_full(ctx, _protein_atoms() + _ben_atoms() + h)
    info = lig_in_str.extract(ctx, atoms)
    assert info["input_h_dropped"] == 8
    built = lig_in_str.build_pose(BEN_AMIDINIUM, list(pdbio.iter_atoms(
        ctx.paths.lig_struct_raw)), "BEN")
    assert built["n_h"] == 9
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        lig_in_str.check_input_h(info, built)
    assert info["input_h_vs_chemistry"] == [8, 9]
    assert "ANOTHER protonation state" in caplog.text
    same = {"resname": "BEN", "copy": "A:1", "input_h_dropped": 9}
    lig_in_str.check_input_h(same, built)
    assert "input_h_vs_chemistry" not in same


# =========================================================================== #
# F843 items 7, 9 and 11 of the review, applied 2026-12-23                    #
# =========================================================================== #
def test_f843_placepose_checks_the_pose_atom_by_atom(tmp_path):
    """Item 7. The check paired every atom of the file with the CLOSEST
    written atom of the same element: a pose with two ring carbons exchanged
    is the SAME point cloud, so it passed, and the molecule written through
    those points had 2.4 A bonds. It now goes atom by atom, by name."""
    pytest.importorskip("rdkit")
    pytest.importorskip("numpy")
    from rdkit.Geometry import Point3D

    from molechestra import s07_placepose
    ctx = _ctx(tmp_path, "--lig-in-str", "BEN", "--smiles", BEN_AMIDINIUM)
    _write_full(ctx, _ben_atoms())
    lig_in_str.extract(ctx, list(pdbio.iter_atoms(ctx.paths.full_pdb)))
    raw = list(pdbio.iter_atoms(ctx.paths.lig_struct_raw))
    built = lig_in_str.build_pose(BEN_AMIDINIUM, raw, "BEN")
    mol = built["mol"]
    conf = mol.GetConformer()
    i, j = 1, 3                                   # C2 and C4 of the ring
    a, b = conf.GetAtomPosition(i), conf.GetAtomPosition(j)
    conf.SetAtomPosition(i, Point3D(b.x, b.y, b.z))
    conf.SetAtomPosition(j, Point3D(a.x, a.y, a.z))
    lig_in_str.write_pose(mol, ctx.paths.lig_struct_sdf)
    _mol2_from_smiles(ctx.paths.lig_mol2, BEN_AMIDINIUM)
    ctx.state.record("ligprep", extra={"pose_from_structure": {
        "resname": "BEN", "copy": "A:1", "chemistry_source": "smiles"}})
    with pytest.raises(ValidationError, match="(?s)atom by atom.*(C2|C4)"):
        s07_placepose.placepose(ctx)
    # the written point cloud IS the structure's: a check by proximity, or an
    # RMSD over the cloud, saw nothing at all
    heavy = {(round(x.x, 3), round(x.y, 3), round(x.z, 3))
             for x in pdbio.iter_atoms(ctx.paths.lig_pose)
             if x.element != "H"}
    assert heavy == {(x, y, z) for _n, _e, x, y, z in BEN_XYZ}


def test_f843_placepose_names_the_atom_that_is_not_where_the_file_has_it(
        tmp_path):
    """Item 7: the message names the atom of the FILE and its deviation, not
    an RMSD over everything (which divides by the number of atoms)."""
    pytest.importorskip("rdkit")
    pytest.importorskip("numpy")
    from rdkit.Geometry import Point3D

    from molechestra import s07_placepose
    ctx = _ctx(tmp_path, "--lig-in-str", "BEN", "--smiles", BEN_AMIDINIUM)
    _write_full(ctx, _ben_atoms())
    lig_in_str.extract(ctx, list(pdbio.iter_atoms(ctx.paths.full_pdb)))
    raw = list(pdbio.iter_atoms(ctx.paths.lig_struct_raw))
    built = lig_in_str.build_pose(BEN_AMIDINIUM, raw, "BEN")
    conf = built["mol"].GetConformer()
    p = conf.GetAtomPosition(7)                     # N1 of the amidine
    conf.SetAtomPosition(7, Point3D(p.x + 0.4, p.y, p.z))
    lig_in_str.write_pose(built["mol"], ctx.paths.lig_struct_sdf)
    _mol2_from_smiles(ctx.paths.lig_mol2, BEN_AMIDINIUM)
    with pytest.raises(ValidationError, match="(?s)N1.*0.400"):
        s07_placepose.placepose(ctx)


def test_f843_the_pose_sdf_carries_the_names_of_the_structure(tmp_path):
    """Item 7: an SDF has no atom-name column, so write_pose keeps the names
    of the input structure in a tag; that is what makes the check an identity
    check and not a positional one."""
    pytest.importorskip("rdkit")
    ctx = _ctx(tmp_path, "--lig-in-str", "BEN")
    _write_full(ctx, _ben_atoms())
    lig_in_str.extract(ctx, list(pdbio.iter_atoms(ctx.paths.full_pdb)))
    raw = list(pdbio.iter_atoms(ctx.paths.lig_struct_raw))
    built = lig_in_str.build_pose(BEN_AMIDINIUM, raw, "BEN")
    lig_in_str.write_pose(built["mol"], ctx.paths.lig_struct_sdf)
    back = lig_in_str.load_pose(ctx.paths.lig_struct_sdf)
    assert lig_in_str.pose_heavy_names(back) == [n for n, _e, *_r in BEN_XYZ]
    # an sdf without the tag (one written before F843) is still usable
    from rdkit import Chem
    m = Chem.Mol(built["mol"])
    m.ClearProp(lig_in_str.POSE_NAMES_TAG) if m.HasProp(
        lig_in_str.POSE_NAMES_TAG) else None
    assert lig_in_str.pose_heavy_names(m) == [n for n, _e, *_r in BEN_XYZ]


def test_f843_autodock_atom_types_say_the_file_came_from_a_pdbqt(tmp_path):
    """Item 9. A pdbqt converted to pdb keeps the AutoDock types in the
    element column: 'HD' is neither 'H' nor 'D', so a polar hydrogen was
    counted as a HEAVY atom and the formula came out unreadable."""
    ctx = _ctx(tmp_path, "--lig-in-str", "BEN")
    adt = {"C": "A", "N": "NA"}
    atoms = _write_full(ctx, _protein_atoms()
                        + [_atom(n, adt.get(e, e), x, y, z)
                           for n, e, x, y, z in BEN_XYZ]
                        + [_atom("HN1", "HD", -3.0, 15.2, 14.6)])
    with pytest.raises(PreflightError,
                       match="(?s)AutoDock.*A, HD, NA.*pdbqt"):
        lig_in_str.extract(ctx, atoms)


def test_f843_an_element_column_that_is_not_an_element_aborts(tmp_path):
    """Item 9: and anything else that is not a chemical element is named as
    such, instead of reaching the formula as a made-up element."""
    ctx = _ctx(tmp_path, "--lig-in-str", "BEN")
    atoms = _write_full(ctx, [_atom(n, "XX" if n == "C1" else e, x, y, z)
                              for n, e, x, y, z in BEN_XYZ])
    with pytest.raises(PreflightError, match="(?s)C1.*XX.*element"):
        lig_in_str.extract(ctx, atoms)


def test_f843_deuterium_in_the_input_is_said_and_recorded(tmp_path, caplog):
    """Item 9: a neutron structure brings D. They are dropped like any input
    hydrogen and rebuilt as H: the isotope does not survive, and that is not
    something to find out afterwards."""
    ctx = _ctx(tmp_path, "--lig-in-str", "BEN")
    ds = [_atom("D1", "D", -2.5, 16.1, 15.9), _atom("D2", "D", -3.0, 15.2,
                                                    14.6)]
    atoms = _write_full(ctx, _protein_atoms() + _ben_atoms() + ds)
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        info = lig_in_str.extract(ctx, atoms)
    assert info["input_d_dropped"] == 2
    assert info["input_h_dropped"] == 2
    assert "deuterium" in caplog.text and "isotope" in caplog.text


def test_f843_methods_say_the_altloc_and_the_occupancy(tmp_path):
    """Item 11. Which alternate conformation was simulated, and with what
    occupancy the ligand sits in the crystal, were only in state.json: they
    belong in the methods paragraph, because they are the starting pose."""
    from molechestra import methods
    state = {"meta": {"ligand_smiles": BEN_AMIDINIUM},
             "stages": {
                 "separate": {"extra": {
                     "structure_original": "3PTB.cif",
                     "lig_in_str": {
                         "resname": "BEN", "copy": "A:1",
                         "altloc": {"present": ["A", "B"], "kept": ["A"]},
                         "occupancy": 0.6}}},
                 "ligprep": {"extra": {"seed": 42, "pose_from_structure": {
                     "chemistry_source": "smiles", "resname": "BEN"}}},
                 "placepose": {"extra": {
                     "select_by": "input-structure",
                     "pose_source": {"resname": "BEN", "copy": "A:1"}}}}}
    for lang, words in (
            ("en", ("alternate conformations in the file (A, B)", "altloc A",
                    "highest mean occupancy",
                    "modelled at a mean occupancy of 0.60",
                    "the alternative one carries the rest",
                    "at full occupancy")),
            ("es", ("conformaciones alternativas en el archivo (A, B)",
                    "altloc A", "mayor ocupacion media",
                    "ocupacion media 0.60", "la alternativa lleva el resto",
                    "ocupacion completa"))):
        paragraphs, _ = methods._text(methods.Data(tmp_path, state, lang),
                                      lang)
        txt = "\n".join(paragraphs)
        for w in words:
            assert w in txt, (lang, w)


def test_f843_methods_say_an_altloc_tie_is_arbitrary(tmp_path):
    """Item 11: if the alternate conformations tie in occupancy, F8 keeps the
    first one, which is an arbitrary choice: the paper has to say so."""
    from molechestra import methods
    state = {"meta": {},
             "stages": {
                 "separate": {"extra": {"lig_in_str": {
                     "resname": "BEN", "copy": "A:1",
                     "altloc": {"present": ["A", "B"], "kept": ["A"],
                                "tie": ["A", "B"]},
                     "occupancy": 1.0}}},
                 "placepose": {"extra": {
                     "select_by": "input-structure",
                     "pose_source": {"resname": "BEN", "copy": "A:1"}}}}}
    for lang, word in (("en", "arbitrary"), ("es", "arbitraria")):
        paragraphs, _ = methods._text(methods.Data(tmp_path, state, lang),
                                      lang)
        txt = "\n".join(paragraphs)
        assert word in txt, lang
        # full occupancy: nothing to say about it
        assert "occupancy in the crystal" not in txt
        assert "ocupacion media en el cristal" not in txt


def test_f843_methods_say_a_partial_occupancy_without_altlocs(tmp_path):
    """Item 11, after the scientific review: with NO alternate conformations
    the missing occupancy is something else (waters, another ligand), and
    only then may the text say the site is partly this ligand."""
    from molechestra import methods
    state = {"meta": {},
             "stages": {
                 "separate": {"extra": {"lig_in_str": {
                     "resname": "BEN", "copy": "A:1", "altloc": None,
                     "occupancy": 0.6}}},
                 "placepose": {"extra": {
                     "select_by": "input-structure",
                     "pose_source": {"resname": "BEN", "copy": "A:1"}}}}}
    for lang, words in (
            ("en", ("occupancy in the crystal is 0.60",
                    "only partly this ligand")),
            ("es", ("ocupacion media en el cristal es 0.60",
                    "solo en parte este ligando"))):
        paragraphs, _ = methods._text(methods.Data(tmp_path, state, lang),
                                      lang)
        txt = "\n".join(paragraphs)
        for w in words:
            assert w in txt, (lang, w)
        assert "alternate conformations" not in txt


def test_f843_a_composite_altloc_pose_is_warned_and_said_in_methods(
        tmp_path, caplog):
    """Found by the scientific review of this change. F8 completes a residue
    with the atoms the chosen conformation does not have: for a side chain
    that is a heuristic, for the ligand it IS the starting pose, and saying
    'altloc A' would be false, because the pose is a mixture of A and B."""
    from molechestra import methods
    ctx = _ctx(tmp_path, "--lig-in-str", "BEN")
    a = _ben_atoms(alt="A")                       # 9 atoms, occupancy 0.60
    b = _ben_atoms(alt="B", shift=0.5) + [        # 10: one atom only in B
        _atom("C7", "C", 0.0, 20.0, 20.0, alt="B")]
    _write_full(ctx, _protein_atoms() + a + b)
    txt = []
    for ln in ctx.paths.full_pdb.read_text().splitlines():
        if " BEN " in ln:
            o = "  0.60" if ln[16:17] == "A" else "  0.40"
            ln = ln[:54] + o + ln[60:]
        txt.append(ln)
    ctx.paths.full_pdb.write_text("\n".join(txt) + "\n")
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        info = lig_in_str.extract(ctx, list(pdbio.iter_atoms(
            ctx.paths.full_pdb)))
    assert info["altloc"]["kept"] == ["A", "B"]      # the mixture
    assert info["altloc"]["chosen"] == "A"           # highest mean occupancy
    assert info["altloc"]["composite"] == ["C7"]
    assert "COMPOSITE" in caplog.text and "C7" in caplog.text
    state = {"meta": {}, "stages": {
        "separate": {"extra": {"lig_in_str": info}},
        "placepose": {"extra": {"select_by": "input-structure",
                                "pose_source": {"resname": "BEN"}}}}}
    for lang, words in (("en", ("altloc A", "COMPOSITE", "C7",
                                "does not exist as such in the crystal")),
                        ("es", ("altloc A", "COMPUESTA", "C7",
                                "no existe como tal en el cristal"))):
        paragraphs, _ = methods._text(methods.Data(tmp_path, state, lang),
                                      lang)
        out = "\n".join(paragraphs)
        for w in words:
            assert w in out, (lang, w)


def test_f843_an_empty_element_column_is_warned(tmp_path, caplog):
    """Item 9, after the review: an empty element column is not an error, but
    then the element is guessed from the first letter of the name, which is
    wrong for Cl, Br, Zn... The guess is said instead of being silent."""
    ctx = _ctx(tmp_path, "--lig-in-str", "BEN")
    atoms = _write_full(ctx, [_atom(n, "", x, y, z)
                              for n, _e, x, y, z in BEN_XYZ])
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        info = lig_in_str.extract(ctx, atoms)
    assert info["n_heavy"] == 9
    assert "no element column" in caplog.text and "Cl, Br" in caplog.text


def test_f843_a_renamed_pdbqt_is_recognised_by_its_aromatic_carbons(tmp_path):
    """Item 9, measured: in a pdbqt the AutoDock type sits at columns 78-79,
    so a two-letter type leaves its first letter in the element column and is
    read as the right element ('HD' -> H). The one-letter 'A' of an aromatic
    carbon IS read as an element, and that is what gives the file away."""
    ctx = _ctx(tmp_path, "--lig-in-str", "BEN")
    rows = [(n, "A" if e == "C" else e, x, y, z) for n, e, x, y, z in BEN_XYZ]
    atoms = _write_full(ctx, [_atom(n, e, x, y, z) for n, e, x, y, z in rows])
    with pytest.raises(PreflightError, match="(?s)AutoDock.*pdbqt"):
        lig_in_str.extract(ctx, atoms)
