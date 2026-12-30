"""System setup table (reproducibility checklist).

Communications Biology 6:268 (2023), doi 10.1038/s42003-023-04653-0, asks for a
table with box, number of atoms, protonation, restraints, cutoff, thermostat
and barostat, and the software versions. What is protected here:

  * that every value comes from a file of the system (state.json,
    validation.json, the prmtop, the .in files), not from a program default;
  * that whatever is not recorded shows up as visibly missing;
  * that the cutoff and restraints of each stage are read from the .in files
    that were actually run (if someone edited a .in by hand, the table says so).

Pure Python: AmberTools is not needed.
"""
from __future__ import annotations

import json

from molechestra.assembly import read_cntrl, assembly_markdown, assembly_table


def _prmtop(p, labels, natom=1234, box=(109.4712190, 80.0, 80.0, 80.0)):
    lab = "".join(f"{x:<4}" for x in labels)
    lines = ["%VERSION  VERSION_STAMP = V0001.000",
             "%FLAG POINTERS", "%FORMAT(10I8)",
             f"{natom:8d}" + "".join(f"{0:8d}" for _ in range(9)),
             "%FLAG RESIDUE_LABEL", "%FORMAT(20a4)"]
    lines += [lab[i:i + 80] for i in range(0, len(lab), 80)]
    lines += ["%FLAG BOX_DIMENSIONS", "%FORMAT(5E16.8)",
              "".join(f"{v:16.8E}" for v in box)]
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _ctx(tmp_path, **extra):
    import argparse

    from molechestra.context import Ctx
    from molechestra.paths import Paths
    from molechestra.state import State

    base = {"output": str(tmp_path), "lang": None, "methods_out": None,
            "bundle_dir": None, "include_trajectories": False, "zip": False,
            "force": False, "system_name": None}
    base.update(extra)
    return Ctx(args=argparse.Namespace(**base), paths=Paths(tmp_path),
               state=State(tmp_path), work=tmp_path)


def _in(p, body):
    p.write_text("titulo\n &cntrl\n" + body + "\n &end\n", encoding="utf-8")


def _system(tmp_path, *, with_ins=True):
    state = {"stages": {
        "protonate": {"extra": {"ph": 7.4, "his_default": None,
                                "forced": ["A:57:HIS->HIP"],
                                "reassignments": [],
                                "disulfides": ["A:10-A:20"]}},
        "param": {"extra": {"ff": "gaff2", "charge_model": "resp"}},
        "tleap": {"extra": {"protein_ff": "ff14SB", "water": "tip3p",
                            "buffer": 10.0, "box_shape": "oct",
                            "ions_frcmod": "frcmod.ionsjc_tip3p",
                            "salt_mM": 150.0, "ion_model": None,
                            "hmr": True}},
        "md-inputs": {"extra": {"temp": 300.0, "dt_ps": 0.004,
                                "thermostat": "langevin", "gamma_ln": 2.0,
                                "barostat": "mc", "replicas": 3,
                                "prod_ns_real": 50.0, "seeds": [11, 22, 33],
                                "ntwx": 2500, "engine": "pmemd.cuda",
                                "eq_stages": [5.0, 0.0]}},
    # what `_record_cofactor` writes when 'param' parameterises the
    # cofactor: the resolved force field and the charge level achieved. NOT
    # the name of the library package (F229).
    }, "meta": {"cofactor_ff": "gaff2", "cofactor_charge_model": "resp"}}
    (tmp_path / "state.json").write_text(json.dumps(state))
    (tmp_path / "validation.json").write_text(json.dumps({
        "natom_prmtop": 1234, "net_charge": 0.0,
        "counts": {"LIG": 1, "NDP": 1, "Na+": 4, "Cl-": 4, "WAT": 300},
        "salt_cation": "Na+", "salt_anion": "Cl-",
        "salt_conc_mM": 148.0, "salt_requested_mM": 150.0,
        "hmr_in_prmtop": True,
        "periodic_image": {"box": [80.0, 80.0, 80.0, 109.471, 109.471,
                                   109.471], "box_shape": "oct",
                           "min_image_gap": 21.3, "cutoff": 9.0,
                           # F672: measured on the simulated coordinates
                           "measured_on": "inpcrd"}}))
    _prmtop(tmp_path / "SYS.prmtop",
            ["MET", "HIE", "HIP", "CYX", "CYX", "ASH", "LIG", "WAT"])
    env = tmp_path / "environment"
    env.mkdir()
    (env / "versions.json").write_text(json.dumps({
        "binarios": {"pmemd.cuda": {"version": "24", "ruta": "/x/pmemd.cuda"},
                     "tleap": {"version": "AmberTools 26", "ruta": "/y"}},
        "mdprep": {"version": "0.9", "codigo": {"digest": "abc123" * 6}}}))
    if with_ins:
        mask = "restraintmask='!:WAT,Na+,Cl-'"
        _in(tmp_path / "mini1.in", f"imin=1, ntb=1, cut=9.0, ntr=1,\n"
            f"maxcyc=2500, {mask}, restraint_wt=25.0,")
        _in(tmp_path / "heat.in", "imin=0, ntb=1, ntp=0, nstlim=12500, "
            "dt=0.004, cut=9.0, temp0=300, ntt=3, gamma_ln=2, ntr=1, "
            f"{mask}, restraint_wt=5,")
        _in(tmp_path / "eq1.in", "imin=0, ntb=2, ntp=1, barostat=2, "
            "nstlim=25000, dt=0.004, cut=9.0, temp0=300, ntt=3, gamma_ln=2,"
            f"\n  ntr=1, {mask}, restraint_wt=5,")
        _in(tmp_path / "eq2.in", "imin=0, ntb=2, ntp=1, barostat=2, "
            "nstlim=25000, dt=0.004, cut=9.0, temp0=300, ntt=3, gamma_ln=2,"
            " ntr=0,")
        _in(tmp_path / "md.in", "imin=0, ntc=2, ntf=2, ntb=2, ntp=1, "
            "barostat=2, nstlim=12500000, dt=0.004, cut=10.0, temp0=300, "
            "ntt=3, gamma_ln=2, irest=1,")
    return state


# Other test files import these helpers (`_ctx`, `_prmtop`, `_system`).
# Some still use the old Spanish name `_sistema` (test_f213, test_f215,
# test_f224, test_f225, test_legacy_output_names): keep the alias until
# they are all translated.
_sistema = _system


def test_read_cntrl_takes_namelist_values_and_strips_quotes(tmp_path):
    _in(tmp_path / "x.in", "imin=0, cut=9.0,\n  restraintmask='!:WAT,Na+', "
        "restraint_wt=5, ntr=1,")
    c = read_cntrl(tmp_path / "x.in")
    assert c["imin"] == "0" and c["cut"] == "9.0"
    assert c["restraintmask"] == "!:WAT,Na+"
    assert c["restraint_wt"] == "5"


def test_read_cntrl_of_missing_file_returns_empty(tmp_path):
    assert read_cntrl(tmp_path / "no.in") == {}


def test_table_reads_box_atoms_waters_and_salt_from_files(tmp_path):
    state = _system(tmp_path)
    t = assembly_table(tmp_path, state, tmp_path / "SYS.prmtop")
    s = t["sistema"]
    assert s["natom"] == 1234
    assert s["forma_caja"] == "oct"
    assert s["caja_A"][:3] == [80.0, 80.0, 80.0]
    assert s["aguas"] == 300
    assert s["cationes"] == {"Na+": 4} and s["aniones"] == {"Cl-": 4}
    assert s["sal_mM"] == 148.0 and s["sal_pedida_mM"] == 150.0
    assert s["carga_neta"] == 0.0


def test_table_counts_protonation_states_from_prmtop(tmp_path):
    state = _system(tmp_path)
    p = assembly_table(tmp_path, state, tmp_path / "SYS.prmtop")["protonacion"]
    assert p["ph"] == 7.4
    assert p["conteo_prmtop"] == {"HIE": 1, "HIP": 1, "CYX": 2, "ASH": 1}
    assert p["forzados"] == ["A:57:HIS->HIP"]
    assert p["disulfuros"] == ["A:10-A:20"]


def test_restraints_and_cutoff_come_from_each_in_file(tmp_path):
    """If someone edited md.in by hand (cut=10), the table says so, not the 9
    from the template."""
    state = _system(tmp_path)
    t = assembly_table(tmp_path, state, tmp_path / "SYS.prmtop")
    stages = {e["archivo"]: e for e in t["etapas"]}
    assert list(stages) == ["mini1.in", "heat.in", "eq1.in", "eq2.in",
                            "md.in"]
    assert stages["mini1.in"]["tipo"] == "minimizacion"
    assert stages["mini1.in"]["restraint_wt"] == 25.0
    assert stages["heat.in"]["tipo"] == "NVT"
    assert stages["eq1.in"]["tipo"] == "NPT"
    assert stages["eq1.in"]["restraint_wt"] == 5.0
    assert stages["eq1.in"]["restraintmask"] == "!:WAT,Na+,Cl-"
    assert stages["eq2.in"]["restraint_wt"] == 0.0
    assert stages["md.in"]["cut"] == 10.0
    assert t["dinamica"]["cutoff_A"] == 10.0
    assert t["dinamica"]["shake"] == "ntc=2"


def test_table_includes_force_fields_and_versions(tmp_path):
    state = _system(tmp_path)
    t = assembly_table(tmp_path, state, tmp_path / "SYS.prmtop")
    ff = t["campos_de_fuerza"]
    assert ff["proteina"] == "ff14SB" and ff["agua"] == "tip3p"
    assert ff["iones"] == "frcmod.ionsjc_tip3p"
    assert ff["ligando"] == "gaff2" and ff["cargas_ligando"] == "resp"
    assert ff["cofactor"] == "gaff2" and ff["cargas_cofactor"] == "resp"
    d = t["dinamica"]
    assert d["dt_fs"] == 4.0 and d["hmr"] is True
    assert d["termostato"] == "langevin" and d["gamma_ln_ps-1"] == 2.0
    assert d["barostato"] == "mc"
    assert d["replicas"] == 3 and d["semillas"] == [11, 22, 33]
    v = t["versiones"]
    assert v["binarios"]["pmemd.cuda"]["version"] == "24"
    assert v["mdprep_digest"].startswith("abc123")


def test_unrecorded_values_stay_missing_and_are_not_invented(tmp_path):
    """Without md-inputs or .in files there is no thermostat or cutoff: the
    table does not fill them in with the template default."""
    state = {"stages": {"tleap": {"extra": {"protein_ff": "ff14SB"}}}}
    t = assembly_table(tmp_path, state, None)
    assert t["dinamica"]["termostato"] is None
    assert t["dinamica"]["cutoff_A"] is None
    assert t["etapas"] == []
    assert "dinamica.termostato" in t["faltantes"]
    assert "dinamica.cutoff_A" in t["faltantes"]
    assert "versiones" in t["faltantes"]


def test_table_markdown_shows_values_and_missing_entries(tmp_path):
    state = _system(tmp_path)
    t = assembly_table(tmp_path, state, tmp_path / "SYS.prmtop")
    md = "\n".join(assembly_markdown(t, "es"))
    assert "Tabla de armado" in md
    assert "| NATOM | 1234 |" in md
    assert "mini1.in" in md and "25" in md
    assert "10 A" in md or "| 10 |" in md
    en = "\n".join(assembly_markdown(assembly_table(tmp_path, {}, None), "en"))
    assert "System setup table" in en and "not recorded" in en


def test_methods_writes_setup_table_to_json_and_text(tmp_path):
    from molechestra.methods import methods_cmd

    state = _system(tmp_path)
    ctx = _ctx(tmp_path, lang="en")
    ctx.state.data.update(state)
    methods_cmd(ctx)
    j = json.loads((tmp_path / "ASSEMBLY.json").read_text(encoding="utf-8"))
    assert j["sistema"]["natom"] == 1234
    txt = (tmp_path / "METHODS.en.md").read_text(encoding="utf-8")
    assert "System setup table" in txt
    # the cutoff in the methods text also comes from md.in
    assert "10 A cutoff" in txt and "9 A cutoff" not in txt


def test_bundle_includes_setup_table(tmp_path):
    from molechestra.bundle import bundle_cmd

    _system(tmp_path)
    bundle_cmd(_ctx(tmp_path, system_name="X"))
    b = tmp_path / "bundle_X"
    assert json.loads((b / "ASSEMBLY.json").read_text())["sistema"]["natom"] \
        == 1234
    assert "Tabla de armado" in (b / "ASSEMBLY.md").read_text(encoding="utf-8")
    sums = (b / "CHECKSUMS.sha256").read_text()
    assert "ASSEMBLY.json" in sums and "ASSEMBLY.md" in sums


def test_bundle_includes_final_coordinates_of_each_replica(tmp_path):
    """The checklist asks for the final coordinates. They are one .rst per
    replica (MB), not the trajectory: they are always included. With segments
    the last one goes in, and never a .tmp (a segment cut halfway)."""
    from molechestra.bundle import bundle_cmd

    _system(tmp_path)
    for rep in ("rep1", "rep2"):
        (tmp_path / rep).mkdir()
        (tmp_path / rep / "eq1.rst").write_text("eq")
        (tmp_path / rep / "md.nc").write_text("x" * 100)
    (tmp_path / "rep1" / "md.rst").write_text("final1")
    (tmp_path / "rep2" / "md.001.rst").write_text("t1")
    (tmp_path / "rep2" / "md.002.rst").write_text("t2")
    (tmp_path / "rep2" / "md.003.rst.tmp").write_text("cortado")
    bundle_cmd(_ctx(tmp_path, system_name="X"))
    final_dir = tmp_path / "bundle_X" / "final_coordinates"
    assert (final_dir / "rep1" / "md.rst").read_text() == "final1"
    assert (final_dir / "rep2" / "md.002.rst").read_text() == "t2"
    assert not (final_dir / "rep2" / "md.001.rst").exists()
    assert not list(final_dir.rglob("*.tmp")) and not list(final_dir.rglob("eq1.rst"))
    assert not list((tmp_path / "bundle_X").rglob("md.nc"))


def test_f229_cofactor_fixture_uses_a_value_the_code_writes(
        tmp_path):
    """`meta['cofactor_ff']` is written by `_record_cofactor(gaff=...)` with
    what `resolve_ligand_ff` resolves: gaff2 or gaff, never the NAME of the
    library package ('nadph-ryde', which is what `--cofactor` receives). A
    fixture with a value the real code never writes makes the tests pass on a
    case that does not exist (F229)."""
    from molechestra.s06_param import LIGAND_FFS

    state = _system(tmp_path)
    assert state["meta"]["cofactor_ff"] in LIGAND_FFS
    t = assembly_table(tmp_path, state, tmp_path / "SYS.prmtop")
    assert t["campos_de_fuerza"]["cofactor"] in LIGAND_FFS


def test_methods_states_n_over_g_and_cites_grossfield_if_per_observable(
        tmp_path):
    from molechestra.methods import Data, _text

    an = tmp_path / "analysis"
    an.mkdir()
    (an / "summary.json").write_text(json.dumps({
        "analyses": ["rmsd"], "replicas": {},
        "convergencia": {
            "dentro_de_replica": {"rep1": {"bb": {"g": 3.0}}},
            "entre_replicas": {"bb (media, A)": {"n_replicas": 3}},
            "por_observable": {"bb (media, A)": {"n_replicas": 3}}}}))
    text, citations = _text(Data(tmp_path, {"stages": {"analyze": {}}}), "en")
    assert "independent samples n/g" in " ".join(text)
    assert "incertidumbre" in citations


def test_methods_states_upper_bound_if_no_plateau_f139(tmp_path):
    from molechestra.methods import Data, _text

    an = tmp_path / "analysis"
    an.mkdir()
    po = {"bb (media, A)": {"n_replicas": 3, "sin_plateau": ["rep1"]},
          "sitio (media, A)": {"n_replicas": 3, "sin_plateau": []}}
    (an / "summary.json").write_text(json.dumps({
        "analyses": ["rmsd"], "replicas": {},
        "convergencia": {
            "dentro_de_replica": {"rep1": {"bb": {"g": 3.0}}},
            "entre_replicas": {"bb (media, A)": {"n_replicas": 3}},
            "por_observable": po}}))
    text = " ".join(_text(Data(tmp_path, {"stages": {"analyze": {}}}),
                            "en")[0])
    # the old summary (Spanish keys) is read with the current ones (F281)
    assert "n/g an upper bound" in text and "bb (mean, A)" in text
    assert "sitio" not in text.split("upper bound")[0].split("for ")[-1]
