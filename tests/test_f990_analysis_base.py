"""What `analyze` had hard-wired underneath every analysis (F990-F999).

Every cpptraj script of `analyze` starts the same way: `autoimage`, `strip
<solvent>`, and then masks written into the code. None of it could be reached
from the console, and three of those decisions are scientific ones:

  * F990: the water was ALWAYS thrown away. A water that sits between the
    donor and the acceptor blocks the reaction, and it could not even be
    counted: `watershell`, `closest`, `radial` with water, `density`,
    `volmap`, water-mediated hydrogen bonds, `spam`, `gist` and `diffusion`
    are all impossible on a trajectory without solvent. `--keep-water` keeps
    it (all of it, or the N closest to a mask); the default still strips it.
  * F991: the stripped trajectory is a CACHE, and its fingerprint (F294) did
    not know about the solvent choice: a trajectory stripped with one
    criterion would have been reused for a run that asked for another one,
    silently.
  * F992: `autoimage` went out bare, so the anchor was cpptraj's default -the
    entire first molecule-. The manual says that for densely packed systems
    that anchor "may not be appropriate" and recommends "a small region which
    should lie near the center of your system", naming the two cases
    molechestra has: a protein dimer and a membrane.
  * F993: `&!@/H`, `@CA,C,N` and `@CA` were written out in a dozen places,
    with no flag and no single source of truth.
  * F994: the fitting reference was the only one there was: neither the
    average structure nor an external one (a crystal) could be used.
  * F995: `mass` appeared in some `rms` and not in others, with no criterion
    written down anywhere.
  * F996: `--start-frame`/`--stop-frame` were applied to EACH chunk of a
    replica split with `--chunk-ns`, so they meant something different
    depending on how the production had been cut, and `--help` did not say so.

SOURCES of every keyword (nothing here is invented):
  * `cpptraj help autoimage`, `help closest`, `help rms` and `help strip` of
    CPPTRAJ V7.6.2, the binary AmberTools 26 ships (run on the WSL env
    `ambertools26` of the development PC).
  * Amber-MD/cpptraj `doc/cpptraj.lyx` (the source of the Amber reference
    manual), sections `autoimage`, `closest | closestwaters`, `rmsd`,
    `average` and `watershell`.

Pure Python: neither AmberTools nor RDKit are needed.
"""

from __future__ import annotations

import pathlib

import pytest

from molechestra import cli, pipeline
from molechestra.analysis import imaging, masks, solvent
from molechestra.errors import PreflightError, StageError

#: a small system: 4 protein residues, cofactor, ligand, 25 waters, 2 ions.
#: The waters are 25 and not 2 so that `--keep-water 20` is a legal ask
#: (there is a preflight that refuses to keep more molecules than there are)
RESNAMES = (("ALA", "ALA", "ALA", "ALA", "NDP", "LIG")
            + ("WAT",) * 25 + ("Na+", "Cl-"))

#: the same, as a DIMER: two protein stretches separated by the het groups
DIMER = (("ALA", "ALA", "ALA", "NDP", "LIG", "ALA", "ALA", "ALA")
         + ("WAT",) * 25 + ("Na+", "Cl-"))


# --------------------------------------------------------------------------- #
# helpers                                                                      #
# --------------------------------------------------------------------------- #
def _prmtop(work, resnames, name="S.prmtop"):
    """A minimal prmtop: only RESIDUE_LABEL, which is what the masks read."""
    work.mkdir(parents=True, exist_ok=True)
    p = work / name
    lines = ["%VERSION  VERSION_STAMP = V0001.000",
             "%FLAG TITLE", "%FORMAT(20a4)", "fake",
             "%FLAG POINTERS", "%FORMAT(10I8)", "       1",
             "%FLAG RESIDUE_LABEL", "%FORMAT(20a4)"]
    row = ""
    for i, r in enumerate(resnames):
        row += f"{r:<4}"
        if (i + 1) % 20 == 0:
            lines.append(row)
            row = ""
    if row:
        lines.append(row)
    lines += ["%FLAG RADIUS_SET", "%FORMAT(1a80)", "modified"]
    p.write_text("\n".join(lines) + "\n")
    return p


def _system(tmp_path, resnames=RESNAMES, chunks=1):
    work = tmp_path / "S"
    (work / "rep1").mkdir(parents=True)
    _prmtop(work, list(resnames), name="S.prmtop")
    if chunks == 1:
        (work / "rep1" / "md.nc").write_text("x")
    else:
        for k in range(1, chunks + 1):
            (work / "rep1" / f"md.{k:03d}.nc").write_text("x")
    return work


def _cfg(work, *argv):
    from molechestra.s12_analyze import _build_cfg
    args = cli.build_parser().parse_args(
        ["analyze", "-o", str(work), "--ref", "first", "--cpptraj", "cpptraj",
         "--cof-resname", "NDP", *argv])
    return _build_cfg(pipeline.make_ctx(args))


def _scripts(cfg, monkeypatch, what="strip"):
    """Runs a step with cpptraj replaced, and returns {name: script}."""
    from molechestra.analysis import calculations
    from molechestra.analysis import cpptraj as cp
    out: dict[str, str] = {}

    def fake(c, name, script, tag=None):
        out[name] = script
        if name == "00_topology":
            c.strip_prmtop.write_text("%FLAG TITLE\n", encoding="utf-8")
        if name.endswith("_rmsd_rep1"):
            # what cpptraj writes: the header carries one column per series
            cols = " bb" + (" bb_xtal" if c.extra_ref is not None else "")
            (c.data / "rep1_rmsd_bb.dat").write_text(
                "#Frame" + cols + "\n       1   0.0000\n", encoding="utf-8")
        if name == "00a_anchor":
            # stands in for the measurement: the LAST protein residue is the
            # one closest to the centre of mass
            res = c.topo.protein
            (c.data / "anchor.dat").write_text(
                "#Frame " + " ".join(f"a_{r}" for r in res) + " rog\n"
                + "       1 " + " ".join("1.0" if r == res[-1] else "9.0"
                                         for r in res) + " 12.0\n",
                encoding="utf-8")
        return None

    monkeypatch.setattr(cp, "_cpptraj", fake)
    monkeypatch.setattr(calculations._cp, "_cpptraj", fake)
    monkeypatch.setattr(cp, "_detect_ntwprt", lambda c: None)
    cfg.outdir.mkdir(parents=True, exist_ok=True)
    cfg.data.mkdir(parents=True, exist_ok=True)
    cfg.scripts.mkdir(parents=True, exist_ok=True)
    if what == "strip":
        cp._prep_stripped(cfg)
        for i, parts in enumerate(cfg.trajs, 1):
            cfg.strip_traj(i).write_bytes(b"x")
        cp._strip_trajs(cfg)
    elif what == "rmsd":
        calculations._ana_rmsd(cfg)
    elif what == "rmsf":
        calculations._ana_rmsf(cfg)
    elif what == "pca":
        calculations._ana_pca(cfg)
    elif what == "contacts":
        calculations._ana_contacts(cfg)
    return out


def _joined(scripts: dict) -> str:
    return "\n".join(scripts.values())


# --------------------------------------------------------------------------- #
# F990: the water                                                              #
# --------------------------------------------------------------------------- #
def test_f990_the_default_still_throws_the_water_away(tmp_path, monkeypatch):
    """CLAUDE.md: a default is not changed without an explicit request. With
    no new flag the strip is the one that always ran."""
    cfg = _cfg(_system(tmp_path))
    s = _scripts(cfg, monkeypatch)
    assert "parmstrip :Cl-,Na+,WAT" in s["00_topology"]
    assert "strip :Cl-,Na+,WAT" in s["01_strip_rep1"]
    assert "closest" not in _joined(s)


def test_f990_keep_water_all_strips_nothing(tmp_path, monkeypatch):
    cfg = _cfg(_system(tmp_path), "--keep-water", "all")
    s = _scripts(cfg, monkeypatch)
    assert "parmstrip" not in s["00_topology"]
    assert "strip " not in s["01_strip_rep1"]
    assert "closest" not in _joined(s)


def test_f990_keep_water_n_uses_the_documented_closest(tmp_path, monkeypatch):
    """`closest <# to keep> <mask> [first|oxygen] ...` (cpptraj.lyx, section
    `closest | closestwaters`). `first` = measure the distance to the first
    atom of each solvent molecule, "recommended for standard water models as
    it will increase speed of calculation"."""
    cfg = _cfg(_system(tmp_path), "--keep-water", "20")
    s = _scripts(cfg, monkeypatch)
    traj = s["01_strip_rep1"]
    assert "closest 20 :1-6 first" in traj
    # the box ions are still removed, and BEFORE closest, so that the topology
    # `parmout` writes is the one of the kept system
    assert traj.index("strip :Cl-,Na+") < traj.index("closest 20")
    assert ":WAT" not in traj.split("closest")[0]
    # the topology comes out of the same action, on one frame
    assert "closest 20 :1-6 first" in s["00_topology"]
    assert "parmout" in s["00_topology"]


def test_f990_keep_water_n_can_be_asked_around_another_mask(tmp_path,
                                                            monkeypatch):
    cfg = _cfg(_system(tmp_path), "--keep-water", "10",
               "--keep-water-mask", ":6")
    s = _scripts(cfg, monkeypatch)
    assert "closest 10 :6 first" in s["01_strip_rep1"]


def test_f990_keep_water_mask_without_a_number_aborts(tmp_path):
    with pytest.raises(PreflightError) as e:
        _cfg(_system(tmp_path), "--keep-water", "all",
             "--keep-water-mask", ":6")
    assert "--keep-water-mask" in str(e.value)


def test_f990_more_waters_than_there_are_aborts(tmp_path):
    """`closest N` with N larger than the solvent is not a shell, and the
    error cpptraj gives for it does not name the flag that caused it."""
    with pytest.raises(PreflightError, match="only has"):
        _cfg(_system(tmp_path), "--keep-water", "400")


def test_f990_keep_water_with_mmgbsa_aborts(tmp_path):
    """MM/GBSA is an IMPLICIT solvent model: explicit waters in the receptor
    would be counted twice."""
    with pytest.raises(PreflightError) as e:
        _cfg(_system(tmp_path), "--keep-water", "20",
             "--analyses", "mmgbsa")
    assert "MM/GBSA" in str(e.value)


def test_f990_a_closest_run_records_which_waters_were_kept(tmp_path,
                                                           monkeypatch):
    """The N kept molecules are DIFFERENT in each frame; `closestout` is the
    only record of which ones they were (cpptraj.lyx: the file is `Frame
    Molecule Distance FirstAtom#`)."""
    cfg = _cfg(_system(tmp_path), "--keep-water", "20")
    s = _scripts(cfg, monkeypatch)
    assert "closestout" in s["01_strip_rep1"]


# --------------------------------------------------------------------------- #
# F991: the cache knows what it was stripped with (the F294 trap)              #
# --------------------------------------------------------------------------- #
def test_f991_the_strip_fingerprint_carries_the_water_choice(tmp_path):
    """F294 again: a trajectory stripped with one criterion must NOT be
    reused by a run that asks for another one."""
    from molechestra.analysis import cpptraj as cp
    work = _system(tmp_path)
    base = _cfg(work)
    kept = _cfg(work, "--keep-water", "20")
    parts = [work / "rep1" / "md.nc"]
    assert cp.strip_source(base, parts) != cp.strip_source(kept, parts)


def test_f991_the_default_fingerprint_does_not_change(tmp_path):
    """And the one of a DEFAULT run has to stay exactly what it was, or every
    cache on disk (18 GB in a real case) would be re-stripped for nothing."""
    from molechestra.analysis import cpptraj as cp
    work = _system(tmp_path)
    cfg = _cfg(work)
    src = cp.strip_source(cfg, [work / "rep1" / "md.nc"])
    assert set(src) == {"trajectory", "prmtop", "strip_mask",
                        "without_solvent", "start", "stop", "stride"}


def test_f991_a_cache_stripped_with_another_water_is_redone(tmp_path,
                                                            monkeypatch):
    from molechestra.analysis import cpptraj as cp
    from molechestra.analysis.fingerprint import write_fingerprint
    work = _system(tmp_path)
    base = _cfg(work)
    base.outdir.mkdir(parents=True, exist_ok=True)
    base.scripts.mkdir(parents=True, exist_ok=True)
    base.strip_prmtop.write_text("x", encoding="utf-8")
    dst = base.strip_traj(1)
    dst.write_bytes(b"old")
    write_fingerprint(dst, cp.strip_source(base, base.trajs[0]))
    # the same run reuses it...
    runs: list[str] = []
    monkeypatch.setattr(cp, "_cpptraj",
                        lambda c, n, s, tag=None: runs.append(n))
    cp._strip_trajs(base)
    assert runs == []
    # ...and one that asks to keep water does NOT
    kept = _cfg(work, "--keep-water", "20")
    kept.outdir.mkdir(parents=True, exist_ok=True)
    cp._strip_trajs(kept)
    assert runs == ["01_strip_rep1"]


# --------------------------------------------------------------------------- #
# F992: the autoimage anchor                                                   #
# --------------------------------------------------------------------------- #
def test_f992_a_single_chain_system_keeps_the_bare_autoimage(tmp_path,
                                                             monkeypatch):
    """"For most cases just specifying 'autoimage' alone is sufficient"
    (cpptraj.lyx, `autoimage`). One soluble chain is that case, and it is what
    ran until now."""
    cfg = _cfg(_system(tmp_path))
    s = _scripts(cfg, monkeypatch)
    for line in s["01_strip_rep1"].splitlines():
        if line.startswith("autoimage"):
            assert line == "autoimage"
            break
    else:
        raise AssertionError("there is no autoimage in the strip")


def test_f992_a_dimer_gets_a_measured_anchor(tmp_path, monkeypatch):
    """"for very densely packed systems the default anchor (entire first
    molecule) may not be appropriate ... it is recommended to choose as the
    anchor a small region which should lie near the center of your system.
    For example, in a protein dimer system one could choose a single residue
    that is near the center of the interface between the two monomers"
    (cpptraj.lyx, `autoimage`). molechestra MEASURES that residue on the
    reference frame instead of guessing it."""
    cfg = _cfg(_system(tmp_path, DIMER))
    s = _scripts(cfg, monkeypatch)
    assert "00a_anchor" in s
    # one distance per protein residue, against the whole solute, on ONE
    # frame and after a default autoimage that puts the solute together
    assert s["00a_anchor"].count("distance a_") == len(cfg.topo.protein)
    assert "autoimage\n" in s["00a_anchor"]
    assert cfg.image.anchor == ":8"
    assert "autoimage anchor :8" in s["01_strip_rep1"]


def test_f992_the_anchor_pass_does_not_let_imaging_hide_a_broken_solute(
        tmp_path, monkeypatch):
    """`distance` images by default (`cpptraj help distance`: [noimage]), so
    a solute broken by the periodic boundary would give innocent-looking
    minimum-image distances. With `noimage` the numbers come out absurd, and
    the `radgyr` of the same pass is what notices: in a compact body there is
    always a residue within its radius of gyration of the centre of mass."""
    cfg = _cfg(_system(tmp_path, DIMER))
    s = _scripts(cfg, monkeypatch)
    assert " noimage " in s["00a_anchor"]
    assert "radgyr rog" in s["00a_anchor"]


def test_f992_a_broken_frame_gets_no_anchor_instead_of_a_wrong_one(
        tmp_path, monkeypatch):
    """The measurement is made after a DEFAULT autoimage, which is the very
    command whose anchor is in question: if that frame came out with the
    protein in pieces, its centre of mass is in the middle of nothing. Then
    no anchor is chosen and the bare `autoimage` stays."""
    from molechestra.analysis import cpptraj as cp
    cfg = _cfg(_system(tmp_path, DIMER))
    seen: dict[str, str] = {}

    def fake(c, name, script, tag=None):
        seen[name] = script
        if name == "00_topology":
            c.strip_prmtop.write_text("%FLAG TITLE\n", encoding="utf-8")
        if name == "00a_anchor":           # nearest 30 A, Rg 10 A
            res = c.topo.protein
            (c.data / "anchor.dat").write_text(
                "#Frame " + " ".join(f"a_{r}" for r in res) + " rog\n"
                + "       1 " + " ".join("30.0" for _ in res) + " 10.0\n",
                encoding="utf-8")

    monkeypatch.setattr(cp, "_cpptraj", fake)
    monkeypatch.setattr(cp, "_detect_ntwprt", lambda c: None)
    for d in (cfg.outdir, cfg.data, cfg.scripts):
        d.mkdir(parents=True, exist_ok=True)
    cp._prep_stripped(cfg)
    for i, _parts in enumerate(cfg.trajs, 1):
        cfg.strip_traj(i).write_bytes(b"x")
    cp._strip_trajs(cfg)
    assert cfg.image.anchor is None
    assert "autoimage\n" in seen["01_strip_rep1"]
    assert "autoimage anchor" not in seen["01_strip_rep1"]


def test_f992_an_explicit_anchor_wins(tmp_path, monkeypatch):
    cfg = _cfg(_system(tmp_path, DIMER), "--autoimage-anchor", ":5")
    s = _scripts(cfg, monkeypatch)
    assert "autoimage anchor :5" in s["01_strip_rep1"]
    assert "00a_anchor" not in s


def test_f992_anchor_none_is_the_bare_command(tmp_path, monkeypatch):
    cfg = _cfg(_system(tmp_path, DIMER), "--autoimage-anchor", "none")
    s = _scripts(cfg, monkeypatch)
    assert "autoimage\n" in s["01_strip_rep1"]
    assert "anchor" not in s["01_strip_rep1"]


def test_f992_the_membrane_options_are_reachable(tmp_path, monkeypatch):
    """`moveanchor` and `mode byvec` are the two the manual names for
    membranes; they are offered, not turned on by default (the manual says
    they "may" help, which is not a measurement)."""
    cfg = _cfg(_system(tmp_path), "--autoimage-mode", "byvec",
               "--autoimage-moveanchor")
    s = _scripts(cfg, monkeypatch)
    assert "autoimage moveanchor mode byvec" in s["01_strip_rep1"]


def test_f992_an_anchor_with_blanks_aborts(tmp_path):
    with pytest.raises(PreflightError):
        _cfg(_system(tmp_path), "--autoimage-anchor", ":1 & @CA")


def test_f992_the_anchor_is_in_the_strip_fingerprint(tmp_path):
    """Changing the anchor changes the imaging, so the cached trajectory is
    not the same trajectory (F294)."""
    from molechestra.analysis import cpptraj as cp
    work = _system(tmp_path)
    base = _cfg(work)
    other = _cfg(work, "--autoimage-anchor", ":3")
    parts = [work / "rep1" / "md.nc"]
    assert cp.strip_source(base, parts) != cp.strip_source(other, parts)


# --------------------------------------------------------------------------- #
# F993: the masks                                                              #
# --------------------------------------------------------------------------- #
def test_f993_the_default_masks_are_the_ones_that_always_ran(tmp_path,
                                                             monkeypatch):
    cfg = _cfg(_system(tmp_path))
    rmsd = _joined(_scripts(cfg, monkeypatch, "rmsd"))
    assert "rms bb first :1-4@CA,C,N mass" in rmsd
    assert ":1-6&!@/H nofit" in rmsd            # the complex, heavy atoms
    rmsf = _joined(_scripts(cfg, monkeypatch, "rmsf"))
    assert ":1-4@CA byres" in rmsf
    pca = _joined(_scripts(cfg, monkeypatch, "pca"))
    assert "matrix covar name COVAR :1-4@CA" in pca


def test_f993_the_fit_mask_is_one_flag_for_every_fit(tmp_path, monkeypatch):
    cfg = _cfg(_system(tmp_path), "--fit-mask", "heavy")
    rmsd = _joined(_scripts(cfg, monkeypatch, "rmsd"))
    assert "@CA,C,N" not in rmsd
    assert "rms bb first :1-4&!@/H mass" in rmsd
    rmsf = _joined(_scripts(cfg, monkeypatch, "rmsf"))
    assert "@CA,C,N" not in rmsf


def test_f993_the_rmsf_and_pca_atoms_are_chosen(tmp_path, monkeypatch):
    cfg = _cfg(_system(tmp_path), "--rmsf-mask", "backbone",
               "--pca-mask", "backbone")
    assert ":1-4@CA,C,N byres" in _joined(_scripts(cfg, monkeypatch, "rmsf"))
    assert ("matrix covar name COVAR :1-4@CA,C,N"
            in _joined(_scripts(cfg, monkeypatch, "pca")))


def test_f993_the_heavy_atom_selection_is_a_flag(tmp_path, monkeypatch):
    cfg = _cfg(_system(tmp_path), "--rmsd-atoms", "all",
               "--contact-atoms", "all")
    rmsd = _joined(_scripts(cfg, monkeypatch, "rmsd"))
    assert "&!@/H" not in rmsd
    assert "rms complejo first :1-6 nofit" in rmsd
    contacts = _joined(_scripts(cfg, monkeypatch, "contacts"))
    assert "&!@/H" not in contacts


def test_f982_heavy_atoms_are_selected_by_element_everywhere(tmp_path,
                                                             monkeypatch):
    """F982: `@H=` is a NAME wildcard -"whose name starts with H"-, not an
    element, so it also takes the atoms AMBER calls HG (mercury), HO, HF, HE.
    Measured on CPPTRAJ V7.6.2: in the test system, renaming atom 37 (the N
    of residue 5) to `HG` makes `:5&!@H=` select 4 atoms and `:5&!@/H` select
    5, and the one they disagree on is exactly atom 37; with no renaming both
    give the same 82 for `:1-20&!@H=`. The fix is ONE definition
    (`constants.HEAVY_ATOMS`), because two of them inside the same analysis
    would be worse than the bug."""
    from molechestra import sitecheck
    from molechestra.analysis import clustering, constants

    assert constants.HEAVY_ATOMS == "&!@/H"
    # one definition, not a copy per module
    assert masks.SHORTCUTS["heavy"] == constants.HEAVY_ATOMS
    assert clustering.BB_SHORTCUTS["heavy"] == constants.HEAVY_ATOMS

    cfg = _cfg(_system(tmp_path))
    text = (_joined(_scripts(cfg, monkeypatch, "rmsd"))
            + _joined(_scripts(cfg, monkeypatch, "contacts")))
    assert "!@/H" in text and "!@H=" not in text
    # the clustering of the ligand and the site check of the equilibration
    assert clustering.ligand_mask(cfg.cluster, cfg.topo, "LIG").endswith(
        constants.HEAVY_ATOMS)
    assert "!@H=" not in pathlib.Path(
        sitecheck.__file__).read_text(encoding="utf-8")


def test_f993_a_mask_with_blanks_aborts(tmp_path):
    with pytest.raises(PreflightError):
        _cfg(_system(tmp_path), "--fit-mask", "@CA, C")


def test_f993_every_mask_option_is_in_the_parser():
    """One source of truth: the table declares the flags and the console
    offers exactly those (the same rule as the clustering table of F940)."""
    flags = set()
    for action in cli.build_parser()._actions:
        flags.update(action.option_strings)
    sub = [a for a in cli.build_parser()._actions
           if hasattr(a, "choices") and isinstance(a.choices, dict)]
    ana = sub[0].choices["analyze"]
    flags = {o for a in ana._actions for o in a.option_strings}
    for opt in masks.OPTIONS:
        assert opt.flag in flags, f"{opt.flag} is not in `analyze`"


# --------------------------------------------------------------------------- #
# F994: the fitting reference                                                  #
# --------------------------------------------------------------------------- #
def test_f994_the_default_reference_does_not_change(tmp_path, monkeypatch):
    cfg = _cfg(_system(tmp_path))
    assert "rms bb first " in _joined(_scripts(cfg, monkeypatch, "rmsd"))


def test_f994_the_average_structure_is_the_documented_two_pass(tmp_path,
                                                               monkeypatch):
    """`rms ... average` does not exist in cpptraj. The documented spelling is
    `average crdset <name>` + `run` + `rms ref <name>` (cpptraj.lyx, section
    `average`: "To create an average structure of atoms named CA and then use
    it as a reference for an rms command in a subsequent run")."""
    cfg = _cfg(_system(tmp_path), "--rmsd-ref", "average")
    s = _joined(_scripts(cfg, monkeypatch, "rmsd"))
    assert "average crdset" in s
    assert s.index("average crdset") < s.index("rms bb ref ")
    assert "\nrun\n" in s


def test_f994_previous_and_first_are_passed_through(tmp_path, monkeypatch):
    cfg = _cfg(_system(tmp_path), "--rmsd-ref", "previous")
    assert "rms bb previous " in _joined(_scripts(cfg, monkeypatch, "rmsd"))


def test_f994_an_external_structure_is_an_extra_series(tmp_path, monkeypatch):
    xtal = tmp_path / "xtal.pdb"
    xtal.write_text("ATOM\n", encoding="utf-8")
    cfg = _cfg(_system(tmp_path), "--extra-ref", str(xtal))
    s = _joined(_scripts(cfg, monkeypatch, "rmsd"))
    assert "reference " in s and "[xtal]" in s
    assert "rms bb_xtal ref [xtal]" in s


def test_f998_the_extra_reference_does_not_move_the_frame(tmp_path,
                                                         monkeypatch):
    """F998: `rms` MODIFIES the frame unless it is told not to, and every
    `nofit` series of the same script is measured in whatever frame the last
    fit left. MEASURED on CPPTRAJ V7.6.2 with the branch's own order: the
    `complejo` series goes from 0.4148 to 0.4152 A when the external
    reference is the system itself, and from 0 to 32.29 A when it is rotated
    90 degrees; with `nomod` it is the same to the last digit as a run
    without --extra-ref. The file itself already said so for `rms sitio`:
    "'rms' with fitting reorients the frame, so everything 'nofit' above has
    to be computed already"."""
    ref = tmp_path / "xtal.pdb"
    ref.write_text("ATOM      1  CA  ALA A   1       0.0   0.0   0.0\n")
    cfg = _cfg(_system(tmp_path), "--extra-ref", str(ref))
    s = _joined(_scripts(cfg, monkeypatch, "rmsd"))
    xtal = next(ln for ln in s.splitlines() if ln.startswith("rms bb_xtal"))
    assert " nomod" in xtal, xtal
    # and it is still a fit, so it carries `mass` (F995)
    assert " mass" in xtal and " nofit" not in xtal
    # the series that must not be disturbed come after it in the script
    assert s.index("rms bb_xtal") < s.index("rms complejo")


def test_f997_an_extra_ref_that_cpptraj_skipped_aborts(tmp_path, monkeypatch):
    """MEASURED on CPPTRAJ V7.6.2: with `rms ... ref [xtal] :1-20@CA
    :1-10@CA` (14 atoms against 7) cpptraj writes «Number of atoms in target
    mask (14) does not equal number of atoms in reference mask (7)» +
    «Setup incomplete for [rms]: Skipping», does NOT write the column and
    **returns 0**. Nothing downstream would have noticed."""
    from molechestra.analysis import calculations
    from molechestra.analysis import cpptraj as cp
    ref = tmp_path / "xtal.pdb"
    ref.write_text("ATOM      1  CA  ALA A   1       0.0   0.0   0.0\n")
    cfg = _cfg(_system(tmp_path), "--extra-ref", str(ref))

    def fake(c, name, script, tag=None):
        if name == "00_topology":
            c.strip_prmtop.write_text("%FLAG TITLE\n", encoding="utf-8")
        if name.endswith("_rmsd_rep1"):      # cpptraj skipped the series
            (c.data / "rep1_rmsd_bb.dat").write_text(
                "#Frame             bb\n       1   0.0000\n",
                encoding="utf-8")

    monkeypatch.setattr(cp, "_cpptraj", fake)
    monkeypatch.setattr(calculations._cp, "_cpptraj", fake)
    for d in (cfg.outdir, cfg.data, cfg.scripts):
        d.mkdir(parents=True, exist_ok=True)
    with pytest.raises(StageError, match="--extra-ref-mask"):
        calculations._ana_rmsd(cfg)


def test_f994_an_external_reference_that_is_not_a_structure_aborts(tmp_path):
    rst = tmp_path / "other.rst"
    rst.write_text("x", encoding="utf-8")
    with pytest.raises(PreflightError) as e:
        _cfg(_system(tmp_path), "--extra-ref", str(rst))
    assert "--extra-ref-parm" in str(e.value)


# --------------------------------------------------------------------------- #
# F995: `mass`                                                                 #
# --------------------------------------------------------------------------- #
def test_f995_every_fit_is_mass_weighted_and_no_measurement_is(tmp_path,
                                                               monkeypatch):
    """The criterion, written down once: an `rms` that FITS defines the frame
    the rest is measured in, and it is the mass-weighted superposition (the
    same weighting `radgyr mass` and the inertia tensor use); an `rms nofit`
    is a measurement in a frame that is already defined, and there every atom
    counts once."""
    cfg = _cfg(_system(tmp_path))
    text = "\n".join(_joined(_scripts(cfg, monkeypatch, w))
                     for w in ("rmsd", "rmsf", "pca"))
    for line in text.splitlines():
        if not line.startswith("rms "):
            continue
        if "nofit" in line:
            assert " mass" not in line, line
        else:
            assert " mass" in line, line


def test_f995_no_fit_mass_turns_it_off_everywhere(tmp_path, monkeypatch):
    cfg = _cfg(_system(tmp_path), "--no-fit-mass")
    text = "\n".join(_joined(_scripts(cfg, monkeypatch, w))
                     for w in ("rmsd", "rmsf", "pca"))
    assert " mass" not in "\n".join(l for l in text.splitlines()
                                    if l.startswith("rms "))
    # radgyr is not an rms and keeps its own mass weighting
    assert "radgyr rog :1-4 mass" in _joined(_scripts(cfg, monkeypatch,
                                                      "rmsd"))


# --------------------------------------------------------------------------- #
# F996: the frames of a replica cut into chunks                                #
# --------------------------------------------------------------------------- #
def test_f996_the_window_counts_over_the_whole_replica():
    """With `--chunk-ns` a replica is md.001.nc + md.002.nc + ...  cpptraj
    numbers the frames of EACH file from 1, so the window has to be
    translated chunk by chunk; before this it was applied to each one."""
    from molechestra.analysis.cpptraj import chunk_windows
    # two chunks of 100 frames; frames 150-250 of the replica
    assert chunk_windows([100, 100, 100], start=150, stop=250, stride=1) == [
        None, (50, 100, 1), (1, 50, 1)]
    # the stride keeps its lattice across the cut: 1, 11, ... 91, 101 (= 1 of
    # the second chunk), not 1 of each chunk
    assert chunk_windows([95, 95], start=1, stop=None, stride=10) == [
        (1, 95, 10), (6, 95, 10)]


def test_f1001_a_stride_below_one_aborts(tmp_path):
    """`--stride 0` was swallowed by an `or 1` (the same shape of bug as
    F944) and a negative one went through to cpptraj."""
    work = _system(tmp_path)
    with pytest.raises(PreflightError, match="--stride"):
        _cfg(work, "--stride", "0")
    with pytest.raises(PreflightError, match="--stride"):
        _cfg(work, "--stride", "-5")


def test_f1001_an_extra_ref_without_rmsd_aborts(tmp_path):
    ref = tmp_path / "xtal.pdb"
    ref.write_text("ATOM      1  CA  ALA A   1       0.0   0.0   0.0\n")
    with pytest.raises(PreflightError, match="rmsd"):
        _cfg(_system(tmp_path), "--extra-ref", str(ref),
             "--analyses", "rmsf")


def test_f996_a_single_chunk_is_what_it_always_was(tmp_path, monkeypatch):
    cfg = _cfg(_system(tmp_path), "--start-frame", "5", "--stop-frame", "20")
    s = _scripts(cfg, monkeypatch)
    assert "md.nc 5 20 1" in s["01_strip_rep1"]


def test_f996_without_frame_counts_it_warns_instead_of_guessing(tmp_path,
                                                                monkeypatch,
                                                                caplog):
    """The .nc of the test is not a real NetCDF: the number of frames cannot
    be read, so the old per-chunk behaviour stays and it is SAID."""
    cfg = _cfg(_system(tmp_path, chunks=2), "--start-frame", "5")
    with caplog.at_level("WARNING"):
        s = _scripts(cfg, monkeypatch)
    assert "md.001.nc 5 last 1" in s["01_strip_rep1"]
    assert any("chunk" in r.message.lower() for r in caplog.records)


# --------------------------------------------------------------------------- #
# what is recorded                                                             #
# --------------------------------------------------------------------------- #
def test_the_settings_are_in_the_summary(tmp_path):
    """A number that cannot be reproduced cannot be cited: the water, the
    imaging and the masks of the run go into summary.json, like the
    clustering of F940."""
    cfg = _cfg(_system(tmp_path), "--keep-water", "20")
    block = {**solvent.settings(cfg.water, cfg.topo),
             **imaging.settings(cfg.image),
             **masks.settings(cfg.masks)}
    assert block["keep_water"].startswith("closest 20")
    assert "autoimage" in block
    assert block["fit_mask"] == "@CA,C,N"
