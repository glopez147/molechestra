"""The hydrogen bonds were looked for by atom NAME, not by element (F981).

`_ana_hbonds` emitted `@N*,O*` as donormask/acceptormask. In cpptraj `@`
selects by atom NAME ("All masks are case-sensitive", Atom Mask Selection
Syntax); selecting by ELEMENT is `@/`, e.g. `@/N`. For a protein the names of
the donors and acceptors start with N or O and the two masks agree, but the
atom names of a ligand or of a cofactor are whatever whoever wrote its
parameters chose (`--cofactor-prep` / `--cofactor-lib` take a file from
outside), and there the name mask silently leaves them out.

Measured with cpptraj V7.6.2 on tz2.ortho (10 frames, solute): with the names
as they come, both masks find the SAME 9 hydrogen bonds (4.778 per frame);
renaming the N/O atoms of residues 1-6 to X1/X2, `@N*,O*` finds ZERO with no
warning, and `@/N,O` keeps the same 9.

Pure Python: neither AmberTools nor RDKit are needed.
"""

from __future__ import annotations

import pytest

from molechestra import cli, pipeline

RESNAMES = ("ALA",) * 4 + ("NDP", "LIG", "WAT")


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


def _cfg(tmp_path, *argv, resnames=RESNAMES):
    from molechestra.s12_analyze import _build_cfg
    work = tmp_path / "S"
    (work / "rep1").mkdir(parents=True)
    _prmtop(work, list(resnames))
    (work / "rep1" / "md.nc").write_text("x")
    args = cli.build_parser().parse_args(
        ["analyze", "-o", str(work), "--ref", "first", "--cpptraj", "cpptraj",
         "--cof-resname", "NDP", *argv])
    cfg = _build_cfg(pipeline.make_ctx(args))
    cfg.trajs = [[work / "rep1" / "md.nc"]]
    return cfg


def _script(cfg, monkeypatch) -> str:
    from molechestra.analysis import calculations
    out: dict[str, str] = {}
    monkeypatch.setattr(calculations._cp, "_cpptraj",
                        lambda c, name, s, tag=None: out.update({name: s}))
    calculations._ana_hbonds(cfg)
    return "\n".join(out.values())


# --------------------------------------------------------------------------- #
# F981                                                                         #
# --------------------------------------------------------------------------- #
def test_f981_the_masks_select_by_element(tmp_path, monkeypatch):
    txt = _script(_cfg(tmp_path), monkeypatch)
    assert "@/N,O" in txt
    assert "@N*,O*" not in txt


def test_f981_every_hbond_mask_is_by_element(tmp_path, monkeypatch):
    """Six masks are emitted (ligand donor/acceptor, cofactor donor/acceptor
    and their environments): not one of them may stay on names."""
    txt = _script(_cfg(tmp_path), monkeypatch)
    masks = [tok for line in txt.splitlines() if line.startswith("hbond ")
             for tok in line.split() if "@" in tok]
    assert masks, "the hbond script emitted no mask"
    for m in masks:
        assert "@/" in m, f"mask by name: {m}"


def test_f981_the_ligand_and_the_cofactor_keep_their_residue(tmp_path,
                                                             monkeypatch):
    """The change is the element, nothing else: the residues each mask is
    about stay what they were."""
    txt = _script(_cfg(tmp_path), monkeypatch)
    assert ":6@/N,O" in txt                 # the ligand (LIG, residue 6)
    assert ":5@/N,O" in txt                 # the cofactor (NDP, residue 5)
    assert ":1-4,5@/N,O" in txt             # protein + cofactor environment


@pytest.mark.parametrize("resnames,argv", [
    (RESNAMES, []),
    (("ALA",) * 4 + ("NDP", "WAT"), ["--no-ligand"]),
])
def test_f981_no_mask_by_name_survives_anywhere(tmp_path, monkeypatch,
                                                resnames, argv):
    """Also for a system without a ligand (F167), where only the block of the
    cofactor is left."""
    txt = _script(_cfg(tmp_path, *argv, resnames=resnames), monkeypatch)
    assert "hbond " in txt
    assert "N*" not in txt and "O*" not in txt
