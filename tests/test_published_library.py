"""The PUBLISHED ligands shipped with molechestra are found on their own.

`molechestra/cofactors/ligands/` is the user's LOCAL cache and is in .gitignore:
what a run generates is not redistributed. The published parameters that are
distributed go in `cofactors/published/ligands/`, and the `param` stage has to
find them all the same, without the user passing any flag: that is the whole
point of shipping them.

Today they are the 48 antimicrobials of Malloci et al. (Molecules 2015,
doi 10.3390/molecules200813997, CC BY 4.0), with their published RESP
HF/6-31G(d) charges, which is the expensive calculation.
"""
from __future__ import annotations

import json

import pytest

from molechestra.paramcache import ParamLibrary


def _entry(root, key, *, meta_extra=None):
    d = root / key
    d.mkdir(parents=True, exist_ok=True)
    for suf in (".mol2", ".frcmod", ".lib"):
        (d / f"LIG{suf}").write_text("contenido\n")
    meta = {"resname": "LIG", "charge": 0, "ff": "gaff2", "key": key}
    meta.update(meta_extra or {})
    (d / "meta.json").write_text(json.dumps(meta))
    return d


def test_a_local_cache_entry_is_found(tmp_path):
    lib = ParamLibrary(tmp_path)
    _entry(lib.ligands_dir, "LIG-AAA-qp0-gaff2")
    assert lib.find_ligand("LIG-AAA-qp0-gaff2") is not None


def test_a_published_entry_is_found_even_if_not_in_the_cache(tmp_path,
                                                                      monkeypatch):
    from molechestra import paramcache
    pub = tmp_path / "published"
    monkeypatch.setattr(paramcache, "PUBLISHED_LIGANDS", pub / "ligands")
    _entry(pub / "ligands", "LIG-PUB-qp0-gaff2")
    lib = ParamLibrary(tmp_path / "otra")
    e = lib.find_ligand("LIG-PUB-qp0-gaff2")
    assert e is not None
    assert e.meta.get("published") is True


def test_the_local_cache_wins_over_the_published_one(tmp_path, monkeypatch):
    # if someone re-parameterised with --refresh-params, their version wins
    from molechestra import paramcache
    pub = tmp_path / "published"
    monkeypatch.setattr(paramcache, "PUBLISHED_LIGANDS", pub / "ligands")
    _entry(pub / "ligands", "LIG-X-qp0-gaff2", meta_extra={"de": "publicada"})
    lib = ParamLibrary(tmp_path)
    _entry(lib.ligands_dir, "LIG-X-qp0-gaff2", meta_extra={"de": "local"})
    e = lib.find_ligand("LIG-X-qp0-gaff2")
    assert e.meta["de"] == "local"
    assert not e.meta.get("published")


def test_the_published_entries_are_never_written_over(tmp_path, monkeypatch):
    # storing has to go to the local cache, never overwrite what is distributed
    from molechestra import paramcache
    pub = tmp_path / "published"
    monkeypatch.setattr(paramcache, "PUBLISHED_LIGANDS", pub / "ligands")
    _entry(pub / "ligands", "LIG-Y-qp0-gaff2")
    lib = ParamLibrary(tmp_path)
    src = tmp_path / "src"
    src.mkdir()
    for n in ("a.mol2", "a.frcmod", "a.lib"):
        (src / n).write_text("nuevo\n")
    lib.store_ligand("LIG-Y-qp0-gaff2", {"resname": "LIG"},
                     mol2=src / "a.mol2", frcmod=src / "a.frcmod",
                     lib=src / "a.lib")
    assert (pub / "ligands" / "LIG-Y-qp0-gaff2" / "LIG.mol2").read_text() \
        == "contenido\n"
    assert (lib.ligands_dir / "LIG-Y-qp0-gaff2" / "LIG.mol2").read_text() \
        == "nuevo\n"


def test_an_incomplete_published_entry_is_not_used(tmp_path, monkeypatch):
    from molechestra import paramcache
    pub = tmp_path / "published"
    monkeypatch.setattr(paramcache, "PUBLISHED_LIGANDS", pub / "ligands")
    d = _entry(pub / "ligands", "LIG-Z-qp0-gaff2")
    (d / "LIG.lib").unlink()
    assert ParamLibrary(tmp_path).find_ligand("LIG-Z-qp0-gaff2") is None


def test_published_entries_do_not_warn_about_the_environment(tmp_path, monkeypatch, caplog):
    # the "parameterised in ANOTHER environment" warning makes sense for what the
    # user generated, not for what ships in the package: it would always fire
    import logging
    from molechestra import paramcache
    pub = tmp_path / "published"
    monkeypatch.setattr(paramcache, "PUBLISHED_LIGANDS", pub / "ligands")
    _entry(pub / "ligands", "LIG-W-qp0-gaff2",
             meta_extra={"env": {"rdkit": "0.0", "antechamber": "0.0",
                                 "embed_seed": 1, "mdprep": "0.0"}})
    lib = ParamLibrary(tmp_path)
    with caplog.at_level(logging.WARNING):
        assert lib.find_ligand("LIG-W-qp0-gaff2") is not None
    assert "ANOTHER environment" not in caplog.text


# --------------------------------------------------------------------------- #
# the ones that really ship in the package                                     #
# --------------------------------------------------------------------------- #
def _shipped():
    from molechestra import paramcache
    d = paramcache.PUBLISHED_LIGANDS
    return sorted(p for p in d.iterdir() if p.is_dir()) if d.is_dir() else []


@pytest.mark.skipif(not _shipped(), reason="no published ligands installed")
def test_all_published_entries_are_complete_and_cited():
    lib = ParamLibrary()
    for d in _shipped():
        e = lib.find_ligand(d.name)
        assert e is not None, f"{d.name} is not found"
        assert e.complete, f"{d.name} incomplete"
        assert e.meta.get("source_doi"), f"{d.name} without a source DOI"
        assert e.meta.get("source_licence"), f"{d.name} without a licence"


@pytest.mark.skipif(not _shipped(), reason="no published ligands installed")
def test_each_published_key_is_reproduced_from_its_smiles():
    # it is what decides whether a normal run finds them
    pytest.importorskip("rdkit")
    lib = ParamLibrary()
    for d in _shipped():
        e = lib.find_ligand(d.name)
        key, _ = ParamLibrary.ligand_key(
            resname=e.meta["resname"], charge=e.meta["charge"],
            ff=e.meta["ff"], smiles=e.meta["smiles"])
        assert key == d.name, f"{d.name}: the key does not come from its SMILES"


@pytest.mark.skipif(not _shipped(), reason="no published ligands installed")
def test_no_published_entry_has_guessed_parameters():
    # parmchk2 marks with ATTN what it did not find and had to estimate
    lib = ParamLibrary()
    for d in _shipped():
        e = lib.find_ligand(d.name)
        assert e.meta.get("frcmod_attn") == 0, f"{d.name} has ATTN lines"


@pytest.mark.skipif(not _shipped(), reason="no published ligands installed")
def test_each_published_smiles_is_the_same_species_as_its_parameters():
    """F238: the key coming from the SMILES is not enough.

    The key is the InChIKey of the SMILES, and the SMILES was derived by the
    importer from the source .sdf. If that .sdf has an incomplete valence (a C
    with three bonds and no declared charge), RDKit fills the gap with an
    implicit H when re-reading the SMILES: the key ends up pointing to a species
    with MORE H than the one parameterised inside. Then a run with that SMILES
    finds the entry and takes the charges of ANOTHER molecule.
    """
    Chem = pytest.importorskip("rdkit.Chem")
    lib = ParamLibrary()
    for d in _shipped():
        e = lib.find_ligand(d.name)
        m = Chem.MolFromSmiles(e.meta["smiles"])
        assert m is not None, f"{d.name}: RDKit cannot read its SMILES"
        m = Chem.AddHs(m)
        assert m.GetNumAtoms() == e.meta["n_atoms"], (
            f"{d.name} ({e.meta.get('compuesto')}): the SMILES gives "
            f"{m.GetNumAtoms()} atoms and the stored parameters have "
            f"{e.meta['n_atoms']}")
        assert Chem.GetFormalCharge(m) == e.meta["charge"], (
            f"{d.name}: the SMILES adds up to {Chem.GetFormalCharge(m):+d} and the "
            f"entry declares {e.meta['charge']:+d}")


def test_an_entry_indexed_by_another_species_is_not_reused(tmp_path):
    """F238: the guard that prevents taking the charges of another molecule.

    If the SMILES the entry is indexed by does not describe the parameters it
    stores, reusing it would put charges and atom names of another species into
    the system. `param` checks it on the entry itself (not against the run's
    geometry, which on the reuse path does not determine the charges).
    """
    pytest.importorskip("rdkit")
    from molechestra.errors import PreflightError
    from molechestra.s06_param import _check_same_species

    lib = ParamLibrary(tmp_path)
    # ethanol: CCO is 9 atoms with the Hs, not 11
    _entry(lib.ligands_dir, "LIG-AAA-qp0-gaff2",
             meta_extra={"smiles": "CCO", "n_atoms": 11})
    with pytest.raises(PreflightError, match="is not consistent"):
        _check_same_species(lib.find_ligand("LIG-AAA-qp0-gaff2"),
                                 "LIG-AAA-qp0-gaff2")

    # consistent: no complaint
    _entry(lib.ligands_dir, "LIG-BBB-qp0-gaff2",
             meta_extra={"smiles": "CCO", "n_atoms": 9})
    _check_same_species(lib.find_ligand("LIG-BBB-qp0-gaff2"),
                             "LIG-BBB-qp0-gaff2")

    # without a stored SMILES there is nothing to check (old entries)
    _entry(lib.ligands_dir, "LIG-CCC-qp0-gaff2", meta_extra={"n_atoms": 9})
    _check_same_species(lib.find_ligand("LIG-CCC-qp0-gaff2"),
                             "LIG-CCC-qp0-gaff2")
