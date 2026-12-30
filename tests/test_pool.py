"""batch with several proteins (pool.py): reading and matrix (without the stack)."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from molechestra import pool
from molechestra.errors import PreflightError


def _a(**kw):
    base = {"proteins_file": None, "proteins_dir": None}
    base.update(kw)
    return SimpleNamespace(**base)


def test_proteins_from_a_folder(tmp_path):
    for n in ("b.cif", "a.pdb", "notas.txt", "c d.mmcif"):
        (tmp_path / n).write_text("x")
    ps = pool.read_proteins(_a(proteins_dir=str(tmp_path)))
    assert [p["nombre"] for p in ps] == ["a", "b", "c_d"]
    assert all(p["opciones"] == {} for p in ps)


def test_tsv_with_per_protein_options(tmp_path):
    (tmp_path / "x.cif").write_text("x")
    (tmp_path / "y.cif").write_text("x")
    (tmp_path / "p.tsv").write_text(
        "nombre\testructura\tcofactor_resname\tcof-reactive\tsalt_mM\t"
        "keep_ions\n"
        "IRED\tx.cif\tNDP\tC4N\t100\tsi\n"
        "# comentario\n"
        "LIPA\ty.cif\t\t\t\t\n")
    ps = pool.read_proteins(_a(proteins_file=str(tmp_path / "p.tsv")))
    assert ps[0]["opciones"] == {"cofactor_resname": "NDP",
                                 "cof_reactive": "C4N", "salt_mM": 100.0,
                                 "keep_ions": True}
    assert ps[1]["opciones"] == {}                     # empty cells: command line
    assert ps[0]["estructura"] == tmp_path / "x.cif"   # relative to the TSV


def test_tsv_rejects_columns_that_are_not_options(tmp_path):
    (tmp_path / "x.cif").write_text("x")
    (tmp_path / "p.tsv").write_text("nombre\testructura\tcofactorr\n"
                                    "A\tx.cif\tNDP\n")
    with pytest.raises(PreflightError) as e:
        pool.read_proteins(_a(proteins_file=str(tmp_path / "p.tsv")))
    assert "cofactorr" in str(e.value)
    (tmp_path / "q.tsv").write_text("nombre\testructura\tsmiles\nA\tx.cif\tC\n")
    with pytest.raises(PreflightError):              # it belongs to the batch, not to the row
        pool.read_proteins(_a(proteins_file=str(tmp_path / "q.tsv")))


def test_repeated_names_and_missing_structures(tmp_path):
    (tmp_path / "x.cif").write_text("x")
    (tmp_path / "p.tsv").write_text("nombre\testructura\nA\tx.cif\nA\tx.cif\n")
    with pytest.raises(PreflightError):
        pool.read_proteins(_a(proteins_file=str(tmp_path / "p.tsv")))
    (tmp_path / "q.tsv").write_text("nombre\testructura\nA\tnoexiste.cif\n")
    with pytest.raises(PreflightError) as e:
        pool.read_proteins(_a(proteins_file=str(tmp_path / "q.tsv")))
    assert "noexiste" in str(e.value)


def _pair(tmp_path, name, affinity):
    d = tmp_path / name
    d.mkdir()
    (d / "dock_energies.json").write_text(json.dumps(
        {"affinities": [affinity, affinity + 0.5],
         "convergence": {"converged": True}}))
    return {"estado": "OK", "dir": str(d)}


def test_matrix_ranks_z_and_control(tmp_path):
    prots = [{"nombre": "P1"}, {"nombre": "P2"}]
    substrates = [("ctrl", "C"), ("s1", "CC"), ("s2", "CCC")]
    # P2 scores everything 3 kcal/mol "better": the pocket, not the substrates
    res = {("P1", "ctrl"): _pair(tmp_path, "a", -6.0),
           ("P1", "s1"): _pair(tmp_path, "b", -7.0),
           ("P1", "s2"): _pair(tmp_path, "c", -5.0),
           ("P2", "ctrl"): _pair(tmp_path, "d", -9.0),
           ("P2", "s1"): _pair(tmp_path, "e", -10.0),
           ("P2", "s2"): {"estado": "FALLO", "error": "x"}}
    rows = pool.matrix(res, prots, substrates, "ctrl")
    f = {(x["proteina"], x["sustrato"]): x for x in rows}
    assert f[("P1", "s1")]["rango_en_proteina"] == 1
    assert f[("P1", "s1")]["delta_control"] == -1.0
    assert f[("P2", "s1")]["delta_control"] == -1.0     # same relative effect
    assert f[("P1", "s1")]["z_en_proteina"] == pytest.approx(-1.0)
    assert "z_en_proteina" not in f[("P2", "s1")]       # only 2 substrates OK
    assert f[("P2", "s1")]["rango_entre_proteinas"] == 1
    assert f[("P2", "s2")]["estado"] == "FALLO"


def test_summary_writes_tsv_and_md_with_the_warning(tmp_path):
    prots = [{"nombre": "P1"}]
    substrates = [("s1", "C")]
    res = {("P1", "s1"): _pair(tmp_path, "a", -6.0)}
    pool._summary(res, prots, substrates, tmp_path / "out", None)
    md = (tmp_path / "out" / "MATRIX.md").read_text()
    assert "NOT comparable between" in md and "-6.00" in md
    tsv = (tmp_path / "out" / "matrix.tsv").read_text().splitlines()
    assert tsv[0].startswith("proteina\tsustrato") and len(tsv) == 2
