"""crossdock: superposition, ligand choice and reference (no Vina)."""
from __future__ import annotations

import math

import pytest

from molechestra import crossdock as cd
from molechestra import pdbio
from molechestra.errors import PreflightError, StageError


def _at(record, name, resname, chain, resseq, x, y, z, el=None):
    return pdbio.Atom(record, 0, name, resname, chain, resseq, x, y, z,
                      el or name[:1])


def test_align_with_gaps():
    pairs = cd.align("ACDEFGHIK", "ACDGHIK")
    aligned = {(i, j) for i, j in pairs}
    assert (0, 0) in aligned and (8, 6) in aligned
    ident = sum(1 for i, j in pairs if "ACDEFGHIK"[i] == "ACDGHIK"[j])
    assert ident == 7


def _rot(t):
    c, s = math.cos(t), math.sin(t)
    return [[c, -s, 0], [s, c, 0], [0, 0, 1]]


def test_superpose_recovers_the_transform_even_if_a_loop_moves():
    import random

    import numpy as np
    random.seed(3)
    P = [[random.uniform(-15, 15) for _ in range(3)] for _ in range(60)]
    R = np.array(_rot(0.7))
    t = np.array([5.0, -3.0, 2.0])
    # Y = the same protein rotated/translated; 10 CA of a "loop" moved 6 A
    Q = (np.array(P) - t) @ R             # P = Q @ R.T + t
    Q[50:] += 6.0
    pairs = [(_at("ATOM", "CA", "ALA", "A", i, *p),
              _at("ATOM", "CA", "ALA", "A", i, *q))
             for i, (p, q) in enumerate(zip(P, Q.tolist()))]
    sup = cd.superpose(pairs)
    assert sup["n_nucleo"] == 50                     # the loop was left out
    assert sup["rmsd_nucleo"] < 1e-6
    assert np.allclose(sup["R"], R, atol=1e-6)


def test_superpose_requires_a_minimum_of_pairs():
    pairs = [(_at("ATOM", "CA", "ALA", "A", i, i, 0, 0),
              _at("ATOM", "CA", "ALA", "A", i, i, 0, 0)) for i in range(10)]
    with pytest.raises(StageError):
        cd.superpose(pairs)


def _identity():
    import numpy as np
    return {"R": np.eye(3), "t": np.zeros(3)}


def test_choose_ligand_ignores_additives_and_requires_being_in_the_box(tmp_path):
    f = tmp_path / "y.pdb"
    ats = ([_at("HETATM", f"C{i}", "BEN", "A", 1, 1.0 + i * 0.3, 0, 0)
            for i in range(9)]
           + [_at("HETATM", f"C{i}", "GOL", "A", 2, 0.5, 0.5 + i * 0.2, 0)
              for i in range(6)]
           + [_at("HETATM", f"C{i}", "XYZ", "A", 3, 40 + i * 0.3, 40, 40)
              for i in range(9)])
    pdbio.write_pdb(f, ats)
    cands = cd.candidates(f, exclude=set())
    assert {k[3] for k in cands} == {"BEN", "XYZ"}           # without the GOL
    k, _, _X, d = cd.choose_ligand(cands, _identity(), [2.0, 0, 0],
                                   [20, 20, 20], None)
    assert k[3] == "BEN" and d < 1.0
    with pytest.raises(StageError) as e:                      # XYZ: outside
        cd.choose_ligand(cands, _identity(), [2.0, 0, 0], [20, 20, 20],
                          "XYZ")
    assert "OUTSIDE" in str(e.value)
    with pytest.raises(PreflightError):
        cd.choose_ligand(cands, _identity(), [0, 0, 0], [20, 20, 20], "NAD")


CIF_ETHANOL = """data_TEST
loop_
_chem_comp_bond.comp_id
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
_chem_comp_bond.pdbx_aromatic_flag
EOH C1 C2 SING N
EOH C2 O  SING N
EOH C1 H11 SING N
"""


def test_reference_from_the_chem_comp_bond(tmp_path):
    pytest.importorskip("rdkit")
    import numpy as np
    y = tmp_path / "y.cif"
    y.write_text(CIF_ETHANOL)
    ats = [_at("HETATM", "C1", "EOH", "A", 1, 0, 0, 0),
           _at("HETATM", "C2", "EOH", "A", 1, 1.5, 0, 0),
           _at("HETATM", "O", "EOH", "A", 1, 2.0, 1.4, 0)]
    X = np.array([[a.x, a.y, a.z] for a in ats])
    ref, smi, origin = cd.rdkit_reference(y, ("A", 1, "", "EOH"), ats, X, None)
    assert smi == "CCO" and ref.GetNumAtoms() == 3 and "chem_comp" in origin
    # with a heavy atom missing from the crystal: it stops
    with pytest.raises(StageError) as e:
        cd.rdkit_reference(y, ("A", 1, "", "EOH"), ats[:2], X[:2], None)
    assert "missing heavy atoms" in str(e.value)


def test_reference_with_smiles(tmp_path):
    pytest.importorskip("rdkit")
    import numpy as np
    ats = [_at("HETATM", "C1", "EOH", "A", 1, 0, 0, 0),
           _at("HETATM", "C2", "EOH", "A", 1, 1.5, 0, 0),
           _at("HETATM", "O1", "EOH", "A", 1, 2.0, 1.4, 0)]
    X = np.array([[a.x, a.y, a.z] for a in ats])
    ref, _smi, origin = cd.rdkit_reference(tmp_path / "no.cif",
                                           ("A", 1, "", "EOH"), ats, X, "OCC")
    assert ref.GetNumAtoms() == 3 and origin == "--cross-smiles"
    with pytest.raises(StageError):                    # another molecule
        cd.rdkit_reference(tmp_path / "no.cif", ("A", 1, "", "EOH"), ats, X,
                            "CCCO")


# --------------------------------------------------------------------------- #
# F196: crossdock inherited the ENGINE but not the binary path                #
# --------------------------------------------------------------------------- #
def _ctx_crossdock(tmp_path, params, **args):
    import argparse
    import json

    from molechestra.context import Ctx
    from molechestra.paths import Paths
    from molechestra.state import State

    (tmp_path / "dock_energies.json").write_text(json.dumps(
        {"center": [1.0, 2.0, 3.0], "box": [20, 20, 20], "params": params}),
        encoding="utf-8")
    base = {"vina_gpu_bin": None}
    base.update(args)
    return Ctx(args=argparse.Namespace(**base), paths=Paths(tmp_path),
               state=State(tmp_path), work=tmp_path)


def test_f196_crossdock_resolves_the_gpu_binary_before_preparing_anything(
        tmp_path, monkeypatch):
    """`as_dict()` does not store `gpu_bin` (it is a machine path), so crossdock
    inherited 'vina-gpu' without knowing where the binary is and aborted late,
    after converting structures and generating ligands."""
    from molechestra import dockengines

    d = tmp_path / "vinagpu"
    d.mkdir()
    exe = d / dockengines.GPU_BIN
    exe.write_text("#!/bin/sh\nexit 0\n")
    for k in dockengines.GPU_KERNELS:
        (d / k).write_bytes(b"\x00kernel")
    monkeypatch.delenv(dockengines.GPU_ENV, raising=False)

    ctx = _ctx_crossdock(tmp_path, {"engine": "vina-gpu", "gpu_thread": 8000},
                         vina_gpu_bin=str(exe))
    _, _, dp = cd._parameters(ctx)
    assert dp.engine == "vina-gpu"
    assert dp.gpu_bin == str(exe.resolve())


def test_f196_without_gpu_binary_crossdock_aborts_with_the_recipe(tmp_path,
                                                             monkeypatch):
    from molechestra import dockengines

    monkeypatch.delenv(dockengines.GPU_ENV, raising=False)
    monkeypatch.setattr(dockengines.shutil, "which", lambda *_a, **_k: None)
    ctx = _ctx_crossdock(tmp_path, {"engine": "vina-gpu"})
    with pytest.raises(PreflightError) as e:
        cd._parameters(ctx)
    assert dockengines.GPU_BIN in str(e.value)


def test_f196_the_cpu_path_looks_for_no_binary(tmp_path, monkeypatch):
    from molechestra import dockengines

    def explode(*_a, **_k):                     # pragma: no cover - never called
        raise AssertionError("the CPU path must not touch the GPU engine")

    monkeypatch.setattr(dockengines, "find_gpu_binary", explode)
    ctx = _ctx_crossdock(tmp_path, {"engine": "vina-cpu", "exhaustiveness": 32})
    center, box, dp = cd._parameters(ctx)
    assert (center, box, dp.engine) == ([1.0, 2.0, 3.0], [20, 20, 20],
                                         "vina-cpu")


def test_f196_the_log_does_not_mention_exhaustiveness_with_the_gpu_engine():
    """With the GPU that number means nothing (F221): the effort is set by
    --gpu-thread and --gpu-search-depth."""
    from molechestra import dockparams

    gpu = cd._effort(dockparams.DockParams(engine="vina-gpu",
                                             gpu_thread=4000,
                                             gpu_search_depth=26))
    assert "exhaustiveness" not in gpu
    assert "4000" in gpu and "26" in gpu
    cpu = cd._effort(dockparams.DockParams())
    assert cpu == "exhaustiveness 32"
