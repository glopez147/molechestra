"""F451: with `--extra-ligand`, the convergence verdict only looked at the MAIN
ligand.

`dock` writes one pdbqt per independent run, then `_split_multiligand_output`
leaves that file with the MAIN ligand ONLY and puts each other ligand of the
set in its own sidecar. The convergence record was built right after with
`heavy_coords_first_pose(run_pdbqt)`, so `top_pose_rmsd_vs_best` -the number
that decides CONVERGE / DOES NOT CONVERGE- was the RMSD of the main molecule
alone.

The pose of a co-docked set is the pose OF THE SET (PROJECT §5.35): every
ligand travels in it. Two runs that put the main ligand in the same place and
the other one 8 A apart are NOT the same solution, and molechestra was calling them
converged.
"""
from __future__ import annotations


def _pdbqt(coords, name="C"):
    """Minimal one-model pose pdbqt with these heavy atoms."""
    lines = ["MODEL 1", "REMARK VINA RESULT:    -9.0      0.000      0.000"]
    for i, (x, y, z) in enumerate(coords, 1):
        lines.append(
            f"ATOM  {i:5d}  {name}{i:<2d} UNL     1    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00     0.000 C ")
    lines += ["TORSDOF 0", "ENDMDL", ""]
    return "\n".join(lines)


def _write_run(tmp_path, n, main, extra):
    from molechestra import s05_dock

    run = tmp_path / f"dock_out_pocket1_run{n}.pdbqt"
    run.write_text(_pdbqt(main), encoding="utf-8")
    s05_dock._extra_sidecar(run, "B11").write_text(_pdbqt(extra),
                                                   encoding="utf-8")
    return run


def test_f451_top_coords_cover_the_whole_set(tmp_path):
    from molechestra import dockparams, s05_dock

    main = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)]
    extra = [(10.0, 0.0, 0.0)]
    run = _write_run(tmp_path, 1, main, extra)

    alone = dockparams.heavy_coords_first_pose(
        run.read_text(encoding="utf-8"))
    assert len(alone) == 2                      # what was measured before

    rec = s05_dock.top_coords_record(run, [("CCO", "B11")], main="MS4")
    groups = rec["top_coords_per_ligand"]
    assert [g[0] for g in groups] == ["MS4", "B11"]     # main first, then extras
    assert groups[0][1] == alone                        # each one kept apart
    assert groups[1][1] == [[10.0, 0.0, 0.0]]

    # with no extra ligand nothing changes: the record is the historical one
    assert s05_dock.top_coords_record(run, []) == {"top_coords": alone}


def test_f451_a_set_whose_other_ligand_moved_does_not_converge(tmp_path):
    from molechestra import dockparams, s05_dock

    main = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)]
    r1 = _write_run(tmp_path, 1, main, [(10.0, 0.0, 0.0)])
    r2 = _write_run(tmp_path, 2, main, [(18.0, 0.0, 0.0)])   # 8 A away

    def runs(extras):
        out = []
        for i, (s, r) in enumerate(((42, r1), (7961, r2)), 1):
            d = {"run": i, "seed": s, "affinities": [-9.0],
                 "best_affinity": -9.0, "poses_file": r.name}
            d.update(s05_dock.top_coords_record(r, extras, main="MS4"))
            out.append(d)
        return out

    good = dockparams.convergence(runs([("CCO", "B11")]))
    assert good["converged"] is False
    assert good["max_top_pose_rmsd"] == 8.0            # the molecule that moved
    assert good["top_pose_rmsd_per_ligand"] == [{"MS4": 0.0, "B11": 8.0}]

    # the old behaviour, kept here so the regression is unmistakable: looking
    # at the main ligand alone the two runs are identical and it says CONVERGE
    bad = dockparams.convergence(runs([]))
    assert bad["max_top_pose_rmsd"] == 0.0
    assert bad["converged"] is True


# --------------------------------------------------------------------------- #
# F452: averaging the RMSD over the whole set DILUTES it                       #
# --------------------------------------------------------------------------- #
def test_f452_a_main_ligand_that_moved_is_not_diluted_by_the_other(tmp_path):
    """The first fix of F451 concatenated the atoms of every ligand into ONE
    list and compared it against the single 2.0 A threshold. That average
    hides a molecule that really moved behind one that did not: with 17 + 22
    atoms the main ligand needed 2.0*sqrt(39/17) = 3.03 A to trip the same
    threshold, so cases that used to be caught started saying CONVERGE.

    The verdict has to be per LIGAND: the largest of the per-molecule RMSDs
    against the same threshold.
    """
    from molechestra import dockparams, s05_dock

    # 17 atoms for the main one and 22 for the extra, as in the real system
    main_a = [(float(i), 0.0, 0.0) for i in range(17)]
    main_b = [(float(i), 2.5, 0.0) for i in range(17)]     # moved 2.5 A
    extra = [(0.0, 0.0, float(i)) for i in range(22)]      # did not move

    r1 = _write_run(tmp_path, 1, main_a, extra)
    r2 = _write_run(tmp_path, 2, main_b, extra)
    extras = [("CCO", "B11")]

    def runs():
        out = []
        for i, (s, r) in enumerate(((42, r1), (7961, r2)), 1):
            d = {"run": i, "seed": s, "affinities": [-9.0],
                 "best_affinity": -9.0, "poses_file": r.name}
            d.update(s05_dock.top_coords_record(r, extras))
            out.append(d)
        return out

    conv = dockparams.convergence(runs())
    assert conv["max_top_pose_rmsd"] == 2.5          # the molecule, not the set
    assert conv["converged"] is False

    # and the per-ligand numbers are reported, not only the maximum
    assert conv["top_pose_rmsd_per_ligand"] == [{"MS4": 2.5, "B11": 0.0}] or \
           conv["top_pose_rmsd_per_ligand"][0]["B11"] == 0.0


def test_f452_a_single_ligand_run_measures_exactly_what_it_always_did(tmp_path):
    from molechestra import dockparams, s05_dock

    a = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)]
    b = [(0.0, 1.0, 0.0), (1.0, 1.0, 0.0)]
    r1 = tmp_path / "one_run1.pdbqt"
    r1.write_text(_pdbqt(a), encoding="utf-8")
    r2 = tmp_path / "one_run2.pdbqt"
    r2.write_text(_pdbqt(b), encoding="utf-8")

    runs = []
    for i, r in enumerate((r1, r2), 1):
        d = {"run": i, "seed": i, "affinities": [-9.0], "best_affinity": -9.0,
             "poses_file": r.name}
        d.update(s05_dock.top_coords_record(r, []))
        runs.append(d)
    conv = dockparams.convergence(runs)
    assert conv["max_top_pose_rmsd"] == 1.0
    assert conv["converged"] is True
