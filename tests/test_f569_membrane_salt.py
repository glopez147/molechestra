"""F569: the background salt of a membrane follows the same convention as the
water route: neutralise with counterions and, ON TOP, N = round(salt_mM *
waters / 55500) pairs placed on waters chosen with SALT_SEED.

packmol-memgen with `--salt --saltcon C` counts the counterions INSIDE C
(cation = C*V, anion = C*V - |Q|): measured on sys_lo12n200 (30 Na+, 4 Cl-),
where the water rule gives ~61 Na+ and ~31 Cl-. Project decision,
2026-12-08: one convention in all of molechestra."""
import random

import pytest

from molechestra import membrane
from molechestra import s09_tleap as t
from molechestra.s10_validate import salt_concentration, salt_warning_text


def _cmd(tmp_path, **kw):
    pdb = tmp_path / "complex.pdb"
    pdb.write_text("ATOM\n")
    return membrane.command(membrane.parse_composition("POPC", None),
                            pdb=pdb, output_pdb=tmp_path / "memb.pdb", **kw)


def test_f569_packmol_memgen_is_not_asked_for_salt(tmp_path):
    import inspect
    # the salt is not even a parameter of the command any more
    assert "salt_mM" not in inspect.signature(membrane.command).parameters
    cmd = _cmd(tmp_path)
    assert "--salt" not in cmd
    assert "--saltcon" not in cmd


def test_f569_counterions_are_still_the_requested_ions(tmp_path):
    # packmol-memgen always neutralises, and its default cation is K+
    # (main.py of AmberTools 26: --salt_c default "K+", used without --salt)
    cmd = _cmd(tmp_path)
    assert cmd[cmd.index("--salt_c") + 1] == "Na+"
    assert cmd[cmd.index("--salt_a") + 1] == "Cl-"
    cmd = _cmd(tmp_path, cation="K+")
    assert cmd[cmd.index("--salt_c") + 1] == "K+"
    assert "--salt" not in cmd


def _atom(serial, name, resn, chain, resseq, x, y, z):
    return (f"ATOM  {serial:5d} {name:<4s} {resn:<3s} {chain}{resseq:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00\n")


def _packed(path, n_wat, n_na=2):
    """A packmol-memgen-like PDB: one lipid head, waters, counterions."""
    lines = [_atom(1, "P31", "PC", "A", 1, 0, 0, 0), "TER\n"]
    s = 2
    for k in range(n_wat):
        x = float(k % 40) * 3.1
        y = float(k // 40) * 3.1
        for name, dx in (("O", 0.0), ("H1", 0.96), ("H2", -0.24)):
            lines.append(_atom(s, name, "WAT", "F", k + 1, x + dx, y, 20.0))
            s += 1
        lines.append("TER\n")
    for k in range(n_na):
        lines.append(_atom(s, "Na+", "Na+", "H", k + 1, 1.0, 1.0, -30.0 - k))
        s += 1
        lines.append("TER\n")
    lines.append("END\n")
    path.write_text("".join(lines))


def _residues(path):
    out = []
    for l in path.read_text().splitlines():
        if l.startswith(("ATOM", "HETATM")):
            key = l[17:27]
            if not out or out[-1][0] != key:
                out.append((key, l[17:20].strip(), []))
            out[-1][2].append((l[12:16].strip(),
                               (float(l[30:38]), float(l[38:46]),
                                float(l[46:54]))))
    return out


def test_f569_pairs_follow_the_water_rule(tmp_path):
    src, dst = tmp_path / "bilayer.pdb", tmp_path / "bilayer_salt.pdb"
    _packed(src, 740)
    info = t.membrane_salt(src, dst, 150.0, "Na+", "Cl-", seed=42)
    # 150 * 740 / 55500 = 2.0 -> 2 pairs, over the waters BEFORE the salt
    assert info["n_waters"] == 740
    assert info["pairs"] == round(150.0 * 740 / t.WATERS_PER_MOLAR) == 2
    res = _residues(dst)
    names = [r[1] for r in res]
    assert names.count("WAT") == 740 - 4
    assert names.count("Na+") == 2 + 2          # counterions + salt
    assert names.count("Cl-") == 2


def test_f569_ions_sit_on_the_oxygen_of_waters_chosen_with_the_seed(tmp_path):
    src, dst = tmp_path / "bilayer.pdb", tmp_path / "bilayer_salt.pdb"
    _packed(src, 1110)
    info = t.membrane_salt(src, dst, 150.0, "Na+", "Cl-", seed=42)
    n = info["pairs"]
    assert n == 3
    # the rule of choose_salt_waters / addIonsRand with random.Random(seed)
    oxy = [r[2][0][1] for r in _residues(src) if r[1] == "WAT"]
    rng = random.Random(42)
    pool = list(range(len(oxy)))
    want = []
    for ion in ("Na+", "Cl-") * n:
        want.append((ion, oxy[pool.pop(rng.randrange(len(pool)))]))
    got = [(r[1], r[2][0][1]) for r in _residues(dst)
           if r[1] in ("Na+", "Cl-")][2:]          # after the 2 counterions
    assert [g[0] for g in got] == [w[0] for w in want]
    for (_i, a), (_j, b) in zip(got, want):
        assert a == pytest.approx(b, abs=1e-3)
    # every ion is ONE atom and its water is gone
    for r in _residues(dst):
        if r[1] in ("Na+", "Cl-"):
            assert len(r[2]) == 1
    left = {r[2][0][1] for r in _residues(dst) if r[1] == "WAT"}
    assert not any(tuple(w[1]) in left for w in want)
    # same seed, same file
    dst2 = tmp_path / "again.pdb"
    t.membrane_salt(src, dst2, 150.0, "Na+", "Cl-", seed=42)
    assert dst2.read_text() == dst.read_text()


def test_f569_validate_no_longer_warns_on_a_membrane(tmp_path):
    src, dst = tmp_path / "bilayer.pdb", tmp_path / "bilayer_salt.pdb"
    _packed(src, 3700)
    info = t.membrane_salt(src, dst, 150.0, "Na+", "Cl-", seed=42)
    names = [r[1] for r in _residues(dst)]
    pairs = min(names.count("Na+"), names.count("Cl-"))
    assert pairs == info["pairs"] == 10
    assert salt_warning_text(pairs, names.count("WAT"), 150.0,
                             membrane=True) is None
    assert salt_concentration(pairs, pairs, names.count("WAT")) == \
        pytest.approx(150.0, abs=1.0)


def test_f569_no_salt_copies_the_packing(tmp_path):
    src, dst = tmp_path / "bilayer.pdb", tmp_path / "bilayer_salt.pdb"
    _packed(src, 740)
    info = t.membrane_salt(src, dst, 0.0, "Na+", "Cl-", seed=42)
    assert info["pairs"] == 0
    assert [r[1] for r in _residues(dst)] == [r[1] for r in _residues(src)]


def test_f569_salt_that_does_not_fit_aborts(tmp_path):
    from molechestra.errors import StageError
    src, dst = tmp_path / "bilayer.pdb", tmp_path / "bilayer_salt.pdb"
    _packed(src, 3)
    with pytest.raises(StageError):
        t.membrane_salt(src, dst, 60000.0, "Na+", "Cl-", seed=42)


def test_f569_waters_of_the_complex_are_never_replaced(tmp_path):
    """revisor-cientifico (2026-12-08): a WAT of the complex (metal site,
    --keep-waters) was a candidate; with seed 139 the metal-site water was
    replaced and the ligand moved from mol.3 to mol.2. As in the water route
    (prior_waters, project decision of 2026-10-17) only the packed waters are
    candidates."""
    src = tmp_path / "bilayer.pdb"
    lines = [_atom(1, "CA", "ALA", "A", 1, 0, 0, 0), "TER\n",
             _atom(2, "ZN", "ZN", "A", 2, 2, 0, 0), "TER\n",
             _atom(3, "O", "WAT", "A", 3, 4, 0, 0), "TER\n",
             _atom(4, "C1", "LIG", "L", 4, 6, 0, 0), "TER\n"]
    s = 5
    for k in range(370):
        for name, dx in (("O", 0.0), ("H1", 0.96), ("H2", -0.24)):
            lines.append(_atom(s, name, "WAT", "W", k + 1, k * 3.1 + dx, 9, 20))
            s += 1
        lines.append("TER\n")
    lines.append("END\n")
    src.write_text("".join(lines))
    solute = [r[0] for r in _residues(src)][:4]
    for seed in range(400):
        dst = tmp_path / f"out{seed}.pdb"
        info = t.membrane_salt(src, dst, 150.0, "Na+", "Cl-", seed=seed,
                               prior_waters=1)
        # N over ALL waters, as pass 1 of the water route counts them
        assert info["n_waters"] == 371 and info["pairs"] == 1
        res = [r[0] for r in _residues(dst)][:4]
        assert res == solute, seed
