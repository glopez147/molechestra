"""F260: broken-symmetry guess for the antiferromagnetic Fe-S clusters.

The [Fe2S2] and [Fe3S4] clusters are derived with MCPB.py + Psi4 in the spin
state of Carvalho & Swart (J. Chem. Inf. Model. 54 (2014) 613, Table 1), which
is a broken-symmetry (BS) determinant: started from SAD, a low-multiplicity UKS
does not land there. `molechestra/broken_symmetry.py` builds the guess from the
high-spin orbitals; these tests check its arithmetic without Psi4, and that the
`broken_symmetry` key of the MCPB input reaches the worker jobs.
"""
from __future__ import annotations

import pytest

from molechestra import broken_symmetry as B
from molechestra.metalsites import FES_STATES

np = pytest.importorskip("numpy")


def test_parse_spec():
    assert B.parse_spec(None) is None
    assert B.parse_spec(["11", "2"]) == {"hs_mult": 11, "flip": [2]}
    assert B.parse_spec(["16", "1", "3"]) == {"hs_mult": 16, "flip": [1, 3]}
    for bad in (["11"], ["x", "2"], ["1", "2"], ["11", "0"], ["11", "2", "2"]):
        with pytest.raises(ValueError):
            B.parse_spec(bad)


@pytest.mark.parametrize("hs,mult,n", [(11, 1, 5), (10, 2, 4), (16, 6, 5),
                                       (15, 5, 5), (16, 4, 6)])
def test_n_flip(hs, mult, n):
    assert B.n_flip(hs, mult) == n


@pytest.mark.parametrize("hs,mult", [(11, 2), (11, 11), (5, 7)])
def test_n_flip_impossible(hs, mult):
    with pytest.raises(ValueError):
        B.n_flip(hs, mult)


def test_states_are_consistent():
    """Every state of FES_STATES can be reached and leaves the flipped Fe
    with the d electrons the spin state says (Table 1 of the paper)."""
    for (cl, st), s in FES_STATES.items():
        n = B.n_flip(s["hs_mult"], s["mult"])
        assert s["hs_mult"] - 1 - 2 * n == s["mult"] - 1, (cl, st)
        assert all(1 <= k <= s["n_fe"] for k in s["flip"])
    assert FES_STATES[("FES", "ox")]["mult"] == 1          # S = 0
    assert FES_STATES[("FES", "red")]["mult"] == 2         # S = 1/2
    assert FES_STATES[("F3S", "red")]["mult"] == 5         # S = 2


def test_flip_atoms():
    sym = ["C", "Fe", "S", "FE", "H"]
    assert B.flip_atoms(sym, [2]) == [3]
    assert B.flip_atoms(sym, [1, 2]) == [1, 3]
    with pytest.raises(ValueError):
        B.flip_atoms(sym, [3])


def _toy():
    """Orthonormal AO basis (S = I), 6 functions: 0-2 on atom 0, 3-5 on atom
    1. One doubly occupied orbital spread over both, and two magnetic alpha
    orbitals that are the + and - combinations of a function on each atom
    (delocalised, as a high-spin SCF can leave them)."""
    S = np.eye(6)
    paired = np.array([1, 0, 0, 1, 0, 0]) / np.sqrt(2)
    a = np.array([0, 1, 0, 0, 0, 0.])
    b = np.array([0, 0, 0, 0, 1, 0.])
    m1, m2 = (a + b) / np.sqrt(2), (a - b) / np.sqrt(2)
    rest = np.array([[1, 0, 0, -1, 0, 0], [0, 0, 1, 0, 0, 0],
                     [0, 0, 0, 0, 0, 1.]]).T
    rest[:, 0] /= np.sqrt(2)
    Ca = np.column_stack([paired, m1, m2, rest])
    Cb = np.column_stack([paired, m1, m2, rest])
    return S, Ca, Cb, [0, 0, 0, 1, 1, 1]


def test_bs_orbitals_localises_and_flips():
    S, Ca, Cb, centre = _toy()
    ca, cb, w = B.bs_orbitals(S, Ca, Cb, 3, 1, centre, [1], 1)
    assert ca.shape == (6, 2) and cb.shape == (6, 2)
    assert w == pytest.approx([1.0])
    # the flipped (beta) orbital sits on atom 1, the kept alpha one on atom 0
    assert abs(cb[4, 1]) == pytest.approx(1.0)
    assert abs(ca[:, 1] @ np.array([0, 1, 0, 0, 0, 0])) == pytest.approx(1.0)
    # each occupied set stays orthonormal
    assert ca.T @ S @ ca == pytest.approx(np.eye(2))
    assert cb.T @ S @ cb == pytest.approx(np.eye(2))
    # BS: the alpha and beta densities differ in sign on the two atoms
    da, db = ca @ ca.T, cb @ cb.T
    spins = B.spin_populations(S, da, db, centre, 2)
    assert spins == pytest.approx([1.0, -1.0])
    assert sum(spins) == pytest.approx(0.0)


def test_check_signs():
    sym = ["Fe", "Fe", "S"]
    assert B.check_signs([3.1, -3.0, 0.1], sym, [1]) is None
    msg = B.check_signs([3.1, 2.9, 0.1], sym, [1])
    assert "atom 2" in msg and "negative" in msg


def test_key_reaches_the_jobs(monkeypatch):
    """`broken_symmetry` of the MCPB input is validated against both models
    before any QM (a wrong ordinal aborts with the reason)."""
    from molechestra import mcpb
    from molechestra.errors import StageError
    small = {"simbolos": ["Fe", "Fe", "S"], "mult": 1}
    large = {"simbolos": ["C", "Fe", "Fe", "S"], "mult": 1}
    bs = mcpb.broken_symmetry_job({"broken_symmetry": ["11", "2"]}, small,
                                  large)
    assert bs == {"hs_mult": 11, "flip": [2]}
    assert mcpb.broken_symmetry_job({}, small, large) is None
    with pytest.raises(StageError, match="ordinal"):
        mcpb.broken_symmetry_job({"broken_symmetry": ["11", "3"]}, small,
                                 large)
    with pytest.raises(StageError, match="multiplicity"):
        mcpb.broken_symmetry_job({"broken_symmetry": ["10", "2"]}, small,
                                 large)


def test_fingerprint_unchanged_without_key(tmp_path):
    """The QM stamp of runs without broken symmetry keeps its hash; with the
    key, it changes (a BS run is not the same QM)."""
    from types import SimpleNamespace

    from molechestra import mcpb
    inp = tmp_path / "SITE.in"
    (tmp_path / "SITE_small_opt.com").write_text("x")
    (tmp_path / "SITE_large_mk.com").write_text("y")
    inp.write_text("group_name SITE\n")
    a = SimpleNamespace(mcpb_no_opt=False)
    h0 = mcpb._qm_fingerprint(tmp_path, inp, a)
    import hashlib
    ref = hashlib.sha256(b"x" + b"y" + b"False").hexdigest()
    assert h0 == ref
    inp.write_text("group_name SITE\nbroken_symmetry 11 2\n")
    assert mcpb._qm_fingerprint(tmp_path, inp, a) != h0


def test_scf_options_only_convergence_aids():
    assert B.parse_scf_options(None) == {}
    assert B.parse_scf_options(["soscf=true", "level_shift=0.1",
                                "maxiter=400"]) == {
        "soscf": True, "level_shift": 0.1, "maxiter": 400}
    for bad in (["basis=sto-3g"], ["reference=rks"], ["soscf=maybe"],
                ["level_shift"]):
        with pytest.raises(ValueError):
            B.parse_scf_options(bad)


def test_scf_options_travel_inside_bs():
    from molechestra import mcpb
    small = {"simbolos": ["Fe", "Fe"], "mult": 1}
    bs = mcpb.broken_symmetry_job({"broken_symmetry": ["11", "2"],
                                   "psi4_scf_options": ["soscf=true"]},
                                  small, small)
    assert bs["scf"] == {"soscf": True}


def test_following_instability_sets_follow_only_inside_the_routine():
    """Psi4 1.11 refuses FOLLOW with UKS at the start of the SCF: the SCF runs
    with CHECK and only the stability routine sees FOLLOW, and the class is
    restored afterwards."""
    from types import SimpleNamespace

    from molechestra import mcpb_worker as W
    opts = {"STABILITY_ANALYSIS": "CHECK"}
    seen = []

    class UHF:
        def stability_analysis(self):
            seen.append(opts["STABILITY_ANALYSIS"])
            return False
    original = UHF.stability_analysis
    core = SimpleNamespace(UHF=UHF, set_global_option=opts.__setitem__)
    psi4 = SimpleNamespace(core=core)
    with W._following_instability(psi4):
        UHF().stability_analysis()
        assert opts["STABILITY_ANALYSIS"] == "CHECK"
    assert seen == ["FOLLOW"]
    assert UHF.stability_analysis is original


def test_f301_each_followed_attempt_gets_the_whole_maxiter_budget():
    """F301: Psi4 1.11 sets HF.iteration_ = 0 only in scf_initialize; after a
    rotation scf_finalize_energy calls self.iterations() again WITHOUT resetting
    it, and scf_iterate raises SCFConvergenceError when iteration_ >= MAXITER.
    So MAXITER was a budget shared by every followed attempt: on the GPU station
    ([Fe2S2]+ of 1CZP) the saddle converged at iteration 172 and the rotated
    SCF, converging smoothly, hit 200 after 28 iterations. When the routine
    rotates (returns True), the counter goes back to 0; when it does not, it is
    left alone (it is the count of the last SCF)."""
    from types import SimpleNamespace

    from molechestra import mcpb_worker as W
    opts = {"STABILITY_ANALYSIS": "CHECK"}

    class UHF:
        iteration_ = 172
        rotate = True

        def stability_analysis(self):
            return self.rotate
    core = SimpleNamespace(UHF=UHF, set_global_option=opts.__setitem__)
    psi4 = SimpleNamespace(core=core)
    with W._following_instability(psi4):
        w = UHF()
        assert w.stability_analysis() is True
        assert w.iteration_ == 0
        w.iteration_, w.rotate = 45, False
        assert w.stability_analysis() is False
        assert w.iteration_ == 45


def test_f302_wait_says_it_was_the_broken_symmetry_scf(tmp_path):
    """F302: the [Fe2S2]+ run on the GPU station died inside _bs_guess (the BS
    SCF of the optimisation, before any Hessian) and the message sent you to the
    Hessian displacements and the reference (F131). When the traceback goes
    through _bs_guess, the message says it was the broken-symmetry SCF."""
    import types

    from molechestra import mcpb
    from molechestra.errors import StageError
    job_file = tmp_path / "opt.json"
    job_file.write_text("{}")
    (tmp_path / "opt.stdout").write_text(
        "Traceback (most recent call last):\n"
        '  File "mcpb_worker.py", line 418, in task_opt\n'
        '    guess = _bs_guess(psi4, t, tmp, "opt")\n'
        '  File "mcpb_worker.py", line 140, in _bs_guess\n'
        "psi4.driver.p4util.exceptions.SCFConvergenceError: Could not "
        "converge SCF iterations in 200 iterations.\n")
    proc = types.SimpleNamespace(poll=lambda: 1)  # F360: _wait polls
    with pytest.raises(StageError) as e:
        mcpb._wait([(proc, job_file)])
    msg = str(e.value)
    assert "broken-symmetry" in msg and "F301" in msg
    assert "Hessian displacements start" not in msg
