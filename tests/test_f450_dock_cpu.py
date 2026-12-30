"""F450: there was no way to limit how many CPU threads Vina uses.

`_dock_one` built `Vina(sf_name=..., seed=..., verbosity=1)` and never passed
`cpu`, and the python API of Vina 1.2.7 reads `cpu=0` as "detect the cores of
the machine and use them all". Measured on the lab server (shared machine, 16 hardware
threads) while docking a `--extra-ligand` set: the process ran with 32 threads
and 1461 % CPU, i.e. ~14.6 of the 16 threads, with no flag able to stop it.
Psi4 already had `--resp-cores`; the docking had nothing.

It does NOT change the result: F237 measured the same list of 20 poses with
`cpu = 0, 8, 16, 24` on the same inputs. That is why `cpu` stays OUT of
`as_dict()`, which is the record of the parameters and the key of everything
that was fingerprinted before: a hardware knob must not move a fingerprint.
"""
from __future__ import annotations

import types


class _Args:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def test_dock_cpu_reaches_the_params_and_not_the_fingerprint():
    from molechestra import dockparams

    dp = dockparams.resolve(_Args(dock_cpu=6))
    assert dp.cpu == 6
    # a hardware knob is not a parameter of the docking: it must not appear in
    # the record, or every fingerprint taken before this flag existed moves
    assert "cpu" not in dp.as_dict()

    assert dockparams.resolve(_Args()).cpu == 0        # default: unchanged


def test_dock_cpu_is_handed_to_vina(tmp_path, monkeypatch):
    """The flag is useless if it does not reach the constructor."""
    from pathlib import Path

    from molechestra import dockparams, s05_dock

    seen = {}

    class _Vina:
        def __init__(self, sf_name="vina", cpu=0, seed=0, verbosity=1, **kw):
            seen["cpu"] = cpu
            seen["seed"] = seed

        def set_receptor(self, *a, **kw):
            pass

        def set_ligand_from_file(self, *a, **kw):
            pass

        def compute_vina_maps(self, **kw):
            pass

        def dock(self, **kw):
            pass

        def write_poses(self, out, **kw):
            Path(out).write_text("MODEL 1\nTORSDOF 1\nENDMDL\n", encoding="utf-8")

        def energies(self, **kw):
            return [[-7.5, 0.0, 0.0]]

    mod = types.ModuleType("vina")
    mod.Vina = _Vina
    monkeypatch.setitem(__import__("sys").modules, "vina", mod)

    dp = dockparams.resolve(_Args(dock_cpu=6))
    out = tmp_path / "dock_out.pdbqt"
    s05_dock._dock_one("rec.pdbqt", "lig.pdbqt", [0, 0, 0], [20, 20, 20],
                       dp, 42, out)
    assert seen["cpu"] == 6
    assert seen["seed"] == 42


def test_dock_cpu_rejects_a_negative_count():
    from molechestra import dockparams
    from molechestra.errors import PreflightError

    try:
        dockparams.resolve(_Args(dock_cpu=-1))
    except PreflightError as e:
        assert "--dock-cpu" in str(e)
    else:                                       # pragma: no cover
        raise AssertionError("a negative thread count has to abort")


# --------------------------------------------------------------------------- #
# F453: the flag has to survive the paths that REBUILD the parameters, and     #
# it has to complain when it cannot do anything                                #
# --------------------------------------------------------------------------- #
def test_f453_crossdock_does_not_lose_the_thread_cap(tmp_path, monkeypatch):
    """`crossdock` rebuilds DockParams from `dock_energies.json`, which on
    purpose does NOT carry `cpu` (it is hardware, not a parameter). Taking the
    engine from the record and the thread cap from nowhere left the longest
    docking job of the project -N proteins x M substrates- grabbing every core
    again. The console has to win, as always."""
    import json

    from molechestra import crossdock

    class _Paths:
        def __init__(self, f):
            self.dock_energies = f

    class _Ctx:
        def __init__(self, f, args):
            self.paths = _Paths(f)
            self.args = args

    f = tmp_path / "dock_energies.json"
    f.write_text(json.dumps({"center": [0, 0, 0], "box": [20, 20, 20],
                             "params": {"exhaustiveness": 32, "seed": 42,
                                        "engine": "vina-cpu"}}),
                 encoding="utf-8")

    _c, _b, dp = crossdock._parameters(_Ctx(f, _Args(dock_cpu=6)))
    assert dp.exhaustiveness == 32          # the record still rules the search
    assert dp.cpu == 6                      # the console rules the hardware

    # without the flag nothing changes
    assert crossdock._parameters(_Ctx(f, _Args()))[2].cpu == 0


def test_f453_dock_cpu_with_the_gpu_engine_aborts_instead_of_being_ignored():
    """`--extra-ligand` with vina-gpu aborts; `--dock-cpu` was swallowed in
    silence. Same rule for both: nothing silent."""
    from molechestra import dockparams
    from molechestra.errors import PreflightError

    try:
        dockparams.resolve(_Args(dock_cpu=6, dock_engine="vina-gpu"))
    except PreflightError as e:
        assert "--dock-cpu" in str(e) and "vina-gpu" in str(e)
    else:                                       # pragma: no cover
        raise AssertionError("it has to say that the flag does nothing there")
