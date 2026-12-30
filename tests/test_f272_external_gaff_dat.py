"""F272: --metal-site-params with GAFF 1 took the terms from the INSTALLED
gaff.dat (1.81, 2017), not from the version the parameters were derived with.
Shahrokh et al. 2012 is of the GAFF 1.4 era (March 2010): for its heme the two
versions differ in 68 of 76 bonds and 100 of 130 angles (up to 8.6 degrees in
the porphyrin angles). The manifest can now bring that gaff.dat ('gaff_dat');
without it the run warns.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from molechestra import metal_external as mx
from molechestra import mol2io

DAT = """AMBER General Force Field (fixture, Version {v})
nc 14.01         0.530

hc  nc
nc-nc  {k}    1.300       test

nc-nc-nc   70.0     {a}    test




MOD4      RE
  nc          1.8240  0.1700

END
"""


@pytest.fixture
def site(tmp_path, monkeypatch):
    root = tmp_path / "amber"
    (root / "parm").mkdir(parents=True)
    (root / "cmd").mkdir()
    (root / "parm" / "gaff.dat").write_text(DAT.format(v="1.81", k=400.0,
                                                       a=110.0))
    (root / "cmd" / "leaprc.gaff").write_text(
        'addAtomTypes {\n\t{ "nc" "N" "sp2" }\n}\n')
    monkeypatch.setattr(mx, "_amber_dat", lambda name: root / name)
    d = tmp_path / "params"
    d.mkdir()
    mol2io.write(d / "U.mol2", [{"id": 1, "name": "N1", "x": 0, "y": 0,
                                 "z": 0, "type": "nc", "charge": -1.0}],
                 [], "U")
    (d / "old_gaff.dat").write_text(DAT.format(v="1.4", k=350.0, a=105.0))
    man = {"name": "s", "citation": "c", "charge": -1, "gaff": "gaff",
           "units": [{"unit": "U", "mol2": "U.mol2", "from": ["A:1"]}]}
    (d / "site.json").write_text(json.dumps(man))
    return d, man


def test_f272_installed_gaff_dat_is_used_and_warned(site, tmp_path, caplog):
    d, _ = site
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        spec = mx.install(mx.load(d), tmp_path / "work")
    assert "INSTALLED gaff.dat" in caplog.text and "F272" in caplog.text
    text = (Path(spec["dir"]) / "gaff1_terms.frcmod").read_text()
    assert "400.0" in text and spec["gaff1"].endswith("Version 1.81)")


def test_f272_the_users_gaff_dat_wins(site, tmp_path, caplog):
    d, man = site
    man["gaff_dat"] = "old_gaff.dat"
    (d / "site.json").write_text(json.dumps(man))
    with caplog.at_level(logging.WARNING, logger="molechestra"):
        spec = mx.install(mx.load(d), tmp_path / "work")
    assert "INSTALLED gaff.dat" not in caplog.text
    text = (Path(spec["dir"]) / "gaff1_terms.frcmod").read_text()
    assert "350.0" in text and "105.0" in text and "400.0" not in text
    assert spec["gaff1"].endswith("Version 1.4)")
    assert "old_gaff.dat" in spec["sha256"]


def test_f272_a_missing_gaff_dat_stops(site):
    d, man = site
    man["gaff_dat"] = "nope.dat"
    (d / "site.json").write_text(json.dumps(man))
    from molechestra.errors import PreflightError
    with pytest.raises(PreflightError, match="nope.dat"):
        mx.load(d)
