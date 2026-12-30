"""F493: gamd.in carried ig=IG_PLACEHOLDER and GAMD_README told the user to
run it with pmemd directly.

Nothing substitutes the placeholder in gamd.in (run_replicas.sh only uses
md.in, heat.in and eq*.in), and the README command passes the file as it is.
Measured with sander of AmberTools 26 (WSL, 2026-12-06) on the md.in that
md-inputs writes: with ig=IG_PLACEHOLDER it aborts with "error in reading
namelist cntrl"; with an integer there the namelist is read. (sander refuses
gamd.in's namelist even with an integer ig, so it cannot test gamd.in
itself; pmemd was not tried.)

Now every replica gets its own runnable input, gamd.repN.in, with a concrete
ig from the rule of molechestra/seeds.py, recorded in state.json; gamd.in stays as
the template (analyze reads ntwx from it) and its header says it is not to
be run.
"""
from __future__ import annotations

import json
import re

from test_f470_continue import _md_inputs

from molechestra import seeds as seed_rule


def _ig(text: str) -> str:
    return re.search(r"\big\s*=\s*([^,\s]+)", text).group(1)


def test_f493_each_replica_gets_a_runnable_gamd_input(tmp_path):
    _md_inputs(tmp_path, prod_ns=10.0, replicas=2, gamd=True)
    igs = []
    for i in (1, 2):
        f = tmp_path / f"gamd.rep{i}.in"
        assert f.is_file()
        ig = _ig(f.read_text())
        assert ig.isdigit(), ig
        igs.append(int(ig))
    assert igs[0] != igs[1]

    extra = json.loads((tmp_path / "state.json").read_text())[
        "stages"]["md-inputs"]["extra"]
    assert extra["gamd"]["seeds"] == {"rep1": igs[0], "rep2": igs[1]}
    # never an ig of heat/eq nor of a production chunk
    taken = set(extra["seeds"]) | seed_rule.recorded(extra["chunk_seeds"])
    assert not set(igs) & taken


def test_f493_the_readme_runs_the_per_replica_inputs(tmp_path):
    _md_inputs(tmp_path, prod_ns=10.0, replicas=2, gamd=True)
    readme = (tmp_path / "GAMD_README.md").read_text()
    assert "-i gamd.rep1.in" in readme and "-i gamd.rep2.in" in readme
    assert "-i gamd.in " not in readme
    # the stage it starts from is the LAST equilibration stage that exists
    assert "rep1/eq5.rst" in readme


def test_f493_the_readme_follows_the_equilibration_scheme(tmp_path):
    _md_inputs(tmp_path, prod_ns=10.0, replicas=1, gamd=True,
               eq_stages="5,0")
    readme = (tmp_path / "GAMD_README.md").read_text()
    assert "rep1/eq2.rst" in readme and "eq5.rst" not in readme


def test_f493_the_template_says_it_is_not_to_be_run(tmp_path):
    _md_inputs(tmp_path, prod_ns=10.0, replicas=2, gamd=True)
    head = (tmp_path / "gamd.in").read_text().splitlines()[0]
    assert "run_replicas.sh" not in head
    assert "gamd.repN.in" in head


def test_f493_same_inputs_same_ig(tmp_path):
    _md_inputs(tmp_path, prod_ns=10.0, replicas=2, gamd=True)
    first = (tmp_path / "gamd.rep1.in").read_text()
    _md_inputs(tmp_path, prod_ns=10.0, replicas=2, gamd=True)
    assert (tmp_path / "gamd.rep1.in").read_text() == first
