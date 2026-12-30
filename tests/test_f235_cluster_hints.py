"""Clusters that molechestra does not parameterise yet must say WHAT they are
missing, not give a generic suggestion.

Until now, running into an Fe2S2 (`FES`), an Fe3S4 (`F3S`) or a haem c
(`HEC`) gave the same message as any metal group: "GAFF has no types for
metals ... published parameters or MCPB.py". That is true but not enough:
for those three more is known, and what is known changes what is best to do.

  * Fe2S2 and Fe3S4: the parameters ARE published, in the same work that the
    Fe4S4 package molechestra already ships comes from (Carvalho & Swart, JCIM
    2014, 54, 613-620, doi 10.1021/ci400718m, which derives [Fe2S2(SCH3)4]2+/+,
    [Fe3S4(SCH3)3]+/0 and [Fe4S4(SCH3)4]2+/+). What is missing is not the
    science: it is the package in the repo.
  * haem c: it is bound by TWO thioethers to the Cys of the CXXCH motif. The
    bicovalent mechanism already exists (F78); the parameters are missing.

Sending someone to MCPB.py without telling them that there are published
parameters for their cluster makes them waste hours of QM for nothing.
"""
from __future__ import annotations

from molechestra import s01_separate as sep


def test_each_hint_names_the_cluster_and_gives_its_source():
    assert sep.CLUSTER_HINTS
    for resname, hint in sep.CLUSTER_HINTS.items():
        assert resname.isupper()
        assert len(hint) > 40, f"the hint for {resname} says nothing"


def test_fe2s2_and_fe3s4_say_parameters_are_published():
    for rn in ("FES", "F3S"):
        hint = sep.CLUSTER_HINTS[rn]
        assert "10.1021/ci400718m" in hint, f"{rn} without the citation"
        assert "mcpb" in hint.lower(), f"{rn} without the path available today"


def test_fe2s2_says_it_is_the_same_work_as_the_existing_fe4s4():
    assert "Fe4S4" in sep.CLUSTER_HINTS["FES"]


def test_haem_c_says_two_thioethers_of_the_cxxch_motif():
    hint = sep.CLUSTER_HINTS["HEC"]
    assert "CXXCH" in hint
    assert "bicovalent" in hint.lower()


def test_cluster_without_hint_does_not_break():
    assert sep.cluster_hint("NOEXISTE") == ""


def test_hint_is_returned_by_resname():
    assert "10.1021/ci400718m" in sep.cluster_hint("FES")
    assert "10.1021/ci400718m" in sep.cluster_hint("fes")


def test_hints_are_included_in_the_abort_message():
    text = sep.hints_block(["FES", "ZN"])
    assert "FES" in text
    assert "10.1021/ci400718m" in text
    # ZN has no hint: it does not make one up
    assert "ZN:" not in text


def test_no_known_cluster_gives_empty_block():
    assert sep.hints_block(["ZN", "MG"]) == ""
