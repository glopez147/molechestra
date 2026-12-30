# Contributing

Thanks for your interest. This is a scientific tool: the rules below are not
style preferences, they are what keeps its results trustworthy.

## The one rule that is not negotiable

**Nothing invents a number.** No force-field parameter, charge, cut-off or
threshold enters this code without a source: a file it was read from, or a
paper it is cited from, named in the code or in the documentation next to the
value. If a parameter cannot be sourced, the program aborts with instructions
instead of guessing. A pull request that adds an unsourced number will be asked
for its source before anything else.

Two consequences worth stating:

* **A default is a scientific claim.** The defaults (pH, box, force fields,
  water model, ion model, equilibration schedule, salt) come from a validated
  protocol and each one carries its citation. Changing one is a separate
  discussion from the change that motivated it.
* **A result is reported with its uncertainty and its n.** This applies to the
  analysis code and to anything written in the documentation.

## Before you open a pull request

```bash
python3 -m pytest tests/ -q --ignore=tests/test_acceptance.py
ruff check molechestra tests
```

Both must be green. The suite takes a few minutes; it skips on its own the
modules that need RDKit, NumPy or AmberTools when they are not installed, so it
runs on a plain checkout.

`tests/test_acceptance.py` is excluded on purpose: it needs the full external
stack and a GPU, and it runs on the maintainers' machines.

## Language

Everything published is in English: code, comments, docstrings, log and error
messages, documentation. The one deliberate exception is `methods.py`, which
writes the methods section of a paper in English **and** in Spanish — that is a
feature of the tool, and the tests that check that output assert in Spanish.

`tests/publication_policy.py` is the single source of truth of that rule and of
which files of the tree are published at all;
`tests/test_f897_publication_boundary.py` enforces both, so a document in
Spanish, or a link to a file that is not published, fails the suite.

## Reporting a bug

Every stage persists the script it ran and records what it did, so a good
report is mostly copy and paste:

1. the command you ran;
2. `state.json` from the output directory;
3. the `logs/` file of the failing stage, and the persisted `.sh` of the
   external tool that failed;
4. `python3 -m molechestra doctor`, which reports the versions of the external
   tools it found.

Please do not paste a screenshot of a traceback: the text is more useful.

If the bug is scientific rather than mechanical (a parameter that looks wrong,
an analysis that disagrees with the literature), say what you expected and
where that expectation comes from. That is the fastest way to settle it.

## Fixing a bug

The project's habit, which we ask contributors to follow:

1. **first a test that fails** and names the behaviour, then the fix;
2. the test keeps its name afterwards, so the regression cannot come back
   silently;
3. one small commit per change, with the suite green.

## Changing the chemistry

A change that touches charges, force-field parameters, restraints, protonation,
atom masks or anything a simulation's physics depends on gets a second pair of
eyes before it is merged, and its reasoning is written down with sources. If
you are proposing one, open an issue first and describe the change in terms of
what it does to the model, not only to the code.

## Scope

This tool orchestrates external programs (AmberTools, RDKit, AutoDock Vina,
pdb2pqr/PROPKA, gemmi, Open Babel, fpocket) and keeps its own Python logic to
what genuinely needs it. A pull request that reimplements in Python something
one of those tools already does will usually be declined, unless there is a
measured reason.

## Licence

By contributing you agree that your contribution is licensed under the
GPL-3.0-or-later, like the rest of the project.
