**What this changes, and why**

**Checklist**

- [ ] `python3 -m pytest tests/ -q --ignore=tests/test_acceptance.py` is green
- [ ] `ruff check molechestra tests` is green
- [ ] a test that fails without this change was added, and it names the behaviour
- [ ] every numeric value this adds carries its source (file or citation)
- [ ] the documentation was updated if the command line changed

**Does this change the chemistry or physics of the prepared system?**
(charges, parameters, restraints, protonation, masks, analysis definitions)

- [ ] No
- [ ] Yes — and the reasoning, with sources, is below

**If yes, describe the change in terms of the model**, not only the code: what
does a simulation prepared before and after this change differ in?
