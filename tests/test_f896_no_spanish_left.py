"""F896: the Spanish left outside the trees the earlier translation passes walked.

The 2026-11-22 pass translated `molechestra/` and `tests/`, F213 the METHODS
assembly, F855 the published metadata and F856 the CI workflow. Each one
walked ONE tree, so what belonged to none of them survived: the founding
prompt at the root, the comments of `environment.yml`, two whole test
modules written afterwards, and the frozen outputs of the validation
campaigns under `tools/` (whose generators had already been translated, so
the stored text no longer matched what a re-run prints).

This test is that sweep, kept: every file git tracks is scored for Spanish,
and anything outside `DELIBERATE` fails. Adding a file to `DELIBERATE`
requires the reason in the comment next to it, so the list can be read and
shrunk rather than grown by reflex.
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

import publication_policy

ROOT = Path(__file__).resolve().parents[1]

#: not text, or text whose language is not ours to choose
BINARY = {".docx", ".png", ".svg", ".prmtop", ".inpcrd", ".ncrst", ".off",
          ".lib", ".mol2", ".frcmod", ".prep", ".prepi", ".sdf", ".pdb",
          ".cif", ".lock", ".prp", ".frcfld", ".out", ".log", ".LICENSE"}

#: the internal logs: Spanish there is the project's decision (2026-12-23),
#: and the `*_ES` copies are the Spanish version by definition
LOGS = {"ANALISIS.md", "ANALISIS_ES.md", "PROJECT.md", "PROJECT_ES.md",
        "STATUS.md", "MANUAL.md", "MANUAL_ES.md", "README_ES.md",
        "contexto_molechestra_ES.md", "PROMPT_molechestra_ES.md", "LICENSE",
        "CLAUDE.md", "AGENTES.md"}

#: Spanish that is CORRECT and stays. Only files the sweep below actually
#: flags are listed: a dead entry is a hole, so `test_f896_no_dead_exceptions`
#: fails if one stops being needed. One line, one reason.
DELIBERATE = {
    # the Spanish output of the software, and what pins it
    "molechestra/methods.py",                      # the `es` branch of every text
    "molechestra/assembly.py",                     # `_ROT["es"]` + the ASSEMBLY.json vocabulary
    "molechestra/loops.py",                        # the keys of the PDBFixer attempt log
    "molechestra/s09_tleap.py",                    # the keys and `regla` of salt_placement.json
    "tests/fixtures/methods_golden.json",     # frozen METHODS.es.md
    "tests/test_mcpb_transfer.py",            # quotes methods.py's `es` literally
    "tests/test_f665_membrane_options.py",    # `lang == "es"` assertions
    "tests/test_metal_external.py",           # idem
    "tests/test_f486_equil_seeds.py",         # idem
    "tests/test_f545_membrane_ref.py",        # idem
    "tests/test_protein_only.py",             # idem
    "tests/test_user_restraints.py",          # idem
    "tests/test_assembly.py",                 # the ASSEMBLY.json keys
    "tests/test_mcpb.py",                     # the mcpb worker JSON keys
    "tests/test_f405_state_keys_english.py",  # a pre-F405 state.json, on purpose
    "tests/test_f213_assembly_english.py",    # quotes the pre-F213 Spanish keys
    "tests/test_f855_published_meta_english.py",   # quotes the pre-F855 Spanish
    "tests/test_f856_workflow_public.py",     # carries a list of Spanish words as data
    "tests/test_f570_no_private_paths.py",    # carries Spanish usernames as data
    "tests/publication_policy.py",            # the Spanish detector's own word list
    "tests/test_f891_package_readmes_english.py",  # its own list of Spanish words
    "tests/test_f892_published_index_english.py",  # idem
    "tests/test_f897_publication_boundary.py",   # quotes the Spanish it must catch
    "tests/test_f894_stale_published_claims.py", # quotes the Spanish MANUAL_ES line
    "tests/test_f840_lig_in_str.py",          # quotes methods.py's `es` literally
    "tests/test_f896_no_spanish_left.py",     # carries the word list below as data
    # the content of a Spanish-language talk, and the table whose Spanish row
    # labels `fig_3zdn_h6.py` PARSES (translating it breaks the figure silently)
    # headers of results already on disk
    "tools/validation/redock_astex/screening.csv",
    # a Spanish -> English glossary: bilingual by construction
    "tools/translation_glossary.md",
    # how this repository is worked on, not what it publishes
}

#: Deliberate Spanish that the detector does NOT flag today (single keys, short
#: labels), recorded so the next sweep does not "fix" it: the worker JSON of
#: `mcpb.py`/`mcpb_worker.py` (`nombre`, `opciones`, `desde`, `carpeta`,
#: `salida`), the `{etapa}`/`{descripcion}` placeholders of `gamd.in.tmpl`, the
#: `reglas` modres variant, `tests/fixtures/summary_es_legacy.json` and
#: `test_f854_state_keys_spanish.py` (pre-F281/F854 files, on purpose), the
#: Spanish title line of `tools/heme_metal/convert_4zf6.py` (it must reproduce
#: the published HEMO_4ZF6.frcmod byte for byte), the first 12 lines of
#: `RESUMEN_20261111.txt` (the `criterio.txt` step labels, which `select_pkad.py`
#: keeps as the results on disk have them), and the `seleccion.tsv` /
#: `ligandos.csv` headers.

#: Spanish that is NOT correct but belongs to work going on in another tree
#: the day F896 was written. These entries are temporary: the test below fails
#: once a file here is clean, so the list empties itself instead of rotting.
#: Not a list of our own: the single source of truth of what is still in
#: Spanish lives in `publication_policy.SPANISH_PENDING` (F897), so a file
#: that one of the other branches translates leaves both guards at once.
ASSIGNED_ELSEWHERE = frozenset(publication_policy.SPANISH_PENDING)

#: Spanish function words that no English word contains between boundaries.
#: `no`, `si`, `la`, `el`, `se`, `sin` and `replica` are left out on purpose:
#: they collide with English prose and with identifiers.
WORDS = re.compile(
    r"(?<![\w-])(que|para|con|por|desde|porque|seg[uú]n|los|las|una|unos|unas"
    r"|como|pero|cuando|esta|este|esto|m[aá]s|hay|entre|donde|tambi[eé]n|cada"
    r"|debe|puede|tiene|hace|est[aá]n|dentro|antes|despu[eé]s|mismo|otra"
    r"|archivo|archivos|carpeta|salida|etapa|etapas|usuario|siempre|nunca"
    r"|aunque|corrida|ligando|prote[ií]na|cargas|semilla)(?![\w-])",
    re.IGNORECASE)


def tracked() -> list[str]:
    r = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True,
                       text=True)
    if r.returncode != 0:
        pytest.skip("git is not available or this is not a checkout")
    return [f for f in r.stdout.splitlines() if f.strip()]


def spanish_lines(path: Path) -> list[str]:
    """Lines with two or more Spanish markers: one alone is a false positive
    (an identifier, a citation, a resname)."""
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return []
    return [ln.strip()[:120] for ln in text.splitlines()
            if len(WORDS.findall(ln)) >= 2]


def is_internal(rel: str) -> bool:
    """Whether the file stays out of the public repository. The pruning list
    is `publication_policy` (F897) and not a second copy here: spelling the
    internal paths out inside `tests/` also tripped the F897 guard that
    forbids published code from naming a path of an internal tree."""
    return publication_policy.is_internal(rel)


def candidates() -> list[str]:
    out = []
    for f in tracked():
        if Path(f).suffix.lower() in BINARY or Path(f).name in LOGS:
            continue
        if f in DELIBERATE or f in ASSIGNED_ELSEWHERE or is_internal(f):
            continue
        out.append(f)
    return out


def test_f896_nothing_public_is_in_spanish():
    """The sweep itself. A new file in Spanish fails here, and the fix is to
    translate it - not to add it to DELIBERATE without a reason."""
    bad = {}
    for f in candidates():
        hits = spanish_lines(ROOT / f)
        if hits:
            bad[f] = hits[:3]
    assert not bad, "Spanish in files that go to the public repository:\n" + \
        "\n".join(f"  {f}: {h}" for f, h in sorted(bad.items()))


@pytest.mark.parametrize("path", sorted(DELIBERATE | ASSIGNED_ELSEWHERE))
def test_f896_the_exceptions_still_exist(path):
    """A stale exception hides the next regression: if a file on the list is
    renamed or deleted, the entry has to go with it."""
    assert (ROOT / path).exists(), f"{path} is on the exception list but is " \
        "not there"


@pytest.mark.parametrize("path", sorted(DELIBERATE))
def test_f896_no_dead_exceptions(path):
    """An exception that no longer matches anything is a hole in the sweep:
    the file could go back to Spanish and nothing would say so."""
    assert spanish_lines(ROOT / path), (
        f"{path} no longer trips the sweep: take it off DELIBERATE (move the "
        "reason to the comment block above if the Spanish is still there)")


@pytest.mark.parametrize("path", sorted(ASSIGNED_ELSEWHERE))
def test_f896_the_in_flight_list_is_still_needed(path):
    """ASSIGNED_ELSEWHERE is a waiver with an expiry date. When the other work
    tree lands and the file is English, this fails: remove the entry, and the
    file goes back under the sweep above."""
    assert spanish_lines(ROOT / path), (
        f"{path} is in English now: take it off ASSIGNED_ELSEWHERE so that "
        "the sweep covers it again")


def test_f896_the_frozen_outputs_match_their_generator():
    """The reason the stored outputs were Spanish: the generators had already
    been translated and nobody re-read the files next to them. These phrases
    are the current wording of `cmp_published.py` and `analyse_pkad.py`."""
    base = ROOT / "tools/validation"
    resumen = (base / "resp_vs_published/resultados_20261111/resumen1.txt")
    if not resumen.exists():
        pytest.skip("validation outputs not in this checkout")
    txt = resumen.read_text(encoding="utf-8")
    for phrase in ("isomorphisms: ", "atoms permuted among them: ",
                   "same number of H per heavy atom: ", "RESULT: n=",
                   "  per group (united charge: molechestra | published | delta):"):
        assert phrase in txt, phrase
    gen = (base / "resp_vs_published/cmp_published.py").read_text(
        encoding="utf-8")
    for phrase in ("isomorphisms: ", "same number of H per heavy atom: "):
        assert phrase in gen, f"the generator no longer prints {phrase!r}"
