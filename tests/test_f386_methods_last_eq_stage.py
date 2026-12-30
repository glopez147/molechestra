"""F386: the methods section said "the last stage ran without restraints"
whatever the last weight of --eq-stages was."""
from types import SimpleNamespace

import pytest


def _text(tmp_path, lang, stages):
    from molechestra import methods
    from molechestra.state import State
    st = State(tmp_path / f"{lang}{len(stages)}{stages[-1]}")
    st.record("md-inputs", extra={"eq_stages": stages, "eq_ps": 500.0,
                                  "heat_ps": 100.0, "temp": 300.0},
              args=SimpleNamespace())
    paragraphs, _ = methods._text(methods.Data(st.work, st.data, lang), lang)
    return " ".join(paragraphs)


@pytest.mark.parametrize("lang", ["es", "en"])
def test_f386_methods_last_eq_stage_follows_its_weight(tmp_path, lang):
    free = "sin restraints" if lang == "es" else "without restraints"
    assert free in _text(tmp_path, lang, [5.0, 2.0, 1.0, 0.5, 0.0])
    held = _text(tmp_path, lang, [5.0, 2.0, 1.0])
    assert free not in held
    if lang == "es":
        assert "el ultimo tramo conservo restraints de 1 kcal/mol A^2" in held
    else:
        assert "the last stage kept restraints of 1 kcal/mol A^2" in held
