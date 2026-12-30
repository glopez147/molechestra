"""Tests for the HTML report (C#18): molechestra/report.py.

What is protected:
  * that the content comes from SUMMARY.md (formerly RESUMEN.md) and not from a
    second implementation of the tables (duplicating them would guarantee that
    at some point they say different things);
  * that the Markdown converter **escapes** the HTML of the text: a `<` in an
    atom name cannot open a tag;
  * that the report is SELF-CONTAINED (figures embedded as data: URIs), which is
    what allows mailing it without losing anything;
  * that without matplotlib the report is still written, with a note saying it
    is missing.
"""

from __future__ import annotations

import base64
import re

import pytest

from molechestra.report import (
    LOCATION,
    build_html,
    write_report,
    insert_figures,
    md_to_html,
    png_data_uri,
)


# --------------------------------------------------------------------------- #
# Markdown -> HTML                                                             #
# --------------------------------------------------------------------------- #
def test_headings_and_paragraphs():
    h = md_to_html("# Titulo\n\nUn parrafo\ncon dos lineas.\n\n## Seccion\n")
    assert "<h1>Titulo</h1>" in h
    assert "<p>Un parrafo con dos lineas.</p>" in h
    assert "<h2>Seccion</h2>" in h


def test_tables_are_converted_whole():
    md = ("| replica | media |\n"
          "|---|---|\n"
          "| rep1 | 1.08 |\n"
          "| rep2 | 1.02 |\n")
    h = md_to_html(md)
    assert h.count("<tr>") == 3          # header + 2 rows
    assert "<th>replica</th>" in h and "<td>1.08</td>" in h
    # with horizontal scroll: a 13-column table cannot break the width
    assert "table-scroll" in h


def test_bold_and_code():
    h = md_to_html("El **valor** de `igb=2` importa.\n")
    assert "<strong>valor</strong>" in h
    assert "<code>igb=2</code>" in h


def test_the_text_html_is_escaped():
    """A '<' in the text (masks such as ':LIG<:5.0') cannot open a tag."""
    h = md_to_html("La mascara `(:480<:5.0)` y a < b.\n")
    # the '<' arrives escaped, never as an opening tag
    assert "&lt;:5.0)" in h and "a &lt; b" in h
    assert "<:5.0)" not in h
    # and the code is still code
    assert "<code>(:480&lt;:5.0)</code>" in h


def test_a_script_in_the_text_is_not_executed():
    h = md_to_html("texto <script>alert(1)</script> mas texto\n")
    assert "<script>" not in h
    assert "&lt;script&gt;" in h


def test_quotes_and_lists():
    h = md_to_html("> Mind this.\n\n- one\n- two\n\n1. first\n2. second\n")
    assert "<blockquote><p>Mind this.</p></blockquote>" in h
    assert "<ul><li>one</li><li>two</li></ul>" in h
    assert "<ol><li>first</li><li>second</li></ol>" in h


def test_the_horizontal_rule():
    assert "<hr>" in md_to_html("a\n\n---\n\nb\n")


def test_a_table_without_separators_is_not_taken_as_a_table():
    h = md_to_html("| esto no | es tabla |\n")
    assert "<table>" not in h


# --------------------------------------------------------------------------- #
# embedded figures                                                             #
# --------------------------------------------------------------------------- #
PNG = b"\x89PNG\r\n\x1a\n" + b"x" * 40


def test_the_figures_go_INSIDE_the_file():
    """Self-contained: if the figure were an <img src='fig.png'> the report would
    break when moved or mailed."""
    uri = png_data_uri(PNG)
    assert uri.startswith("data:image/png;base64,")
    assert base64.b64decode(uri.split(",", 1)[1]) == PNG


def test_each_figure_goes_after_its_heading():
    body = ("<h2>RMSD (A)</h2><p>tabla</p>"
              "<h2>Reactive distance (A)</h2><p>otra</p>")
    out = insert_figures(body, {"rmsd": (PNG, "pie uno"),
                                    "dist": (PNG, "pie dos")})
    i_rmsd = out.index("<h2>RMSD (A)</h2>")
    i_fig1 = out.index("id='fig-rmsd'")
    i_dist = out.index("<h2>Reactive distance")
    assert i_rmsd < i_fig1 < i_dist
    assert "pie uno" in out and "pie dos" in out


def test_a_figure_without_its_heading_is_not_lost():
    """If someone rewords a heading, the figure falls to the end (visible and
    fixable) instead of disappearing silently."""
    out = insert_figures("<h2>Otra cosa</h2>", {"pca": (PNG, "pie")})
    assert "Other figures" in out and "id='fig-pca'" in out


def test_every_location_key_is_reachable():
    """Every declared figure has a heading to go under."""
    body = "".join(f"<h2>{p} algo</h2>" for p in LOCATION.values())
    figs = {k: (PNG, "pie") for k in LOCATION}
    out = insert_figures(body, figs)
    assert "Other figures" not in out
    for k in LOCATION:
        assert f"id='fig-{k}'" in out


# --------------------------------------------------------------------------- #
# building the report                                                          #
# --------------------------------------------------------------------------- #
def test_the_report_is_a_complete_responsive_html():
    h = build_html("Analisis X", "# Analisis X\n\nTexto.\n")
    assert h.startswith("<!doctype html>")
    assert "<title>Analisis X</title>" in h
    assert 'name="viewport"' in h
    assert "prefers-color-scheme: dark" in h      # adapts to the reader's theme
    assert h.rstrip().endswith("</html>")


def test_the_title_is_escaped_too():
    h = build_html("A <b>&</b> B", "# x\n")
    assert "<title>A &lt;b&gt;&amp;&lt;/b&gt; B</title>" in h


def test_without_matplotlib_the_report_is_still_written(tmp_path, monkeypatch):
    from molechestra import report

    monkeypatch.setattr(report, "has_matplotlib", lambda: False)
    dst = write_report(tmp_path / "informe.html", "X",
                           "# X\n\n| a |\n|---|\n| 1 |\n", figs=None)
    h = dst.read_text(encoding="utf-8")
    assert "<table>" in h                          # the tables are there
    assert "matplotlib" in h and "conda install" in h   # and it says it is missing
    assert "data:image/png" not in h


def test_with_figures_the_missing_note_does_not_appear(tmp_path):
    dst = write_report(tmp_path / "informe.html", "X",
                           "# X\n\n## RMSD (A)\n", {"rmsd": (PNG, "pie")})
    h = dst.read_text(encoding="utf-8")
    assert "conda install" not in h
    assert "data:image/png;base64," in h


def test_figures_without_matplotlib_returns_empty(tmp_path, monkeypatch):
    from molechestra import report

    monkeypatch.setattr(report, "has_matplotlib", lambda: False)
    assert report.figures(tmp_path, {}, n_reps=3, nac_cutoff=4.0) == {}


# --------------------------------------------------------------------------- #
# integration with analyze                                                     #
# --------------------------------------------------------------------------- #
def test_the_report_comes_from_the_same_SUMMARY_md(tmp_path, monkeypatch):
    """A single source of truth: the HTML is the converted markdown, not a
    second implementation of the tables."""
    from molechestra import s12_analyze
    from molechestra.s12_analyze import _report_html

    cfg = _cfg(tmp_path)
    md = "# Analisis de MD - X\n\n## RMSD (A)\n\n| a | b |\n|---|---|\n| 1 | 2 |\n"
    monkeypatch.setattr(s12_analyze.report, "figures", lambda *a, **k: {})
    _report_html(cfg, {"system": "X"}, md)
    h = (cfg.outdir / "report.html").read_text(encoding="utf-8")
    assert "<td>1</td>" in h and "<td>2</td>" in h
    assert "<h2>RMSD (A)</h2>" in h


def test_a_plotting_error_does_not_bring_down_the_analysis(tmp_path, monkeypatch,
                                                  caplog):
    """The analysis was already computed: a failing plot cannot lose it."""
    from molechestra import s12_analyze
    from molechestra.s12_analyze import _report_html

    cfg = _cfg(tmp_path)

    def explode(*a, **k):
        raise RuntimeError("matplotlib crashed")

    monkeypatch.setattr(s12_analyze.report, "figures", explode)
    with caplog.at_level("WARNING"):
        _report_html(cfg, {"system": "X"}, "# X\n")
    assert any("HTML report" in r.getMessage() for r in caplog.records)


def test_no_html_is_honoured(tmp_path, monkeypatch):
    from molechestra.cli import build_parser

    assert build_parser().parse_args(["analyze", "--no-html"]).no_html is True
    assert build_parser().parse_args(["analyze"]).no_html is False


def _cfg(tmp_path):
    from molechestra.s12_analyze import AnaCfg, TopoMap

    out = tmp_path / "analysis"
    (out / "data").mkdir(parents=True)
    return AnaCfg(
        work=tmp_path, outdir=out, prmtop=tmp_path / "p.prmtop", trajs=[],
        ref=None, analyses=["rmsd"], stride=1, start=1, stop="last",
        topo=TopoMap(resnames=["ALA"], protein=[1], ligand=[2]),
        cof_reactive=None, lig_reactive=None, nac_cutoff=4.0, clusters=5,
        pca_modes=3, cluster_bb=False, sieve=10, cpptraj="cpptraj",
        force=False)


# --------------------------------------------------------------------------- #
# real figures (only if matplotlib is present)                                #
# --------------------------------------------------------------------------- #
def test_the_real_figures_are_drawn_from_the_dat_files(tmp_path):
    pytest.importorskip("matplotlib")
    from molechestra import report

    data = tmp_path / "data"
    data.mkdir()

    def dat(name, cols, rows):
        txt = "#Frame " + " ".join(cols) + "\n"
        for i, f in enumerate(rows, 1):
            txt += f"{i:8d} " + " ".join(f"{x:10.4f}" for x in f) + "\n"
        (data / name).write_text(txt, encoding="utf-8")

    import math
    import random
    for r in (1, 2):
        rng = random.Random(r)
        n = 300
        dat(f"rep{r}_rmsd_bb.dat", ["bb"], [[1 + .1 * rng.random()]
                                            for _ in range(n)])
        dat(f"rep{r}_rmsd_lig.dat", ["ligando"], [[2 + rng.random()]
                                                  for _ in range(n)])
        dat(f"rep{r}_rmsd_sitio.dat", ["sitio", "ligando_sitio"],
            [[1.0, 2.2] for _ in range(n)])
        dat(f"rep{r}_dist.dat", ["d"], [[4 + rng.gauss(0, .5)]
                                        for _ in range(n)])
        dat(f"rep{r}_angle.dat", ["a"], [[120 + rng.gauss(0, 20)]
                                         for _ in range(n)])
        dat(f"rep{r}_rmsf.dat", ["rmsf"], [[.5 + .01 * i] for i in range(30)])
    dat("pca_proyeccion.dat", ["Mode1", "Mode2"],
        [[math.cos(i / 50), math.sin(i / 70)] for i in range(600)])
    (data / "block_averaging.dat").write_text(
        "#replica observable tam_bloque n_bloques sem\n"
        "rep1 bb 1 300 0.010\nrep1 bb 2 150 0.014\nrep1 bb 4 75 0.019\n",
        encoding="utf-8")

    figs = report.figures(data, {}, n_reps=2, nac_cutoff=4.0,
                          nac_angle=(150.0, 180.0), site_residues=[5, 9])
    assert set(figs) == {"rmsd", "dist", "nac", "rmsf", "pca", "bloques"}
    for png, caption in figs.values():
        assert png.startswith(b"\x89PNG")
        assert len(png) > 1000 and caption

    # and they all go into the report, in their place
    md = ("# X\n\n## RMSD (A)\n\n## Reactive distance (A)\n\n"
          "### NAC criterion (near attack conformation)\n\n"
          "## Per-residue RMSF (A)\n\n## PCA (CA)\n\n"
          "### Independent samples within each replica\n")
    h = build_html("X", md, figs)
    assert "Other figures" not in h
    assert h.count("data:image/png;base64,") == 6


def test_the_real_report_leaves_no_broken_html(tmp_path):
    pytest.importorskip("matplotlib")
    h = build_html("X", "# X\n\n| a |\n|---|\n| <1 |\n", {})
    # balanced tags in what we generate
    for tag in ("table", "tbody", "main", "body", "html"):
        assert h.count(f"<{tag}") == h.count(f"</{tag}>"), tag
    assert re.search(r"<td>&lt;1</td>", h)
