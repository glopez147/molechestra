"""HTML report of the post-MD analysis, with the figures inside the file.

A single self-contained `.html`: the figures are embedded as `data:` URIs, so
it opens with a double click, can be e-mailed and is archived as a single
attachment. There is no image folder that can get separated from the report.

The CONTENT is not written twice: the `SUMMARY.md` that `s12_analyze` already
builds is taken and converted to HTML. Duplicating the tables in two formats
would be a guarantee that at some point they say different things. The only
thing this module adds are the figures and the styling.

matplotlib is optional: if it is not there, the report is written anyway
(tables and text) with a note saying what is missing and how to install it.
"""
from __future__ import annotations

import base64
import html
import io
import logging
import re
from pathlib import Path

LOG = logging.getLogger("molechestra")

#: where each figure goes inside the report: {key: heading it is inserted
#: after}. It is searched by prefix of the title, so the exact text of the
#: heading can change without breaking anything.
LOCATION = {
    "rmsd": "RMSD",
    "dist": "Reactive distance",
    "nac": "NAC criterion",
    "rmsf": "Per-residue RMSF",
    "pca": "PCA",
    "bloques": "Independent samples",
}

CSS = """
:root { color-scheme: light dark; --ink:#1a1a1a; --bg:#fdfdfc;
        --border:#d8d8d4; --soft:#f4f4f1; --accent:#8a4b2a; --muted:#666; }
@media (prefers-color-scheme: dark) {
  :root { --ink:#e8e6e3; --bg:#1b1b1a; --border:#3a3a38; --soft:#252524;
          --accent:#d99a6c; --muted:#a0a0a0; }
}
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--ink);
       font:16px/1.65 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,
            "Helvetica Neue",Arial,sans-serif; }
main { max-width: 60rem; margin:0 auto; padding: 2.5rem 1.25rem 5rem; }
h1 { font-size:1.9rem; line-height:1.2; margin:0 0 .3rem; }
h2 { font-size:1.35rem; margin:2.8rem 0 .8rem; padding-bottom:.3rem;
     border-bottom:2px solid var(--border); }
h3 { font-size:1.08rem; margin:2rem 0 .6rem; color:var(--accent); }
h4 { font-size:.98rem; margin:1.4rem 0 .5rem; }
p, li { max-width: 46rem; }
code { background:var(--soft); padding:.12em .35em; border-radius:3px;
       font-size:.88em; font-family:ui-monospace,SFMono-Regular,Menlo,
       Consolas,monospace; }
blockquote { margin:1.2rem 0; padding:.8rem 1.1rem; background:var(--soft);
             border-left:4px solid var(--accent); border-radius:0 4px 4px 0; }
blockquote p { margin:.3rem 0; }
.table-scroll { overflow-x:auto; margin:1rem 0; }
table { border-collapse:collapse; font-size:.87rem; min-width:100%; }
th, td { padding:.4rem .7rem; text-align:right; border-bottom:1px solid var(--border);
         white-space:nowrap; }
th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) { text-align:left; }
thead th { background:var(--soft); font-weight:600; border-bottom:2px solid var(--border); }
tbody tr:hover { background:var(--soft); }
figure { margin:1.6rem 0; }
figure img { width:100%; height:auto; display:block; border:1px solid var(--border);
             border-radius:6px; background:#fff; }
figcaption { font-size:.85rem; color:var(--muted); margin-top:.5rem;
             max-width:46rem; }
.footer { margin-top:3.5rem; padding-top:1rem; border-top:1px solid var(--border);
       font-size:.85rem; color:var(--muted); }
.notice { background:var(--soft); border-left:4px solid var(--accent);
         padding:.8rem 1.1rem; border-radius:0 4px 4px 0; margin:1.2rem 0;
         font-size:.9rem; }
"""


# --------------------------------------------------------------------------- #
# Markdown -> HTML (the subset molechestra emits, not a general parser)             #
# --------------------------------------------------------------------------- #
def _inline(s: str) -> str:
    """Bold, code and escapes. The order matters: EVERYTHING is escaped first
    and the tags are reintroduced afterwards, so that a `<` of the text does not
    open a tag."""
    s = html.escape(s)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    return s


def md_to_html(md: str) -> str:
    """Converts the SUMMARY.md to HTML.

    It is NOT a general Markdown converter: it covers exactly what `_markdown()`
    writes (headings, tables, lists, quotes, paragraphs) and nothing else.
    Writing a full parser would mean pulling in a dependency or 300 lines for a
    format we control ourselves."""
    out: list[str] = []
    lines = md.splitlines()
    i = 0
    paragraph: list[str] = []

    def close_paragraph():
        if paragraph:
            out.append("<p>" + _inline(" ".join(paragraph)) + "</p>")
            paragraph.clear()

    while i < len(lines):
        ln = lines[i]
        s = ln.strip()

        if not s:
            close_paragraph()
            i += 1
            continue

        m = re.match(r"^(#{1,6})\s+(.*)$", s)
        if m:
            close_paragraph()
            n = len(m.group(1))
            out.append(f"<h{n}>{_inline(m.group(2))}</h{n}>")
            i += 1
            continue

        if s.startswith("---") and set(s) == {"-"}:
            close_paragraph()
            out.append("<hr>")
            i += 1
            continue

        # table: a row with | and the next one of separators
        if s.startswith("|") and i + 1 < len(lines) and \
                re.match(r"^\|[\s:|-]+\|$", lines[i + 1].strip()):
            close_paragraph()
            header = [c.strip() for c in s.strip("|").split("|")]
            i += 2
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append([c.strip() for c in
                             lines[i].strip().strip("|").split("|")])
                i += 1
            t = ["<div class='table-scroll'><table><thead><tr>"]
            t += [f"<th>{_inline(c)}</th>" for c in header]
            t.append("</tr></thead><tbody>")
            for f in rows:
                t.append("<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in f)
                         + "</tr>")
            t.append("</tbody></table></div>")
            out.append("".join(t))
            continue

        if s.startswith(">"):
            close_paragraph()
            quote = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                quote.append(lines[i].strip().lstrip(">").strip())
                i += 1
            out.append("<blockquote><p>" + _inline(" ".join(quote))
                       + "</p></blockquote>")
            continue

        m = re.match(r"^(\d+)\.\s+(.*)$", s)
        if m or s.startswith(("- ", "* ")):
            close_paragraph()
            ordered = bool(m)
            tag = "ol" if ordered else "ul"
            items = []
            while i < len(lines):
                cur = lines[i].strip()
                mm = re.match(r"^\d+\.\s+(.*)$", cur)
                if mm:
                    items.append(mm.group(1))
                elif cur.startswith(("- ", "* ")):
                    items.append(cur[2:])
                elif cur and items and not cur.startswith(("|", "#", ">")):
                    items[-1] += " " + cur          # indented continuation
                else:
                    break
                i += 1
            out.append(f"<{tag}>"
                       + "".join(f"<li>{_inline(x)}</li>" for x in items)
                       + f"</{tag}>")
            continue

        paragraph.append(s)
        i += 1

    close_paragraph()
    return "\n".join(out)


# --------------------------------------------------------------------------- #
# Figures                                                                      #
# --------------------------------------------------------------------------- #
def has_matplotlib() -> bool:
    import importlib.util
    try:
        return importlib.util.find_spec("matplotlib") is not None
    except (ImportError, ValueError):
        return False


def _plt():
    """pyplot with the Agg backend: the report is generated without a display
    (ssh, queue)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 130, "savefig.dpi": 130, "font.size": 9,
        "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False,
        "axes.spines.right": False, "figure.autolayout": True,
    })
    return plt


def png_data_uri(data: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def _save(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
    return buf.getvalue()


def figures(data: Path, res: dict, *, n_reps: int, nac_cutoff: float,
            nac_angle=None, site_residues=()) -> dict[str, tuple[bytes, str]]:
    """{key: (png, caption)} out of the raw .dat files.

    Each figure is built on its own and the errors are swallowed per figure: a
    missing series cannot bring down the whole report."""
    if not has_matplotlib():
        return {}
    plt = _plt()
    # imported in here so as not to create a cycle report <-> analysis.report
    from .analysis.summary import _read_dat, _series, frames_per_replica

    figs: dict[str, tuple[bytes, str]] = {}

    def series(rep, suf):
        return _series(data / f"rep{rep}_{suf}.dat")

    # ---- 1. RMSD: the global one against the one referred to the site (C#16)
    try:
        bb = {i: series(i, "rmsd_bb") for i in range(1, n_reps + 1)}
        lig = {i: series(i, "rmsd_lig") for i in range(1, n_reps + 1)}
        sit = {i: series(i, "rmsd_site") for i in range(1, n_reps + 1)}
        if any(bb.values()):
            n_pan = 2 if any(lig.values()) else 1
            fig, ax = plt.subplots(1, n_pan, figsize=(5.2 * n_pan, 3.2),
                                   squeeze=False)
            for i in range(1, n_reps + 1):
                y = (bb.get(i) or {}).get("bb")
                if y:
                    ax[0][0].plot(y, lw=.7, label=f"rep{i}")
            ax[0][0].set(xlabel="frame", ylabel="RMSD (A)",
                         title="Backbone of the protein")
            ax[0][0].legend(frameon=False, fontsize=8)
            if n_pan == 2:
                for i in range(1, n_reps + 1):
                    g = next((v for k, v in (lig.get(i) or {}).items()
                              if k.startswith("ligando")), None)
                    l_ = next((v for k, v in (sit.get(i) or {}).items()
                               if k.startswith("ligando_sitio")), None)
                    c = f"C{i - 1}"
                    if g:
                        ax[0][1].plot(g, lw=.6, ls="--", color=c, alpha=.55)
                    if l_:
                        ax[0][1].plot(l_, lw=.8, color=c, label=f"rep{i}")
                    elif g:
                        ax[0][1].plot([], [], color=c, label=f"rep{i}")
                ax[0][1].set(xlabel="frame", ylabel="RMSD (A)",
                             title="Ligand: site (solid) vs global (dashed)")
                ax[0][1].legend(frameon=False, fontsize=8)
            figs["rmsd"] = (_save(fig),
                            ("RMSD against the reference. In the right-hand "
                            "panel, the solid line is the ligand measured after "
                            "aligning on the SITE and the dashed one after "
                            "aligning the whole protein: the gap between the "
                            "two is what the movement of the rest of the "
                            "protein contributed."))
    except Exception as e:                       # pragma: no cover - defensive  # noqa: BLE001
        LOG.warning("report: could not draw the RMSD (%s)", e)

    # ---- 2. reactive distance: series + histogram ----
    try:
        dd = {i: series(i, "dist") for i in range(1, n_reps + 1)}
        if any(dd.values()):
            fig, ax = plt.subplots(1, 2, figsize=(10.4, 3.2),
                                   gridspec_kw={"width_ratios": [2, 1]})
            for i in range(1, n_reps + 1):
                for y in (dd.get(i) or {}).values():
                    ax[0].plot(y, lw=.5, color=f"C{i - 1}", label=f"rep{i}")
                    ax[1].hist(y, bins=60, histtype="step", density=True,
                               color=f"C{i - 1}")
            for a in ax:
                (a.axhline if a is ax[0] else a.axvline)(
                    nac_cutoff, color="k", ls=":", lw=1)
            ax[0].set(xlabel="frame", ylabel="distance (A)",
                      title="Reactive distance")
            ax[0].legend(frameon=False, fontsize=8)
            ax[1].set(xlabel="distance (A)", ylabel="density",
                      title="Distribution")
            figs["dist"] = (_save(fig),
                            (f"The dashed line is the productive geometry "
                            f"threshold ({nac_cutoff} A). Being below it is "
                            "necessary but not sufficient: see the figure of "
                            "the NAC criterion."))
    except Exception as e:                       # pragma: no cover  # noqa: BLE001
        LOG.warning("report: could not draw the reactive distance (%s)", e)

    # ---- 3. NAC: distance against angle. The figure of the criterion. ----
    try:
        aa = {i: series(i, "angle") for i in range(1, n_reps + 1)}
        if any(aa.values()) and any(dd.values()):
            fig, ax = plt.subplots(figsize=(5.6, 4.0))
            for i in range(1, n_reps + 1):
                d = next(iter((dd.get(i) or {}).values()), None)
                a = next(iter((aa.get(i) or {}).values()), None)
                if not d or not a:
                    continue
                n = min(len(d), len(a))
                ax.scatter(d[:n], a[:n], s=1.5, alpha=.18, color=f"C{i - 1}",
                           label=f"rep{i}", linewidths=0)
            lo, hi = (nac_angle if nac_angle else (None, None))
            ax.axvline(nac_cutoff, color="k", ls=":", lw=1)
            if lo is not None:
                ax.axhspan(lo, hi, xmax=1.0, color="0.5", alpha=.12, lw=0)
                ax.axhline(lo, color="k", ls=":", lw=1)
                # the NAC box = the two conditions at once
                ax.add_patch(plt.Rectangle(
                    (ax.get_xlim()[0], lo), nac_cutoff - ax.get_xlim()[0],
                    hi - lo, facecolor="tab:green", alpha=.18, lw=0, zorder=0))
            ax.set(xlabel="distance (A)", ylabel="angle (degrees)",
                   title="NAC criterion: BOTH conditions")
            leg = ax.legend(frameon=False, fontsize=8, markerscale=6)
            for h in leg.legend_handles:
                h.set_alpha(1)
            figs["nac"] = (_save(fig),
                           ("Each point is a frame. The green rectangle is the "
                           "productive geometry: distance below the threshold "
                           "**and** angle in the range. The whole cloud that "
                           "falls to the left of the vertical line but below "
                           "the rectangle is what the distance alone counted in "
                           "excess."))
    except Exception as e:                       # pragma: no cover  # noqa: BLE001
        LOG.warning("report: could not draw the NAC criterion (%s)", e)

    # ---- 4. per-residue RMSF, with the site marked ----
    try:
        fig, ax = plt.subplots(figsize=(10.4, 3.0))
        drawn = False
        for i in range(1, n_reps + 1):
            _cols, rows = _read_dat(data / f"rep{i}_rmsf.dat")
            if not rows:
                continue
            drawn = True
            ax.plot([f[0] for f in rows], [f[1] for f in rows], lw=.8,
                    label=f"rep{i}")
        if drawn:
            for r in site_residues:
                ax.axvline(r, color="tab:green", alpha=.22, lw=1.6, zorder=0)
            ax.set(xlabel="residue", ylabel="RMSF (A)",
                   title="Per-residue fluctuation")
            ax.legend(frameon=False, fontsize=8)
            figs["rmsf"] = (_save(fig),
                            ("The green bands are the residues of the binding "
                            "site. If the site is among the most mobile parts "
                            "of the protein, any metric measured there inherits "
                            "that fluctuation."))
        else:
            import matplotlib.pyplot as _p
            _p.close(fig)
    except Exception as e:                       # pragma: no cover  # noqa: BLE001
        LOG.warning("report: could not draw the RMSF (%s)", e)

    # ---- 5. PC1-PC2 landscape ----
    try:
        proj = _series(data / "pca_projection.dat")
        modes = list(proj.values())
        # the projection comes with the replicas concatenated, in order, and
        # they are NOT assumed to be equal: one may have been cut short (F357)
        n_tot = len(modes[0]) if modes else 0
        frames = frames_per_replica(data, n_reps)
        if len(modes) >= 2 and (sum(frames) != n_tot
                                or any(f <= 0 for f in frames)):
            LOG.warning(
                "report: the PCA projection has %d frames and the replicas "
                "add up to %s %s: it cannot be split by replica, the PC1-PC2 "
                "figure is not drawn.", n_tot, sum(frames), frames)
        elif len(modes) >= 2:
            fig, ax = plt.subplots(figsize=(4.8, 4.4))
            s0 = 0
            for i, n in enumerate(frames):
                s1 = s0 + n
                ax.scatter(modes[0][s0:s1], modes[1][s0:s1], s=1.5, alpha=.2,
                           color=f"C{i}", label=f"rep{i + 1}", linewidths=0)
                s0 = s1
            ax.set(xlabel="PC1 (A)", ylabel="PC2 (A)",
                   title="Conformational landscape")
            leg = ax.legend(frameon=False, fontsize=8, markerscale=6)
            for h in leg.legend_handles:
                h.set_alpha(1)
            figs["pca"] = (_save(fig),
                           ("The replicas are projected into a COMMON space: if "
                           "each one occupies its own island, they did not "
                           "explore the same subspace and the sampling is not "
                           "converged. Look at the cosine content too before "
                           "interpreting the modes."))
    except Exception as e:                       # pragma: no cover  # noqa: BLE001
        LOG.warning("report: could not draw the PCA (%s)", e)

    # ---- 6. block averaging curve: the figure that justifies the error ----
    try:
        curve = data / "block_averaging.dat"
        if curve.exists():
            curves: dict[tuple[str, str], list[tuple[int, float]]] = {}
            for ln in curve.read_text(encoding="utf-8").splitlines()[1:]:
                p = ln.split()
                if len(p) == 5:
                    curves.setdefault((p[0], p[1]), []).append(
                        (int(p[2]), float(p[4])))
            if curves:
                fig, ax = plt.subplots(figsize=(5.6, 3.4))
                for (rep, obs), pts in curves.items():
                    pts.sort()
                    ax.plot([x for x, _ in pts], [y for _, y in pts], lw=.9,
                            marker="o", ms=2.5, label=f"{rep} {obs}")
                ax.set(xscale="log", xlabel="block size (frames)",
                       ylabel="error of the mean",
                       title="Block averaging")
                if len(curves) <= 12:
                    ax.legend(frameon=False, fontsize=6.5, ncols=2)
                figs["bloques"] = (
                    _save(fig),
                    ("The error grows with the block size until the block goes "
                    "past the correlation time, and there it FLATTENS OUT. That "
                    "plateau is the real error. If a curve keeps rising at the "
                    "right-hand edge, the true error is larger than the one "
                    "reported and more sampling is needed."))
    except Exception as e:                       # pragma: no cover  # noqa: BLE001
        LOG.warning("report: could not draw the block averaging (%s)", e)

    return figs


# --------------------------------------------------------------------------- #
# Building the HTML                                                            #
# --------------------------------------------------------------------------- #
def _figure_block(key: str, png: bytes, caption: str) -> str:
    return (f"<figure id='fig-{key}'>"
            f"<img alt='{html.escape(key)}' src='{png_data_uri(png)}'>"
            f"<figcaption>{_inline(caption)}</figcaption></figure>")


def insert_figures(body: str, figs: dict) -> str:
    """Puts each figure after the heading it belongs to.

    It is searched by PREFIX of the heading text (table LOCATION), so
    rewording a title in the SUMMARY.md does not leave the figure orphaned: in
    the worst case it ends up at the end, which is visible and fixable, and it
    is not lost."""
    placed = set()
    for key, prefix in LOCATION.items():
        if key not in figs:
            continue
        m = re.search(r"<h([23])>" + re.escape(prefix) + r"[^<]*</h\1>",
                      body)
        if not m:
            continue
        png, caption = figs[key]
        body = (body[:m.end()] + "\n" + _figure_block(key, png, caption)
                  + body[m.end():])
        placed.add(key)
    leftover = [k for k in figs if k not in placed]
    if leftover:
        body += "\n<h2>Other figures</h2>\n" + "\n".join(
            _figure_block(k, *figs[k]) for k in leftover)
    return body


def build_html(title: str, md: str, figs: dict | None = None,
               note: str = "") -> str:
    """The full report, in a single file."""
    body = md_to_html(md)
    if figs:
        body = insert_figures(body, figs)
    notice = f"<div class='notice'>{_inline(note)}</div>" if note else ""
    return (
        "<!doctype html>\n"
        '<html lang="en"><head><meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{html.escape(title)}</title>\n"
        f"<style>{CSS}</style></head>\n<body><main>\n"
        + notice + body +
        "\n<p class='footer'>Generated by <code>molechestra analyze</code>. The "
        "figures are embedded in this same file: it can be moved or e-mailed "
        "without losing them. The raw data are in <code>data/</code> and the "
        "cpptraj scripts in <code>cpptraj/</code>."
        "</p>\n</main></body></html>\n")


def write_report(target: Path, title: str, md: str,
                     figs: dict | None = None) -> Path:
    note = ""
    if not figs and not has_matplotlib():
        note = ("Report without figures: **matplotlib** is missing from the "
                "environment. `conda install -n molechestra matplotlib` and run "
                "`molechestra analyze` again (it recomputes nothing, it reuses the "
                ".dat files).")
    target.write_text(build_html(title, md, figs, note),
                       encoding="utf-8", newline="\n")
    return target
