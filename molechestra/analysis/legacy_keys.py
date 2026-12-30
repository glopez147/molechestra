"""analysis/legacy_keys.py

The keys of `summary.json` (and of `mmgbsa/params.json`) were Spanish until
2026-11-23 (F281). New analyses write them in English; this module is the ONE
table old -> new and the reader that turns an old summary into a current one,
so that `report`, `methods` and anything else that re-reads a summary only has
to know the English keys. Same idea as `paths.legacy()` for file names.

Only KEYS are renamed, never values: every number stays as it was.

Two kinds of keys live in a summary and they are treated differently:

* program keys (``"media"``, ``"entre_replicas"``, ``"rmsd_sitio"``...): renamed
  with `KEYS`;
* data labels (a distance pair, a cpptraj data set such as ``ligando_sitio``, a
  replica, an MM/GBSA component, an observable such as ``"bb (media, A)"``):
  they are the children of the containers in `LABEL_CONTAINERS`. A user label
  is never run through `KEYS` (a pair the user called ``"media"`` stays
  ``"media"``); only the observable labels the program itself built are
  translated, with `LABELS` and `LABEL_SUFFIXES`.

The cpptraj data-set names (``ligando``, ``sitio``, ``complejo``,
``ligando_sitio``) are column names of the .dat files, not keys this module
owns: they are left as they are.
"""
from __future__ import annotations

import json
from pathlib import Path

#: old (Spanish) program key -> current key. Anywhere in the summary except
#: directly under a label container.
KEYS: dict[str, str] = {
    # statistics of a series (summary._stats) and block averaging
    "media": "mean",
    "mediana": "median",
    "aviso": "warning",
    "avisos": "warnings",
    "sem_ingenuo": "naive_sem",
    "n_efectivo": "n_effective",
    "tiempo_correlacion_frames": "correlation_time_frames",
    "curva": "curve",
    "tam_bloque": "block_size",
    "n_bloques": "n_blocks",
    # between replicas (convergence.summary_across_replicas / bootstrap_ci)
    "por_replica": "per_replica",
    "ic95_t": "ci95_t",
    "ic_lo": "ci_lo",
    "ic_hi": "ci_hi",
    "nivel": "level",
    "rango": "range",
    "amplitud": "spread",
    # convergence block and per_observable
    "convergencia": "convergence",
    "entre_replicas": "across_replicas",
    "dentro_de_replica": "within_replica",
    "por_observable": "per_observable",
    "metodo": "method",
    "aviso_replicas": "replicas_warning",
    "frames_por_replica": "frames_per_replica",
    "g_por_replica": "g_per_replica",
    "n_efectivo_por_replica": "n_effective_per_replica",
    "n_efectivo_total": "n_effective_total",
    "sin_plateau": "no_plateau",
    # per replica
    "rmsd_complejo": "rmsd_complex",
    "rmsd_sitio": "rmsd_site",
    "rmsf_mas_moviles": "rmsf_most_mobile",
    "residuo": "residue",
    "pct_bajo_cutoff": "pct_below_cutoff",
    "contactos": "contacts",
    "del_ligando": "ligand_residue",
    "pares_en_contacto": "pairs_in_contact",
    # NAC criterion and prochiral face
    "criterio": "criterion",
    "rango_angulo": "angle_range",
    "pct_angulo_ok": "pct_angle_ok",
    "sobreestimacion_solo_distancia": "distance_only_overestimate",
    "nac_cara_positiva": "nac_positive_face",
    "nac_cara_negativa": "nac_negative_face",
    "pct_nac_cara_positiva": "pct_nac_positive_face",
    "pct_nac_cara_negativa": "pct_nac_negative_face",
    "relacion_caras": "face_ratio",
    "exceso_cara_pct": "face_excess_pct",
    # hydrogen bonds
    "lig_aceptor": "lig_acceptor",
    "cof_aceptor": "cof_acceptor",
    "aceptor": "acceptor",
    "dador_H": "donor_H",
    "dador": "donor",
    "ocupancia_pct": "occupancy_pct",
    "dist_media": "mean_dist",
    "angulo_medio": "mean_angle",
    # native contacts
    "n_nativos": "n_native",
    "no_nativos": "non_native",
    "n_pares_residuos": "n_residue_pairs",
    "pares": "pairs",
    "retencion": "retention",
    "contactos_nativos": "native_contacts",
    "grupos": "groups",
    "atomos": "atoms",
    "distancia": "distance",
    "referencia": "reference",
    "ref_primer_frame": "ref_first_frame",
    "corte": "cutoff",
    # PCA and clusters
    "autovalores": "eigenvalues",
    "n_autovalores_calculados": "n_eigenvalues_computed",
    "varianza_total": "total_variance",
    "modos": "modes",
    "modo": "mode",
    "autovalor": "eigenvalue",
    "pct_varianza": "pct_variance",
    "pct_acumulado": "pct_cumulative",
    "pct_cubierto_por_los_calculados": "pct_covered_by_computed",
    "fraccion": "fraction",
    # MM/GBSA (mmgbsa.parse_final and analysis.energy)
    "componentes": "components",
    "promedio": "mean",
    "por_frame": "per_frame",
    "receptor_otros": "receptor_others",
    # GaMD reweighting (analysis.gamd_rw)
    "temperatura_K": "temperature_K",
    "primer_frame_produccion": "production_first_frame",
    "media_kcal": "mean_kcal",
    "desvio_kcal": "sd_kcal",
    "desvio_kT": "sd_kT",
    "asimetria": "skewness",
    "curtosis_exceso": "excess_kurtosis",
    "anarmonicidad": "anharmonicity",
    "confiable": "reliable",
    "pct_nac_sesgado": "pct_nac_biased",
    "pct_nac_reponderado": "pct_nac_reweighted",
    "nac_reponderado_entre_replicas": "nac_reweighted_across_replicas",
}

#: keys that are only renamed inside the MM/GBSA block (and its params.json):
#: elsewhere ``ligando`` is a cpptraj data-set name and stays.
MMGBSA_KEYS: dict[str, str] = {"ligando": "ligand"}

#: observable labels the program builds (convergence tables): exact ...
LABELS: dict[str, str] = {
    "RMSF medio (A)": "mean RMSF (A)",
    "Q contactos nativos (media)": "native contacts Q (mean)",
    "Q contactos nativos": "native contacts Q",
}
#: ... and by suffix (``"<label> (media, A)"``)
LABEL_SUFFIXES: tuple[tuple[str, str], ...] = (
    (" (media, A)", " (mean, A)"),
    (" (% < umbral)", " (% < threshold)"),
    (" (% angulo ok)", " (% angle ok)"),
)

#: (current) keys whose children are data labels, not program keys
LABEL_CONTAINERS = frozenset({
    "replicas", "rmsd_bb", "rmsd_lig", "rmsd_complex", "rmsd_site", "radgyr",
    "dist", "nac", "components", "per_replica", "g_per_replica",
    "n_effective_per_replica", "frames_per_replica", "cosine_content",
    "nac_reweighted_across_replicas", "omitted_no_ligand", "receptor_others",
    # F422: the series of the OTHER ligands of the set are keyed by RESNAME,
    # which is a user label (a ligand called 'MEDIA' must not become 'mean')
    "clusters_extra_lig", "contacts_extra_lig", "hbonds_extra_lig",
    "mmgbsa_extra_lig",
})
#: (current) keys whose children are labels only inside `convergence` (in the
#: MM/GBSA block `across_replicas` is a statistics dict, not a table)
CONVERGENCE_TABLES = frozenset({"across_replicas", "per_observable"})


def is_label_container(parent: str | None, grandparent: str | None) -> bool:
    """Are the children of `parent` (whose own parent is `grandparent`) data
    labels rather than program keys?"""
    return (parent in LABEL_CONTAINERS
            or grandparent == "within_replica"
            or (parent in CONVERGENCE_TABLES and grandparent == "convergence"))


def modern_label(label: str) -> str:
    """Current name of an observable label (or the label itself)."""
    if label in LABELS:
        return LABELS[label]
    for old, new in LABEL_SUFFIXES:
        if label.endswith(old):
            return label[:-len(old)] + new
    return label


def _rename(d: dict, table: dict[str, str]) -> dict:
    """Renames the keys of ONE dict. If both the old and the new key are
    present, the new one wins (it was written by the current code)."""
    out: dict = {}
    for k, v in d.items():
        new = table.get(k, k) if isinstance(k, str) else k
        if new != k and new in d:
            continue
        out[new] = v
    return out


def _walk(obj, parent: str | None, grandparent: str | None,
          in_mmgbsa: bool):
    if isinstance(obj, list):
        return [_walk(x, parent, grandparent, in_mmgbsa) for x in obj]
    if not isinstance(obj, dict):
        return obj
    if is_label_container(parent, grandparent):
        renamed = {}
        for k, v in obj.items():
            new = modern_label(k) if isinstance(k, str) else k
            if new != k and new in obj:
                continue
            renamed[new] = v
    else:
        table = {**KEYS, **MMGBSA_KEYS} if in_mmgbsa else KEYS
        renamed = _rename(obj, table)
    return {k: _walk(v, k, parent,
                     in_mmgbsa or str(k).startswith("mmgbsa"))
            for k, v in renamed.items()}


def modernise_summary(summary: dict) -> dict:
    """An old summary.json (Spanish keys) -> the same content with the current
    keys. A current one comes out unchanged. Returns a new dict."""
    if not isinstance(summary, dict):
        return summary
    return _walk(summary, None, None, False)


def modernise_mmgbsa_params(params: dict) -> dict:
    """mmgbsa/params.json of an old run (``ligando``, ``receptor_otros``) ->
    current keys."""
    if not isinstance(params, dict):
        return params
    return _walk(params, "mmgbsa", None, True)


def load_summary(path) -> dict:
    """Reads a summary.json, old or new, with the current keys. {} if it does
    not exist or cannot be read."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return modernise_summary(data) if isinstance(data, dict) else {}
