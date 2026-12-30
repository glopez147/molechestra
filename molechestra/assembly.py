"""System setup table, for the supplementary material.

The checklist of Communications Biology 6:268 (2023), doi
10.1038/s42003-023-04653-0, asks for a table with the box, the number of
atoms, the protonation states, the restraints, the cutoff, the thermostat and
the barostat, and the software versions. This is that table, in JSON and in
Markdown, built ONLY out of what was left on disk:

* ``state.json``: what each stage noted down (force fields, requested salt,
  thermostat, seeds...);
* ``validation.json``: what ``validate`` measured on the assembled system
  (waters, ions, charge, box, actual salt);
* the ``prmtop``: NATOM, the box and the residue names (where the protonation
  states that really reached the topology come from);
* the ``.in`` files that were run: cutoff, dt, thermostat, barostat and
  restraints of EACH stage. If somebody edited an ``.in`` by hand, the table
  says so; the template does not.

A row with no value has THREE different states and the table tells them apart
(F225/F226), because mixing them up is stating something false about the
system:

* ``faltantes`` -> "not recorded": the datum should be in some file and it is
  not. It is a reproducibility DEBT. It is never filled in with a default of
  the program.
* ``ninguno`` -> "none": the stage measured it and the answer is zero (an
  empty list or an empty count). It is a RESULT, not a debt.
* ``no_aplica`` -> "not applicable": the question makes no sense for this
  system (the metal ion model of a system with no crystal metals).

The three lists go into the JSON; the foot of the table names ONLY those of
``faltantes``, which is exactly what those rows say.

It is used by ``molechestra methods`` (ASSEMBLY.json + the table section in
METHODS.<lang>.md) and by ``molechestra bundle`` (ASSEMBLY.json + ASSEMBLY.md in
the deposit): one single function, one single table.
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path

LOG = logging.getLogger("molechestra")

#: Residue names of the alternative protonation states of ff14SB (amino12.lib
#: of AmberTools): His in its three forms, protonated Asp/Glu, neutral Lys,
#: deprotonated or disulfide Cys, neutral Arg, deprotonated Tyr.
#: The names with the N/C prefix of the terminals are counted as well.
PROTONATION_STATES = ("HID", "HIE", "HIP", "ASH", "GLH", "LYN", "CYM",
                       "CYX", "ARN", "TYM")

#: order of the stages just as run_replicas.sh runs them
_FIXED_ORDER = ("mini1.in", "mini2.in", "mini3.in", "heat.in")

#: the sections of the table that are {row: value} (stages and versions are
#: not): the row classification and the Markdown walk them, in this order.
_SECTIONS = ("sistema", "campos_de_fuerza", "protonacion", "dinamica")

_RE_CNTRL = re.compile(r"&cntrl(.*?)(?:&end|/\s*$)",
                       re.IGNORECASE | re.DOTALL | re.MULTILINE)
_RE_PAR = re.compile(r"(\w+)\s*=\s*('[^']*'|\"[^\"]*\"|[^,\s]+)")


# --------------------------------------------------------------------------- #
# reading                                                                      #
# --------------------------------------------------------------------------- #
def read_cntrl(path: Path) -> dict[str, str]:
    """The &cntrl namelist of an Amber .in as {key: value} (strings, keys in
    lower case, without quotes). {} if the file is not there."""
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {}
    m = _RE_CNTRL.search(text)
    if not m:
        return {}
    return {k.lower(): v.strip("'\"") for k, v in _RE_PAR.findall(m.group(1))}


def _json(p: Path) -> dict:
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _i(v):
    f = _f(v)
    return int(f) if f is not None else None


def _in_files(work: Path, state: dict) -> list[Path]:
    """The .in files of the protocol in the order they run: mini1-3, heat,
    eq1..eqN (numeric order), md. Only the ones that exist."""
    work = Path(work)
    eqs = sorted(work.glob("eq*.in"),
                 key=lambda p: _i(re.sub(r"\D", "", p.stem)) or 0)
    names = [*_FIXED_ORDER, *(p.name for p in eqs), "md.in"]
    return [work / n for n in names if (work / n).is_file()]


def _stage(path: Path) -> dict:
    c = read_cntrl(path)
    imin = _i(c.get("imin")) or 0
    ntb = _i(c.get("ntb"))
    if imin == 1:
        kind = "minimizacion"
    elif ntb == 2 or (_i(c.get("ntp")) or 0) > 0:
        kind = "NPT"
    elif ntb == 1:
        kind = "NVT"
    else:
        kind = None
    ntr = _i(c.get("ntr")) or 0
    return {
        "archivo": path.name,
        "tipo": kind,
        "pasos": _i(c.get("maxcyc") if imin == 1 else c.get("nstlim")),
        "dt_ps": _f(c.get("dt")),
        "temp0_K": _f(c.get("temp0")),
        "ntt": _i(c.get("ntt")),
        "gamma_ln": _f(c.get("gamma_ln")),
        "ntp": _i(c.get("ntp")),
        "barostat": _i(c.get("barostat")),
        "cut": _f(c.get("cut")),
        "ntc": _i(c.get("ntc")),
        "restraint_wt": (_f(c.get("restraint_wt")) or 0.0) if ntr else 0.0,
        "restraintmask": c.get("restraintmask") if ntr else None,
    }


def _prmtop_info(prmtop: Path | None) -> dict:
    if not prmtop or not Path(prmtop).is_file():
        return {}
    from . import prmtop as pt
    out: dict = {}
    try:
        out["natom"] = pt.natom(prmtop)
    except Exception as e:                  # noqa: BLE001 - odd prmtop
        # F388: it carries on without natom, but it says why (nothing silent)
        LOG.warning("assembly: natom could not be read from %s: %s",
                    Path(prmtop).name, e)
    box = [_f(x) for x in pt.field(prmtop, "BOX_DIMENSIONS")]
    if len(box) == 4 and None not in box:
        # BOX_DIMENSIONS = beta, a, b, c (Amber prmtop format)
        # (one single angle: tleap builds boxes with the three angles equal)
        out["caja"] = [round(c, 3) for c in box[1:]] + [round(box[0], 3)] * 3
    count: dict[str, int] = {}
    for lab in pt.residue_labels(prmtop):
        base = lab[1:] if len(lab) == 4 and lab[0] in "NC" else lab
        if base in PROTONATION_STATES:
            count[base] = count.get(base, 0) + 1
    out["protonacion"] = count
    return out


# --------------------------------------------------------------------------- #
# the table                                                                    #
# --------------------------------------------------------------------------- #
def assembly_table(work: Path, state: dict, prmtop: Path | None) -> dict:
    """The setup table as a dict (what goes into ASSEMBLY.json)."""
    work = Path(work)
    state = state or {}
    st = state.get("stages", {}) or {}
    meta = state.get("meta", {}) or {}

    def ex(stage):
        return (st.get(stage, {}) or {}).get("extra", {}) or {}

    val = _json(work / "validation.json")
    env = _json(work / "environment" / "versions.json")
    tl, md, pr, pa = ex("tleap"), ex("md-inputs"), ex("protonate"), ex("param")
    se = ex("separate")
    pinfo = _prmtop_info(prmtop)
    img = val.get("periodic_image") or {}
    counts = val.get("counts") or {}
    cat = val.get("salt_cation") or tl.get("salt_cation")
    ani = val.get("salt_anion") or tl.get("salt_anion")

    box = img.get("box") or pinfo.get("caja")
    system = {
        "forma_caja": img.get("box_shape") or tl.get("box_shape"),
        "caja_A": box,
        "buffer_A": tl.get("buffer"),
        # F672: only a gap measured on the simulated coordinates (a
        # validation.json from before F672 measured complex.pdb)
        "separacion_minima_imagen_A": (img.get("min_image_gap")
                                       if img.get("measured_on") == "inpcrd"
                                       else None),
        "natom": pinfo.get("natom") or val.get("natom_prmtop"),
        "aguas": counts.get("WAT", tl.get("n_waters")),
        "cationes": {cat: counts[cat]} if cat in counts else None,
        "aniones": {ani: counts[ani]} if ani in counts else None,
        "sal_mM": val.get("salt_conc_mM"),
        "sal_pedida_mM": val.get("salt_requested_mM", tl.get("salt_mM")),
        "carga_neta": val.get("net_charge"),
    }
    ff = {
        "proteina": tl.get("protein_ff"),
        "agua": tl.get("water"),
        "iones": tl.get("ions_frcmod"),
        "modelo_iones_metalicos": tl.get("ion_model"),
        # the metal of a BONDED site (ZAFF, Fe4S4, MCPB, the Fe of a heme)
        # does not go into ions_xtal.pdb, so it carries no free-ion parameters
        # and the row above stays empty: without this row, the table would not
        # mention the metals of the system anywhere (scientific review of
        # F226). `separate` ALWAYS notes the list down, so an empty list is
        # "none" and the absence of the key is a missing datum.
        "sitios_metalicos": _metal_sites(se),
        "ligando": pa.get("ff"),
        "cargas_ligando": pa.get("charge_model"),
        # with published parameters (--cofactor nadph-ryde, the route the
        # project recommends) `param` does not re-parameterise and does not
        # write meta.cofactor_ff; what IS left on disk is the force field
        # family the set was developed on, which tleap notes down for the
        # sentence about mixing families (F227).
        "cofactor": meta.get("cofactor_ff") or tl.get("cofactor_ff_origin"),
        "cargas_cofactor": meta.get("cofactor_charge_model"),
    }
    prot = {
        "ph": pr.get("ph"),
        "conteo_prmtop": pinfo.get("protonacion"),
        "forzados": pr.get("forced"),
        "reasignados": pr.get("reassignments"),
        "disulfuros": pr.get("disulfides"),
    }

    stages = [_stage(p) for p in _in_files(work, state)]
    prod = next((e for e in stages if e["archivo"] == "md.in"), {})
    dt = md.get("dt_ps") if md.get("dt_ps") is not None else prod.get("dt_ps")
    hmr = val.get("hmr_in_prmtop")
    if hmr is None:
        hmr = tl.get("hmr")
    dynamics = {
        "motor": md.get("engine"),
        "temperatura_K": md.get("temp", prod.get("temp0_K")),
        "dt_fs": round(dt * 1000.0, 3) if dt is not None else None,
        "hmr": hmr,
        "shake": (f"ntc={prod['ntc']}" if prod.get("ntc") is not None
                  else None),
        "cutoff_A": prod.get("cut"),
        "termostato": md.get("thermostat"),
        "gamma_ln_ps-1": md.get("gamma_ln", prod.get("gamma_ln")),
        "barostato": md.get("barostat"),
        "replicas": md.get("replicas"),
        "produccion_ns_por_replica": md.get("prod_ns_real",
                                            md.get("prod_ns")),
        "semillas": md.get("seeds"),
        "ntwx": md.get("ntwx"),
    }
    versions = {}
    if env:
        versions = {
            "binarios": {k: {"version": v.get("version"),
                             "ruta": v.get("ruta")}
                         for k, v in sorted((env.get("binarios") or {})
                                            .items())},
            "python": (env.get("python") or {}).get("version"),
            "mdprep": (env.get("mdprep") or {}).get("version"),
            "mdprep_digest": ((env.get("mdprep") or {}).get("codigo")
                              or {}).get("digest"),
        }

    t = {"sistema": system, "campos_de_fuerza": ff, "protonacion": prot,
         "dinamica": dynamics, "etapas": stages, "versiones": versions,
         "fuentes": {
             "sistema": "validation.json, prmtop (NATOM, BOX_DIMENSIONS), "
                        "state.json[tleap]",
             "campos_de_fuerza": "state.json[tleap, param, separate, meta]",
             "protonacion": "state.json[protonate], RESIDUE_LABEL of the prmtop",
             "dinamica": "state.json[md-inputs], md.in",
             "etapas": "&cntrl of each .in",
             "versiones": "environment/versions.json (molechestra env)"}}
    na = _not_applicable(tl)
    missing, empty = [], []
    for sec in _SECTIONS:
        for k, v in t[sec].items():
            key = f"{sec}.{k}"
            if key in na:
                continue
            if v == [] or v == {}:
                # the stage measured it and the answer is zero: it is a result
                empty.append(key)
            elif v is None:
                missing.append(key)
    if not stages:
        missing.append("etapas")
    if not versions:
        missing.append("versiones")
    t["faltantes"] = missing
    t["ninguno"] = empty
    t["no_aplica"] = na
    return t


def _metal_sites(se: dict) -> dict[str, int] | None:
    """{package: how many sites} from `separate.extra["metal_sites"]`.

    `None` if the key is not there (old run: nobody noted it down), `{}` if the
    stage ran and found no bonded metal site. The packages are those of
    `metalsites.py` ("zaff", "fe4s4-swart", "mcpb", the published heme): the
    table does not make them up, it counts them.
    """
    ms = se.get("metal_sites")
    if ms is None:
        return None
    out: dict[str, int] = {}
    for s in ms:
        package = str((s or {}).get("paquete") or "no package declared")
        out[package] = out.get(package, 0) + 1
    return out


def _not_applicable(tl: dict) -> list[str]:
    """The rows whose question MAKES NO SENSE for this system.

    It is not the same as a missing datum: declaring "not recorded" where the
    question does not apply makes up a reproducibility debt that does not exist
    (F226). Each case needs a POSITIVE signal that the stage ran and decided
    there was nothing to note down; without that signal the datum is really
    missing.

    Today there is only one: `s09_tleap` always writes the `ion_model` key,
    with the model if the system carries crystal metals and with `None` if it
    does not (`ion_model if has_metals else None`). The key present and empty
    is the signal; if the key is not there, tleap did not run (or it is an old
    run) and then it is indeed a missing datum.
    """
    na = []
    if "ion_model" in tl and tl.get("ion_model") is None:
        na.append("campos_de_fuerza.modelo_iones_metalicos")
    return na


# --------------------------------------------------------------------------- #
# Markdown                                                                     #
# --------------------------------------------------------------------------- #
_ROT = {
    "es": {"title": "Tabla de armado del sistema", "nr": "no registrado",
           # the other two states of a row with no value (F225/F226): measured
           # and empty, and a question that does not apply to this system.
           # They are NOT missing data.
           "ninguno": "ninguno", "na": "no aplica",
           "yes": "si", "no": "no",
           "item": "item", "value": "valor", "stages": "Etapas (de los .in)",
           "vers": "Versiones", "falt": "No registrado en ningun archivo",
           "cols_vers": "| programa | version | ruta |",
           "note": ("Cada valor sale de un archivo del sistema (columna "
                    "fuente en ASSEMBLY.json); lo que no esta registrado no se "
                    "completa con un default."),
           "cols": ("| archivo | tipo | pasos | dt (ps) | T (K) | ntt | "
                    "gamma_ln | ntp/barostat | cut (A) | restraint "
                    "(kcal/mol A^2) | mascara |")},
    "en": {"title": "System setup table", "nr": "not recorded",
           "ninguno": "none", "na": "not applicable",
           "yes": "yes", "no": "no",
           "item": "item", "value": "value", "stages": "Stages (from the .in "
           "files)", "vers": "Software versions",
           "falt": "Not recorded in any file",
           "cols_vers": "| program | version | path |",
           "note": ("Every value is read from a file of the system (see "
                    "'fuentes' in ASSEMBLY.json); nothing missing is filled "
                    "with a default."),
           "cols": ("| file | type | steps | dt (ps) | T (K) | ntt | "
                    "gamma_ln | ntp/barostat | cut (A) | restraint "
                    "(kcal/mol A^2) | mask |")},
}

#: Name of each row of the table, per language. **It has to be complete in
#: both**: a key with no entry falls back to the raw name (in Spanish) and
#: METHODS.en.md comes out half and half (F213). The generic test
#: `test_f213_toda_clave_de_la_tabla_tiene_nombre_en_los_dos_idiomas` fails if
#: a row is added to `assembly_table` and not translated.
_NAMES = {
    "es": {# --- system ---
           "forma_caja": "forma de la caja", "caja_A": "caja (a, b, c en A; "
           "angulos)", "buffer_A": "buffer (A)",
           "separacion_minima_imagen_A": "separacion minima soluto-imagen (A)",
           "natom": "NATOM", "aguas": "aguas",
           "cationes": "cationes de la sal", "aniones": "aniones de la sal",
           "sal_mM": "sal (mM, real)", "sal_pedida_mM": "sal (mM, pedida)",
           "carga_neta": "carga neta",
           # --- force fields ---
           "proteina": "campo de fuerza de la proteina",
           "agua": "modelo de agua", "iones": "parametros de iones (frcmod)",
           # The possible values are FOUR (s09_tleap.ION_MODELS) and hfe/iod
           # are 12-6 as well: the label does not promise a dichotomy that the
           # value does not keep. Which one it is is told by the prose of
           # methods (_metal_ions_sentence), which also cites Li and Merz.
           "modelo_iones_metalicos": "parametros de iones metalicos (Li/Merz)",
           # the bonded metal carries no free-ion parameters: without this row
           # the table would not mention it (scientific review of F226)
           "sitios_metalicos": "sitios metalicos enlazados (paquete por "
                               "sitio)",
           "ligando": "campo de fuerza del ligando",
           "cargas_ligando": "modelo de cargas del ligando",
           # the row holds what 'param' noted down (gaff2) or, with published
           # parameters, the FAMILY the set was developed on (ff94): the label
           # has to say both (F227)
           "cofactor": "campo de fuerza del cofactor (o familia de origen si "
                       "son parametros publicados)",
           "cargas_cofactor": "modelo de cargas del cofactor",
           # --- protonation ---
           # HIE is the default of the pipeline itself and CYX a disulfide Cys:
           # they are not "non-standard", they are the alternative states of
           # ff14SB.
           "ph": "pH (asignacion de estados de protonacion)",
           "conteo_prmtop": "estados de protonacion en el prmtop (por "
                            "residuo)",
           "forzados": "estados fijados a mano (--res-state)",
           # The list carries EVERY rename to an AMBER name (the predicted HIE,
           # the CYX of each disulfide) and on top of that the ones set by
           # hand: it overlaps with the row above and the label has to say so.
           "reasignados": "residuos renombrados a estados de AMBER "
                          "(predichos + fijados)",
           # protonate notes down ALL the SG-SG pairs closer than the cutoff;
           # the bridge is only declared to tleap if both ended up CYX
           # (s02_protonate)
           "disulfuros": "pares SG-SG detectados (< corte)",
           # --- dynamics ---
           "motor": "motor de MD", "temperatura_K": "temperatura (K)",
           "dt_fs": "paso de integracion (fs)",
           "hmr": "HMR aplicado (reparto de masa a los hidrogenos)",
           # the value is the flag: with ntc=1 there is no constraint at all
           "shake": "restricciones de enlace (SHAKE, ntc)",
           # it comes from the cut of md.in; heat/eq can have another one (see
           # the stages)
           "cutoff_A": "cutoff de no enlazantes, produccion (A)",
           "termostato": "termostato",
           "gamma_ln_ps-1": "gamma_ln (ps^-1)", "barostato": "barostato",
           "replicas": "numero de replicas",
           "produccion_ns_por_replica": "produccion por replica (ns, de "
                                        "md.in)",
           "semillas": "semillas de la MD (s_r, una por replica: el ig del calentamiento)",
           "ntwx": "ntwx (pasos entre frames, produccion)"},
    "en": {# --- system ---
           "forma_caja": "box shape", "caja_A": "box (a, b, c in A; angles)",
           "buffer_A": "buffer (A)",
           "separacion_minima_imagen_A": "minimum solute-image distance (A)",
           "natom": "NATOM", "aguas": "waters",
           "cationes": "salt cations", "aniones": "salt anions",
           "sal_mM": "salt (mM, actual)", "sal_pedida_mM": "salt (mM, "
           "requested)", "carga_neta": "net charge",
           # --- force fields ---
           "proteina": "protein force field", "agua": "water model",
           "iones": "ion parameters (frcmod)",
           "modelo_iones_metalicos": "metal ion parameters (Li/Merz)",
           "sitios_metalicos": "bonded metal sites (package per site)",
           "ligando": "ligand force field",
           "cargas_ligando": "ligand charge model",
           "cofactor": "cofactor force field (or source family for published "
                       "parameters)",
           "cargas_cofactor": "cofactor charge model",
           # --- protonation ---
           "ph": "pH (protonation-state assignment)",
           "conteo_prmtop": "protonation states in the prmtop (by residue)",
           "forzados": "states set manually (--res-state)",
           "reasignados": "residues renamed to AMBER states "
                          "(predicted + manual)",
           "disulfuros": "SG-SG pairs detected (< cutoff)",
           # --- dynamics ---
           "motor": "MD engine", "temperatura_K": "temperature (K)",
           "dt_fs": "time step (fs)",
           "hmr": "HMR applied (hydrogen mass repartitioning)",
           "shake": "bond constraints (SHAKE, ntc)",
           "cutoff_A": "nonbonded cutoff, production (A)",
           "termostato": "thermostat",
           "gamma_ln_ps-1": "gamma_ln (ps^-1)", "barostato": "barostat",
           "replicas": "number of replicas",
           "produccion_ns_por_replica": "production per replica (ns, from "
                                        "md.in)",
           "semillas": "MD random seeds (s_r, one per replica: the ig of heating)",
           "ntwx": "ntwx (steps between frames, production)"},
}

#: Name of each section, for the list of missing data (which otherwise comes
#: out as `campos_de_fuerza.modelo_iones_metalicos`).
_SECT = {
    "es": {"sistema": "sistema", "campos_de_fuerza": "campos de fuerza",
           "protonacion": "protonacion", "dinamica": "dinamica"},
    "en": {"sistema": "system", "campos_de_fuerza": "force fields",
           "protonacion": "protonation", "dinamica": "dynamics"},
}

#: The type of each stage (`_stage`) in the language of the text. NPT and NVT
#: are not translated; the JSON always keeps the internal vocabulary.
_TYPES = {"en": {"minimizacion": "minimization"}}


def _missing_txt(key: str, lang: str) -> str:
    """A missing datum ('campos_de_fuerza.modelo_iones_metalicos') as a person
    would read it ('force fields: metal ion model (12-6/12-6-4)')."""
    r = _ROT.get(lang, _ROT["en"])
    if key in ("etapas", "versiones"):
        return r["stages"] if key == "etapas" else r["vers"]
    sec, _, k = key.partition(".")
    name = _NAMES.get(lang, _NAMES["en"]).get(k, k.replace("_", " "))
    return f"{_SECT.get(lang, _SECT['en']).get(sec, sec)}: {name}"


def _fmt(v, nr: str, r: dict | None = None) -> str:
    if v is None or v == {} or v == []:
        return nr
    if isinstance(v, bool):
        # before str(): `True` is English even in METHODS.es.md (F228). It goes
        # before the rest because a bool IS an int.
        r = r or _ROT["es"]
        return r["yes"] if v else r["no"]
    if isinstance(v, dict):
        return ", ".join(f"{k} {w}" for k, w in v.items())
    if isinstance(v, list):
        return ", ".join(str(x) for x in v)
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def assembly_markdown(t: dict, lang: str = "es") -> list[str]:
    """The table in Markdown, for METHODS.<lang>.md and for the deposit."""
    r = _ROT.get(lang, _ROT["en"])
    nr = r["nr"]
    L = [f"## {r['title']}", "", f"_{r['note']}_", "",
         f"| {r['item']} | {r['value']} |", "|---|---|"]
    names = _NAMES.get(lang, _NAMES["en"])
    # the three states of a row with no value, as assembly_table classified them:
    # what the row says has to be the same as what the foot says (F225).
    state = {c: r["ninguno"] for c in t.get("ninguno") or []}
    state.update({c: r["na"] for c in t.get("no_aplica") or []})
    for sec in _SECTIONS:
        for k, v in (t.get(sec) or {}).items():
            txt = state.get(f"{sec}.{k}") or _fmt(v, nr, r)
            L.append(f"| {names.get(k, k.replace('_', ' '))} | {txt} |")
    L.append("")

    L += [f"### {r['stages']}", ""]
    types = _TYPES.get(lang, {})
    if t.get("etapas"):
        L += [r["cols"], "|---" * 11 + "|"]
        for e in t["etapas"]:
            baro = ("-" if e["ntp"] in (None, 0)
                    else f"{e['ntp']}/{_fmt(e['barostat'], '-')}")
            L.append(
                f"| {e['archivo']} | {_fmt(types.get(e['tipo'], e['tipo']), nr)} | "
                f"{_fmt(e['pasos'], '-')} | {_fmt(e['dt_ps'], '-')} | "
                f"{_fmt(e['temp0_K'], '-')} | {_fmt(e['ntt'], '-')} | "
                f"{_fmt(e['gamma_ln'], '-')} | {baro} | "
                f"{_fmt(e['cut'], nr)} | {_fmt(e['restraint_wt'], '0')} | "
                f"{e['restraintmask'] or '-'} |")
    else:
        L.append(nr)
    L.append("")

    L += [f"### {r['vers']}", ""]
    v = t.get("versiones") or {}
    if v:
        L += [r["cols_vers"], "|---|---|---|"]
        for k, b in (v.get("binarios") or {}).items():
            L.append(f"| {k} | {_fmt(b.get('version'), nr)} | "
                     f"`{b.get('ruta')}` |")
        L += ["", f"Python {_fmt(v.get('python'), nr)}; molechestra "
              f"{_fmt(v.get('mdprep'), nr)}, digest "
              f"`{(v.get('mdprep_digest') or nr)[:16]}`."]
    else:
        L.append(nr + " (`molechestra env`)")
    L.append("")
    if t.get("faltantes"):
        L += [f"{r['falt']}: "
              + ", ".join(_missing_txt(x, lang) for x in t["faltantes"])
              + ".", ""]
    return L


def write_assembly(dst_dir: Path, work: Path, state: dict,
                    prmtop: Path | None, lang: str = "es",
                    md_name: str | None = None) -> tuple[Path, Path | None]:
    """Writes ASSEMBLY.json (and ASSEMBLY.md if a name is asked for). Returns
    the paths and leaves the table ready to be embedded."""
    t = assembly_table(work, state, prmtop)
    dst_dir = Path(dst_dir)
    j = dst_dir / "ASSEMBLY.json"
    j.write_text(json.dumps(t, indent=2, ensure_ascii=False),
                 encoding="utf-8", newline="\n")
    m = None
    if md_name:
        m = dst_dir / md_name
        m.write_text("\n".join(assembly_markdown(t, lang)), encoding="utf-8",
                     newline="\n")
    return j, m
