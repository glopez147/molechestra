"""state_keys.py

The keys of `state.json` that describe the bonded metal site and the bilayer
were Spanish until 2026-11-25 (F405), and those of the modified-residue plan
and of the table of skipped stages until 2026-12-22 (F854). New runs write
them in English; this module is the ONE table old -> new and the reader that
turns an old state into a current one, so that the stages, `methods` and
anything else that re-reads a state only have to know the English keys.

Same idea as `analysis/legacy_keys.py` for `summary.json` (F281) and
`paths.legacy()` for file names.

It also carries `SPLIT_FLAGS` (F446): the one key whose FLAG was split in two
on 2026-11-27, which is a change of meaning and not of spelling, so it is
migrated AND announced.

Only KEYS are renamed, never values: a value that happens to read like an old
key stays as it is. The translation is idempotent, so loading and saving an old
state migrates it in place without ever translating twice.

What is NOT renamed here, on purpose:

* the keys of the HOST <-> QM WORKER protocol (`espines_bs`, `estabilidad_bs`,
  `ayudas_scf`, `rotaciones`, `segundos`, `metodo`, `grupo`...): they travel in
  `*_res.json` between two processes and in `psi4_mcpb.json`, so renaming them
  is a protocol change, which is its own job (the versioned contract is already
  on the architecture list). Where the state COPIES one of those values, the
  state key is English and the source is read with its own name;
* the keys of the published packages' `site.json` (`cita`, `derivacion`,
  `tipos`, `aminoacidos`): shipped data files, renaming them would invalidate
  the packages already harvested;
* the labels of the assembly table (`assembly.py`), which are a rendered
  report, not state;
* labels and values the user chose.
"""
from __future__ import annotations

#: old (Spanish) key -> current key, anywhere in `state.json`.
KEYS: dict[str, str] = {
    # --- meta.mcpb_sitio: the bonded metal site built with MCPB.py ---------
    "mcpb_sitio": "mcpb_site",
    "especie": "species",
    "unidades": "units",
    "optimizado": "optimised",
    "constantes": "constants",
    "angulo_agua": "water_angle",
    "transferido_de": "transferred_from",
    "ezaff_fuera": "ezaff_out_of_range",
    "hemos_transferidos": "transferred_haems",
    "mulliken_metales": "metal_mulliken",
    # --- the bilayer (`--membrane`) ----------------------------------------
    "membrana": "membrane",
    "membrana_caja": "membrane_box",
    "lipidos": "lipids",
    "residuos_lipidicos": "lipid_residues",
    "caja_packmol": "packmol_box",
    "caja_prmtop": "prmtop_box",
    "carga_no_estandar": "nonstandard_charge",
    "peor_contacto": "worst_contact",
    "pares_bajo_tolerancia": "pairs_below_tolerance",
    "fosforos_por_monocapa": "phosphorus_per_leaflet",
    "separacion_monocapas": "leaflet_separation",
    "asimetrica": "asymmetric",
    # --- F854: the table of stages that did NOT run, and why ---------------
    "etapas_omitidas": "skipped_stages",
}

#: keys renamed ONLY inside a given container, because the word is generic and
#: means other things elsewhere (same idea as legacy_keys.LABEL_CONTAINERS)
NESTED: dict[str, dict[str, str]] = {
    "transferred_from": {"origen": "source", "que": "what"},
    "transferred_haems": {"origen": "source", "a": "to"},
    # F854: the modified-residue plan (`stages.separate.extra` and the
    # `modres.json` the later stages re-read). It goes here and not in KEYS
    # because `unidad` is also the key of a metal-site ligand and `padre`
    # that of a hydrogen in `modres_param`: other dictionaries, not renamed.
    "modified_residues": {"politica": "policy", "padre": "parent",
                          "unidad": "unit", "libreria": "library"},
}

#: destination keys, to recognise a state that is already current
_NEW = frozenset(KEYS.values())

#: F446: `stages.<stage>.args` keys that were renamed because the FLAG behind
#: them was SPLIT IN TWO, not because the word was Spanish.
#:
#: `--exclude-ligand` used to do two unrelated things: choose what `analyze`
#: MEASURES and take a ligand out of the positional restraint mask of
#: `md-inputs`. In the `md-inputs` entry of a state it could only ever mean
#: the second one (that is the only thing the stage did with it), so renaming
#: it to the flag that now owns that job makes a re-entry write the SAME .in
#: files the run was made with.
#:
#: The migration is DESTRUCTIVE (the old key is popped and the next `save()`
#: rewrites the file), so it has to carry BOTH halves of the old meaning or
#: the run loses one of them for good. The measurement half therefore goes to
#: `meta` as well, under `SPLIT_META` (scientific review of 2026-11-28: the
#: first version only renamed the key and warned once, so a warning lost in a
#: `nohup` log was the only surviving record of what that run had excluded).
SPLIT_FLAGS: dict[str, dict[str, str]] = {
    "md-inputs": {"exclude_ligand": "unrestrained_ligand"},
}

#: the OTHER half of each split key: `meta` key it is also copied to, and the
#: flag that reads it back. `analyze` does not persist its own flags, so
#: without this the choice of what is measured had nowhere to live.
SPLIT_META: dict[str, tuple[str, str]] = {
    "exclude_ligand": ("excluded_ligands", "--exclude-ligand"),
}


def split_flags(data) -> list[tuple[str, str, str, object, bool]]:
    """Migrates the keys of `SPLIT_FLAGS` IN PLACE in a loaded `state.json`.

    Returns `[(stage, old key, new key, stored value, other half kept)]`,
    which is what the caller needs to say out loud what happened. The last
    field is NOT decoration: the other half can fail to travel (a value that
    does not parse), and a message claiming nothing was lost right after
    losing it is worse than no message. Idempotent: a state that already has
    the new key loses the old one without changing the value (the new key was
    written by the current code, same rule as `legacy_keys._rename`), and a
    current state returns [].
    """
    moved: list[tuple[str, str, str, object, bool]] = []
    if not isinstance(data, dict):
        return moved
    stages = data.get("stages")
    if not isinstance(stages, dict):
        return moved
    for stage, table in SPLIT_FLAGS.items():
        entry = stages.get(stage)
        args = entry.get("args") if isinstance(entry, dict) else None
        if not isinstance(args, dict):
            continue
        for old, new in table.items():
            if old not in args:
                continue
            value = args.pop(old)
            if new in args:
                continue            # already migrated: the new key wins
            if value is None or value == "None":
                continue            # the flag was not used in that run
            args[new] = value
            moved.append((stage, old, new, value,
                          _keep_other_half(data, old, value)))
    return moved


def _keep_other_half(data: dict, old: str, value) -> bool:
    """Copies the meaning that the renamed key ALSO had into `meta`.

    True when that half is now safe in `meta` (either because it was copied
    here or because the current code had already written it), False when it
    could not travel and the caller has to say so.

    `value` is what `state.stage_args` stored, i.e. a JSON list for a
    repeatable flag (F243). Anything that does not parse as a list of names is
    left alone rather than guessed at: a state nobody can read is not improved
    by inventing its contents.
    """
    import json
    key_flag = SPLIT_META.get(old)
    if not key_flag:
        return False
    meta_key, _flag = key_flag
    meta = data.setdefault("meta", {})
    if not isinstance(meta, dict):
        return False
    if meta.get(meta_key) is not None:
        return True                 # the current code already wrote it
    try:
        names = json.loads(value) if isinstance(value, str) else value
    except ValueError:
        return False
    if isinstance(names, list) and all(isinstance(x, str) for x in names):
        meta[meta_key] = [x.upper() for x in names]
        return True
    return False


def translate(data, _container: str | None = None):
    """An old `state.json` (or any part of one) with its keys in English.

    Recursive and idempotent; values are never touched.
    """
    if isinstance(data, dict):
        inner = NESTED.get(_container or "", {})
        out = {}
        for k, v in data.items():
            if not isinstance(k, str):
                out[k] = translate(v)
                continue
            new = inner.get(k) or KEYS.get(k, k)
            out[new] = translate(v, new)
        return out
    if isinstance(data, list):
        return [translate(v, _container) for v in data]
    return data


def has_old_keys(data, _container: str | None = None) -> bool:
    """Whether anything in `data` still uses a key of the tables (for a log
    line when a state is migrated)."""
    if isinstance(data, dict):
        inner = NESTED.get(_container or "", {})
        for k, v in data.items():
            if isinstance(k, str) and (k in KEYS or k in inner):
                return True
            if has_old_keys(v, KEYS.get(k, k) if isinstance(k, str) else None):
                return True
        return False
    if isinstance(data, list):
        return any(has_old_keys(v, _container) for v in data)
    return False
