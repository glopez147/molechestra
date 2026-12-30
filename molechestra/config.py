"""config.py - optional cofactor/system config file (YAML or TOML).

The file is NOT mandatory (spec §7). It saves repeating a cofactor's flags.
Command-line options ALWAYS take precedence over the file.

Accepts .yaml/.yml (if PyYAML is available) or .toml (tomllib, py>=3.11).
Free, flat structure; the keys match the argparse dests (hyphens ->
underscores). Example:

    cofactor_resname: NDP
    cofactor_prep:    cofactors/nadph.prep
    cofactor_frcmod:  cofactors/nadph.frcmod
    cofactor_map:     cofactors/nadph.map
    resname_lib:      NPH
    center_atom:      C4N
    cof_reactive:     C4N
    ph:               7.4
    salt_mM:          150
"""

from __future__ import annotations

import difflib
import functools
import json
from pathlib import Path


def load_config(path: str | Path) -> dict:
    path = Path(path)
    if not path.exists():
        from .errors import PreflightError
        raise PreflightError(f"--config: file {path} does not exist")
    text = path.read_text(encoding="utf-8")
    suffix = path.suffix.lower()

    if suffix in (".yaml", ".yml"):
        try:
            import yaml  # type: ignore
        except ImportError as e:
            from .errors import PreflightError
            raise PreflightError(
                "--config .yaml requires PyYAML (pip install pyyaml); or use .toml"
            ) from e
        data = yaml.safe_load(text) or {}
    elif suffix == ".toml":
        try:
            import tomllib  # py>=3.11
        except ImportError as e:
            from .errors import PreflightError
            raise PreflightError(
                "--config .toml requires Python >= 3.11 (tomllib)") from e
        data = tomllib.loads(text)
    else:
        from .errors import PreflightError
        raise PreflightError(
            f"--config: unsupported extension '{suffix}' (use .yaml or .toml)")

    if not isinstance(data, dict):
        from .errors import PreflightError
        raise PreflightError("--config: the content must be a key: value mapping")
    # normalise hyphens -> underscores (to match the argparse dests)
    return {k.replace("-", "_"): v for k, v in data.items()}


#: text a yes/no cell or value may carry (pool TSV, --config, state.json)
TRUTHY = {"1", "si", "sí", "yes", "true", "verdadero", "x", "y", "t"}
FALSY = {"0", "no", "false", "falso", "n", "f", ""}
#: parser dests that are not options a file can set
_NOT_OPTIONS = {"help", "version"}


@functools.lru_cache(maxsize=1)
def _cached_actions() -> tuple:
    import argparse

    from .cli import build_parser
    out: dict = {}

    def walk(p):
        for act in p._actions:
            if act.dest and act.dest not in _NOT_OPTIONS:
                out.setdefault(act.dest, act)
            if isinstance(getattr(act, "choices", None), dict):
                for child in act.choices.values():
                    if isinstance(child, argparse.ArgumentParser):
                        walk(child)
    walk(build_parser())
    return tuple(out.items())


def parser_actions() -> dict:
    """{dest: argparse.Action} of every option of every subcommand.

    The parser is the single source of truth for each option's name, type,
    choices and whether it is a list (F374): no separate table."""
    return dict(_cached_actions())


def _flag(act) -> str:
    return "--" + act.dest.replace("_", "-")


def _suggest(word: str, options) -> str:
    """The "did you mean" hint for `word` among `options`, or empty."""
    options = [str(o) for o in options]
    lower = {o.lower(): o for o in options}
    hit = difflib.get_close_matches(str(word).lower(), list(lower), n=1)
    return f" (did you mean '{lower[hit[0]]}'?)" if hit else ""


def _is_list(act) -> bool:
    import argparse
    # F671: a fixed count (nargs=3, --membrane-dims X Y Z) is a list too
    return (isinstance(act, argparse._AppendAction) or act.nargs in ("+", "*")
            or (isinstance(act.nargs, int) and act.nargs > 1))


def coerce(act, raw, *, origin: str):
    """Text (or a YAML/TOML scalar) -> the value argparse would have given.

    F374: the ONE coercer of --config, of the per-protein columns of pool
    and of the state.json inheritance. Before there were three (and --config
    had none: the raw value went in, without type or choices). It applies the
    parser's `type`, checks `choices` and rebuilds lists; a value that does
    not fit aborts with `origin` (where it came from) in the message.
    """
    import argparse

    from .errors import PreflightError
    if raw is None:
        return None
    flag = _flag(act)
    if isinstance(act, argparse._StoreTrueAction):
        if isinstance(raw, bool):
            return raw
        text = str(raw).strip().lower()
        if text in TRUTHY:
            return True
        if text in FALSY:
            return False
        raise PreflightError(
            f"{origin}: '{raw}' is not a yes/no value for {flag} "
            "(use true or false).")
    if _is_list(act):
        items = raw
        if isinstance(raw, str):
            # F243: a repeatable flag is stored in state.json as a JSON list
            if raw[:1] == "[" and raw[-1:] == "]":
                try:
                    items = json.loads(raw)
                except ValueError:
                    items = None
                if not isinstance(items, list):
                    raise PreflightError(
                        f"{origin}: {flag} = {raw!r} looks like a list but "
                        "is not valid JSON (e.g. [\"a\", \"b\"]).")
            else:
                items = [raw]
        elif not isinstance(raw, (list, tuple)):
            items = [raw]
        return [_scalar(act, x, origin, flag) for x in items]
    return _scalar(act, raw, origin, flag)


def _scalar(act, raw, origin: str, flag: str):
    import argparse

    from .errors import PreflightError
    if isinstance(raw, bool):
        raise PreflightError(
            f"{origin}: {flag} got a yes/no value ({raw}), but it takes a "
            "value. YAML reads unquoted off/on/no/yes as booleans: quote it "
            "(e.g. 'off').")
    if isinstance(raw, (int, float)):
        raw = str(raw)
    if not isinstance(raw, str):
        raise PreflightError(
            f"{origin}: {flag} takes a single value, not {raw!r}.")
    value = raw
    if act.type is not None:
        try:
            value = act.type(raw)
        except (TypeError, ValueError, argparse.ArgumentTypeError) as e:
            raise PreflightError(
                f"{origin}: the value '{raw}' is not valid for {flag} "
                f"({e}).") from e
    if act.choices is not None and value not in act.choices:
        raise PreflightError(
            f"{origin}: '{raw}' is not a valid choice for {flag} "
            f"({', '.join(map(str, act.choices))})"
            f"{_suggest(raw, act.choices)}.")
    return value


def merge_config_into_args(args, config: dict, *,
                           origin: str = "--config") -> list:
    """Apply config values ONLY where the user did not pass the flag.

    Convention: argparse sets default=None on the configurable flags; if the
    value is None, it is taken from the config. That way the command line
    always wins. A `store_true` flag defaults to False (argparse cannot tell
    "not passed" from "off"): a `true` in the config switches it on, as a
    True in state.json does.

    F374: a key that is not an option of molechestra aborts (with a suggestion);
    before, `sal_typo: 150` was dropped without a word and the run went on
    with the default. Every value goes through `coerce` (type and choices).
    A key that IS an option of another subcommand (one config shared by
    `all` and `analyze`) is not applied here and is returned, so the caller
    can say so.
    """
    from .errors import PreflightError
    acts = parser_actions()
    unknown = [k for k in config if k not in acts]
    if unknown:
        detail = "\n".join(f"    {k}{_suggest(k, acts)}" for k in unknown)
        raise PreflightError(
            f"{origin}: keys that are not molechestra options:\n{detail}\n"
            "  The keys are the option names with underscores "
            "(--salt-mM -> salt_mM). Nothing was run.")
    values = {k: coerce(acts[k], v, origin=origin) for k, v in config.items()}
    ignored = []
    for key, val in values.items():
        if not hasattr(args, key):
            ignored.append(key)
            continue
        current = getattr(args, key)
        if current is None or (current is False and val is True):
            setattr(args, key, val)
    return ignored
