"""The identity of a residue, spelled ONE way (F408).

A residue is identified by its chain, its number and its insertion code. The
audit of the `arquitecto-python` skill counted **73 places in 13 files**
building that key by hand (2026-11-26); this module replaced **43 of them in 10
files**, in three different spellings:

    (at.chain, at.resseq, (at.icode or "").strip())      # from an atom
    (d["chain"], d["resseq"], d["icode"])                # from a dict, raw
    (d["chain"], int(d["resseq"]), (d.get("icode") or "").strip())

The first one is harmless: `pdbio.parse_atom` already strips the insertion code
at the door (`pdbio.py:61`), so an atom never carries " " or None. The other two
are not the same key: a dict written with `icode: null`, with `"52 "` or with
`resseq` as a string does NOT match one normalised the other way, and nothing
says so - the residue simply is not found, and a metal site, a bond or a
renamed unit is silently left out.

Those dicts come from JSON on disk (`state.json`, the site files, what MCPB
leaves), i.e. from outside the process, which is exactly where a value can
arrive spelled differently.

`ResKey` is a 3-field tuple, so it compares and prints like the tuples it
replaces. The residue NAME is deliberately not part of it: it is a label, not
an identity (the same residue is CYS before and CYX after, and MCPB renames
it again).
"""

from __future__ import annotations

from typing import NamedTuple


class ResKey(NamedTuple):
    """(chain, resseq, icode) already normalised: the identity of a residue."""

    chain: str
    resseq: int
    icode: str = ""

    @classmethod
    def of(cls, obj) -> "ResKey":
        """The key of whatever names a residue: an atom (`pdbio.Atom` or
        anything with .chain/.resseq/.icode), a dict read from JSON, or a
        tuple/ResKey already built."""
        if isinstance(obj, ResKey):
            return obj
        if isinstance(obj, (tuple, list)):
            if len(obj) > 3:
                # a key of 4 is (chain, resseq, icode, RESNAME): dropping the
                # name here would silently merge two different residues with
                # the same number (scientific review of F408)
                raise TypeError(
                    f"ResKey.of: {tuple(obj)!r} has {len(obj)} elements. A key "
                    "of 4 carries the residue NAME, which is not part of the "
                    "identity: pass its first three, or build the key of 4 as "
                    "(*reskey.of(x), resname).")
            chain, resseq = obj[0], obj[1]
            icode = obj[2] if len(obj) > 2 else ""
        elif isinstance(obj, dict):
            chain, resseq = obj.get("chain"), obj.get("resseq")
            icode = obj.get("icode")
        else:
            chain, resseq = getattr(obj, "chain"), getattr(obj, "resseq")
            icode = getattr(obj, "icode", "")
        return cls.make(chain, resseq, icode)

    @classmethod
    def make(cls, chain, resseq, icode="") -> "ResKey":
        """Normalises the three pieces: the chain without blanks, the number as
        an int (JSON and the console give it as a string) and the insertion
        code without blanks ("" and None are the same thing: no code)."""
        return cls((chain or "").strip(), int(resseq),
                   (icode or "").strip())

    def as_dict(self, **extra) -> dict:
        """{"chain", "resseq", "icode"} plus whatever else is passed, which is
        how a residue travels in the JSON files of the package."""
        return {"chain": self.chain, "resseq": self.resseq,
                "icode": self.icode, **extra}

    def label(self) -> str:
        """"A:52" / "A:52B", the way the residue is named in a message."""
        return f"{self.chain}:{self.resseq}{self.icode}"

    def __str__(self) -> str:
        return self.label()


def of(obj) -> ResKey:
    """Shorthand for `ResKey.of`."""
    return ResKey.of(obj)


def make(chain, resseq, icode="") -> ResKey:
    """Shorthand for `ResKey.make`."""
    return ResKey.make(chain, resseq, icode)


def index(items, key=None) -> dict[ResKey, object]:
    """{ResKey: item} out of an iterable of residues (dicts or atoms).

    `key` extracts what names the residue, if the item is not the residue
    itself. The LAST one wins, like the dict comprehensions it replaces.
    """
    return {ResKey.of(key(x) if key else x): x for x in items}
