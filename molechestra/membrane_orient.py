"""Two report-only checks of how the protein sits in the bilayer (F650, F651).

Both run in the `tleap` stage right after packmol-memgen packs, on the packed
PDB, and both only REPORT: they go to the log and to the stage record
(`stages.tleap.extra.orientation_check` of state.json) and never stop a build.

The membrane frame is measured, not assumed: packmol-memgen builds the
bilayer in the xy plane, so the normal is z, and the midplane is taken as the
midpoint between the mean z of the head phosphorus atoms of each leaflet
(the same two bands, split at their largest gap, that `membrane.count_leaflets`
uses). No numeric parameter enters F651; F650's one alarm (below) has its
source in defaults.py.

F651, protein in one leaflet only
---------------------------------
A leaflet is the slab between the midplane and the mean plane of its
phosphorus atoms. The solute (the complex that went into packmol-memgen) is
counted heavy atom by heavy atom in each slab. A protein with atoms in one
slab and none in the other does not cross the membrane as placed; one with
atoms in neither does not even enter it. The criterion is ProPrep's (v1.23.0,
`src/proprep/membrane_prep/packmol_runner.py`, `_LeafletVolumes`: it warns when
packmol-memgen reports zero protein volume in exactly one leaflet), applied to
atoms instead of packmol-memgen's Monte Carlo volume, so that it does not
depend on the wording of that binary's log. For a transmembrane protein the
warning means the orientation failed (ProPrep's case: MEMEMBED left the
6R2Q barrel under the membrane); for a peripheral or monotopic protein it is
expected.

F650, the orientation against OPM
---------------------------------
OPM (Orientations of Proteins in Membranes) holds, for deposited entries, a
placement computed with PPM and curated. When the input is a PDB entry that
OPM has, the placement used here is compared with OPM's: the angle between
the two membrane normals as seen from the protein, whether the protein is the
other way up, and how deep its centre sits along the normal in each. The
procedure follows ProPrep v1.23.0 (`src/proprep/membrane_prep/opm_check.py`):

* OPM's file is the one ProPrep downloads (`OPM_URL`), public and without
  registration; it is kept in the work dir as `opm_<id>.pdb` and reused, and a
  local file can be given instead (`--membrane-opm FILE`) for offline use.
* The prepared complex is renumbered, so it is paired with OPM's file through
  `full.pdb` (the input in author numbering): an atom of the complex that sits
  at exactly the coordinates (to the 3 decimals of a PDB) of an atom of
  `full.pdb` takes that atom's identity (chain, residue number, insertion code,
  atom name), which is then looked up in OPM's file.
* Unlike ProPrep, OPM's file is NOT required to be an exact rigid copy of the
  deposited one: OPM's 1AFO differs from model 1 of the NMR entry by a 1.14 A
  RMSD after the best rigid fit (measured, n = 1), so ProPrep's 0.01 A gate
  would refuse it. The fit RMSD is reported instead.

The angle has an alarm (F650, decision of 2026-12-16): a WARNING when the
normals are more than `OPM_TILT_ALARM_DEG` (5 deg) apart and the paired atoms,
as OPM places them, reach both of OPM's boundary planes. The 5 deg is the bound
OPM's authors give for the SCALAR tilt of a transmembrane protein between
different structures of the same protein (Lomize et al., Nucleic Acids Res.
2012, 40, D370-D376, doi 10.1093/nar/gkr703; the source states no n). It is
applied here to a stricter metric, the angle between the normals, which is
>= |delta tilt| because it adds the azimuthal rotation: the alarm fires
earlier than the source's bound, never later. Worth a look, not a verdict.
Only the paired atoms are seen, so a pairing that covers one domain, or a
short or very tilted TM peptide, can look peripheral; the report says how
many atoms were paired. The same paper gives up to 50 deg for peripheral
proteins, so those get no alarm, and no
published number bounds the depth of the protein centre (the 1 A it gives is
for the hydrophobic thickness), so the depth is only reported. Being the
other way up is categorical and is warned: it only matters when the two sides
differ (an asymmetric bilayer, F526: packmol-memgen puts the FIRST group of
`--membrane` in the LOWER leaflet, -z).
"""

from __future__ import annotations

import logging
import re
import urllib.error
import urllib.request
from pathlib import Path

from . import pdbio
from .defaults import value as _default

LOG = logging.getLogger("molechestra")

#: OPM's oriented coordinates of an entry; the same address ProPrep v1.23.0
#: uses (`opm_check.py`, OPM_URL). Public, no registration.
OPM_URL = "https://opm-assets.storage.googleapis.com/pdb/{pdb_id}.pdb"

#: F650 decision: the bound on the SCALAR tilt of a TM protein, "estimated
#: from the comparison of different structures of the same protein" (Lomize et
#: al., NAR 2012, doi 10.1093/nar/gkr703: "approximately 5 [deg] for the tilt
#: angle"). Registered in defaults.py with the full quotation. The 2006 paper
#: (doi 10.1110/ps.062126106) gave ~2 deg between crystal forms with the
#: original PPM; the 2012 paper describes OPM as positioned by PPM 2.0, so its
#: figure is the one about the reference molechestra compares against (and the
#: larger one, i.e. fewer alarms).
OPM_TILT_ALARM_DEG = _default("opm_tilt_alarm_deg")
OPM_TILT_SOURCE = ("Lomize et al., Nucleic Acids Res. 2012, 40, D370-D376, "
                   "doi 10.1093/nar/gkr703")

#: three non-collinear points fix a rigid frame (the mathematical minimum;
#: ProPrep's MIN_COINCIDENT_ATOMS)
MIN_PAIRED = 3

_PDB_ID = re.compile(r"^[0-9][A-Za-z0-9]{3}$")


class NotComparable(RuntimeError):
    """The placement cannot be compared with OPM's; the message says why."""


# --------------------------------------------------------------------------- #
# geometry                                                                     #
# --------------------------------------------------------------------------- #
def _heavy(a) -> bool:
    el = (a.element or "").upper()
    if el:
        return el not in ("H", "D")
    return not a.name.upper().startswith(("H", "D"))


def _thousandths(x, y, z) -> tuple[int, int, int]:
    return (round(x * 1000), round(y * 1000), round(z * 1000))


def leaflet_planes(packed_pdb: Path, lipid_resnames=None):
    """`(mean z of the lower P band, mean z of the upper P band)`, or None.

    The bands are split at the largest gap of the sorted z values, as in
    `membrane.count_leaflets`."""
    if lipid_resnames is None:
        from .membrane import lipid_residues
        lipid_resnames = lipid_residues()
    zs = sorted(a.z for a in pdbio.iter_atoms(packed_pdb)
                if a.resname.upper() in lipid_resnames
                and ((a.element or "").upper() == "P"
                     or a.name.upper() in ("P", "P31")))
    if len(zs) < 2:
        return None
    gap, cut = max((zs[i + 1] - zs[i], i) for i in range(len(zs) - 1))
    low, up = zs[:cut + 1], zs[cut + 1:]
    return (sum(low) / len(low), sum(up) / len(up))


def solute_pairs(complex_pdb: Path, packed_pdb: Path):
    """`[(atom of complex_tleap, the same atom in the packed PDB)]` for heavy
    atoms. The solute goes first and in the same order in the packed PDB
    (`membrane.check_solute_order`); the atom names are checked too."""
    cplx = list(pdbio.iter_atoms(complex_pdb))
    packed = []
    for a in pdbio.iter_atoms(packed_pdb):
        packed.append(a)
        if len(packed) == len(cplx):
            break
    if len(packed) < len(cplx):
        raise NotComparable(f"{packed_pdb.name} holds fewer atoms than "
                            f"{complex_pdb.name}")
    for i, (a, b) in enumerate(zip(cplx, packed)):
        if a.name != b.name:
            raise NotComparable(
                f"atom {i + 1} is {a.name} in {complex_pdb.name} and {b.name} "
                f"in {packed_pdb.name}: the solute is not in the same order")
    return [(a, b) for a, b in zip(cplx, packed) if _heavy(a)]


def leaflet_occupancy(pairs, planes) -> dict:
    """Solute heavy atoms in each leaflet slab (midplane to P plane)."""
    z_low, z_up = planes
    mid = (z_low + z_up) / 2
    zs = [b.z for _, b in pairs]
    return {
        "upper": sum(mid <= z <= z_up for z in zs),
        "lower": sum(z_low <= z < mid for z in zs),
        "solute_heavy_atoms": len(zs),
        "solute_z_range": [round(min(zs) - mid, 2), round(max(zs) - mid, 2)]
        if zs else None,
        "phosphate_planes": [round(z_low - mid, 2), round(z_up - mid, 2)],
        "midplane_z": round(mid, 3),
    }


def one_leaflet_warning(occ: dict) -> str | None:
    up, low = occ["upper"], occ["lower"]
    if up and low:
        return None
    zr = occ["solute_z_range"]
    where = (f"(solute heavy atoms from z = {zr[0]:+.1f} to {zr[1]:+.1f} A "
             f"around the midplane; phosphate planes at "
             f"{occ['phosphate_planes'][0]:+.1f} and "
             f"{occ['phosphate_planes'][1]:+.1f} A)") if zr else ""
    if not up and not low:
        return ("the oriented solute has atoms in neither leaflet: it does "
                f"not enter the membrane {where}. For a membrane protein the "
                "orientation failed; check it (--membrane-preoriented with "
                "an OPM/PPM structure is the alternative to MEMEMBED).")
    side = "upper" if up else "lower"
    return (f"the oriented solute occupies the {side} leaflet only "
            f"({up or low} heavy atoms there, none in the other): as placed, "
            f"it does not cross the membrane {where}. For a transmembrane "
            "protein the orientation failed (check it; --membrane-preoriented "
            "with an OPM/PPM structure is the alternative to MEMEMBED); for a "
            "peripheral or monotopic protein it is expected. Criterion of "
            "ProPrep v1.23.0 (packmol_runner.py, _LeafletVolumes), on atoms.")


def _kabsch(source, target):
    """Rotation (row vectors: fitted = source @ R + t) and RMSD.

    `geometry.kabsch` TRANSPOSED: this module multiplies a row of coordinates
    on the right (`xyz @ rot + shift`), so what it wants is R.T, and the
    third row of it is our normal (0,0,1) seen in the target's frame.

    `ascontiguousarray` is not cosmetic: `R.T` is a transposed VIEW, and numpy
    dispatches `xyz @ rot` differently for a view, which moves the last bit of
    every coordinate it writes. The matrix is the same either way, but a
    re-run of an oriented system would not reproduce its own output file."""
    import numpy as np

    from .geometry import kabsch as _core
    rot, _sc, _tc, rmsd = _core(source, target)
    return np.ascontiguousarray(rot.T), rmsd


# --------------------------------------------------------------------------- #
# OPM                                                                          #
# --------------------------------------------------------------------------- #
def pdb_id_of(path: Path | None) -> str | None:
    """The PDB ID of a structure file: HEADER cols 63-66 of a .pdb or
    `_entry.id` of an mmCIF. None if there is none."""
    if path is None or not Path(path).is_file():
        return None
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("HEADER"):
                cand = line[62:66].strip()
                return cand.upper() if _PDB_ID.match(cand) else None
            if line.startswith("_entry.id"):
                parts = line.split()
                cand = parts[1].strip("'\"") if len(parts) > 1 else ""
                return cand.upper() if _PDB_ID.match(cand) else None
            if line.startswith(("ATOM", "HETATM", "_atom_site.")):
                return None
    return None


def _default_urlopen(url, timeout=None):
    """The network, unless a test swapped it out (tests/conftest.py blocks
    it: no test goes to OPM)."""
    return urllib.request.urlopen(url, timeout=timeout)


def fetch_opm(pdb_id: str, dest_dir: Path, *, timeout: float = 30,
              urlopen=None) -> Path | None:
    """OPM's file of the entry, downloaded once into `dest_dir`.

    None if OPM has no such entry. Raises OSError (URLError) if OPM could not
    be reached. `urlopen` is injectable for tests."""
    out = Path(dest_dir) / f"opm_{pdb_id.lower()}.pdb"
    if out.is_file() and out.stat().st_size > 0:
        return out
    opener = urlopen or _default_urlopen
    url = OPM_URL.format(pdb_id=pdb_id.lower())
    try:
        with opener(url, timeout=timeout) as resp:
            data = resp.read()
    except urllib.error.HTTPError as e:
        if e.code in (403, 404):
            return None
        raise
    if b"ATOM" not in data:
        return None
    out.write_bytes(data)
    return out


#: F730: OPM writes the topology of some entries as a `REMARK OPM <side> ...`
#: line, where `<side>` is where its N-terminus looks: the same word
#: packmol-memgen's `--n_ter` takes, with the same convention (pymemembed
#: `_get_nterm`, `lib/pymemembed/__init__.py`: "'in' if N-terminus is inside
#: (Z < 0), 'out' if outside (Z > 0)", which it states matches MEMEMBED's C++
#: `get_nterm()`; in OPM's own files the first ATOM is at z < 0 in the `in`
#: entries and at z > 0 in the `out` ones, measured on the six below).
#: Measured on OPM's public files (2026-12-16, 1AFO and 2KS1 plus a scan of
#: 600 entries with seed 42): six entries carry the line, 2KYH, 3FB5 and 3F7Y
#: with `in` and 1AFO, 2KS1 and 3ODU with `out`, and OPM's API agrees with
#: all six (`topology_show_in`). It is rare (4 of the 600 scanned, 0.7 %), so
#: the advice below only exists for the entries that carry it. OPM's topology
#: is that of ONE subunit (its `topology_subunit` field), which is what the
#: advice says. The other fields of the line are not interpreted.
_OPM_NTER = re.compile(r"^REMARK\s+OPM\s+(in|out)\b", re.IGNORECASE)


def opm_nter_side(opm_pdb: Path) -> str | None:
    """`in` | `out` as OPM declares it for the entry, or None if its file
    does not say (most of them do not)."""
    try:
        with open(opm_pdb, encoding="utf-8", errors="replace") as f:
            for line in f:
                m = _OPM_NTER.match(line)
                if m:
                    return m.group(1).lower()
                if line.startswith(("ATOM", "HETATM")):
                    return None
    except OSError:
        return None
    return None


#: F749: OPM's API, the same public backend the OPM web site reads
#: (opm.phar.umich.edu/main.js) and the one F745 took its selection from.
OPM_API_URL = ("https://opm-back.cc.lehigh.edu/opm-backend/"
               "primary_structures?search={pdb_id}")

#: F746: OPM's class id of "Beta-barrel transmembrane" (API `/classtypes`,
#: consulted 2026-12-17: id 2; the same id F745 used for its BB stratum).
OPM_BETA_BARREL_CLASSTYPE = 2


def opm_api_topology(pdb_id: str, dest_dir: Path, *, timeout: float = 30,
                     urlopen=None) -> dict | None:
    """F749: the topology OPM gives for the entry, or None (not in OPM as a
    primary structure, or OPM unreachable: said in the log).

    `topology_show_in` is what OPM's own page turns into its "Topology"
    line: `membrane.topology_in` when true, `topology_out` when false (e.g.
    "cytoplasmic side" / "extracellular side" for a plasma membrane), shown
    as "subunit <topology_subunit> (N terminus <side>)" (OPM front end,
    main.js, read 2026-12-17). The NAR 2012 paper defines that topology as
    the "membrane side associated with protein N-terminus" (Lomize et al.,
    doi 10.1093/nar/gkr703). Against OPM's coordinates: in all 33 F745
    entries with a `topology_subunit`, that subunit's first residue lies at
    z < 0 when the API says in and z > 0 when it says out, the convention
    of packmol-memgen's `--n_ter` (pymemembed `_get_nterm`, F730); and it
    agrees with the `REMARK OPM` line in the six entries that carry one
    (F730). The answer is cached as `opm_<id>_api.json` in `dest_dir`."""
    import json
    pid = pdb_id.lower()
    dest = Path(dest_dir)
    cache = dest / f"opm_{pid}_api.json"
    url = OPM_API_URL.format(pdb_id=pid)
    raw = None
    if cache.is_file() and cache.stat().st_size > 0:
        raw = cache.read_bytes()
    else:
        try:
            with (urlopen or _default_urlopen)(url, timeout=timeout) as resp:
                raw = resp.read()
        except Exception as e:                  # noqa: BLE001 - report only
            LOG.info("tleap: OPM's API could not be reached for %s (%s): "
                     "its topology is not known.", pdb_id,
                     type(e).__name__)
            return None
    try:
        objs = json.loads(raw.decode("utf-8")).get("objects") or []
    except (ValueError, AttributeError, UnicodeDecodeError):
        LOG.info("tleap: OPM's API answered something that is not its JSON "
                 "for %s: its topology is not known.", pdb_id)
        return None
    if not cache.is_file():
        dest.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(raw)
    entry = next((o for o in objs
                  if str(o.get("pdbid", "")).lower() == pid), None)
    if entry is None:
        return None
    show_in = entry.get("topology_show_in")
    return {"side": None if show_in is None else ("in" if show_in else "out"),
            "subunit": str(entry.get("topology_subunit") or "").strip(),
            "classtype_id": entry.get("classtype_id"),
            "membrane": entry.get("membrane_name_cache"),
            "source": url}


def first_chain(pdb: Path) -> str | None:
    """Chain of the first ATOM record: the residue packmol-memgen's
    `--n_ter` and the PPM3 deck put on the chosen side (F730)."""
    try:
        for a in pdbio.iter_atoms(pdb):
            if a.record == "ATOM":
                return (a.chain or "").strip() or None
    except OSError:
        return None
    return None


def opm_half_thickness(opm_pdb: Path) -> float | None:
    """OPM's `1/2 of bilayer thickness` remark (hydrophobic), in A."""
    with open(opm_pdb, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("REMARK") and "bilayer thickness" in line:
                try:
                    return float(line.split(":")[-1])
                except ValueError:
                    return None
            if line.startswith(("ATOM", "HETATM")):
                return None
    return None


def _key(a):
    return (a.chain, a.resseq, a.icode, a.resname, a.name)


def compare_with_opm(pairs, deposited_pdb: Path, opm_pdb: Path, *,
                     z_mid: float) -> dict:
    """Placement in the packed bilayer (frame: z normal, `z_mid` midplane)
    against OPM's (z normal, z = 0 midplane), over the paired heavy atoms."""
    import numpy as np
    by_xyz = {}
    for a in pdbio.iter_atoms(deposited_pdb):
        if _heavy(a):
            by_xyz.setdefault(_thousandths(a.x, a.y, a.z), _key(a))
    opm = {}
    for a in pdbio.iter_atoms(opm_pdb):
        if a.resname != "DUM" and _heavy(a):
            opm.setdefault(_key(a), (a.x, a.y, a.z))
    bridged = placed = 0
    pl, ref = [], []
    for a, b in pairs:
        k = by_xyz.get(_thousandths(a.x, a.y, a.z))
        if k is None:
            continue
        bridged += 1
        if k in opm:
            pl.append((b.x, b.y, b.z - z_mid))
            ref.append(opm[k])
    placed = len(pl)
    if bridged < MIN_PAIRED:
        raise NotComparable(
            f"only {bridged} heavy atoms of the complex are still at their "
            f"coordinates in {Path(deposited_pdb).name} (the structure was "
            "moved or remodelled), so OPM's frame cannot be carried over")
    if placed < MIN_PAIRED:
        raise NotComparable(
            f"only {placed} atoms pair with OPM's file by chain, residue "
            "number, residue name and atom name (another model or "
            "numbering)")
    pl, ref = np.array(pl), np.array(ref)
    half = opm_half_thickness(opm_pdb)
    rot, rmsd = _kabsch(pl, ref)
    # our normal (0,0,1) seen in OPM's frame is the third row of rot
    angle = float(np.degrees(np.arccos(np.clip(rot[2, 2], -1.0, 1.0))))
    flipped = angle > 90.0
    cz = float(pl[:, 2].mean())
    return {
        "tilt_deg": round(180.0 - angle if flipped else angle, 2),
        "flipped": flipped,
        # the raw angle between the normals: near 90 deg "flipped" is not
        # meaningful and this says so
        "normal_angle_deg": round(angle, 2),
        "centre_z": round(-cz if flipped else cz, 2),
        "opm_centre_z": round(float(ref[:, 2].mean()), 2),
        "fit_rmsd": round(rmsd, 3),
        "paired_atoms": placed,
        "bridged_atoms": bridged,
        "solute_heavy_atoms": len(pairs),
        "opm_half_thickness": half,
        # F650: the PAIRED atoms, in OPM's placement, reach both boundary
        # planes of its hydrophobic slab. Only the paired atoms are seen: a
        # pairing that covers one domain, or a short or very tilted TM
        # peptide, can say False for a transmembrane protein
        "paired_span_both_planes": (None if half is None else
                              bool(ref[:, 2].min() <= -half
                                   and ref[:, 2].max() >= half)),
    }


def _resolve_opm(spec, work: Path, deposited_pdb, input_copy, urlopen):
    """`(status, pdb_id, opm_path, note)` from --membrane-opm."""
    if spec is not None and str(spec).lower() == "off":
        return "off", None, None, "--membrane-opm off"
    if spec is not None and Path(spec).is_file():
        return "file", pdb_id_of(deposited_pdb), Path(spec), None
    if spec is not None and str(spec).lower() != "auto":
        if not _PDB_ID.match(str(spec)):
            return ("skipped", None, None,
                    f"--membrane-opm {spec}: neither a file, a PDB ID, "
                    "'auto' nor 'off'")
        pdb_id = str(spec).upper()
    else:
        pdb_id = pdb_id_of(deposited_pdb) or pdb_id_of(input_copy)
        if pdb_id is None:
            return ("skipped", None, None,
                    "the input carries no PDB ID (give one, or an OPM file, "
                    "with --membrane-opm)")
    try:
        path = fetch_opm(pdb_id, work, urlopen=urlopen)
    except Exception as e:                      # noqa: BLE001 - report only
        # OSError/URLError, but also http.client.IncompleteRead (an
        # HTTPException, not an OSError): no download may stop the stage
        return ("unavailable", pdb_id, None,
                f"OPM could not be reached ({type(e).__name__}); give the "
                "file with --membrane-opm FILE to check offline")
    if path is None:
        return "not in OPM", pdb_id, None, f"OPM has no entry {pdb_id}"
    return "downloaded", pdb_id, path, None


def tilt_alarm(res: dict) -> bool | None:
    """F650: True/False for a protein OPM places across the membrane, None
    when the alarm does not apply (peripheral in OPM, or no thickness)."""
    if not res.get("paired_span_both_planes"):
        return None
    return res["tilt_deg"] > OPM_TILT_ALARM_DEG


#: what the 5 deg is and what it is applied to, said the same way everywhere
_TILT_BOUND = (f"~{OPM_TILT_ALARM_DEG:g} deg is the bound Lomize et al. give "
               "for the SCALAR tilt of transmembrane proteins between "
               f"structures of the same protein ({OPM_TILT_SOURCE}; the "
               "source states no n); here it is applied to the angle between "
               "the normals, which is >= |delta tilt| because it adds the "
               "azimuthal rotation, so it warns earlier, never later")


def _tilt_scope(res: dict) -> str:
    paired = (f"{res['paired_atoms']} of {res['solute_heavy_atoms']} solute "
              "heavy atoms paired")
    if res.get("paired_span_both_planes"):
        return (f"Alarm above {OPM_TILT_ALARM_DEG:g} deg ({_TILT_BOUND}); "
                "no threshold on the depth (no published bound for the "
                "centre of the protein).")
    if res.get("paired_span_both_planes") is False:
        return ("No alarm on the angle: the paired atoms do not reach both "
                f"of OPM's boundary planes ({paired}). That is what a "
                "peripheral protein looks like (its tilt in OPM may be "
                f"uncertain by up to 50 deg, {OPM_TILT_SOURCE}), but also a "
                "pairing that covers only one domain (other numbering, "
                "missing chains) or a short or very tilted TM peptide: check "
                "which one it is. No threshold on the depth.")
    return ("No alarm on the angle: OPM's file gives no hydrophobic "
            "thickness, so whether the paired atoms reach both of its "
            f"boundary planes is unknown ({paired}); no threshold on the "
            "depth.")


def _tilt_warning(res: dict, method: str | None = None) -> str | None:
    if not tilt_alarm(res):
        return None
    if method == "ppm3":
        # F790: PPM3 already placed it, so "try PPM3" is no advice. In the
        # e2e of 2026-12-17 (F792) PPM3 on OPM's own coordinates of 2KYH
        # landed 2.2 deg from OPM and on the deposited model 1 (0.73 A away
        # from OPM's file) 9.9 deg; on 1AFO it was 12.8 deg even from OPM's
        # coordinates. No single cause is claimed
        advice = ("It was already oriented with PPM3, so re-running it is "
                  "no remedy. The difference may come from the structure "
                  "given (OPM's file need not hold the deposited model, "
                  "coordinates or residues), from PPM3's dependence on the "
                  "starting orientation, or from OPM's own placement of "
                  "this entry. Look at the placement before trusting it")
    else:
        advice = ("Look at the placement (or try --membrane-orient ppm3, "
                  "the method behind OPM) before trusting it")
    return (f"the membrane normal is {res['tilt_deg']:.1f} deg away from "
            f"OPM's, above the alarm ({_TILT_BOUND}). {advice}; the fit "
            f"RMSD between the two files is {res['fit_rmsd']:.2f} A, and a "
            "large one means OPM holds another model or conformation.")


def _nter_line(opm_side: str | None, nter: str | None, explicit: bool,
               asymmetric: bool, source: str = "REMARK OPM"):
    """F730: `(text, level)` comparing the side that was ASKED for with the
    one OPM declares, or None when there is nothing to say.

    It is about the request, not about the geometry that came out: what the
    structure ended up doing is the comparison with OPM above (tilt, depth,
    the other way up).

    `nter is None` means nobody oriented (the structure came pre-oriented):
    no side was chosen, so there is nothing to compare. A WARNING only when
    the user chose nothing AND the bilayer is asymmetric: the console always
    wins (PROJECT.md §2), and in a symmetric bilayer turning the protein over
    is a 180 deg rotation of the whole box, which is the same system (the
    closed decision of F650 for 'the other way up'). Nothing is changed in
    any case."""
    if nter is None or opm_side is None:
        return None
    if opm_side == nter:
        return (f"the N-terminus was asked for '{nter}' (--membrane-nter) "
                f"and OPM declares '{opm_side}' for this entry: the request "
                "agrees with OPM's topology (whether the structure ended up "
                "that way is the comparison with OPM, separately).",
                logging.INFO)
    said = (f"you asked for --membrane-nter {nter}" if explicit else
            f"this run used the default --membrane-nter {nter} "
            "(packmol-memgen's)")
    if not asymmetric:
        tail = (" This bilayer is symmetric: both leaflets are the same, so "
                "turning the protein over is a 180 deg rotation of the whole "
                "box and the system is the same one (F650 treats 'the other "
                "way up' the same way). Nothing was changed.")
    elif explicit:
        tail = (" This bilayer is asymmetric, so the two leaflets are not "
                "the same: check that each face of the protein faces the "
                "leaflet you meant (F526).")
    else:
        tail = (" This bilayer is asymmetric, so the two leaflets are not "
                "the same (F526). Nothing was changed: re-run with "
                f"--membrane-nter {opm_side} if OPM's topology is the one "
                "you want, or leave it if you know better (the side is "
                "biology: which face of the protein looks at the cytoplasm).")
    return (f"N-terminus asked for on the OTHER side than OPM: {said}, and "
            f"OPM declares '{opm_side}' ({source}, the topology of "
            f"one subunit of the entry).{tail}",
            logging.WARNING if asymmetric and not explicit else logging.INFO)


def _opm_lines(pdb_id, res: dict, asymmetric: bool):
    info = (f"orientation vs OPM {pdb_id or ''}: membrane normal "
            f"{res['tilt_deg']:.1f} deg away from OPM's; protein centre at "
            f"z = {res['centre_z']:+.1f} A here, {res['opm_centre_z']:+.1f} A "
            f"in OPM (difference "
            f"{res['centre_z'] - res['opm_centre_z']:+.1f} A); "
            f"{res['paired_atoms']} of {res['solute_heavy_atoms']} solute "
            f"heavy atoms paired with OPM's file, fit RMSD "
            f"{res['fit_rmsd']:.2f} A (the conformational difference between "
            "the two files: a large one means OPM holds another model or "
            "conformation, and the angle is then less meaningful)"
            + (f"; OPM hydrophobic thickness "
               f"{2 * res['opm_half_thickness']:.1f} A"
               if res["opm_half_thickness"] is not None else "")
            + ". Here z = 0 is the midpoint of the two phosphate planes; in "
            "OPM it is the centre of the hydrophobic slab. "
            + _tilt_scope(res))
    warn, level = None, logging.INFO
    if res["flipped"]:
        level = logging.WARNING if asymmetric else logging.INFO
        warn = ("the protein is the OTHER WAY UP compared with OPM: the face "
                "OPM puts at +z is at -z here. OPM's sides come from the "
                "literature, which no calculation on the structure can know.")
        if asymmetric:
            warn += (" This bilayer is asymmetric: packmol-memgen puts the "
                     "FIRST group of --membrane (before '//') in the LOWER "
                     "leaflet, -z (F526). Check that each face of the protein "
                     "faces the leaflet you meant.")
        else:
            warn += " In a symmetric bilayer both sides are the same."
        if 80.0 <= res["normal_angle_deg"] <= 100.0:
            warn += (f" (The normals are {res['normal_angle_deg']:.0f} deg "
                     "apart, close to perpendicular: which way up is then "
                     "hardly defined.)")
    return info, warn, level


def _nter_compare(opm_path: Path, topo: dict | None, complex_pdb: Path,
                  nter: str | None, explicit: bool, asymmetric: bool) -> dict:
    """F730/F749: the side asked for against OPM's topology; logged, and
    the keys that go to state.json.

    OPM's side comes from its API (`topology_show_in`, F749) or, without it,
    from the `REMARK OPM` line of its file (F730). It is the side of the
    N-terminus of ONE subunit (`topology_subunit`), while `--n_ter` acts on
    the first residue of the structure: if that is another chain, the two
    are not compared (in F745, 7QBA, 7XZ5 and 6WUH have another chain first,
    and in all three its N-terminus is on the OTHER side).

    Decision (F749): OPM's side is never applied, not even when the user
    chose none. The system would then depend on the network and on OPM's
    database at the time of the run (the same command giving two different
    systems, against PROJECT.md §2) and on the chain caveat above. molechestra
    warns; the user re-runs with --membrane-nter."""
    file_side = opm_nter_side(opm_path)
    subunit = None
    if topo and topo.get("side"):
        opm_side, source = topo["side"], "OPM API topology_show_in"
        subunit = topo.get("subunit") or None
    elif file_side:
        opm_side, source = file_side, "REMARK OPM"
    else:
        opm_side, source = None, None
    first = first_chain(complex_pdb)
    other_chain = bool(subunit and first != subunit)
    same = (None if nter is None or opm_side is None or other_chain
            else opm_side == nter)
    info = {"n_ter": nter, "opm_n_ter": opm_side,
            "opm_n_ter_source": source, "opm_topology_subunit": subunit,
            "n_ter_matches_opm": same}
    if topo:
        info["opm_classtype_id"] = topo.get("classtype_id")
        info["opm_api_source"] = topo.get("source")
    if file_side and topo and topo.get("side") and file_side != topo["side"]:
        LOG.warning("tleap: OPM's file says '%s' (REMARK OPM) and its API "
                    "'%s' (topology_show_in) for the N-terminus: they "
                    "disagree; the API's is used.", file_side, topo["side"])
    if other_chain and nter is not None:
        LOG.info("tleap: OPM declares the N-terminus of subunit %s '%s' "
                 "(%s), while --membrane-nter acts on the first residue of "
                 "the structure, chain %s: the two are not compared. "
                 "Whether the protein sits as in OPM is the comparison of "
                 "the whole placement with OPM.", subunit, opm_side, source,
                 first or "(blank)")
        return info
    said = _nter_line(opm_side, nter, explicit, asymmetric,
                      source=source or "REMARK OPM")
    if said:
        LOG.log(said[1], "tleap: %s", said[0])
    return info


def _side_unverified(asymmetric: bool, nter: str | None, why: str) -> None:
    """F749: in an asymmetric bilayer, say that which face of the protein
    looks at which leaflet was NOT checked against anything."""
    if not asymmetric:
        return
    asked = (f"the N-terminus was put '{nter}' (--membrane-nter)"
             if nter is not None else
             "the structure came pre-oriented, so its own file decided")
    LOG.warning(
        "tleap: which side of this ASYMMETRIC bilayer each face of the "
        "protein looks at was NOT verified (%s): %s. packmol-memgen puts the "
        "first group of --membrane (before '//') in the lower leaflet, -z "
        "(F526), and 'in' puts the N-terminus there. Check the topology of "
        "the protein (OPM, UniProt 'Topological domain') and re-run with "
        "--membrane-nter in|out if it is the other one; in molechestra's "
        "benchmark the default 'in' left 12 of 33 transmembrane entries "
        "(those crossing OPM's slab) the other way up (F749).", why, asked)


# --------------------------------------------------------------------------- #
# orchestration (never raises)                                                 #
# --------------------------------------------------------------------------- #
def orientation_report(*, work: Path, complex_pdb: Path, packed_pdb: Path,
                       deposited_pdb: Path | None, input_copy: Path | None,
                       spec, asymmetric: bool, lipid_resnames=None,
                       nter: str | None = None, nter_explicit: bool = False,
                       method: str | None = None, urlopen=None) -> dict:
    """Runs both checks, logs them and returns what goes to state.json.

    `nter` is the side the N-terminus was put on (F730), or None if nobody
    oriented the structure. `method` is the orientation method (F746).

    F749: `opm.side_verified` says whether which face of the protein looks
    at which leaflet was checked against OPM: by the comparison of the whole
    placement (the 'other way up' of F650) or, failing that, by comparing
    the side asked for with OPM's topology. In an asymmetric bilayer an
    unverified side is a WARNING, whatever the reason (no OPM entry, no
    network, --membrane-opm off). OPM's topology never changes what is
    built: the default `--membrane-nter in` stays (see `_nter_compare`)."""
    rep: dict = {"leaflets": {"status": "not checked"},
                 "opm": {"status": "not checked"}}
    pairs = planes = None
    try:
        planes = leaflet_planes(packed_pdb, lipid_resnames)
        pairs = solute_pairs(complex_pdb, packed_pdb)
        if planes is None:
            raise NotComparable("no lipid phosphorus in the packed PDB")
        occ = leaflet_occupancy(pairs, planes)
        msg = one_leaflet_warning(occ)
        rep["leaflets"] = {"status": "one leaflet" if msg else "both",
                           **occ}
        if msg:
            LOG.warning("tleap: %s", msg)
        else:
            LOG.info("tleap: the solute crosses the bilayer midplane (%d "
                     "heavy atoms in the upper leaflet, %d in the lower).",
                     occ["upper"], occ["lower"])
    except Exception as e:                      # noqa: BLE001 - report only
        LOG.warning("tleap: whether the protein crosses the membrane could "
                    "not be checked (%s).", e)
        rep["leaflets"] = {"status": "not checked", "reason": str(e)}

    status, pdb_id, opm_path, note = _resolve_opm(
        spec, Path(work), deposited_pdb, input_copy, urlopen)
    if opm_path is None:
        rep["opm"] = {"status": status, "pdb_id": pdb_id, "reason": note,
                      "side_verified": False}
        level = logging.WARNING if status == "unavailable" else logging.INFO
        LOG.log(level, "tleap: orientation not compared with OPM: %s.", note)
        _side_unverified(asymmetric, nter, note)
        return rep
    # F749: OPM's topology from its API (only for an entry downloaded from
    # OPM: a file given with --membrane-opm FILE is the offline route)
    topo = (opm_api_topology(pdb_id, Path(work), urlopen=urlopen)
            if status == "downloaded" and pdb_id else None)
    # F730/F749: the side of the bilayer the N-terminus was put on, against
    # the one OPM declares. It needs no geometry, so it is said even when
    # the atoms cannot be paired; it never changes anything.
    nter_info = _nter_compare(opm_path, topo, complex_pdb, nter,
                              nter_explicit, asymmetric)
    if (topo and topo.get("classtype_id") == OPM_BETA_BARREL_CLASSTYPE
            and method == "memembed"):
        LOG.warning(
            "tleap: OPM classifies %s as a beta-barrel transmembrane "
            "protein, and it was oriented with MEMEMBED, which molechestra runs "
            "without packmol-memgen's --barrel: in molechestra's benchmark "
            "(F746, n = 8 barrels) that left 6 of 8 more than 70 deg away "
            "from OPM, and PPM3 left all 8 within 3.6 deg. Use "
            "--membrane-orient ppm3 (the default).", pdb_id)
    try:
        if pairs is None or planes is None:
            raise NotComparable("the packed solute or the bilayer could not "
                                "be read")
        if deposited_pdb is None or not Path(deposited_pdb).is_file():
            raise NotComparable("there is no full.pdb to pair atoms through")
        res = compare_with_opm(pairs, deposited_pdb, opm_path,
                               z_mid=sum(planes) / 2)
    except Exception as e:                      # noqa: BLE001 - report only
        verified = nter_info["n_ter_matches_opm"] is not None
        rep["opm"] = {"status": "not comparable", "pdb_id": pdb_id,
                      "opm_file": opm_path.name, "reason": str(e),
                      **nter_info, "side_verified": verified}
        LOG.info("tleap: orientation not compared with OPM: %s.", e)
        if not verified:
            _side_unverified(asymmetric, nter, str(e))
        return rep
    info, warn, level = _opm_lines(pdb_id, res, asymmetric)
    side_ok = (not 80.0 <= res["normal_angle_deg"] <= 100.0
               or nter_info["n_ter_matches_opm"] is not None)
    import hashlib
    rep["opm"] = {"status": "compared", "pdb_id": pdb_id,
                  "opm_file": opm_path.name,
                  "opm_source": (OPM_URL.format(pdb_id=pdb_id.lower())
                                 if status == "downloaded" and pdb_id
                                 else str(opm_path)),
                  "opm_sha256": hashlib.sha256(
                      opm_path.read_bytes()).hexdigest(),
                  **res,
                  **nter_info,
                  # F749: the whole placement was compared with OPM's frame
                  # ('the other way up' above), so the side is verified,
                  # unless the normals are near perpendicular, where which
                  # way up is hardly defined (review R1): then only the
                  # topology comparison verifies it
                  "side_verified": side_ok,
                  "tilt_alarm": tilt_alarm(res),
                  "tilt_alarm_deg": OPM_TILT_ALARM_DEG,
                  "tilt_alarm_source": OPM_TILT_SOURCE}
    LOG.info("tleap: %s", info)
    if warn:
        LOG.log(level, "tleap: %s", warn)
    tw = _tilt_warning(res, method)
    if tw:
        LOG.warning("tleap: %s", tw)
    if not side_ok:
        _side_unverified(asymmetric, nter, "the membrane normals are "
                         f"{res['normal_angle_deg']:.0f} deg apart, so which "
                         "way up the protein is against OPM is hardly "
                         "defined")
    return rep


# --------------------------------------------------------------------------- #
# F652: PPM3 as an orientation method                                          #
# --------------------------------------------------------------------------- #
#: `--membrane-orient` values. PPM3 is the default since F745 (registered
#: with its source in defaults.py); MEMEMBED (packmol-memgen's) stays an option.
ORIENT_METHODS = ("memembed", "ppm3", "preoriented")
ORIENT_DEFAULT = _default("membrane_orient")

#: PPM3's executable in AmberTools 26 (packmol-memgen builds it as `immers`
#: and looks for it in its lib/ppm3 or in $AMBERHOME/bin; main.py).
PPM3_BIN = "immers"

#: The fit between PPM3's output and its input is between two copies of the
#: same atoms, exact up to the 3 decimals of a PDB file: worse means the wrong
#: atoms were paired. ProPrep v1.23.0, membrane_prep/orientation.py,
#: MAX_FIT_RMSD = 0.01 A (with that reasoning).
PPM3_MAX_FIT_RMSD = 0.01

PPM3_DIR = "ppm3_orient"

#: F747: seed molechestra gives pymemembed when it orients with `memembed`
#: (registered with its source in defaults.py), and where it does it.
MEMEMBED_SEED = _default("memembed_seed")
MEMEMBED_DIR = "memembed_orient"
MEMEMBED_JSON = "memembed_run.json"


def orientation_method(a) -> str:
    """`memembed` | `ppm3` | `preoriented` from --membrane-orient and the
    older --membrane-preoriented (kept: it means `preoriented`)."""
    orient = getattr(a, "membrane_orient", None)
    pre = bool(getattr(a, "membrane_preoriented", False))
    if orient is None or orient == "":
        return "preoriented" if pre else ORIENT_DEFAULT
    orient = str(orient).lower()
    if orient not in ORIENT_METHODS:
        from .errors import PreflightError
        raise PreflightError(
            f"[membrane] --membrane-orient {orient}: it is one of "
            f"{', '.join(ORIENT_METHODS)}.")
    if pre and orient != "preoriented":
        # --membrane-preoriented is a store_true that state.json passes on
        # (MEMBRANE_OPTIONS) and the console cannot take back: the explicit
        # method wins, out loud
        LOG.warning(
            "[membrane] --membrane-preoriented together with "
            "--membrane-orient %s: the explicit method wins and the "
            "structure IS oriented (with %s).", orient, orient)
    return orient


def method_notice(orient: str) -> str | None:
    """F747: what has to be said about the method itself, or None.

    MEMEMBED as packmol-memgen runs it (pymemembed, AmberTools 26) draws its
    genetic algorithm from numpy's and numba's global generators and
    packmol-memgen has no option to seed them (its `--random` is PACKMOL's).
    molechestra now runs it itself, seeded (`orient_with_memembed`), so a repeated
    run gives the same orientation; but the result is still ONE draw of a
    stochastic search: measured in F745, the same entry with three seeds
    differs by a median of 5.4 deg and up to 83 deg. PPM3 gave identical
    output on repetition (F745, n = 4), so it gets no notice."""
    if orient != "memembed":
        return None
    return (f"--membrane-orient memembed: molechestra seeds pymemembed's genetic "
            f"algorithm (seed {MEMEMBED_SEED}, one thread; F747), so the same "
            "input and software on the same machine give the same "
            "orientation (between machines not tested: numba compiles for "
            "the local CPU with fastmath), but it is one "
            "draw of a stochastic search: over molechestra's benchmark the largest "
            "difference between three seeds had a median of 5.4 deg and "
            "reached 83 deg (F745, n = 33). The default, "
            f"{ORIENT_DEFAULT}, is deterministic.")


def check_ppm3_available(a) -> None:
    """F760: when PPM3 is the method (the default since F745), its binary
    has to be there BEFORE anything is packed; only `immers` itself is
    looked for here (the residue library is checked when it runs)."""
    if not getattr(a, "membrane", None):
        return
    if orientation_method(a) != "ppm3":
        return
    if ppm3_binary() is None:
        from .errors import PreflightError
        how = ("" if getattr(a, "membrane_orient", None)
               else ", the default")
        raise PreflightError(
            f"[membrane] the membrane orientation is PPM3 (--membrane-orient "
            f"ppm3{how}), but PPM3 ({PPM3_BIN}) is not on the PATH nor in "
            "$AMBERHOME/bin or $CONDA_PREFIX/bin. AmberTools 26 "
            "(ambertools-dac) installs it next to packmol-memgen; "
            "--membrane-orient memembed uses packmol-memgen's own method "
            "instead.")


# --------------------------------------------------------------------------- #
# F730: which side of the bilayer the N-terminus goes to                       #
# --------------------------------------------------------------------------- #
#: packmol-memgen's `--n_ter` values (AmberTools 26 main.py, embedopt): `in`
#: puts the N-terminus "down" (-z), `out` up. The same word is handed to
#: whichever orienting program packmol-memgen runs (pymemembed by default in
#: AmberTools 26, the C++ MEMEMBED with --classic_memembed) and written into
#: the PPM3 deck, so molechestra keeps it.
NTER_SIDES = ("in", "out")

#: packmol-memgen's own default, registered with its source in defaults.py
NTER_DEFAULT = _default("membrane_nter")


def nter_side(a) -> str:
    """`in` | `out` from --membrane-nter, or the registered default.

    It validates here and not only in argparse because the value can also
    arrive from `state.json` or `--config` (F671)."""
    v = getattr(a, "membrane_nter", None)
    if v is None or v == "":
        return NTER_DEFAULT
    v = str(v).lower()
    if v not in NTER_SIDES:
        from .errors import PreflightError
        raise PreflightError(
            f"[membrane] --membrane-nter {v}: it is one of "
            f"{', '.join(NTER_SIDES)}.")
    return v


def nter_explicit(a) -> bool:
    """Did the user (or an inherited run) ask for a side, or is this the
    default? Only an explicit choice silences the advice against OPM."""
    return bool(getattr(a, "membrane_nter", None))


def ppm3_binary() -> str | None:
    import os
    import shutil
    found = shutil.which(PPM3_BIN)
    if found:
        return found
    for var in ("AMBERHOME", "CONDA_PREFIX"):
        root = os.environ.get(var)
        if root and (Path(root) / "bin" / PPM3_BIN).is_file():
            return str(Path(root) / "bin" / PPM3_BIN)
    return None


def ppm3_residue_library() -> Path | None:
    """`packmol_memgen/lib/ppm3/res.lib`, which PPM3 reads from its cwd."""
    from .membrane import _memgen_main_file
    main = _memgen_main_file()
    if main is None:
        return None
    lib = main.parent / "lib" / "ppm3" / "res.lib"
    return lib if lib.is_file() else None


#: F793: AMBER protonation states (s02_protonate.VALID_STATES) -> the parent
#: residue the orienters know (F910: pymemembed too, whose
#: packmol_memgen/lib/pymemembed/pdb.py RESIDUE_MAP has only the 20 canonical
#: names and skips any other residue). For PPM3: the residue its library knows. That library (packmol_memgen/lib/ppm3/res.lib,
#: AmberTools 26) has `RES HIS`, `CYS`, `ASP`, `GLU`, `LYS` and none of these
#: names; it ionises ASP, GLU, LYS and ARG itself (its PKA lines; HIS and CYS
#: have none, so they are neutral in its model). With an AMBER name PPM3
#: reads the residue as unknown (gaps in the TM secondary structure, other TM
#: segments; F792). Only the orienter's input is renamed, never the system.
PARENT_RESNAME: dict[str, str] = {
    "HID": "HIS", "HIE": "HIS", "HIP": "HIS",
    "CYX": "CYS", "CYM": "CYS",
    "ASH": "ASP", "GLH": "GLU", "LYN": "LYS",
}


def _zaff_parents() -> dict[str, str]:
    """The ZAFF units a bonded Zn site renames its ligands to (CY1, HE1,
    HD1, AP1, ...; metalsites.ZAFF_CENTRES / ZAFF_WATER_CENTRES) -> the
    parent residue, by the ligand class metalsites gives them (C = Cys,
    HE/HD = His, D = Asp; W, the water, is not a residue of the chain).
    MCPB units are named at run time and are not covered: they are logged as
    residues outside PPM3's library."""
    from .metalsites import ZAFF_CENTRES, ZAFF_WATER_CENTRES
    parent = {"C": "CYS", "HE": "HIS", "HD": "HIS", "D": "ASP"}
    out = {}
    for _, _, units in [*ZAFF_CENTRES.values(), *ZAFF_WATER_CENTRES.values()]:
        for cls, names in units.items():
            if cls in parent:
                out.update({n: parent[cls] for n in names})
    return out


PARENT_RESNAME.update(_zaff_parents())
PPM3_RESNAME = PARENT_RESNAME          # F793 name, kept for its tests


def ppm3_library_residues(lib: Path) -> set[str]:
    """The residue names of a PPM3 `res.lib` (its `RES XXX` lines)."""
    out = set()
    for line in Path(lib).read_text(encoding="utf-8",
                                    errors="replace").splitlines():
        f = line.split()
        if len(f) >= 2 and f[0] == "RES":
            out.add(f[1])
    return out


def write_parent_resname_input(complex_pdb: Path, dest: Path) -> dict:
    """`complex_pdb` with the parent residue names (PARENT_RESNAME) in place
    of the AMBER ones; everything else byte for byte. Returns how many
    residues of each AMBER name were renamed. The input of both orienters,
    PPM3 (F793) and pymemembed (F910)."""
    renamed: dict[str, set] = {}
    with open(complex_pdb, encoding="utf-8", errors="replace") as f, \
            open(dest, "w", encoding="utf-8", newline="\n") as g:
        for line in f:
            if line.startswith(("ATOM", "HETATM")):
                name = line[17:20]
                if name in PARENT_RESNAME:
                    renamed.setdefault(name, set()).add(line[21:27])
                    line = line[:17] + PARENT_RESNAME[name] + line[20:]
            g.write(line)
    return {k: len(v) for k, v in sorted(renamed.items())}


write_ppm3_input = write_parent_resname_input   # F793 name

#: F910: pymemembed's RESIDUE_MAP (AmberTools 26,
#: packmol_memgen/lib/pymemembed/pdb.py): the only residues it puts in its
#: potential (CA of Gly, CB of the rest); any other ATOM residue is skipped.
MEMEMBED_RESIDUES = frozenset((
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"))


def ppm3_deck(pdb: Path, *, input_name: str, n_ter: str = NTER_DEFAULT) -> str:
    """PPM3's input, as packmol-memgen writes it for one planar bilayer
    (AmberTools 26 main.py `ppm3_align`; the same deck as ProPrep): 2, no
    heteroatoms, the file, 1 bilayer, blank, planar, the N-terminus side
    (`--membrane-nter`, F730; packmol-memgen's default is `in`), the protein
    chains."""
    chains = sorted({a.chain for a in pdbio.iter_atoms(pdb)
                     if a.record == "ATOM" and a.chain})
    return (f"2\nno\n{input_name}\n1\n    \nplanar\n{n_ter}\n"
            + ",".join(chains) + "\n")


def _run_ppm3(workdir: Path, inp: Path) -> None:
    """Default runner: a persisted script (shell.run_script), cwd=workdir."""
    from .errors import PreflightError
    from .shell import run_script
    exe = ppm3_binary()
    if exe is None:
        raise PreflightError(
            f"[membrane] --membrane-orient ppm3: PPM3 ({PPM3_BIN}) is not on "
            "the PATH nor in $AMBERHOME/bin. AmberTools 26 (ambertools-dac) "
            "installs it next to packmol-memgen.")
    import shlex
    run_script(f"cd {shlex.quote(str(workdir.resolve()))}\n"
               f"{shlex.quote(exe)} < ppm.inp > ppm3.log",
               stage="tleap", work=workdir.parent, name="membrane_ppm3",
               amber=True, tag="ppm3")


def _heavy_by_identity(pdb: Path) -> dict:
    out = {}
    for a in pdbio.iter_atoms(pdb):
        if a.resname == "DUM" or not _heavy(a):
            continue
        out.setdefault(_key(a), (a.x, a.y, a.z))
    return out


def ppm3_summary(log: Path) -> str | None:
    """PPM3's own result line (transfer energy, thickness, tilt)."""
    try:
        lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    for line in reversed(lines):
        if "emin=" in line and "thickn=" in line:
            return " ".join(line.split())
    return None


def orient_with_ppm3(complex_pdb: Path, work: Path, *,
                     n_ter: str = NTER_DEFAULT, runner=None):
    """Writes `<complex>_ppm3.pdb`: ALL of the complex, moved into the
    membrane frame PPM3 finds. Returns `(path, info)`.

    Only coordinates are taken from PPM3: its output keeps the residues of
    its own library and no hydrogens (ProPrep v1.22 CHANGELOG: 24,057 atoms of
    6R2Q became 10,769), so packing it would drop the ligand and the
    cofactor. The rigid move that carries the shared heavy atoms (by chain,
    residue number, insertion code, residue name and atom name; both sides
    in the library names of `ppm3in.pdb`, F793) onto PPM3's output is
    applied to every atom, as ProPrep v1.22+ does (orientation.py)."""
    from .errors import PreflightError
    import shutil
    sub = Path(work) / PPM3_DIR
    sub.mkdir(parents=True, exist_ok=True)
    for old in ("ppm3in.pdb", "ppm3inout.pdb", "ppm3.log", "ppm.inp",
                "res.lib"):
        (sub / old).unlink(missing_ok=True)
    inp = sub / "ppm3in.pdb"
    # F793: PPM3 gets the names of its own library, not the AMBER states
    renamed = write_parent_resname_input(complex_pdb, inp)
    (sub / "ppm.inp").write_text(ppm3_deck(complex_pdb,
                                           input_name=inp.name,
                                           n_ter=n_ter),
                                 encoding="utf-8")
    lib = ppm3_residue_library()
    unknown = None
    if lib is not None:
        shutil.copyfile(lib, sub / "res.lib")
        known = ppm3_library_residues(lib)
        unknown = sorted({a.resname for a in pdbio.iter_atoms(inp)
                          if a.record == "ATOM" and a.resname not in known})
        if unknown:
            LOG.info("tleap: residues not in PPM3's residue library (PPM3 "
                     "does not use them to place the protein): %s.",
                     ", ".join(unknown))
    elif runner is None:
        raise PreflightError(
            "[membrane] --membrane-orient ppm3: PPM3's residue library "
            "(packmol_memgen/lib/ppm3/res.lib) was not found.")
    (runner or _run_ppm3)(sub, inp)

    out = sub / "ppm3inout.pdb"
    log = sub / "ppm3.log"
    dest = Path(complex_pdb).with_name(Path(complex_pdb).stem + "_ppm3.pdb")
    moved, n_shared, rmsd = _carry_rigid_move(
        complex_pdb, inp, out, dest, program="PPM3", log=log)
    info = {"atoms_moved": moved, "atoms_matched": n_shared,
            "fit_rmsd": round(rmsd, 4), "ppm3_result": ppm3_summary(log),
            "n_ter": n_ter, "ppm3_renamed": renamed,
            "ppm3_unknown_residues": unknown}
    LOG.info("tleap: oriented with PPM3 (%s): %d atoms moved by the rigid "
             "fit of %d shared heavy atoms (RMSD %.4f A).",
             info["ppm3_result"] or "no result line in its log", moved,
             n_shared, rmsd)
    return dest, info


def _carry_rigid_move(complex_pdb: Path, inp: Path, out: Path, dest: Path,
                      *, program: str, log: Path) -> tuple[int, int, float]:
    """Applies to EVERY atom of `complex_pdb` the rigid move that carries the
    heavy atoms of `inp` onto the same atoms in `out` (the orienting
    program's output), and writes `dest`. Returns (atoms moved, atoms
    matched, fit RMSD). The records, names and columns past the coordinates
    are the complex's own; only x, y, z change.

    The fit is between two copies of the same atoms, exact up to the 3
    decimals of a PDB file: worse means the wrong atoms were paired or the
    program moved them non-rigidly (`PPM3_MAX_FIT_RMSD`, ProPrep v1.23.0)."""
    import numpy as np

    from .errors import PreflightError
    if not out.is_file() or out.stat().st_size == 0:
        raise PreflightError(
            f"[membrane] {program} wrote no oriented structure; its log is "
            f"{log}.")
    before, after = _heavy_by_identity(inp), _heavy_by_identity(out)
    shared = sorted(set(before) & set(after))
    if len(shared) < MIN_PAIRED:
        raise PreflightError(
            f"[membrane] only {len(shared)} atoms of the complex are found "
            f"again in {program}'s output ({out}); the orientation cannot be "
            "carried over. Its log is " + str(log) + ".")
    src = np.array([before[k] for k in shared])
    dst = np.array([after[k] for k in shared])
    rot, rmsd = _kabsch(src, dst)
    if rmsd > PPM3_MAX_FIT_RMSD:
        raise PreflightError(
            f"[membrane] {program}'s output is not a rigid copy of the "
            f"complex: {len(shared)} shared heavy atoms fit with an RMSD of "
            f"{rmsd:.3f} A (limit {PPM3_MAX_FIT_RMSD} A, ProPrep v1.23.0). "
            "The orientation was not applied.")
    shift = dst.mean(axis=0) - src.mean(axis=0) @ rot

    moved = 0
    with open(complex_pdb, encoding="utf-8", errors="replace") as f, \
            open(dest, "w", encoding="utf-8", newline="\n") as g:
        for line in f:
            if line.startswith(("ATOM", "HETATM")):
                p = np.array([float(line[30:38]), float(line[38:46]),
                              float(line[46:54])]) @ rot + shift
                line = (f"{line[:30]}{p[0]:8.3f}{p[1]:8.3f}{p[2]:8.3f}"
                        f"{line[54:]}")
                moved += 1
            g.write(line)
    return moved, len(shared), float(rmsd)


# --------------------------------------------------------------------------- #
# F747: MEMEMBED (pymemembed) run by molechestra, seeded                            #
# --------------------------------------------------------------------------- #
def memembed_python() -> str:
    """The Python of packmol-memgen (its shebang), which can import
    pymemembed; `memembed_worker.py` runs with it."""
    from .shell import python_of
    from .membrane import BIN
    return python_of(BIN)


def _run_memembed(workdir: Path, inp: Path, *, n_ter: str, seed: int) -> None:
    """Default runner: a persisted script (shell.run_script) that runs
    `memembed_worker.py` in packmol-memgen's interpreter, cwd=workdir."""
    import shlex

    from . import shell
    worker = Path(__file__).with_name("memembed_worker.py")
    shell.run_script(
        f"cd {shlex.quote(str(Path(workdir).resolve()))}\n"
        f"{shlex.quote(memembed_python())} -I {shlex.quote(str(worker))} "
        f"--pdb {shlex.quote(inp.name)} --n-ter {shlex.quote(n_ter)} "
        f"--seed {int(seed)} --json {MEMEMBED_JSON} > memembed_worker.log 2>&1",
        stage="tleap", work=Path(workdir).parent, name="membrane_memembed",
        amber=True, tag="memembed")


def orient_with_memembed(complex_pdb: Path, work: Path, *,
                         n_ter: str = NTER_DEFAULT,
                         seed: int = MEMEMBED_SEED, runner=None):
    """F747: writes `<complex>_memembed.pdb`, ALL of the complex moved into
    the membrane frame pymemembed finds with its genetic algorithm SEEDED.
    Returns `(path, info)`; packmol-memgen then gets it as pre-oriented.

    packmol-memgen 2026.3.25 runs the same call (`pymemembed_align` with
    `--keepligs`, `--mem_opt 3`, no `--barrel`, `--cpus 1`) but cannot seed
    it, so two identical runs gave different orientations and, with
    `--membrane-ratio`, different lipids per leaflet (F811). The worker seeds
    numpy's and numba's generators and keeps one thread (see
    `memembed_worker.py`). As with PPM3 only the rigid move is taken from the
    output (pdbremix rewrites the records and drops the element column) and
    applied to every atom of the complex."""
    import json

    from .errors import PreflightError
    sub = Path(work) / MEMEMBED_DIR
    sub.mkdir(parents=True, exist_ok=True)
    for old in sub.iterdir():
        if old.is_file():
            old.unlink()
    inp = sub / "memembedin.pdb"
    # F910: pymemembed keeps only the 20 canonical names in its potential;
    # the AMBER states get their parent name, as PPM3's input does (F793)
    renamed = write_parent_resname_input(complex_pdb, inp)
    unknown = sorted({a.resname for a in pdbio.iter_atoms(inp)
                      if a.record == "ATOM"
                      and a.resname not in MEMEMBED_RESIDUES})
    if renamed:
        LOG.info("tleap: residues renamed to their parent for pymemembed "
                 "only (the system keeps them): %s.",
                 ", ".join(f"{k} x{v}" for k, v in renamed.items()))
    if unknown:
        LOG.info("tleap: residues not in pymemembed's residue map (it does "
                 "not use them to place the protein): %s.",
                 ", ".join(unknown))
    (runner or _run_memembed)(sub, inp, n_ter=n_ter, seed=seed)

    stem = inp.stem + n_ter                    # pymemembed: pdb[:-4] + n_ter
    out = sub / f"{stem}_EMBED_ligs.pdb"
    log = sub / f"{stem}_memembed.log"
    dest = Path(complex_pdb).with_name(Path(complex_pdb).stem
                                       + "_memembed.pdb")
    moved, n_shared, rmsd = _carry_rigid_move(
        complex_pdb, inp, out, dest, program="pymemembed", log=log)
    try:
        run = json.loads((sub / MEMEMBED_JSON).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise PreflightError(
            f"[membrane] pymemembed oriented the complex but the worker left "
            f"no record of the seed ({sub / MEMEMBED_JSON}: {e}); the "
            "orientation is not used without it.") from None
    if run.get("seed") != seed:
        raise PreflightError(
            f"[membrane] the worker recorded seed {run.get('seed')} and "
            f"molechestra asked for {seed}.")
    info = {"seed": seed, "threads": run.get("threads"),
            "energy": run.get("energy"), "n_ter": n_ter,
            "packmol_memgen": run.get("packmol_memgen"),
            "numpy": run.get("numpy"), "numba": run.get("numba"),
            "atoms_moved": moved, "atoms_matched": n_shared,
            "fit_rmsd": round(rmsd, 4), "memembed_renamed": renamed,
            "memembed_unknown_residues": unknown}
    LOG.info("tleap: oriented with pymemembed, seed %d, one thread (energy "
             "%s): %d atoms moved by the rigid fit of %d shared heavy atoms "
             "(RMSD %.4f A).", seed, info["energy"], moved, n_shared, rmsd)
    return dest, info
