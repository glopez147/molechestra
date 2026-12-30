#!/usr/bin/env python3
"""Selects a subset of the Astex Diverse Set for redocking against the crystal.

Explicit criteria (the constants and checks below; README.md lists them).
Downloads the mmCIFs from RCSB and the CCD data, applies the filters and writes
screening.csv (one row per entry, with the reason when it is left out).

It invents no number: resolution and SMILES come from RCSB/CCD, the list of
85 Astex Diverse Set entries comes from the file astex85.txt.
"""
from __future__ import annotations

import csv
import json
import sys
import time
import urllib.request
from pathlib import Path

import gemmi

HERE = Path(__file__).resolve().parent
CIF = HERE / "cif"
CIF.mkdir(exist_ok=True)

# metals (includes metalloids used as structural ions)
METALS = {
    "LI", "BE", "NA", "MG", "AL", "K", "CA", "SC", "TI", "V", "CR", "MN", "FE",
    "CO", "NI", "CU", "ZN", "GA", "RB", "SR", "Y", "ZR", "NB", "MO", "TC",
    "RU", "RH", "PD", "AG", "CD", "IN", "SN", "CS", "BA", "LA", "CE", "PR",
    "ND", "SM", "EU", "GD", "TB", "DY", "HO", "ER", "TM", "YB", "LU", "HF",
    "TA", "W", "RE", "OS", "IR", "PT", "AU", "HG", "TL", "PB", "BI", "U",
}

# CCD cofactors / prosthetic groups that disqualify the entry
COFACTORS = {
    "NAD", "NAI", "NAP", "NDP", "NAX", "FAD", "FDA", "FMN", "FMA", "SAM",
    "SAH", "COA", "ACO", "ATP", "ADP", "AMP", "GTP", "GDP", "GNP", "ANP",
    "ACP", "HEM", "HEC", "HEB", "HAS", "DHE", "PLP", "PMP", "TPP", "TDP",
    "BTN", "B12", "COB", "MQ7", "UQ1", "PQQ", "F43", "MDO", "H4B", "BH4",
    "THF", "5GP", "GSH", "GDU", "UDP", "UTP", "CTP", "TTP", "SF4", "FES",
    "F3S", "CLF", "MOS", "MO7",
}

# solvents/cryoprotectants/additives that do NOT disqualify
IGNORABLE = {
    "HOH", "DOD", "GOL", "EDO", "PEG", "PG4", "PGE", "1PE", "2PE", "SO4",
    "PO4", "NO3", "CL", "BR", "IOD", "F", "ACT", "ACY", "DMS", "MES", "TRS",
    "EPE", "IMD", "FMT", "MPD", "BME", "CIT", "FLC", "TLA", "MLI", "MRD",
    "NH4", "AZI", "CO3", "SCN", "BCT", "OXL", "SIN", "ETX", "P6G", "12P",
    "15P", "PE4", "PE5", "XPE", "7PE", "DIO", "DOX", "BU3", "IPA", "EOH",
    "MOH", "ACE", "NH2", "NME", "UNX", "UNL",
}

RES_MAX = 2.5            # A, maximum resolution
D_METAL = 8.0            # A, radius of the "site" in which metals are searched for
HEAVY_MAX = 50           # maximum heavy atoms of the ligand
HEAVY_MIN = 10           # minimum heavy atoms


def _get(url: str, binary: bool = False):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read() if binary else r.read().decode()
        except Exception as e:  # noqa: BLE001
            if attempt == 3:
                raise
            print(f"  retry {attempt + 1} of {url}: {e}", file=sys.stderr)
            time.sleep(3 * (attempt + 1))


def entry_json(pdb: str) -> dict:
    f = CIF / f"{pdb}_entry.json"
    if not f.exists():
        f.write_text(_get(f"https://data.rcsb.org/rest/v1/core/entry/{pdb}"))
    return json.loads(f.read_text())


def comp_json(lig: str) -> dict:
    f = CIF / f"ccd_{lig}.json"
    if not f.exists():
        f.write_text(_get(f"https://data.rcsb.org/rest/v1/core/chemcomp/{lig}"))
    return json.loads(f.read_text())


def mmcif(pdb: str) -> Path:
    f = CIF / f"{pdb}.cif"
    if not f.exists():
        f.write_bytes(_get(f"https://files.rcsb.org/download/{pdb}.cif",
                           binary=True))
    return f


def ccd_smiles(cj: dict) -> tuple[str | None, str | None]:
    """Isomeric CCD SMILES: OpenEye OEToolkits is preferred, then CACTVS."""
    best = {}
    for d in cj.get("pdbx_chem_comp_descriptor", []) or []:
        if d.get("type", "").upper() != "SMILES_CANONICAL":
            continue
        best[d.get("program", "")] = d.get("descriptor")
    for prog in ("OpenEye OEToolkits", "CACTVS", "ACDLabs"):
        for k, v in best.items():
            if k.startswith(prog):
                return v, k
    if best:
        k = sorted(best)[0]
        return best[k], k
    return None, None


def _stereo_vs_crystal(m_smiles, atoms, lig: str) -> str | None:
    """F144: /b,/t,/m layers of the InChI of the SMILES against those of the
    crystal ligand (stereo from the coordinates). None if they match. Having no
    unassigned stereocentre is not enough: the CCD SMILES of 1GPK assigns
    everything and is the enantiomer."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from molechestra.redock import stereo_differs
    lines = []
    for i, a in enumerate(atoms, 1):
        nm = f" {a.name:<3}" if len(a.name) < 4 else a.name
        lines.append(
            f"HETATM{i:5d} {nm} {lig:>3} A   1    "
            f"{a.pos.x:8.3f}{a.pos.y:8.3f}{a.pos.z:8.3f}  1.00  0.00"
            f"          {a.element.name.upper():>2}")
    raw = Chem.MolFromPDBBlock("\n".join(lines) + "\nEND\n",
                               removeHs=True, sanitize=False)
    template = Chem.RemoveAllHs(m_smiles)
    try:
        ref = AllChem.AssignBondOrdersFromTemplate(template, raw)
    except Exception as e:  # noqa: BLE001
        return f"could not compare: {e}"
    return stereo_differs(template, ref)


def analyse(pdb: str, lig: str) -> dict:
    out = {"pdb": pdb, "lig": lig, "motivos": []}
    ej = entry_json(pdb)
    method = ";".join((x.get("method") or "") for x in ej.get("exptl", []))
    res = (ej.get("rcsb_entry_info", {}) or {}).get("resolution_combined") or []
    out["metodo"] = method
    out["resolucion"] = res[0] if res else None
    if not res or res[0] > RES_MAX:
        out["motivos"].append(f"resolution {res[0] if res else '?'} > {RES_MAX}")

    cj = comp_json(lig)
    ci = cj.get("chem_comp", {}) or {}
    out["formula"] = ci.get("formula")
    out["nombre"] = (ci.get("name") or "")[:60]
    smi, prog = ccd_smiles(cj)
    out["smiles_ccd"] = smi
    out["smiles_prog"] = prog
    if not smi:
        out["motivos"].append("no canonical SMILES in the CCD")

    st = gemmi.read_structure(str(mmcif(pdb)))
    st.setup_entities()
    model = st[0]

    # copies of the ligand and their heavy atoms
    copies = []
    for ch in model:
        for r in ch:
            if r.name == lig:
                heavy = [a for a in r if a.element.name != "H"
                         and a.element.name != "D"]
                copies.append((ch.name, str(r.seqid.num), heavy))
    out["n_copias"] = len(copies)
    if len(copies) != 1:
        out["motivos"].append(f"{len(copies)} copies of the ligand (1 is needed)")

    # heteros present in the entry
    het = set()
    entry_metals = set()
    for ch in model:
        for r in ch:
            if r.het_flag != "H" or r.name == "HOH":
                continue
            het.add(r.name)
            for a in r:
                if a.element.name.upper() in METALS:
                    entry_metals.add(a.element.name)
    out["het"] = ",".join(sorted(het - {lig}))
    out["metales_entrada"] = ",".join(sorted(entry_metals))
    cof = sorted((het - {lig}) & COFACTORS)
    out["cofactores"] = ",".join(cof)
    if cof:
        out["motivos"].append(f"cofactor in the entry: {','.join(cof)}")
    others = sorted(het - {lig} - IGNORABLE - set(cof))
    out["het_no_estandar"] = ",".join(others)

    # metals within D_METAL of the ligand
    near = set()
    if copies:
        pos = [a.pos for a in copies[0][2]]
        for ch in model:
            for r in ch:
                for a in r:
                    if a.element.name.upper() not in METALS:
                        continue
                    if any(a.pos.dist(p) <= D_METAL for p in pos):
                        near.add(a.element.name)
    out["metales_sitio"] = ",".join(sorted(near))
    if near:
        out["motivos"].append(f"metal within {D_METAL} A of the ligand: "
                              f"{','.join(sorted(near))}")
    if entry_metals:
        out["motivos"].append(f"metal in the entry: "
                              f"{','.join(sorted(entry_metals))}")

    # covalent bond of the ligand to the polymer (_struct_conn)
    doc = gemmi.cif.read(str(mmcif(pdb)))
    blk = doc.sole_block()
    covale = []
    tab = blk.find("_struct_conn.", ["conn_type_id", "ptnr1_label_comp_id",
                                     "ptnr2_label_comp_id"])
    for row in tab:
        if "covale" in row[0].lower() and lig in (row[1], row[2]):
            covale.append(row.str(0))
    out["covalente"] = ",".join(covale)
    if covale:
        out["motivos"].append("covalent ligand (_struct_conn covale)")

    # heavy atoms of the crystal vs the CCD
    n_ccd = (cj.get("rcsb_chem_comp_info", {}) or {}).get("atom_count_heavy")
    out["heavy_ccd"] = n_ccd
    out["heavy_cristal"] = len(copies[0][2]) if len(copies) == 1 else None
    if n_ccd and out["heavy_cristal"] is not None and \
            out["heavy_cristal"] != n_ccd:
        out["motivos"].append(
            f"incomplete ligand in the crystal ({out['heavy_cristal']} of "
            f"{n_ccd} heavy atoms)")
    if n_ccd and not (HEAVY_MIN <= n_ccd <= HEAVY_MAX):
        out["motivos"].append(f"{n_ccd} heavy atoms outside "
                              f"[{HEAVY_MIN},{HEAVY_MAX}]")

    # RDKit: the SMILES can be read and has no unassigned stereocentres
    if smi:
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog("rdApp.*")
        m = Chem.MolFromSmiles(smi)
        if m is None:
            out["motivos"].append("RDKit cannot read the CCD SMILES")
        else:
            out["heavy_smiles"] = m.GetNumHeavyAtoms()
            if n_ccd and m.GetNumHeavyAtoms() != n_ccd:
                out["motivos"].append(
                    f"SMILES with {m.GetNumHeavyAtoms()} heavy atoms != "
                    f"{n_ccd} in the CCD")
            unassigned = [c for c in Chem.FindMolChiralCenters(
                m, includeUnassigned=True, useLegacyImplementation=False)
                if c[1] in ("?", "Unassigned")]
            out["estereo_sin_asignar"] = len(unassigned)
            if unassigned:
                out["motivos"].append(
                    f"{len(unassigned)} unassigned stereocentre(s) in the SMILES")
            elif len(copies) == 1:
                dif = _stereo_vs_crystal(m, copies[0][2], lig)
                out["estereo_vs_cristal"] = dif or "matches"
                if dif:
                    out["motivos"].append(
                        "the SMILES is a different stereoisomer from the crystal "
                        f"ligand ({dif})")
            from rdkit.Chem import Descriptors, rdMolDescriptors
            out["rotables"] = rdMolDescriptors.CalcNumRotatableBonds(m)
            out["mw"] = round(Descriptors.MolWt(m), 1)
            out["carga_smiles"] = Chem.GetFormalCharge(m)
    out["ok"] = not out["motivos"]
    out["motivo"] = " | ".join(out["motivos"])
    return out


def main() -> int:
    ids = [l.strip() for l in (HERE / "astex85.txt").read_text().split()
           if l.strip()]
    rows = []
    for i, ident in enumerate(ids, 1):
        pdb, lig = ident.split("_")
        print(f"[{i}/{len(ids)}] {pdb} {lig}", flush=True)
        try:
            rows.append(analyse(pdb, lig))
        except Exception as e:  # noqa: BLE001
            print(f"  ERROR {pdb}: {e}", file=sys.stderr, flush=True)
            rows.append({"pdb": pdb, "lig": lig, "ok": False,
                         "motivo": f"error while analysing: {e}"})
    cols = ["pdb", "lig", "ok", "resolucion", "formula", "heavy_ccd",
            "heavy_cristal", "heavy_smiles", "rotables", "mw", "carga_smiles",
            "estereo_sin_asignar", "n_copias", "metales_sitio",
            "metales_entrada", "cofactores", "het_no_estandar", "covalente",
            "smiles_prog", "smiles_ccd", "nombre", "motivo"]
    with open(HERE / "screening.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    ok = [r for r in rows if r.get("ok")]
    print(f"\nPASS {len(ok)} of {len(rows)}")
    for r in sorted(ok, key=lambda x: x["pdb"]):
        print(f"  {r['pdb']} {r['lig']}  res {r['resolucion']}  "
              f"heavy {r['heavy_ccd']}  rot {r.get('rotables')}  "
              f"q {r.get('carga_smiles')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
