"""'methods' subcommand: the methods section, written from state.json.

The idea is simple and that is where the value is: instead of reconstructing
from memory which force field, which water model, how many ions and with which
seed the run used -which is where the mistakes of a methods section are made-,
what the pipeline **recorded while it ran** is read and the text is written
from that.

Two rules that are not broken:

* **Only what is recorded is asserted.** If a stage did not run, it does not
  appear. If a datum is missing, a clearly visible `[TO BE COMPLETED: ...]`
  marker (`[COMPLETAR: ...]` in the Spanish text)
  comes out instead of a made-up default. A methods section that says "TIP3P"
  because that is the default, when the run actually used OPC, is worse than a
  gap.
* **The citations listed are the ones matching what was really used**, not a
  catalogue. If there was no MM/GBSA, Miller is not cited.

The text comes out in English by default because that is where it is pasted -a
manuscript-, with `--lang es` to read it in Spanish.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from .context import Ctx
from .defaults import value
from .errors import PreflightError

LOG = logging.getLogger("molechestra")

LANGUAGES = ("en", "es")

MISSING = {"es": "[COMPLETAR: {}]", "en": "[TO BE COMPLETED: {}]"}

#: References per feature: only the ones that were used get printed. The
#: descriptor at the end is in English on purpose, because the reference list
#: is pasted as it is into a manuscript.
CITATIONS = {
    "ff14SB": "Maier et al. (2015) J. Chem. Theory Comput. 11, 3696. ff14SB.",
    "ff19SB": "Tian et al. (2020) J. Chem. Theory Comput. 16, 528. ff19SB.",
    "tip3p": "Jorgensen et al. (1983) J. Chem. Phys. 79, 926. TIP3P water.",
    "spce": "Berendsen et al. (1987) J. Phys. Chem. 91, 6269. SPC/E water.",
    "tip4pew": "Horn et al. (2004) J. Chem. Phys. 120, 9665. TIP4P-Ew water.",
    "opc": "Izadi et al. (2014) J. Phys. Chem. Lett. 5, 3863. OPC water.",
    "opc3": "Izadi & Onufriev (2016) J. Chem. Phys. 145, 074501. OPC3 water.",
    "gaff": "Wang et al. (2004) J. Comput. Chem. 25, 1157. GAFF.",
    "gaff2": "Wang et al. (2004) J. Comput. Chem. 25, 1157; GAFF2 as "
             "distributed with AmberTools.",
    "bcc": "Jakalian et al. (2002) J. Comput. Chem. 23, 1623. AM1-BCC "
           "charges.",
    "abcg2": "He et al. (2020) J. Chem. Phys. 153, 114502. ABCG2 charges.",
    "iones": "Joung & Cheatham (2008) J. Phys. Chem. B 112, 9020. Monovalent "
             "ion parameters.",
    "fe4s4": "Carvalho & Swart (2014) J. Chem. Inf. Model. 54, 613. "
             "[Fe4S4(SCys)4] parameters (as collated by M. Szaleniec in the "
             "AMBER Parameter Database).",
    "zaff": "Peters et al. (2010) J. Chem. Theory Comput. 6, 2935. Zinc AMBER "
            "force field (ZAFF).",
    "hemo4zf6": "Li & Merz (2016) J. Chem. Inf. Model. 56, 599. MCPB.py; heme "
                "parameters of cytochrome P450 4ZF6 from the official MCPB.py "
                "tutorial (ambermd.org).",
    # sources: the comments of each line of frcmod.ions234lm_{126,1264}_*,
    # frcmod.ionslm_{126,1264}_opc{,3} and lj_1264_pol.dat of AmberTools 26
    "iones_lm_126": "Li et al. (2013) J. Chem. Theory Comput. 9, 2733; Li, Song "
                    "& Merz (2015) J. Phys. Chem. B 119, 883. Li/Merz 12-6 ion "
                    "parameters.",
    "iones_lm_1264": "Li & Merz (2014) J. Chem. Theory Comput. 10, 289; Li, Song "
                     "& Merz (2015) J. Phys. Chem. B 119, 883. Li/Merz 12-6-4 "
                     "ion parameters.",
    "iones_lm_opc": "Li et al. (2020) J. Chem. Theory Comput. 16, 4429; Li et "
                    "al. (2021) J. Chem. Theory Comput. 17, 2342; Sengupta et "
                    "al. (2021) J. Chem. Inf. Model. 61, 869. Li/Merz ion "
                    "parameters for OPC and OPC3 water.",
    # the salt only (no metals): the monovalents of frcmod.ionslm_126_opc{,3}
    "iones_lm_opc_mono": "Sengupta et al. (2021) J. Chem. Inf. Model. 61, 869. "
                         "Li/Merz monovalent ion parameters for OPC and OPC3 "
                         "water.",
    "pol_miller": "Miller (1990) J. Am. Chem. Soc. 112, 8533. Atomic "
                  "polarizabilities of the force-field atom types in AmberTools' "
                  "lj_1264_pol.dat (water, ions and metals come from other "
                  "sources cited in that file), used to scale the 12-6-4 C4 "
                  "terms.",
    "langevin": "Loncharich et al. (1992) Biopolymers 32, 523. Langevin "
                "dynamics.",
    "mcbarostat": "Chow & Ferguson (1995) Comput. Phys. Commun. 91, 283; "
                  "Aqvist et al. (2004) Chem. Phys. Lett. 384, 288. Monte "
                  "Carlo barostat.",
    "berendsen": "Berendsen et al. (1984) J. Chem. Phys. 81, 3684. NOTE: the "
                 "Berendsen thermostat does not sample the canonical "
                 "ensemble.",
    "shake": "Ryckaert et al. (1977) J. Comput. Phys. 23, 327. SHAKE.",
    # F471: why a production run in batches changes the seed between segments.
    # DOI checked against Crossref (api.crossref.org/works/10.1021/ct800573m)
    # and PubMed (PMID 26609854) on 2026-11-28.
    "restart-seeds": "Sindhikara et al. (2009) J. Chem. Theory Comput. 5, "
                     "1624, doi 10.1021/ct800573m. Trajectory "
                     "synchronisation when a stochastic thermostat reuses "
                     "the random seed (it names sequential restarts).",
    "pme": "Darden et al. (1993) J. Chem. Phys. 98, 10089. Particle mesh "
           "Ewald.",
    "hmr": "Hopkins et al. (2015) J. Chem. Theory Comput. 11, 1864. Hydrogen "
           "mass repartitioning.",
    "vina": "Eberhardt et al. (2021) J. Chem. Inf. Model. 61, 3891; Trott & "
            "Olson (2010) J. Comput. Chem. 31, 455. AutoDock Vina.",
    # F220: with --dock-engine vina-gpu what runs is THIS program (a different
    # executable, RILC-BFGS local optimisation), not the Vina of
    # Eberhardt/Trott, even though the scoring function is Vina's (which is why
    # both citations go in). DOI checked against Crossref
    # (api.crossref.org/works/...) on 2026-11-19.
    "vina-gpu": "Tang et al. (2024) IEEE/ACM Trans. Comput. Biol. Bioinform. "
                "21, 2382, doi 10.1109/TCBB.2024.3467127. AutoDock-Vina-GPU "
                "2.1.",
    "meeko": "Forli et al. (2016) Nat. Protoc. 11, 905. Ligand preparation "
             "(Meeko).",
    "propka": "Olsson et al. (2011) J. Chem. Theory Comput. 7, 525. PROPKA3.",
    "pdb2pqr": "Dolinsky et al. (2004) Nucleic Acids Res. 32, W665. PDB2PQR.",
    "amber": "Case et al. Amber (University of California, San Francisco).",
    "cpptraj": "Roe & Cheatham (2013) J. Chem. Theory Comput. 9, 3084. "
               "CPPTRAJ.",
    "rdkit": "RDKit: open-source cheminformatics. https://www.rdkit.org",
    "pdbfixer": "Eastman et al. (2017) PLoS Comput. Biol. 13, e1005659. "
                "OpenMM/PDBFixer.",
    "mmgbsa": "Miller et al. (2012) J. Chem. Theory Comput. 8, 3314. "
              "MMPBSA.py.",
    "nac": "Lightstone & Bruice (1996) J. Am. Chem. Soc. 118, 2595. Near "
           "attack conformations.",
    "cosine": "Hess (2002) Phys. Rev. E 65, 031910. Cosine content of "
              "principal components.",
    "bloques": "Flyvbjerg & Petersen (1989) J. Chem. Phys. 91, 461. Block "
               "averaging.",
    "convergencia": "Grossfield & Zuckerman (2009) Annu. Rep. Comput. Chem. "
                    "5, 23. Convergence in MD simulations.",
    "incertidumbre": "Grossfield et al. (2019) LiveCoMS 1, 5067, doi "
                     "10.33011/livecoms.1.1.5067. Best practices for "
                     "quantification of uncertainty and sampling quality "
                     "in molecular simulations.",
    "fpocket": "Le Guilloux et al. (2009) BMC Bioinformatics 10, 168. "
               "fpocket.",
    # F566: no DOI, it is a web page of ambermd.org
    "amber-tutorial38": "Amber advanced tutorial 38, membrane protein "
                        "systems with PACKMOL-Memgen: equilibration inputs "
                        "(08_npt_pbceq.in). https://ambermd.org/tutorials/"
                        "advanced/tutorial38/equi_input.php",
}

# Those of the modified amino acids and those of the criteria of each reaction
# live in their own modules (with their DOI), and are added here under the same
# key so that the final list has no duplicates or loose texts.
def _add_external_citations() -> None:
    from . import covalent as _c
    from . import membrane as _mb
    from . import modres as _m
    from . import reactions as _r
    from . import resp as _p
    for source in (_m.CITATIONS, _r.CITATIONS, _c.CITATIONS, _p.CITATIONS,
                   _mb.CITATIONS):                              # F391
        for k, v in source.items():
            # F392 (B2 of the review): membrane.CITATIONS is {texto, doi} and
            # here they are strings; without flattening, the References
            # section printed the repr of a dict
            if isinstance(v, dict):
                text = str(v.get("texto") or v.get("text") or "").rstrip()
                doi = v.get("doi")
                v = f"{text} doi:{doi}" if doi else text
            CITATIONS.setdefault(k, v)


_add_external_citations()


# --------------------------------------------------------------------------- #
# Reading the state                                                            #
# --------------------------------------------------------------------------- #
class Data:
    """Convenient access to state.json, validation.json and summary.json."""

    def __init__(self, work: Path, state: dict, lang: str = "en"):
        from . import state_keys
        self.work = work
        self.lang = lang if lang in MISSING else "en"
        # F405: the state can come from a State already loaded (translated) or
        # straight from a state.json of an older run. The translation is
        # idempotent and only touches keys, so doing it here makes the reader
        # work whatever the source is.
        self.state = state_keys.translate(state or {})
        self.meta = self.state.get("meta", {}) or {}
        self.stages = self.state.get("stages", {}) or {}
        self.missing_items: list[str] = []
        self.validation = self._json(work / "validation.json")
        self.env = self._json(work / "environment" / "versions.json")
        self.analysis = self._analysis()

    @staticmethod
    def _json(p: Path) -> dict:
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}

    def _analysis(self) -> dict:
        # F281: a summary.json from before 2026-11-23 has Spanish keys; it is
        # read with the current ones (one table: analysis/legacy_keys.py)
        from .analysis.legacy_keys import load_summary
        for d in sorted(self.work.glob("analysis*")):
            s = load_summary(d / "summary.json")
            if s:
                return s
        return {}

    def did(self, stage: str) -> bool:
        return stage in self.stages

    def arg(self, stage: str, key: str, default=None):
        """An argument a stage ran with.

        CAREFUL: `state.json` stores the arguments **serialised as strings**,
        so a flag that is off arrives as `"False"` -and `bool("False")` is
        `True`-. Without normalising it, the methods section went as far as
        asserting GAFF2 for a run made with GAFF, which is exactly the kind of
        mistake this subcommand exists to avoid."""
        v = (self.stages.get(stage, {}).get("args") or {}).get(key)
        if v in (None, "", "None"):
            return default
        if isinstance(v, str) and v in ("True", "False"):
            return v == "True"
        return v

    def extra(self, stage: str, key: str, default=None):
        v = (self.stages.get(stage, {}).get("extra") or {}).get(key)
        return default if v is None else v

    def missing(self, es_txt: str, en_txt: str | None = None) -> str:
        """A visible marker for what the pipeline cannot know.

        It carries both labels so that the text does not come out mixing
        languages: a `[COMPLETAR: heating length]` in the middle of an English
        paragraph looks exactly like what it is, an oversight."""
        what = (es_txt if self.lang == "es" else (en_txt or es_txt))
        if what not in self.missing_items:
            self.missing_items.append(what)
        return MISSING[self.lang].format(what)

    def bin_ver(self, key: str) -> str | None:
        v = (self.env.get("binarios") or {}).get(key)
        return v.get("version") if v else None

    def mod_ver(self, key: str) -> str | None:
        return (self.env.get("modulos") or {}).get(key)


# --------------------------------------------------------------------------- #
# Writing the text                                                             #
# --------------------------------------------------------------------------- #
#: PDB spellings of the salt ions (resnames.SALT_IONS) -> element symbol
_PDB_ION = {"NA": "Na", "CL": "Cl", "K": "K", "IOD": "I"}


def _salt_formula(cation, anion) -> str:
    """F393: 'KCl' for K+/Cl-, not always 'NaCl'. Monovalent only, as
    resnames.SALT_IONS: one cation per anion, so 'pairs' stays true."""
    def el(name, default):
        name = str(name or default)
        return _PDB_ION.get(name.upper(), name.rstrip("+-"))
    return el(cation, "Na+") + el(anion, "Cl-")


def _num(v, dec=1):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    return f"{f:.{dec}f}".rstrip("0").rstrip(".") if dec else f"{f:.0f}"




def _tr_distances(tr: dict | None) -> str:
    """'Y2-M1 2.176 -> 2.270; ...' with the M-L of the donor and of this system
    that `metal_mcpb._warn_distances` measures (F101), or '' if they are not
    there (transfers before F101 did not store them)."""
    dist = (tr or {}).get("distancias") or []
    return "; ".join(f"{x['enlace']} {x['donante']:.3f} -> {x['este']:.3f}"
                     for x in dist)

def _ligand_waters(species: str) -> int:
    """How many ligand waters the site has, from the description that
    `metal_mcpb.chemical_key` builds (it ends in ', N W' if there are waters).
    That description is in `meta.mcpb_sitio.especie` in the old states too, so
    no new field is needed (F98)."""
    import re
    m = re.search(r",\s*(\d+)\s+W\s*$", species or "")
    return int(m.group(1)) if m else 0

def _sec_metal_sites(d: Data, P: list, cite, es: bool) -> None:
    """F406: the bonded metal sites (Fe4S4, ZAFF, MCPB.py, external packages).

    Taken out of `_text`, which had 1094 lines and a complexity of 356.
    It writes into `P` and marks citations with `cite`; it returns nothing.
    """
    # ----------------------------------------------------- metal sites ----
    sites = d.extra("separate", "metal_sites") or []
    if sites:
        fe = [s for s in sites if s.get("paquete") == "fe4s4-swart"]
        zn = [s for s in sites if s.get("paquete") == "zaff"]
        parts = []
        if fe:
            cite("fe4s4")
            parts.append(
                (f"{len(fe)} cluster(s) [Fe4S4]2+ unido(s) a cuatro Cys con los "
                 "parametros enlazados de Carvalho y Swart (cargas del C y O "
                 "carbonilicos de las Cys corregidas respecto del archivo "
                 "distribuido)")
                if es else
                (f"{len(fe)} [Fe4S4]2+ cluster(s) bound to four Cys with the "
                 "bonded parameters of Carvalho and Swart (with the carbonyl "
                 "C/O charges of the Cys residues corrected with respect to "
                 "the distributed file)"))
        if zn:
            cite("zaff")
            centres = ", ".join(s.get("descripcion", "") for s in zn)
            if not es:
                centres = centres.replace("centro", "centre")
            parts.append(
                (f"{len(zn)} sitio(s) de Zn con el modelo enlazado ZAFF "
                 f"({centres}; los tipos de ZAFF que coinciden con tipos de "
                 "ff14SB se renombraron para no alterar sus parametros de van "
                 "der Waals)")
                if es else
                (f"{len(zn)} Zn site(s) with the bonded ZAFF model ({centres}; "
                 "ZAFF atom types that clash with ff14SB types were renamed so "
                 "that their van der Waals parameters are not overwritten)"))
        heme = [s for s in sites if s.get("paquete") == "hemo-cys-4zf6"]
        if heme:
            cite("hemo4zf6")
            parts.append(
                (f"{len(heme)} hemo(s) b con Cys axial (Fe(III) alto espin, "
                 "pentacoordinado) con el modelo enlazado de MCPB.py del "
                 "tutorial oficial del citocromo P450 4ZF6 (Seminario y RESP "
                 "ChgModB a B3LYP/6-31G*), transferido a este sistema; los "
                 "tipos GAFF del hemo se renombraron para que no los alteren "
                 "los de GAFF2 del resto del sistema, sin cambiar ningun valor")
                if es else
                (f"{len(heme)} heme b group(s) with axial Cys (high-spin "
                 "five-coordinate Fe(III)) with the bonded MCPB.py model of the "
                 "official cytochrome P450 4ZF6 tutorial (Seminario and RESP "
                 "ChgModB at B3LYP/6-31G*), transferred to this system; the "
                 "GAFF atom types of the heme were renamed so that the GAFF2 "
                 "types of the rest of the system do not alter them, without "
                 "changing any value"))
        # F260: Fe2S2 / Fe3S4 with the packages molechestra derived
        from .metalsites import FES_PACKAGES
        fes = [s for s in sites if s.get("paquete") in FES_PACKAGES.values()]
        if fes:
            cite("fe4s4")
            cite("hemo4zf6")
            desc = "; ".join(s.get("descripcion", "") for s in fes)
            parts.append(
                (f"{len(fes)} cluster(s) Fe-S ({desc}) con un modelo enlazado "
                 "derivado con MCPB.py + Psi4 (B3LYP/6-31G*, Seminario y RESP "
                 "ChgModB) sobre ferredoxinas de alta resolucion (PDB 1CZP, 7FD1), en "
                 "el estado de espin de simetria rota de Carvalho y Swart, y "
                 "transferido a este sistema")
                if es else
                (f"{len(fes)} Fe-S cluster(s) ({desc}) with a bonded model "
                 "derived with MCPB.py + Psi4 (B3LYP/6-31G*, Seminario and "
                 "RESP ChgModB) on high-resolution ferredoxins (PDB 1CZP, 7FD1), in "
                 "the broken-symmetry spin state of Carvalho and Swart, and "
                 "transferred to this system"))
        for s in (x for x in sites if x.get("externo")):
            ex = s["externo"]
            sha = "; ".join(f"{f} sha256 {h}" for f, h in
                            sorted((ex.get("sha256") or {}).items()))
            ref = ex.get("cita") + (f", doi:{ex['doi']}" if ex.get("doi")
                                    else "")
            g1 = ex.get("gaff1")
            nocx = ex.get("ca_no_cx") or []
            parts.append(
                f"{s.get('descripcion')}: parametros de {ref}, aportados por "
                f"el usuario y no distribuidos con molechestra ({sha})"
                + (f"; sus tipos GAFF 1 se renombraron y tomaron los terminos "
                   f"de gaff.dat ({g1})" if g1 else "")
                + (f"; el esqueleto de {', '.join(nocx)} usa los tipos de los "
                   "autores (CA CT) y no lleva las correcciones de esqueleto "
                   "de ff14SB" if nocx else "")
                if es else
                f"{s.get('descripcion')}: parameters from {ref}, provided by "
                f"the user and not distributed with molechestra ({sha})"
                + (f"; their GAFF 1 types were renamed and take the gaff.dat "
                   f"terms ({g1})" if g1 else "")
                + (f"; the backbone of {', '.join(nocx)} keeps the authors' "
                   "types (CA CT) and lacks the ff14SB backbone corrections"
                   if nocx else ""))
        mc = [s for s in sites if s.get("paquete") == "mcpb"]
        if mc:
            info = d.meta.get("mcpb_site") or {}
            species_txt = info.get("species") or ", ".join(
                s.get("descripcion", "") for s in mc)
            not_optimised = info.get("optimised") is False
            empirical = info.get("constants") == "2e"
            hoh_gaff2 = info.get("water_angle") == "gaff2"
            tr = info.get("transferred_from")
            # F96: with empirical constants from a transferred site, the only
            # thing that comes from the donor are the CHARGES; the bonded terms
            # are recomputed with the geometry of this system. The old entries
            # have no 'what' and describe the previous behaviour (all
            # transferred).
            tr_charges = bool(tr) and (tr or {}).get("what") == "cargas"
            # F98: the Hessian sentence for the H-O-H only if there are ligand
            # waters, Seminario was used and the site is our own (with
            # transferred charges the frcmod is recomputed here without QM)
            hoh_hessian = (_ligand_waters(species_txt) > 0 and not hoh_gaff2
                            and not tr_charges)
            # F91-A: if the site was transferred, the QM did not run for THIS
            # system: the donor is named before describing it.
            if es:
                steps = [] if (tr_charges or (empirical and hoh_gaff2)) else [
                    "modelo chico sin optimizar, en la geometria del cristal"
                    if not_optimised else "optimizacion del modelo chico"]
                # F91-B: EZAFF takes the M-L distances and the L-M-L angles
                # from the crystal, but idealises the M-O-H ones by
                # coordination number and fixes the angle k by element pair
                # (gene_by_empirical_way / fcfit_ep_angle of pymsmt).
                ezaff = (
                    "las constantes empiricas "
                    "de MCPB (EZAFF; Yu, Li y Merz, 2018), con las distancias "
                    "M-L y los angulos L-M-L del cristal, la k de cada enlace "
                    "del ajuste k(d) de su tabla y las k de angulo por par de "
                    "elementos; EZAFF idealiza los angulos M-O-H de las aguas "
                    "ligando al valor del numero de coordinacion (120 grados "
                    "con tres ligandos) cuando se desvian mas de 5 grados del "
                    "cristal" + (
                        "" if not hoh_hessian else
                        ", y Hessiano (metodo de Seminario) solo para el "
                        "angulo H-O-H de esas aguas"))
                # F96: if only the charges were transferred, EZAFF is not part
                # of the donor's QM: it ran here, with this geometry
                if not tr_charges:
                    steps.append("constantes de fuerza del metal: " + ezaff
                                 if empirical else
                                 "Hessiano para el metodo de Seminario")
                steps.append("ESP de Merz-Kollman para las cargas RESP")
                head = (f"{len(mc)} sitio(s) con un modelo enlazado propio "
                       f"armado con MCPB.py ({species_txt})")
                if tr:
                    head += (
                        (". Las CARGAS de ese sitio no se ajustaron para este "
                         "sistema: se transfirieron de " if tr_charges else
                         ". Los parametros de ese sitio NO se calcularon para "
                         "este sistema: se transfirieron de ")
                        + f"'{tr.get('source')}', un sitio con la misma "
                        "composicion de la primera esfera, como se hace con "
                        "los centros de ZAFF; en ese sistema")
                else:
                    head += ";"
                parts.append(f"{head} la quimica cuantica (B3LYP/6-31G*: "
                              f"{'; '.join(steps)}) se hizo con Psi4")
                if tr_charges:
                    parts[-1] += (
                        ". Las constantes de fuerza del metal NO se "
                        "transfirieron: se recalcularon con la geometria de "
                        "este sistema, sin QM, con " + ezaff)
                    dist = _tr_distances(tr)
                    if dist:
                        parts[-1] += (
                            ". Las cargas RESP se ajustaron en la geometria "
                            "del sitio de origen; distancias metal-ligando "
                            f"(A, origen -> este sistema): {dist}")
            else:
                steps = [] if (tr_charges or (empirical and hoh_gaff2)) else [
                    "small model without optimisation, at the crystal geometry"
                    if not_optimised else "small-model optimisation"]
                ezaff = (
                    "the empirical force constants of "
                    "MCPB (EZAFF; Yu, Li and Merz, 2018), with the M-L "
                    "distances and the L-M-L angles taken from the crystal, "
                    "each bond k from the k(d) fit of its table and the angle "
                    "force constants by element pair; EZAFF idealises the "
                    "M-O-H angles of the ligand waters to the "
                    "coordination-number value (120 degrees with three "
                    "ligands) when they deviate by more than 5 degrees from "
                    "the crystal" + (
                        "" if not hoh_hessian else
                        ", and a Hessian (Seminario method) only for the "
                        "H-O-H angle of those waters"))
                if not tr_charges:
                    steps.append("metal force constants: " + ezaff
                                 if empirical else
                                 "Hessian for the Seminario method")
                steps.append("Merz-Kollman ESP for the RESP charges")
                head = (f"{len(mc)} site(s) with a bespoke bonded model built "
                       f"with MCPB.py ({species_txt})")
                if tr:
                    head += (
                        (". The CHARGES of that site were not fitted for this "
                         "system: they were transferred from " if tr_charges
                         else ". The parameters of that site were NOT derived "
                         "for this system: they were transferred from ")
                        + f"'{tr.get('source')}', a site with the same "
                        "first-shell composition, as is done with the ZAFF "
                        "centres; in that system")
                else:
                    head += ";"
                parts.append(f"{head} the quantum chemistry (B3LYP/6-31G*: "
                              f"{'; '.join(steps)}) was run with Psi4")
                if tr_charges:
                    parts[-1] += (
                        ". The metal force constants were NOT transferred: "
                        "they were recalculated with the geometry of this "
                        "system, without QM, using " + ezaff)
                    dist = _tr_distances(tr)
                    if dist:
                        parts[-1] += (
                            ". The RESP charges were fitted at the geometry "
                            "of the source site; metal-ligand distances (A, "
                            f"source -> this system): {dist}")
            out_of_range = info.get("ezaff_out_of_range") or []
            if empirical and out_of_range:
                det = ", ".join(f"{x['enlace']} (Zn-{x['elemento']}, "
                                f"{_num(x['r0'], 2)} A)" for x in out_of_range)
                span = "; ".join(sorted({
                    f"Zn-{x['elemento']} {_num(x['rango'][0], 3)}-"
                    f"{_num(x['rango'][1], 3)} A" for x in out_of_range}))
                parts[-1] += (
                    f". Las constantes de {det} salen de extrapolar el ajuste "
                    f"de EZAFF fuera del rango de distancias de su tabla "
                    f"({span})"
                    if es else
                    f". The force constants of {det} are extrapolations of "
                    f"the EZAFF fit outside the range of distances of its "
                    f"table ({span})")
            if hoh_gaff2:
                parts[-1] += (
                    ". El angulo H-O-H de las aguas ligando es el de gaff2.dat "
                    "(hw-ow-hw)" if es else
                    ". The H-O-H angle of the ligand waters is taken from "
                    "gaff2.dat (hw-ow-hw)")
            # F403: the metal charge comes from an UNRESTRAINED RESP fit, and
            # that is declared with what F400/F401 measured (decision not to
            # impose it, 2026-11-25)
            parts[-1] += _metal_charge_caveat(info.get("metal_mulliken"), es)
            hc = info.get("transferred_haems")
            if hc:
                parts[-1] += (
                    f". La quimica cuantica se hizo para el hemo c "
                    f"{hc['source']}; sus parametros se transfirieron a "
                    f"{len(hc['to'])} hemo(s) c con la misma quimica (estado "
                    "del Fe, ligandos axiales por rol, tioeteres), como se "
                    "hace con los centros de ZAFF (el calculado "
                    + ("lo eligio el usuario" if hc.get("elegido_por")
                       == "heme_reference" else
                       "es el primero en el orden de la estructura")
                    + "; incluidas las distancias "
                    "de equilibrio Fe-ligando de su geometria). Un mismo "
                    "juego de cargas para todos los hemos puede ser una "
                    "aproximacion importante (Henriques et al. 2013)"
                    if es else
                    f". The quantum chemistry was run for heme c "
                    f"{hc['source']}; its parameters were transferred to "
                    f"{len(hc['to'])} heme c group(s) with the same chemistry "
                    "(Fe state, axial ligands by role, thioethers), as is done "
                    "with the ZAFF centres (the computed one "
                    + ("was chosen by the user" if hc.get("elegido_por")
                       == "heme_reference" else
                       "is the first in the order of the structure")
                    + "; its Fe-ligand equilibrium "
                    "distances included). One charge set for all the hemes "
                    "can be a significant approximation (Henriques et al. "
                    "2013)")
            if any(s.get("descripcion", "").startswith("heme c") for s in mc):
                # PROJECT 5.27 bis: what the heme c model is, so that nobody
                # reads it as a fitted heme c force field
                parts[-1] += (
                    ". En el hemo c, las dos Cys de los tioeteres entraron a "
                    "los modelos QM como residuos del sitio (el hemo se "
                    "ajusto con los tioeteres reales, como en Henriques et "
                    "al. 2013) y recibieron cargas RESP; la unidad del hemo "
                    "termina en CAB/CAC y los terminos del enlace SG-CAB/CAC "
                    "son analogias de parmchk2 (GAFF2), no un ajuste conjunto"
                    if es else
                    ". For the heme c, the two thioether Cys entered the QM "
                    "models as site residues (the heme was fitted with the "
                    "real thioethers, as in Henriques et al. 2013) and "
                    "received RESP charges; the heme unit ends at CAB/CAC "
                    "and the SG-CAB/CAC bond terms are parmchk2 (GAFF2) "
                    "analogies, not a joint fit")
        P.append(("Los centros metalicos se modelaron con un modelo enlazado: "
                  if es else
                  "Metal centres were described with a bonded model: ")
                 + "; ".join(parts) + ".")



def _chemistry_source_text(d: Data, es: bool) -> str:
    """F841: with --lig-in-str, where the chemistry of the ligand came from
    (and, for the CCD, that its protonation is the ideal component's)."""
    pose = d.extra("ligprep", "pose_from_structure") or {}
    if not pose:
        return ""
    chem = d.meta.get("ligand_chemistry") or {}
    src = pose.get("chemistry_source")
    out = (". Ese conformero se uso solo para la parametrizacion: la pose "
           "fue la de la estructura de entrada" if es else
           ". That conformer was used only for the parameterisation: the "
           "pose was that of the input structure")
    if src == "ccd":
        c = chem.get("ccd") or {}
        date = f", {c['date']}" if c.get("date") else ""
        md5 = f", md5 {c['md5']}" if c.get("md5") else ""
        out += (f". La quimica (SMILES) se tomo de la definicion del "
                f"componente {chem.get('ccd_code')} del Chemical Component "
                f"Dictionary del wwPDB ({c.get('file')}{date}{md5}), con su "
                "protonacion de componente ideal, que no es necesariamente "
                "la especie predominante al pH de la simulacion"
                if es else
                f". The chemistry (SMILES) was taken from the definition of "
                f"component {chem.get('ccd_code')} in the wwPDB Chemical "
                f"Component Dictionary ({c.get('file')}{date}{md5}), with its "
                "ideal-component protonation, which is not necessarily the "
                "predominant species at the simulation pH")
    elif src == "interactive":
        out += (". El SMILES lo ingreso el usuario en la terminal" if es
                else ". The SMILES was entered by the user at the terminal")
    adopted = pose.get("stereo_from_structure") or []
    if adopted:
        out += (f"; la estereoquimica no especificada se tomo de la "
                f"estructura ({'; '.join(adopted)})" if es else
                f"; stereochemistry left unspecified was taken from the "
                f"structure ({'; '.join(adopted)})")
    return out


def _structure_pose_sentence(d: Data, P: list, es: bool) -> None:
    """F840: the pose was the ligand of the input structure, not a docking
    of molechestra. Said in place of the docking paragraph."""
    src = d.extra("placepose", "pose_source") or {}
    res = src.get("resname") or "?"
    copy = src.get("copy")
    struct = d.extra("separate", "structure_original") or \
        d.arg("separate", "structure")
    where = f"{res}" + (f" ({copy})" if copy else "")
    s = (f"No se hizo docking: la pose inicial del ligando es la del residuo "
         f"{where} de la estructura de entrada"
         + (f" ({Path(str(struct)).name})" if struct else "")
         + ". Se conservaron exactamente las coordenadas de sus atomos "
         "pesados; los ordenes de enlace, la carga formal y los hidrogenos "
         "salieron de la quimica declarada (no de la geometria), y las "
         "posiciones de los H se generaron con RDKit"
         if es else
         f"No docking was performed: the initial ligand pose is that of "
         f"residue {where} of the input structure"
         + (f" ({Path(str(struct)).name})" if struct else "")
         + ". The coordinates of its heavy atoms were kept exactly; bond "
         "orders, formal charge and hydrogens came from the declared "
         "chemistry (not from the geometry), and the hydrogen positions "
         "were generated with RDKit")
    P.append(s + _structure_pose_altloc(d, es) + ".")


def _structure_pose_altloc(d: Data, es: bool) -> str:
    """F843 (item 11): which alternate conformation of the ligand was
    simulated and with what occupancy it sits in the crystal. That choice IS
    the starting pose of the whole run, so it belongs in the paragraph and
    not only in `state.json`."""
    info = d.extra("separate", "lig_in_str") or {}
    alt = info.get("altloc") or {}
    occ = info.get("occupancy")
    out = ""
    present = ", ".join(alt.get("present") or [])
    kept = alt.get("kept") or []
    main = alt.get("chosen") or (kept[0] if kept else "")
    composite = alt.get("composite") or []
    if present and main:
        out += (f". El ligando tiene conformaciones alternativas en el "
                f"archivo ({present}) y se simulo la altloc {main}, la de "
                "mayor ocupacion media" if es else
                f". The ligand has alternate conformations in the file "
                f"({present}) and the one simulated is altloc {main}, the "
                "one with the highest mean occupancy")
        if alt.get("tie"):
            out += (f" (las conformaciones {', '.join(alt['tie'])} empatan "
                    "en ocupacion media: quedarse con la primera es una "
                    "eleccion arbitraria)" if es else
                    f" (conformations {', '.join(alt['tie'])} tie in mean "
                    "occupancy: keeping the first one is an arbitrary "
                    "choice)")
        if composite:
            # the chosen conformation did not have every atom and F8
            # completed it from another one: the pose is a mixture, and
            # saying only "altloc A" would be false
            out += (f". Esa conformacion no tiene todos los atomos del "
                    f"residuo: {len(composite)} ({', '.join(composite)}) se "
                    "tomaron de otra altloc, asi que la pose de partida es "
                    "COMPUESTA y no existe como tal en el cristal" if es else
                    f". That conformation does not have every atom of the "
                    f"residue: {len(composite)} of them "
                    f"({', '.join(composite)}) were taken from another "
                    "altloc, so the starting pose is COMPOSITE and does not "
                    "exist as such in the crystal")
    if isinstance(occ, (int, float)) and occ < 1.0:
        if present:
            # with altlocs the rest of the occupancy is the OTHER
            # conformation of the same ligand, not another species
            out += (f". Esta conformacion esta modelada con ocupacion media "
                    f"{occ:.2f} y la alternativa lleva el resto; la "
                    "simulacion parte de ella con ocupacion completa"
                    if es else
                    f". This conformation is modelled at a mean occupancy of "
                    f"{occ:.2f} and the alternative one carries the rest; "
                    "the simulation starts from it at full occupancy")
        else:
            out += (f". Su ocupacion media en el cristal es {occ:.2f}: el "
                    "sitio es solo en parte este ligando, y la simulacion "
                    "parte de el con ocupacion completa" if es else
                    f". Its mean occupancy in the crystal is {occ:.2f}: the "
                    "site is only partly this ligand, and the simulation "
                    "starts from it at full occupancy")
    return out


def _sec_docking(d: Data, P: list, cite, es: bool) -> None:
    """F406: the docking: engine, box, preset, poses and the one chosen.

    Taken out of `_text`, which had 1094 lines and a complexity of 356.
    It writes into `P` and marks citations with `cite`; it returns nothing.
    """
    # ------------------------------------------------------------- docking --
    if str(d.extra("placepose", "select_by") or "") == "input-structure":
        _structure_pose_sentence(d, P, es)      # F840: there was no docking
        return
    if d.did("dock"):
        # F220: the engine may NOT be Vina CPU. With --dock-engine vina-gpu
        # what ran is another executable, with another local optimiser and
        # without exhaustiveness: it has to be named, ITS parameters given and
        # ITS paper cited, not Vina's.
        gpu = str(d.meta.get("dock_engine")
                  or d.extra("dock", "engine") or "vina-cpu") == "vina-gpu"
        if gpu:
            cite("vina-gpu")
        cite("vina", "meeko")
        # F221: with the GPU engine `exhaustiveness` does not apply and is not
        # named. F212: with CPU what is recorded in the state wins; the arg is
        # the fallback.
        ex = None if gpu else (d.extra("dock", "exhaustiveness")
                               or d.arg("dock", "exhaustiveness"))
        poses = d.extra("dock", "n_poses") or d.arg("dock", "poses")
        seed = d.extra("dock", "seed")
        if seed is None:
            seed = d.arg("dock", "seed")
        preset = d.extra("dock", "preset") or d.meta.get("dock_preset")
        runs = d.extra("dock", "runs")
        box = d.meta.get("dock_box")
        centre = d.meta.get("dock_center")
        # F202: the affinity of the methods section is that of the pose that
        # was ASSEMBLED, not the best of the docking. With --use-pose or
        # --select-by distance they are not the same: in 3ZDN_RR_loopv2_m1 the
        # best was -6.784 and pose 8, the one that went into the system,
        # -5.526.
        aff = d.extra("placepose", "affinity")
        if aff is None:
            aff = d.extra("dock", "best_affinity")
        if gpu:
            md5 = d.extra("dock", "engine_md5")
            ident = (f"binario OpenCL, md5 {md5}" if es
                     else f"OpenCL binary, md5 {md5}") if md5 else (
                     "binario OpenCL" if es else "OpenCL binary")
            s = (f"El docking se hizo con AutoDock-Vina-GPU 2.1 ({ident}; "
                 "funcion de scoring de AutoDock Vina, optimizacion local "
                 "RILC-BFGS)"
                 if es else
                 f"Docking was performed with AutoDock-Vina-GPU 2.1 ({ident}; "
                 "AutoDock Vina scoring function, RILC-BFGS local "
                 "optimisation)")
        else:
            vv = d.bin_ver("vina")
            s = (f"El docking se hizo con AutoDock Vina{f' {vv}' if vv else ''}"
                 if es else
                 f"Docking was performed with AutoDock Vina"
                 f"{f' {vv}' if vv else ''}")
        if box:
            s += (f", en una caja de {box[0]:g}x{box[1]:g}x{box[2]:g} A"
                  if es else
                  f", in a {box[0]:g}x{box[1]:g}x{box[2]:g} A box")
        if centre:
            s += (f" centrada en ({centre[0]:.3f}, {centre[1]:.3f}, "
                  f"{centre[2]:.3f})" if es else
                  f" centred at ({centre[0]:.3f}, {centre[1]:.3f}, "
                  f"{centre[2]:.3f})")
        if preset:
            s += (f", con el preset '{preset}'" if es
                  else f", with the '{preset}' preset")
        if ex:
            s += (f", exhaustiveness {ex}" if es
                  else f", with exhaustiveness {ex}")
        if gpu:
            # the search effort of the GPU binary: --thread (lanes) and
            # --search_depth (MC iterations per lane). There is no
            # exhaustiveness.
            thr = d.extra("dock", "gpu_thread", d.arg("dock", "gpu_thread"))
            sd = d.extra("dock", "gpu_search_depth",
                         d.arg("dock", "gpu_search_depth"))
            thr_txt = (str(int(thr)) if thr is not None else
                       d.missing("--thread de Vina-GPU", "Vina-GPU --thread"))
            s += (f", con {thr_txt} lanes de busqueda (--thread)" if es
                  else f", with {thr_txt} search lanes (--thread)")
            if sd is None:
                s += (" y " + d.missing("--search_depth de Vina-GPU",
                                      "Vina-GPU --search_depth") if es
                      else " and " + d.missing("--search_depth de Vina-GPU",
                                             "Vina-GPU --search_depth"))
            elif int(sd) > 0:
                s += (f" y search_depth {int(sd)}" if es
                      else f" and search_depth {int(sd)}")
            else:
                s += (" y la profundidad de busqueda heuristica del propio "
                      "binario" if es else
                      " and the binary's own heuristic search depth")
        if poses:
            s += f", {poses} poses"
        # F202: without the independent runs and the seed the docking cannot be
        # repeated, which is precisely what this section has to make possible.
        if runs:
            s += (f", {runs} corridas independientes" if es
                  else f", {runs} independent runs")
        if seed is not None:
            # F237: the seed fixes the search on THE SAME machine. Between
            # different machines, with the same binary and the same inputs,
            # Vina can return other poses (measured 2026-11-21 on two
            # computers). Saying it here keeps the methods section from
            # promising a reproducibility the engine does not give.
            s += (f" y semilla {seed} (que fija la busqueda en la misma "
                  "maquina; entre equipos distintos Vina puede devolver "
                  "otras poses)" if es else
                  f" and seed {seed} (which fixes the search on the same "
                  "machine; on different hardware Vina may return different "
                  "poses)")
        s += "."
        if aff is not None:
            s += (f" La pose elegida tuvo una afinidad de {_num(aff, 2)} "
                  "kcal/mol" if es else
                  f" The selected pose had an affinity of {_num(aff, 2)} "
                  "kcal/mol")
            sel = str(d.extra("placepose", "select_by") or "")
            dist = d.extra("placepose", "dist_reactive")
            pose_n = d.extra("placepose", "chosen_pose")
            if sel == "reactive" and dist is not None:
                s += (f" y se selecciono por la distancia reactiva "
                      f"({_num(dist, 2)} A)" if es else
                      f" and was selected by the reactive distance "
                      f"({_num(dist, 2)} A)")
            elif sel.startswith("use-pose"):
                # F202: choosing the pose by hand is a DECISION, and it is
                # declared
                s += (f" y es la pose {pose_n}, elegida a mano" if es
                      else f" and is pose {pose_n}, chosen by hand")
                if dist is not None:
                    s += (f" (distancia reactiva {_num(dist, 2)} A)" if es
                          else f" (reactive distance {_num(dist, 2)} A)")
            s += "."
        s += _docking_waters_sentence(d, es)
        P.append(s)
        if d.arg("separate", "center_on") == "pocket":
            cite("fpocket")



def _sec_md(d: Data, P: list, cite, es: bool) -> None:
    """F406: minimisation, heating, equilibration and production.

    Taken out of `_text`, which had 1094 lines and a complexity of 356.
    It writes into `P` and marks citations with `cite`; it returns nothing.
    """
    # ------------------------------------------------------------------ MD --
    if d.did("md-inputs"):
        e = d.stages["md-inputs"].get("extra", {}) or {}
        temp = e.get("temp")
        dt = e.get("dt_ps")
        term = e.get("thermostat")
        baro = e.get("barostat")
        gam = e.get("gamma_ln")
        hmr = e.get("hmr")
        reps = e.get("replicas")
        prod = e.get("prod_ns_real") or e.get("prod_ns")
        seeds = e.get("seeds")
        stages = e.get("eq_stages")
        heat = e.get("heat_ps")
        eqps = e.get("eq_ps")
        ntwx = e.get("ntwx")
        cite("shake", "pme")

        from .s11_mdinputs import MEMBRANE_CUT
        mini, cycles, cutoff = _protocol_from_in_files(
            d.work, e.get("cut") if e.get("cut") is not None
            else (MEMBRANE_CUT if e.get("membrane") else None))
        weights_txt = (", ".join(_num(w) for w in mini[:-1])
                     + (" y " if es else " and ") + _num(mini[-1]))
        P.append(
            f"La minimizacion se hizo en {len(mini)} pasos ({cycles} ciclos "
             f"cada uno) con restraints posicionales sobre el soluto de "
             f"{weights_txt} kcal/mol A^2." if es else
             f"Energy minimisation was carried out in {len(mini)} stages "
             f"({cycles} cycles each) with positional restraints on the solute "
             f"of {weights_txt} kcal/mol A^2.")
        # F383: the O of the kept crystal waters go with the solute
        n_xw = len(e.get("crystal_water_residues") or [])
        if n_xw:
            P.append(
                f"El oxigeno de las {n_xw} aguas cristalograficas conservadas "
                f"se restringio con el mismo peso que el soluto en la "
                f"minimizacion, el calentamiento y los tramos del equilibrado "
                f"con peso > 0." if es else
                f"The oxygen atoms of the {n_xw} conserved crystallographic "
                f"waters were restrained with the same weight as the solute "
                f"during minimisation, heating and the equilibration stages "
                f"with weight > 0.")
        # F446 (scientific review of 2026-11-28): --unrestrained-ligand takes
        # a ligand OUT of that mask. Saying "positional restraints on the
        # solute" without this exception describes a protocol that was not the
        # one that ran, in the text that gets published.
        free = [str(r).upper() for r in (e.get("unrestrained_ligands") or [])]
        if free:
            names = _join(free, es)
            many = len(free) > 1
            P.append(
                f"{'Los ligandos' if many else 'El ligando'} {names} se "
                f"{'simularon' if many else 'simulo'} SIN restraints "
                f"posicionales en la minimizacion, el calentamiento y los "
                f"tramos del equilibrado con peso > 0, mientras el resto del "
                f"soluto estuvo sujeto, de modo que "
                f"{'pudieron' if many else 'pudo'} relajar -o desplazarse- "
                f"dentro de un receptor fijo antes de la produccion."
                if es else
                f"{'The ligands' if many else 'The ligand'} {names} "
                f"{'were' if many else 'was'} simulated WITHOUT positional "
                f"restraints during minimisation, heating and the "
                f"equilibration stages with weight > 0, while the rest of the "
                f"solute was restrained, so that "
                f"{'they were' if many else 'it was'} free to relax -or to "
                f"move away- inside a fixed receptor before production.")

        t_txt = _num(temp) if temp is not None else d.missing("temperatura", "temperature")
        heat_txt = (_num(heat) if heat else
                    d.missing('duracion del calentamiento', 'heating length'))
        ramp = e.get("eq1_ramp_ps")
        if e.get("membrane") and e.get("heat_to_K") is not None and ramp:
            # F521: a membrane heats to 100 K in NVT and reaches T in the
            # first NPT stage (tutorial 38 06/07, Lipid21)
            h0, h1 = _num(e.get("heat_from_K")), _num(e.get("heat_to_K"))
            s = (f"El sistema se calento de {h0} a {h1} K en {heat_txt} ps a "
                 f"volumen constante y de {h1} a {t_txt} K durante los "
                 f"primeros {_num(ramp)} ps del primer tramo del equilibrado, "
                 f"a presion constante" if es else
                 f"The system was heated from {h0} to {h1} K over {heat_txt} "
                 f"ps at constant volume and from {h1} to {t_txt} K during "
                 f"the first {_num(ramp)} ps of the first equilibration "
                 f"stage, at constant pressure")
        else:
            s = (f"El sistema se calento de 100 a {t_txt} K en "
                 f"{heat_txt} ps a volumen constante" if es else
                 f"The system was heated from 100 to {t_txt} K over "
                 f"{heat_txt} ps at constant volume")
        P.append(s + ".")
        # F511: in a membrane the lipids are held only in mini1/mini2
        held = e.get("restraintmask_lipids_held")
        ext_lip = d.extra("tleap", "lipid_extension") or []
        if e.get("membrane") and held and held != e.get("restraintmask") \
                and ext_lip:
            # F527-review: lipid_ext residues are not in lipid21.lib, so they
            # stayed restrained with the solute
            P.append(
                f"Los lipidos de Lipid21 se restringieron junto con el soluto "
                f"solo en los dos primeros pasos de minimizacion; los de la "
                f"extension ({_join(sorted(ext_lip), es)}) siguieron "
                f"restringidos como el soluto en todo el calentamiento y el "
                f"equilibrado." if es else
                f"The Lipid21 lipids were restrained together with the solute "
                f"only in the first two minimisation stages; those of the "
                f"extension ({_join(sorted(ext_lip), es)}) stayed restrained "
                f"like the solute through heating and equilibration.")
        elif e.get("membrane") and held and held != e.get("restraintmask"):
            P.append(
                "Los lipidos se restringieron junto con el soluto solo en "
                "los dos primeros pasos de minimizacion; desde el tercero, y "
                "en el calentamiento y el equilibrado, los restraints "
                "posicionales actuaron sobre el soluto y no sobre los "
                "lipidos." if es else
                "The lipids were restrained together with the solute only in "
                "the first two minimisation stages; from the third one on, "
                "and during heating and equilibration, the positional "
                "restraints acted on the solute and not on the lipids.")
        # F545: in a membrane every restrained stage was referenced to the
        # restart of the stage before (tutorial 38), not to the initial pose
        if e.get("ref_coords") == "previous_stage":
            P.append(
                "La referencia de los restraints posicionales de cada paso fue "
                "la estructura final del paso anterior (no la estructura "
                "inicial), como en el tutorial 38 de Amber, porque la caja se "
                "contrae durante el equilibrado NPT; por eso el desplazamiento "
                "acumulado del soluto respecto de la pose inicial no esta "
                "acotado por los restraints." if es else
                "The reference of the positional restraints of each stage was "
                "the final structure of the stage before (not the initial "
                "structure), as in Amber tutorial 38, because the box shrinks "
                "during the NPT equilibration; the cumulative displacement of "
                "the solute from the initial pose is therefore not bounded by "
                "the restraints.")
            # F536: only if a stage really was split by a box-change restart
            split = _box_restart_stages(d.work)
            if split:
                P.append(
                    f"{len(split)} etapa(s) de equilibrado se partieron en "
                    f"tramos al reiniciarse tras un corte de pmemd.cuda por "
                    f"cambio de caja; la referencia de cada tramo fue el "
                    f"restart parcial del tramo anterior, y la composicion en "
                    f"tramos esta en rep*/eqN.prov ({', '.join(split)})."
                    if es else
                    f"{len(split)} equilibration stage(s) were split into "
                    f"stretches when restarted after a pmemd.cuda box-change "
                    f"halt; the reference of each stretch was the partial "
                    f"restart of the stretch before, and the composition in "
                    f"stretches is in rep*/eqN.prov ({', '.join(split)}).")

        if stages:
            weights = " -> ".join(_num(w) for w in stages)
            per_stage = (_num(float(eqps) / len(stages)) if eqps else "?")
            # F386: the last stage is unrestrained only if its weight is 0
            if float(stages[-1]) > 0:
                last = (f"el ultimo tramo conservo restraints de "
                        f"{_num(stages[-1])} kcal/mol A^2" if es else
                        f"the last stage kept restraints of "
                        f"{_num(stages[-1])} kcal/mol A^2")
            else:
                last = ("el ultimo tramo corrio sin restraints" if es else
                        "the last stage ran without restraints")
            P.append(
                f"El equilibrado se hizo en {len(stages)} tramos de {per_stage} ps "
                 f"a presion constante, liberando los restraints de forma "
                 f"escalonada ({weights} kcal/mol A^2); {last}." if es else
                 f"Equilibration was performed in {len(stages)} stages of "
                 f"{per_stage} ps at constant pressure, releasing the positional "
                 f"restraints stepwise ({weights} kcal/mol A^2); {last}.")
        # F566: the unrestrained NPT stage of a bilayer, with its source
        memb_ps = e.get("membrane_eq_ps")
        if e.get("membrane_eq_stage") and memb_ps:
            cite("amber-tutorial38", "membrane-best-practices")
            ns = _num(float(memb_ps) / 1000.0)
            P.append(
                f"Despues, el sistema se simulo {ns} ns sin restraints "
                f"posicionales a presion constante, con el mismo barostato que "
                f"la produccion, para equilibrar la caja, como en el tutorial "
                f"38 de Amber (5 ns de NPT antes de la produccion; el mismo "
                f"tutorial anota que el area por lipido y el espesor se "
                f"estabilizan a > 50 ns, y las mezclas de lipidos pueden "
                f"necesitar 100+ ns segun Smith, Klauda y Sodt 2019)." if es
                else
                f"The system was then simulated for {ns} ns without "
                f"positional restraints at constant pressure, with the same "
                f"barostat as production, to equilibrate the box, as in Amber "
                f"tutorial 38 (5 ns of NPT before production; the same "
                f"tutorial notes that area per lipid and thickness settle at "
                f"> 50 ns, and lipid mixtures can need 100+ ns according to "
                f"Smith, Klauda and Sodt 2019).")

        user_rst = e.get("restraints") or []
        if user_rst:
            P.append(_user_restraints_text(user_rst,
                                           e.get("restraint_stages") or [],
                                           es))

        if term == "langevin":
            cite("langevin")
            t_desc = (f"un termostato de Langevin (gamma = {_num(gam)} ps^-1)"
                      if es else
                      f"a Langevin thermostat (collision frequency "
                      f"{_num(gam)} ps^-1)")
        elif term == "berendsen":
            cite("berendsen")
            t_desc = ("un termostato de Berendsen" if es
                      else "a Berendsen thermostat")
        else:
            t_desc = d.missing("termostato", "thermostat")
        if baro == "mc":
            cite("mcbarostat")
            b_desc = ("un barostato Monte Carlo a 1 atm" if es
                      else "a Monte Carlo barostat at 1 atm")
        elif baro == "berendsen":
            b_desc = ("un barostato de Berendsen a 1 atm" if es
                      else "a Berendsen barostat at 1 atm")
        else:
            b_desc = d.missing("barostato", "barostat")

        # F392 (R2): with a bilayer molechestra imposes ntp=3 (x and y coupled, z
        # free: s11_mdinputs._barostat_block). It is THE specific claim of a
        # membrane paper and it was in no part of the text. It is read from
        # what was recorded and, failing that, from the ntp of md.in.
        ntp = d.extra("md-inputs", "ntp")
        if ntp is None:
            ntp = _protocol_ntp(d.work)
        if str(ntp) == "3":
            b_desc += (" con acoplamiento semi-isotropico (x e y acoplados, z "
                       "libre), que es como se simula una bicapa" if es else
                       " with semi-isotropic coupling (x and y coupled, z "
                       "free), which is how a bilayer is simulated")
            # F483/F521: the surface-tension block pmemd needs with ntp=3,
            # and the taup a membrane uses (read from what was recorded)
            # only if it was really written: read from md.in, or implied by
            # a run recorded after F521 (which always writes it)
            from .assembly import read_cntrl
            csurf = (read_cntrl(d.work / "md.in").get("csurften")
                     if (d.work / "md.in").is_file() else None)
            if str(csurf) == "3" or (csurf is None and "skinnb" in e):
                b_desc += (", con tension superficial nula entre las dos "
                           "interfaces (csurften=3, gamma_ten=0)" if es else
                           ", with zero surface tension on the two interfaces "
                           "(csurften=3, gamma_ten=0)")
            taup = e.get("taup_md")
            if baro == "berendsen" and taup:
                b_desc += (f" y un tiempo de relajacion de la presion de "
                           f"{_num(taup)} ps" if es else
                           f" and a pressure relaxation time of {_num(taup)} "
                           "ps")

        dt_fs = _num(float(dt) * 1000, 0) if dt else d.missing("paso de integracion", "timestep")
        s = (f"La produccion corrio a {t_txt} K con {t_desc} y {b_desc}, con un "
             f"paso de integracion de {dt_fs} fs" if es else
             f"Production was run at {t_txt} K with {t_desc} and {b_desc}, "
             f"using a {dt_fs} fs timestep")
        if hmr:
            cite("hmr")
            s += (", habilitado por reparticion de masas de hidrogeno (HMR, "
                  "3.024 uma)" if es else
                  ", enabled by hydrogen mass repartitioning (HMR, 3.024 amu)")
        s += ("; los enlaces con hidrogeno se restringieron con SHAKE y las "
              "interacciones electrostaticas de largo alcance se trataron con "
              f"PME, con un corte de {_num(cutoff)} A." if es else
              "; bonds involving hydrogen were constrained with SHAKE and "
              "long-range electrostatics were treated with PME, using a "
              f"{_num(cutoff)} A cutoff.")
        P.append(s)

        if reps and prod:
            s = (f"Se corrieron {reps} replicas independientes de "
                 f"{_num(prod)} ns cada una ({_num(float(prod) * int(reps))} ns "
                 f"en total)" if es else
                 f"{reps} independent replicas of {_num(prod)} ns each were "
                 f"run ({_num(float(prod) * int(reps))} ns in total)")
            if seeds:
                per_chunk = bool(e.get("chunk_seeds"))
                # F486: with equil_seeds the replica seed is only heating's
                eqrec = e.get("equil_seeds") or {}
                heat_ok = all(
                    (eqrec.get(f"rep{i}") or {}).get("heat") == int(x)
                    for i, x in enumerate(seeds, start=1))
                if eqrec and heat_ok:
                    where = (" en el calentamiento" if es else " for heating")
                elif eqrec:
                    # a heating kept from a run with other seeds (F486)
                    where = ""
                elif per_chunk:
                    where = (" en el calentamiento y el equilibrado" if es
                             else " for heating and equilibration")
                else:
                    where = ""
                s += (f", con semillas de numeros aleatorios "
                      f"{', '.join(str(x) for x in seeds)}{where}"
                      if es else
                      f", with random seeds "
                      f"{', '.join(str(x) for x in seeds)}{where}")
            if ntwx and dt:
                s += (f", guardando coordenadas cada "
                      f"{_num(int(ntwx) * float(dt))} ps" if es else
                      f", saving coordinates every "
                      f"{_num(int(ntwx) * float(dt))} ps")
            P.append(s + ".")
            eq_s = _equilibration_seeds(e, es, cite)
            if eq_s:
                P.append(eq_s)
            seeds_s = _production_seeds(e, es, cite)
            if seeds_s:
                P.append(seeds_s)

        _continued_production(d, P, es, cite)

        engine = e.get("engine") or "pmemd.cuda"
        ver = d.bin_ver(engine) or d.bin_ver("pmemd.cuda")
        cite("amber")
        P.append(f"Todas las simulaciones se hicieron con {engine}"
                  f"{f' (Amber {ver})' if ver else ''}." if es else
                  f"All simulations were carried out with {engine}"
                  f"{f' (Amber {ver})' if ver else ''}.")
        m1 = e.get("mini1_engine") or "same"
        gpu = ("cuda" in engine or "hip" in engine)
        on_cpu = (gpu and m1 == "auto") or (
            m1 not in ("auto", "same", engine)
            and "cuda" not in m1 and "hip" not in m1)
        if on_cpu and e.get("minimisation_cpu"):
            # F535: a membrane minimised mini1-3 on the CPU (tutorial 38)
            P[-1] = P[-1][:-1] + (
                ", salvo la minimizacion completa, que se corrio en CPU "
                "(doble precision)." if es else
                ", except the whole minimisation, which was run on the CPU "
                "(double precision).")
        elif on_cpu:
            P[-1] = P[-1][:-1] + (
                ", salvo la primera minimizacion, que se corrio en CPU "
                "(doble precision)." if es else
                ", except the first minimisation, which was run on the CPU "
                "(double precision).")


def _box_restart_stages(work: Path) -> list[str]:
    """F536: the rep*/eqN of this work dir whose .prov records a box-change
    restart (a 'stretch ... status=box-halt' line), sorted."""
    out = []
    for prov in sorted(Path(work).glob("rep*/eq*.prov")):
        try:
            text = prov.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if any(line.startswith("stretch ") and "status=box-halt" in line
               for line in text.splitlines()):
            out.append(f"{prov.parent.name}/{prov.stem}")
    return out


def _equilibration_seeds(e: dict, es: bool, cite) -> str:
    """F486: the ig of the equilibration stages, told as they ran.

    Since F486 heat keeps the seed of the replica and every eq stage has its
    own ig (equil_seeds, rule in molechestra/seeds.py). Stages that ran before
    that, under production chunks that were kept, keep the ig they ran with
    (the replica seed): then the text says how many."""
    from . import seeds as seed_rule

    rec = e.get("equil_seeds") or {}
    if not rec:
        return ""
    cite("restart-seeds")
    n_eq = max((len(row) for row in rec.values()), default=1) - 1
    if n_eq < 1:
        return ""
    rule_es = (f"ig = s_r + {seed_rule.EQUIL_OFFSET} + n (s_r, la semilla de "
               f"la replica; n, el numero de etapa)")
    rule_en = (f"ig = s_r + {seed_rule.EQUIL_OFFSET} + n (s_r, the seed of the "
               f"replica; n, the stage number)")
    # Stages kept as they ran (F486): counted by md-inputs (equil_seeds_kept,
    # values other than the rule gives now, e.g. run before F486 or with other
    # --seeds) or, for a record without that count, stages that share their ig
    # with another stage of the same replica. Then the rule is not claimed for
    # them: only how many there are and that state.json has every value.
    kept = int(e.get("equil_seeds_kept") or 0)
    if not kept:
        for row in rec.values():
            vals = list(row.values())
            kept += sum(1 for v in vals if vals.count(v) > 1)
    if kept:
        total = sum(len(row) for row in rec.values())
        if kept >= total:
            return (f"Las {total} etapas de calentamiento y equilibrado ya "
                    f"estaban corridas y conservaron la semilla con la que "
                    f"corrieron (registrada por replica y etapa en "
                    f"state.json)." if es else
                    f"All {total} heating and equilibration stages had "
                    f"already run and kept the seed they ran with (recorded "
                    f"per replica and stage in state.json).")
        return (f"De las {total} etapas de calentamiento y equilibrado, "
                f"{kept} ya estaban corridas y conservaron la semilla con la "
                f"que corrieron; el resto uso una semilla propia por etapa, "
                f"{rule_es}; todas registradas por replica y etapa en "
                f"state.json." if es else
                f"Of the {total} heating and equilibration stages, {kept} "
                f"had already run and kept the seed they ran with; the rest "
                f"used a seed of their own per stage, {rule_en}; all of them "
                f"recorded per replica and stage in state.json.")
    raised = int(e.get("equil_seeds_raised") or 0)
    tail = ((f" ({raised} corridas hacia arriba para no repetir una ya "
             f"usada)" if es else
             f" ({raised} raised to avoid repeating one already used)")
            if raised else "")
    return (f"Cada una de las {n_eq} etapas de equilibrado uso su propia "
            f"semilla, distinta de la del calentamiento y de las de la "
            f"produccion: {rule_es}{tail}, registradas en state.json, porque "
            f"cada etapa arranca del restart de la anterior y el restart no "
            f"guarda el estado del generador de numeros aleatorios."
            if es else
            f"Each of the {n_eq} equilibration stages used its own seed, "
            f"different from that of heating and from those of production: "
            f"{rule_en}{tail}, recorded in state.json, because every stage "
            f"starts from the restart of the one before and the restart does "
            f"not carry the state of the pseudo-random generator.")


def _production_seeds(e: dict, es: bool, cite) -> str:
    """F485: the ig of the production of the first batch, told as it was.

    Since F485 every production chunk has its own ig (chunk_seeds, rule in
    molechestra/seeds.py). A record older than that has none, and its chunks ran
    with the replica seed: with more than one chunk that is said, not hidden.
    """
    rec = e.get("chunk_seeds") or {}
    chunks = int(e.get("chunks") or 1)
    if rec:
        cite("restart-seeds")
        n_ig = sum(len(row) for row in rec.values())
        raised = int(e.get("chunk_seeds_raised") or 0)
        per = max((len(row) for row in rec.values()), default=1)
        # chunks finished with a script older than F485 ran with the replica
        # seed: then the per-chunk claim holds only for the rest
        reused = int(e.get("chunk_seeds_reused") or 0)
        if reused:
            n_ig = len({v for row in rec.values() for v in row.values()})
            # F486: with equil_seeds the replica seed is heating's only
            same_es, same_en = (("la misma del calentamiento",
                                 "the same as heating")
                                if e.get("equil_seeds") else
                                ("la misma del equilibrado",
                                 "the same as the equilibration"))
            return (
                f"La produccion se corrio en {per} tramos por replica; "
                f"{reused} tramos ya corridos antes usaron la semilla de su "
                f"replica ({same_es}) y el resto uso una "
                f"semilla propia por tramo, ig = s_r + k (s_r, la semilla de "
                f"la replica; k, el numero de tramo): {n_ig} valores distintos "
                f"en total, registrados por replica y tramo en state.json."
                if es else
                f"Production was run in {per} chunks per replica; {reused} "
                f"chunks run earlier used the seed of their replica ({same_en}) "
                f"and the rest used a seed of their own "
                f"per chunk, ig = s_r + k (s_r, the seed of the replica; k, the "
                f"chunk number): {n_ig} distinct values in total, recorded per "
                f"replica and chunk in state.json.")
        if per <= 1:
            head = ("La produccion corrio con una semilla propia, distinta de "
                    "la del equilibrado: ig = s_r + 1 (s_r, la semilla de la "
                    "replica)" if es else
                    "Production ran with a seed of its own, different from "
                    "that of the equilibration: ig = s_r + 1 (s_r, the seed of "
                    "the replica)")
        else:
            head = (f"La produccion se corrio en {per} tramos por replica y "
                    f"cada tramo de produccion uso su propia semilla, "
                    f"ig = s_r + k (s_r, la semilla de la replica; k, el "
                    f"numero de tramo), {n_ig} semillas distintas entre si y "
                    f"de las del calentamiento y el equilibrado" if es else
                    f"Production was run in {per} chunks per replica and each "
                    f"production chunk used its own seed, ig = s_r + k (s_r, "
                    f"the seed of the replica; k, the chunk number), {n_ig} "
                    f"seeds different from each other and from those of "
                    f"heating and equilibration")
        tail = ((f" ({raised} corridas hacia arriba para no repetir una ya "
                 f"usada)" if es else
                 f" ({raised} raised to avoid repeating one already used)")
                if raised else "")
        return head + tail + (", registradas en state.json, porque el restart "
                              "no guarda el estado del generador de numeros "
                              "aleatorios." if es else
                              ", recorded in state.json, because the restart "
                              "does not carry the state of the pseudo-random "
                              "generator.")
    if chunks > 1:
        return (f"La produccion se corrio en {chunks} tramos por replica, que "
                f"compartieron la semilla de su replica." if es else
                f"Production was run in {chunks} chunks per replica, which "
                f"shared the seed of their replica.")
    return ""


def _continued_production(d: Data, P: list, es: bool, cite) -> None:
    """Production run in batches ('molechestra continue', F471).

    200 ns that are 100 + 100 are not the same thing as 200 ns in one run: the
    reader has to be told, and told with how much was in each batch and with
    which seeds, because the seed changes between segments (the restart does
    not carry the state of the random number generator).
    """
    hist = d.meta.get("continuations") or []
    if not hist:
        return
    cite("restart-seeds")
    total = sum(float(h.get("ns_added") or 0.0) for h in hist)
    first = hist[0]
    # F488/F489: how long the FIRST batch was, per replica. Records older
    # than F489 have no ns_before_by_replica: the per-replica value is in
    # `replicas` (their single ns_before was the minimum). Unknown (null) is
    # said as unknown, and replicas at different points give a range.
    by = first.get("ns_before_by_replica")
    if by is None:
        by = {r.get("rep"): r.get("ns_before")
              for r in first.get("replicas") or []} or {
            "all": first.get("ns_before")}
    vals = list(by.values())
    if any(v is None for v in vals):
        lo = hi = None
    else:
        lo, hi = min(float(v) for v in vals), max(float(v) for v in vals)
    added = " + ".join(_num(float(h.get("ns_added") or 0.0)) for h in hist)
    if lo is None:
        batches = (f"{len(hist) + 1} tandas: una primera cuya duracion no se "
                   f"midio (falta el .out de alguna pieza, o se continuo desde "
                   f"el restart de otra corrida) + {added} ns" if es else
                   f"{len(hist) + 1} batches: a first one whose length was "
                   f"not measured (a piece without its .out, or a "
                   f"continuation from the restart of another run) + {added} "
                   f"ns")
    else:
        first_txt = _num(lo) if lo == hi else f"{_num(lo)}-{_num(hi)}"
        batches = (f"{len(hist) + 1} tandas de {first_txt} + {added} ns"
                   + (" (la primera, segun la replica)" if lo != hi else "")
                   if es else
                   f"{len(hist) + 1} batches of {first_txt} + {added} ns"
                   + (" (the first one, depending on the replica)"
                      if lo != hi else ""))
    # F485: since then every chunk has its own ig (chunk_seeds). A segment
    # recorded before that has none: its chunks shared the segment seed, and
    # the text says so instead of claiming otherwise.
    new = [h for h in hist if h.get("chunk_seeds")]
    old = [h for h in hist if not h.get("chunk_seeds")]
    seeds = ", ".join(", ".join(str(x) for x in (h.get("seeds") or []))
                      for h in new)
    old_seeds = ", ".join(", ".join(str(x) for x in (h.get("seeds") or []))
                          for h in old)
    n_ig = sum(len(row) for h in new for row in h["chunk_seeds"].values())
    raised = sum(int(h.get("chunk_seeds_raised") or 0) for h in new)
    s = (f"La produccion de cada replica NO se corrio de un tirón: se hizo en "
         f"{batches}, continuando cada "
         f"una desde el restart (coordenadas y velocidades) de la anterior "
         f"con irest=1 y ntx=5" if es else
         f"Production for each replica was NOT run in a single stretch: it "
         f"was done in {batches}, "
         f"each one continuing from the restart (coordinates and velocities) "
         f"of the previous one with irest=1 and ntx=5")
    if new:
        s += (f"; cada tramo de produccion de esas tandas uso su propia "
              f"semilla, ig = s_r + k (s_r, la semilla de la replica en la "
              f"tanda: {seeds}; k, el numero global del tramo), {n_ig} "
              f"semillas distintas entre si y de las ya usadas, registradas "
              f"por replica y tramo en state.json"
              f"{f' ({raised} corridas hacia arriba para no repetir una ya usada)' if raised else ''}"
              f", porque el archivo de restart no guarda el estado del "
              f"generador de numeros aleatorios y repetir ig reproduciria la "
              f"misma secuencia de fuerzas de Langevin" if es else
              f"; each production chunk of those batches used its own seed, "
              f"ig = s_r + k (s_r, the seed of the replica in that batch: "
              f"{seeds}; k, the global chunk number), {n_ig} seeds different "
              f"from each other and from those already used, recorded per "
              f"replica and chunk in state.json"
              f"{f' ({raised} raised to avoid repeating one already used)' if raised else ''}"
              f", because the restart file does not carry the state of the "
              f"pseudo-random generator and repeating ig would replay the "
              f"same sequence of Langevin forces")
    P.append(s + ".")
    if old_seeds:
        multi = any(int(h.get("chunks") or 1) > 1 for h in old)
        P.append(
            (f"En {'la tanda' if len(old) == 1 else 'las tandas'} con "
             f"semillas {old_seeds} cada replica recibio una semilla por "
             f"tanda" + (", que compartieron todos sus tramos: tramos "
                         "consecutivos de una replica se reiniciaron con el "
                         "mismo ig" if multi else "") + ".") if es else
            (f"In the {'batch' if len(old) == 1 else 'batches'} with seeds "
             f"{old_seeds} each replica got one seed per batch"
             + (", shared by all of its chunks: consecutive chunks of a "
                "replica were restarted with the same ig" if multi else "")
             + "."))
    if total and lo is not None:
        if lo == hi:
            P.append(
                f"El total por replica es {_num(lo + total)} ns." if es else
                f"The total per replica is {_num(lo + total)} ns.")
        else:
            P.append(
                f"El total por replica esta entre {_num(lo + total)} y "
                f"{_num(hi + total)} ns." if es else
                f"The total per replica is between {_num(lo + total)} and "
                f"{_num(hi + total)} ns.")


#: cpptraj algorithm -> how it is named in a methods section, and its paper.
#: DBSCAN and DPeaks are published algorithms and the manual cites them
#: (Amber 2025 Reference Manual, p. 853: Ester et al. for DBSCAN, Rodriguez
#: and Laio for DPeaks); hierarchical agglomerative and K-means are classical
#: and the manual cites nobody for them, so neither does this.
CLUSTER_NAMES: dict[str, tuple[str, str]] = {
    "hieragglo": ("agrupamiento jerarquico aglomerativo",
                  "hierarchical agglomerative clustering"),
    "kmeans": ("K-means", "K-means"),
    "dbscan": ("DBSCAN (Ester et al.)", "DBSCAN (Ester et al.)"),
    "dpeaks": ("picos de densidad (Rodriguez y Laio)",
               "density peaks (Rodriguez and Laio)"),
}

#: cpptraj metric -> how it is named
CLUSTER_METRICS: dict[str, tuple[str, str]] = {
    "rms": ("RMSD", "RMSD"),
    "srmsd": ("RMSD corregido por simetria", "symmetry-corrected RMSD"),
    "dme": ("RMSD de matriz de distancias (DME)",
            "distance-matrix RMSD (DME)"),
    "qrmsd": ("RMSD por cuaterniones", "quaternion RMSD"),
}

#: keys of `analysis.clustering.settings` that are reported as 'key value'
CLUSTER_REPORTED = ("clusters", "linkage", "epsilon", "minpoints", "maxit",
                    "choosepoints", "distancecut", "densitycut", "bestrep",
                    "savenreps", "sieveseed", "sieve_restore", "repsilon")


#: the `preparation` values a default run writes: saying them adds nothing
PREP_DEFAULTS = {"autoimage": "autoimage", "fit_mask": "@CA,C,N",
                 "rmsf_mask": "@CA", "pca_mask": "@CA",
                 "rmsd_atoms": "&!@/H", "contact_atoms": "&!@/H",
                 "rmsd_reference": "start"}


def _preparation_sentence(prep: dict, es: bool) -> str:
    """What the trajectory the analyses read was made of (F990-F995).

    Only what DIFFERS from the usual preparation. The default -water and box
    ions stripped, bare `autoimage`, backbone fit, CA fluctuation, heavy-atom
    RMSD- is the one described in the methods of the protocol; a run that
    departs from it is measuring something else and has to say so."""
    if not prep:
        return ""
    bits_es, bits_en = [], []
    water = str(prep.get("keep_water") or "")
    if water and not water.startswith("stripped"):
        bits_es.append(f"el solvente NO se elimino ({water})")
        bits_en.append(f"the solvent was NOT stripped ({water})")
    for key, label_es, label_en in (
            ("autoimage", "el imaging", "imaging"),
            ("fit_mask", "los atomos del ajuste", "the fit atoms"),
            ("rmsf_mask", "los atomos del RMSF", "the RMSF atoms"),
            ("pca_mask", "los atomos del PCA", "the PCA atoms"),
            ("rmsd_atoms", "los atomos del RMSD sin ajuste",
             "the atoms of the RMSD without fitting"),
            ("contact_atoms", "los atomos de los contactos",
             "the contact atoms"),
            ("rmsd_reference", "la referencia del RMSD",
             "the RMSD reference")):
        v = prep.get(key)
        if v and v != PREP_DEFAULTS.get(key):
            bits_es.append(f"{label_es}: {v}")
            bits_en.append(f"{label_en}: {v}")
    # ALWAYS said, in both directions: mass-weighted superposition is not
    # the default of the field (in GROMACS `covar -mwa` is opt-in), so a
    # methods section that only mentions it when it is turned OFF leaves the
    # reader to assume the other one (scientific review, 2026-12-30)
    if prep.get("fits_mass_weighted") is False:
        bits_es.append("los ajustes NO se pesaron por masa")
        bits_en.append("the fits were NOT mass-weighted")
    elif prep.get("fits_mass_weighted") is True:
        bits_es.append("las superposiciones se pesaron por masa")
        bits_en.append("the superpositions were mass-weighted")
    if prep.get("extra_reference"):
        bits_es.append(f"referencia externa adicional: "
                       f"{prep['extra_reference']}")
        bits_en.append(f"additional external reference: "
                       f"{prep['extra_reference']}")
    if not bits_es:
        return ""
    return (("Los analisis se midieron asi: " + "; ".join(bits_es) + ".")
            if es else
            ("The analyses were measured as follows: "
             + "; ".join(bits_en) + "."))


def _cluster_sentence(cs: dict, es: bool) -> str:
    """One sentence saying WHICH clustering produced the tables.

    "clustering with cpptraj" is not a method: hierarchical agglomerative
    with a fixed count and DBSCAN on the same trajectory give different
    tables, and the parameters are part of the result."""
    algo = CLUSTER_NAMES.get(cs.get("algorithm"), (cs.get("algorithm"),) * 2)
    metric = CLUSTER_METRICS.get(cs.get("metric"), (cs.get("metric"),) * 2)
    if cs.get("clustered") is False:
        # F946: a --cluster-kdist pass writes the plot used to CHOOSE the
        # DBSCAN parameters and clusters nothing. Reporting it as a DBSCAN
        # would describe a result that does not exist.
        return ("Solo se escribio el grafico K-dist (K = "
                f"{cs.get('kdist')}) para elegir los parametros de DBSCAN: "
                "en esa pasada no se hizo ningun clustering." if es else
                f"Only the K-dist plot (K = {cs.get('kdist')}) was written, "
                "to choose the DBSCAN parameters: no clustering was done in "
                "that pass.")
    bits = [f"{k} {cs[k]}" for k in CLUSTER_REPORTED if cs.get(k) is not None]
    for k in ("randompoint", "noise", "gauss", "random_sieve"):
        if cs.get(k):
            bits.append(k)
    fit = (cs.get("fit") or {}).get("ligand")
    sieve = cs.get("sieve")
    i = 0 if es else 1
    txt = (f"El clustering se hizo con {algo[i]} sobre el {metric[i]}"
           if es else
           f"Clustering used {algo[i]} on the {metric[i]}")
    if cs.get("mass_weighted"):
        txt += " pesado por masa" if es else ", mass-weighted"
    # F945: only a metric that honours `nofit` groups by the position. With
    # dme or qrmsd the rotation and the translation are gone and what is left
    # is the internal conformation, however the flags were written.
    if fit == "nofit":
        txt += (" sin reajuste (nofit), de modo que agrupa por la POSICION "
                "de la molecula en el sitio" if es else
                " without re-fitting (nofit), so it groups by the POSITION "
                "of the molecule in the site")
    elif fit and fit != "fit":
        txt += (f" ({fit}), de modo que agrupa por la conformacion interna "
                "de la molecula" if es else
                f" ({fit}), so it groups by the internal conformation of the "
                "molecule")
    if bits:
        txt += (f" ({', '.join(bits)})" if es else f" ({', '.join(bits)})")
    if isinstance(sieve, int) and sieve > 1:
        txt += (f", tamizando 1 de cada {sieve} cuadros y asignando el resto "
                "despues" if es else
                f", sieving 1 frame in {sieve} and assigning the rest "
                "afterwards")
    return txt + "."


def _sec_analysis(d: Data, P: list, cite, es: bool, cited) -> None:
    """F406: what `analyze` measured: RMSD, clustering, MM/GBSA, NAC.

    Taken out of `_text`, which had 1094 lines and a complexity of 356.
    It writes into `P` and marks citations with `cite`; it returns nothing.
    """
    # -------------------------------------------------------------- analysis
    if d.analysis:
        cite("cpptraj")
        done = d.analysis.get("analyses") or []
        v = d.bin_ver("cpptraj")
        names = {"rmsd": "RMSD", "rmsf": "RMSF",
                   "pca": "analisis de componentes principales" if es
                          else "principal component analysis",
                   "cluster": "clustering de los modos de union" if es
                              else "binding-mode clustering",
                   "dist": "distancias reactivas" if es
                           else "reactive distances",
                   "hbonds": "puentes de hidrogeno" if es
                             else "hydrogen bonds",
                   "contacts": "contactos del sitio" if es
                               else "binding-site contacts",
                   "mmgbsa": "MM/GBSA",
                   "natcontacts": "fraccion de contactos nativos (Q)" if es
                                  else "fraction of native contacts (Q)"}
        if d.analysis.get("no_ligand"):
            # F168: without a ligand the clustering is of the backbone only and
            # 'dist' is a pair given by hand, not a reaction coordinate
            names["cluster"] = ("clustering conformacional del backbone"
                                  if es else "backbone conformational "
                                  "clustering")
            names["dist"] = ("distancias entre los pares de atomos "
                               "indicados" if es else "distances between "
                               "the specified atom pairs")
        listing = ", ".join(names.get(h, h) for h in done)
        P.append(f"Los analisis se hicieron con CPPTRAJ"
                  f"{f' {v}' if v else ''}: {listing}." if es else
                  f"Analyses were performed with CPPTRAJ"
                  f"{f' {v}' if v else ''}: {listing}.")

        # F940: WHICH clustering. "clustering with cpptraj" is not a method:
        # hierarchical agglomerative with a fixed count and DBSCAN on the
        # same trajectory give different tables, and the parameters are part
        # of the result.
        cs = d.analysis.get("cluster_settings") if "cluster" in done else None
        if cs:
            P.append(_cluster_sentence(cs, es))

        # F990-F995: what the analysis was measured ON. Only said when it is
        # NOT the usual one: a methods section that repeats the default of
        # every run adds noise, but a trajectory that KEPT its water, or one
        # imaged around another anchor, or a fit on other atoms, is another
        # measurement and the reader cannot tell from the numbers.
        prep = d.analysis.get("preparation") or {}
        s = _preparation_sentence(prep, es)
        if s:
            P.append(s)

        nc = d.analysis.get("natcontacts") if "natcontacts" in done else None
        if nc:
            g = nc.get("groups") or []
            scope_es = (f"dentro de {g[0]}" if len(g) == 1
                      else f"entre {g[0]} y {g[1]}")
            scope_en = (f"within {g[0]}" if len(g) == 1
                      else f"between {g[0]} and {g[1]}")
            first = bool(nc.get("ref_first_frame"))
            ref_es = ("el primer frame de cada replica" if first
                      else "la estructura de referencia")
            ref_en = ("the first frame of each replica" if first
                      else "the reference structure")
            off = nc.get("resoffset")
            if isinstance(off, int):
                exc_es = (f" excluyendo los pares de residuos separados por "
                          f"{off} o menos posiciones en la secuencia")
                exc_en = (f", excluding residue pairs {off} or fewer "
                          f"positions apart in sequence")
            else:
                exc_es = (" excluyendo solo los pares dentro de un mismo "
                          "residuo")
                exc_en = ", excluding only pairs within the same residue"
            P.append(
                f"Los contactos nativos {scope_es} (accion nativecontacts de "
                f"CPPTRAJ) se definieron como los pares de atomos pesados a "
                f"menos de {nc.get('distance')} A en {ref_es}{exc_es}. Con "
                f"el mismo corte duro se evaluo cada frame; Q es la fraccion "
                f"de los contactos nativos presentes." if es else
                f"Native contacts {scope_en} (CPPTRAJ nativecontacts action) "
                f"were defined as heavy-atom pairs closer than "
                f"{nc.get('distance')} A in {ref_en}{exc_en}. Each frame was "
                f"evaluated with the same hard cutoff; Q is the fraction of "
                f"native contacts present.")

        site = (d.analysis.get("topology") or {}).get("site_residues")
        if site:
            P.append(
                f"El RMSD del ligando se reporta ademas referido al sitio de "
                 f"union ({len(site)} residuos con algun atomo a menos de "
                 f"{(d.analysis['topology'].get('site_radius'))} A del ligando "
                 f"en la estructura de referencia), realineando sobre esos "
                 f"residuos." if es else
                 f"Ligand RMSD is additionally reported relative to the "
                 f"binding site ({len(site)} residues with any atom within "
                 f"{(d.analysis['topology'].get('site_radius'))} A of the "
                 f"ligand in the reference structure), re-aligning on those "
                 f"residues.")

        # without a ligand there is no NAC: 'dist' is a pair given by hand
        # (F168)
        nac = (None if d.analysis.get("no_ligand")
               else _first_nac(d.analysis))
        if nac:
            cite("nac")
            span = nac.get("angle_range")
            if span:
                P.append(
                    f"La poblacion de conformaciones de ataque cercano (NAC) "
                     f"se definio con los dos criterios: distancia reactiva por "
                     f"debajo de {nac.get('cutoff_dist')} A **y** angulo entre "
                     f"{_num(span[0], 0)} y {_num(span[1], 0)} grados." if es
                     else
                     f"The near-attack-conformation (NAC) population was "
                     f"defined using both criteria: reactive distance below "
                     f"{nac.get('cutoff_dist')} A **and** angle between "
                     f"{_num(span[0], 0)} and {_num(span[1], 0)} degrees.")
            else:
                P.append(
                    f"La geometria productiva se definio solo por la "
                     f"distancia reactiva (< {nac.get('cutoff_dist')} A), que "
                     f"sobreestima la poblacion reactiva." if es else
                     f"Productive geometry was defined by the reactive "
                     f"distance alone (< {nac.get('cutoff_dist')} A), which "
                     f"overestimates the reactive population.")

        conv = d.analysis.get("convergence") or {}
        if conv:
            cite("bloques", "convergencia")
            if conv.get("per_observable"):
                cite("incertidumbre")
            parts = []
            if conv.get("within_replica"):
                parts.append(
                    "el error dentro de cada replica se corrigio por "
                     "correlacion temporal con block averaging, que da la "
                     "ineficiencia estadistica g y el numero de muestras "
                     "independientes n/g de cada observable (el plateau de "
                     "la curva se juzgo con un criterio propio: el ultimo "
                     "punto contra el de dos duplicaciones antes, dentro de "
                     "sus errores de Flyvbjerg y Petersen sumados en "
                     "cuadratura; ese criterio puede aceptar una curva que "
                     "aun no se aplano, asi que g puede estar subestimado "
                     "aun donde no se lo marca como cota)"
                     if es else
                     "within-replica errors were corrected for time "
                     "correlation by block averaging, which gives the "
                     "statistical inefficiency g and the number of "
                     "independent samples n/g of each observable (the "
                     "plateau was judged with our own criterion: the last "
                     "point against the one two doublings earlier, within "
                     "their Flyvbjerg-Petersen errors added in quadrature; "
                     "it can accept a curve that has not yet levelled off, "
                     "so g may be underestimated even where it is not "
                     "flagged as a bound)")
                sp = sorted({k for k, v in (conv.get("per_observable")
                                            or {}).items()
                             if v.get("no_plateau")})
                if sp:
                    # F139: without a plateau, n/g is an upper bound
                    parts.append(
                        "para " + ", ".join(sp) + " la curva de block "
                        "averaging no llego al plateau, o no tenia puntos "
                        "para evaluarlo, en al menos una replica, asi que g "
                        "es una cota inferior y n/g una cota superior"
                        if es else
                        "for " + ", ".join(sp) + " the block-averaging curve "
                        "did not reach, or could not be tested for, a "
                        "plateau in at least one replica, so g is a lower "
                        "bound and n/g an upper bound")
            if conv.get("across_replicas"):
                n = max(v["n_replicas"]
                        for v in conv["across_replicas"].values())
                parts.append(
                    f"los intervalos de confianza al 95 % entre replicas se "
                     f"calcularon con la t de Student (n = {n}) y con "
                     f"bootstrap percentil de semilla fija" if es else
                     f"95 % confidence intervals across replicas were computed "
                     f"with Student's t (n = {n}) and a fixed-seed percentile "
                     f"bootstrap")
            if conv.get("cosine_content"):
                cite("cosine")
                parts.append(
                    "y se calculo el cosine content de los componentes "
                     "principales para descartar los modos dominados por "
                     "difusion" if es else
                     "and the cosine content of the principal components was "
                     "computed to identify modes dominated by random diffusion")
            if parts:
                P.append(("Para la incertidumbre: " if es
                          else "Regarding uncertainty: ")
                         + "; ".join(parts) + ".")

        mg = d.analysis.get("mmgbsa") or {}
        if mg:
            cite("mmgbsa")
            P.append(
                f"Las energias MM/GBSA se calcularon con MMPBSA.py sobre una "
                 f"unica trayectoria, con el modelo GB igb={mg.get('igb')} y "
                 f"radios {mg.get('radii')}, a una concentracion de sal de "
                 f"{mg.get('saltcon')} M, sin termino entropico. Estos valores "
                 f"NO son energias libres de union y solo se usan de forma "
                 f"comparativa." if es else
                 f"MM/GBSA energies were computed with MMPBSA.py using the "
                 f"single-trajectory approach, GB model igb={mg.get('igb')} "
                 f"with {mg.get('radii')} radii, at a salt concentration of "
                 f"{mg.get('saltcon')} M, without an entropy term. These "
                 f"values are NOT binding free energies and are used only "
                 f"comparatively.")
            # --extra-ligand: WHICH molecule the dG is of. The two treatments
            # give very different numbers (the lab server, same system: -3.1 vs -10.2
            # kcal/mol), so a methods section that does not say which one was
            # used is describing an unknown quantity.
            side = mg.get("extra_ligands_in")
            if side:
                P.append(
                    "El sistema tiene mas de un ligando en el sitio: el ΔG "
                    + ("es el del CONJUNTO entero (mascara "
                       f"`{mg.get('ligand')}`, `--mmgbsa-extra-ligand "
                       "ligand`), no el de ninguna de las moleculas por "
                       "separado" if side == "ligand" else
                       f"es el de `{mg.get('ligand')}` con el resto del "
                       "conjunto como parte del RECEPTOR "
                       "(`--mmgbsa-extra-ligand receptor`), asi que incluye "
                       "la interaccion entre los ligandos y no es el ΔG de "
                       "una corrida sin el otro ligando")
                    + ". No hay descomposicion publicada de esa energia por "
                      "ligando y no se la inventa."
                    if es else
                    "The system has more than one ligand in the site: the dG "
                    + ("is that of the WHOLE SET (mask "
                       f"`{mg.get('ligand')}`, `--mmgbsa-extra-ligand "
                       "ligand`), not that of either molecule on its own"
                       if side == "ligand" else
                       f"is that of `{mg.get('ligand')}` with the rest of the "
                       "set as part of the RECEPTOR "
                       "(`--mmgbsa-extra-ligand receptor`), so it includes "
                       "the interaction between the ligands and is not the dG "
                       "of a run without the other ligand")
                    + ". There is no published decomposition of that energy "
                      "per ligand and none is invented.")
            # F422: with --analyze-ligand each there is one dG per molecule,
            # and a methods section that described only the first one would
            # leave out half of what was computed
            per_ligand = d.analysis.get("mmgbsa_extra_lig") or {}
            if per_ligand:
                every = ", ".join([str(mg.get("analyte") or "")]
                                  + sorted(per_ligand))
                P.append(
                    f"Se calculo un ΔG POR LIGANDO ({every}), cada uno con el "
                    "resto del conjunto en SU receptor: son los ΔG de "
                    "analitos distintos, no las dos mitades de un ΔG."
                    if es else
                    f"One dG was computed PER LIGAND ({every}), each with the "
                    "rest of the set in ITS receptor: they are the dG of "
                    "different analytes, not the halves of a single dG.")


def _loop_model_text(info, es: bool) -> str | None:
    """F558: the modelled loop is ONE model, and the methods have to say how
    it was made and that it is kept (F555/F556, loops.py). `info` is the
    `modeled_loops` record of 'separate'; None when nothing was modelled."""
    if not isinstance(info, dict) or not info.get("n_residuos"):
        return None
    qc = info.get("qc") or {}
    n_att = len(qc.get("intentos") or []) or None
    seed = info.get("seed")
    prov = info.get("provenance") or {}
    vers = prov.get("versions") or {}
    threads = prov.get("cpu_threads")
    parts = [f"{name} {vers[k]}" for k, name in (("pdbfixer", "PDBFixer"),
                                                 ("openmm", "OpenMM"))
             if vers.get(k)]
    if threads:
        plural = "" if threads == 1 else "s"
        parts.append(f"{threads} hilo{plural} de CPU" if es
                     else f"{threads} CPU thread{plural}")
    stack = ", ".join(parts)
    attempts = qc.get("intentos") or []
    chosen = qc.get("elegido")
    pick = next((a for a in attempts if a.get("intento") == chosen), {})
    refined = pick.get("refinado", True)       # older records lack the flag
    # the seed reached PDBFixer only if its addMissingAtoms takes one
    # (loops._build); records from before the flag existed say nothing
    pdbfixer_seeded = info.get("pdbfixer_seeded", True)
    reused = bool(info.get("reused"))
    n = info["n_residuos"]
    if es:
        att = f"{n_att} intentos" if n_att else "varios intentos"
        if seed is None:
            sd = "sin semilla fija, por lo que no es reproducible"
        elif pdbfixer_seeded:
            sd = (f"semilla {seed} + i en el intento i, para PDBFixer y para "
                  "la colocacion de hidrogenos del refinado")
        else:
            sd = (f"semilla {seed} + i solo para la colocacion de hidrogenos "
                  "del refinado: esta version de PDBFixer no acepta semilla, "
                  "por lo que el modelo no es reproducible")
        how = ("se conservo el de menor energia entre los que pasaron ese "
               "control" if refined else
               "el refinado fallo y se conservo el primer modelo de PDBFixer "
               "sin refinar que paso ese control")
        keep = ("y se reutilizo en esta preparacion" if reused else
                "para reutilizarlo en las preparaciones posteriores del "
                "sistema con la misma entrada y el mismo --max-gap")
        return (
            f"Los {n} residuos reconstruidos son un unico modelo, no un dato "
            f"experimental. PDBFixer completo ademas las cadenas laterales "
            f"truncadas que hubiera en el resto de la proteina. Se "
            f"construyeron {att} "
            f"({sd}); cada uno se refino con OpenMM sobre la proteina sola, "
            "sin cofactor, ligandos, agua ni metales (campo de fuerza Amber14 "
            "en vacio; atomos pesados del cristal fijos; restricciones de "
            "quiralidad L y de omega trans; una minimizacion con repulsion "
            "blanda seguida de otra con Amber14 completo y corte no "
            "periodico de 10 A) y se reviso que no tuviera residuos D, "
            "enlaces peptidicos cis sin prolina, Ile/Thr con el CB invertido, "
            "metilos de Leu/Val intercambiados ni choques (incluidos los "
            f"hidrogenos); {how}. Las conformaciones del bucle no se "
            "muestrearon. El modelo se guardo en el directorio de trabajo "
            f"(loops_model.pdb, con su sha256 en state.json) {keep}; "
            "rehacerlo da el mismo bucle solo en la misma maquina con el "
            "mismo software" + (f" ({stack})" if stack else "") + ".")
    att = f"{n_att} attempts" if n_att else "several attempts"
    if seed is None:
        sd = "without a fixed seed, so it is not reproducible"
    elif pdbfixer_seeded:
        sd = (f"seed {seed} + i for attempt i, for PDBFixer and for the "
              "hydrogen placement of the refinement")
    else:
        sd = (f"seed {seed} + i only for the hydrogen placement of the "
              "refinement: this PDBFixer version takes no seed, so the model "
              "is not reproducible")
    how = ("the one with the lowest energy among those passing the check was "
           "kept" if refined else
           "the refinement failed and the first unrefined PDBFixer model "
           "passing the check was kept")
    keep = ("and reused in this preparation" if reused else
            "to be reused in later preparations of the system with the same "
            "input and --max-gap")
    return (
        f"The {n} rebuilt residues are a single model, not experimental "
        "data. PDBFixer also completed any truncated side chains elsewhere in "
        f"the protein. {att[0].upper() + att[1:]} were built ({sd}); each "
        "was refined with OpenMM on the protein alone, without cofactor, "
        "ligands, water or metals (Amber14 force field in vacuum; crystal "
        "heavy atoms fixed; L chirality and trans omega restraints; a "
        "soft-repulsion minimisation followed by one with the full Amber14 "
        "and a 10 A non-periodic cutoff) and checked for D residues, cis "
        "non-proline peptide bonds, Ile/Thr with an inverted CB, swapped "
        f"Leu/Val methyls and clashes (hydrogens included); {how}. The "
        "conformations of the loop were not sampled. The model was kept in "
        "the working directory (loops_model.pdb, with its sha256 in "
        f"state.json) {keep}; rebuilding it gives the same loop only on the "
        "same machine with the same software"
        + (f" ({stack})" if stack else "") + ".")


def _text(d: Data, lang: str) -> tuple[list[str], list[str]]:
    """Returns (paragraphs, citation keys used)."""
    es = lang == "es"
    P: list[str] = []
    cited: list[str] = []

    # the force-field keys arrive as tleap wrote them ('ff14SB') or in lower
    # case; they are normalised so that the citation is not lost silently
    _by_lower = {k.lower(): k for k in CITATIONS}

    def cite(*keys):
        for c in keys:
            k = _by_lower.get(str(c).lower()) if c else None
            if k and k not in cited:
                cited.append(k)

    # ------------------------------------------------------------ structure --
    if d.did("separate"):
        structure = d.arg("separate", "structure") or d.missing("archivo de estructura de partida",
                    "input structure file")
        name = Path(str(structure)).name
        chains = d.arg("separate", "chains")
        apo = bool(d.extra("separate", "apo"))
        cof = d.meta.get("cofactor_lib_resname") or d.arg(
            "separate", "cofactor_resname")
        frag = []
        if es:
            frag.append(f"El sistema se construyo a partir de `{name}`")
            if chains:
                frag.append(f", conservando unicamente la(s) cadena(s) {chains}")
            if cof and not apo:
                charge = d.meta.get("cofactor_charge")
                frag.append(f", con el cofactor {cof}")
                if charge is not None:
                    frag.append(f" (carga formal {int(charge):+d}, deducida de "
                                "los ordenes de enlace del mmCIF)")
            frag.append(".")
        else:
            frag.append(f"The system was built from `{name}`")
            if chains:
                frag.append(f", keeping only chain(s) {chains}")
            if cof and not apo:
                charge = d.meta.get("cofactor_charge")
                frag.append(f", including the {cof} cofactor")
                if charge is not None:
                    frag.append(f" (formal charge {charge:+d}, derived from the "
                                "mmCIF bond orders)")
            frag.append(".")
        P.append("".join(frag))

    # ----------------------------------------------------------------- gaps --
    gaps = d.arg("separate", "on_gaps")
    if gaps == "model":
        cite("pdbfixer")
        P.append("Los residuos faltantes de los bucles internos se "
                 "reconstruyeron con PDBFixer; los extremos N- y C-terminal no "
                 "modelados se dejaron como terminales cargados."
                 if es else
                 "Missing residues in internal loops were rebuilt with "
                 "PDBFixer; unmodelled N- and C-terminal tails were left as "
                 "charged termini.")
        loop_model = _loop_model_text(d.extra("separate", "modeled_loops"), es)
        if loop_model:
            P.append(loop_model)
    elif gaps == "ter":
        P.append("Los huecos de cadena se trataron como interrupciones (TER), "
                 "sin unir covalentemente los extremos."
                 if es else
                 "Chain breaks were treated as separate segments (TER), "
                 "without covalently joining the flanking residues.")

    _sec_metal_sites(d, P, cite, es)
    # -------------------------------------------------------- protonation ---
    if d.did("protonate"):
        from .s02_protonate import DEFAULT_PH
        ph = next((v for v in (d.extra("protonate", "ph"),
                               d.arg("protonate", "ph")) if v is not None),
                  DEFAULT_PH)
        cite("pdb2pqr", "propka")
        s = (f"Los estados de protonacion se asignaron a pH {_num(ph)} con "
             f"PDB2PQR/PROPKA3"
             if es else
             f"Protonation states were assigned at pH {_num(ph)} using "
             f"PDB2PQR/PROPKA3")
        ss = d.extra("protonate", "disulfides")
        if ss:
            s += (f", y se detectaron {len(ss)} puente(s) disulfuro"
                  if es else f", and {len(ss)} disulfide bridge(s) were detected")
        P.append(s + ".")

    # -------------------------------------------------------------- ligand --
    smiles = d.meta.get("ligand_smiles") or d.arg("ligprep", "smiles")
    if smiles:
        cite("rdkit")
        q = d.meta.get("ligand_formal_charge")
        seed = d.extra("ligprep", "seed") or d.arg("ligprep", "seed")
        s = (f"El ligando se genero en 3D desde el SMILES `{smiles}`"
             if es else
             f"The ligand was generated in 3D from the SMILES `{smiles}`")
        if q is not None:
            q_txt = ("neutro" if es else "neutral") if int(q) == 0 else                 f"{int(q):+d}"
            s += (f" (carga formal: {q_txt})" if es
                  else f" (formal charge: {q_txt})")
        s += (f" con RDKit (ETKDG, semilla {seed})" if es
              else f" with RDKit (ETKDG, seed {seed})") if seed else\
             (" con RDKit (ETKDG)" if es else " with RDKit (ETKDG)")
        s += _chemistry_source_text(d, es)
        P.append(s + ".")

    # ------------------------- --extra-ligand: the rest of the set (F327) ---
    _extra_ligands_methods(d, P, es)

    _sec_docking(d, P, cite, es)
    # ------------------------------------------------ modified amino acids --
    _modres_methods(d, P, cited, es)

    # ------------------------------------------------------ parameterisation
    # F165: without a ligand 'param' runs all the same (cofactor, residues,
    # metals), so having run 'param' does not mean there was a ligand
    no_lig = bool(d.meta.get("no_ligand") or d.extra("param", "no_ligand"))
    if no_lig:
        # F168: with a published cofactor (--cofactor nadph-ryde,
        # --cofactor-lib) 'param' does not write meta.cofactor_lib_resname; the
        # same thing as the structure sentence is looked at
        with_cof = bool(
            d.meta.get("cofactor_lib_resname")
            or d.extra("assemble", "cofactor_copies")
            or (d.arg("separate", "cofactor_resname")
                and not d.extra("separate", "apo")))
        P.append(
            "El sistema se armo sin ligando (proteina sola"
            + (" con su cofactor" if with_cof else "")
            + "): no hubo docking ni parametrizacion de ligando."
            if es else
            "The system was built without a ligand (protein only"
            + (" with its cofactor" if with_cof else "")
            + "): no docking or ligand parameterisation was performed.")
        cof_ff = d.meta.get("cofactor_ff")
        cof_q = d.meta.get("cofactor_charge_model")
        if cof_ff and cof_q:
            if cof_q == "resp":
                from . import resp as _resp
                cite(cof_ff, *_resp_citations())
                q_name = (f"RESP {_resp.METHOD.upper()}/{_resp.BASE}")
            else:
                cite(cof_ff, cof_q)
                q_name = {"abcg2": "ABCG2", "bcc": "AM1-BCC"}.get(cof_q,
                                                                  cof_q)
            P.append(
                f"El cofactor se parametrizo con {str(cof_ff).upper()} y "
                f"cargas {q_name} (antechamber/parmchk2 de AmberTools)."
                if es else
                f"The cofactor was parameterised with {str(cof_ff).upper()} "
                f"and {q_name} charges (antechamber/parmchk2, AmberTools).")
    if d.did("param") and not no_lig:
        ff = d.meta.get("cofactor_ff") or d.extra("param", "ff") or ""
        # `extra['ff']` is what the stage really resolved; the args are what
        # was asked for, and they may be missing (old runs) or come as a
        # string. The resolved one wins.
        resolved = str(d.extra("param", "ff") or "").lower()
        lig_ff = (resolved if resolved in ("gaff", "gaff2")
                  else (d.arg("param", "ff_ligand")
                        or ("gaff2" if d.arg("param", "gaff2") else "gaff")))
        # the level ACHIEVED (extra) wins over the one asked for (args): if the
        # RESP failed, the stage recorded the fallback that was really used
        model = (d.extra("param", "charge_model")
                  or d.arg("param", "charge_model") or "bcc")
        if model == "resp":
            cite(lig_ff, *_resp_citations())
            P.append(_ligand_resp_paragraph(
                lig_ff, d.extra("param", "resp_qm") or {},
                d.meta.get("cofactor_charge_model") == "resp", es))
        else:
            cite(lig_ff, model)
            q_name = {"abcg2": "ABCG2", "bcc": "AM1-BCC"}.get(model, model)
            P.append(
                f"El ligando se parametrizo con {lig_ff.upper()} y cargas "
                 f"{q_name} (antechamber/parmchk2 de AmberTools)."
                 if es else
                 f"The ligand was parameterised with {lig_ff.upper()} and "
                 f"{q_name} charges (antechamber/parmchk2, AmberTools).")
    if d.did("param"):
        ff = d.meta.get("cofactor_ff") or d.extra("param", "ff") or ""
        if ff and "ff" in str(ff) and str(ff) not in ("gaff", "gaff2"):
            P.append(
                f"Los parametros del cofactor provienen de {ff}; se declara "
                 "la mezcla de familias de campos de fuerza."
                 if es else
                 f"Cofactor parameters were taken from {ff}; the mixing of "
                 "force-field families is declared explicitly.")

    # --------------------------------------------------------------- system --
    if d.did("tleap"):
        prot_ff = d.extra("tleap", "protein_ff") or d.arg(
            "tleap", "protein_ff") or d.missing("campo de fuerza de la proteina", "protein force field")
        water = d.extra("tleap", "water") or d.arg("tleap", "water") or value("water")
        buf = d.extra("tleap", "buffer") or d.arg("tleap", "buffer")
        shape = d.arg("tleap", "box_shape", value("box_shape"))
        salt = d.extra("tleap", "salt_mM") or d.arg("tleap", "salt_mM")
        # F204: `tleap.n_waters` are the waters of the FIRST pass; the second
        # one swaps 2 for each salt pair and the prmtop ends up with fewer
        # (3ZDN_RR_loopv2_m1: 17044 recorded, 16952 in the prmtop, 46 pairs).
        # The prmtop count wins, which is the one the assembly table uses.
        waters = ((d.validation.get("counts") or {}).get("WAT")
                 or d.extra("tleap", "n_waters") or d.meta.get("n_waters"))
        pairs = d.extra("tleap", "nacl_pairs") or d.meta.get("nacl_pairs")
        natom = (d.validation.get("natom_prmtop")
                 or d.extra("validate", "natom_prmtop"))
        salt_real = (d.validation.get("salt_conc_mM")
                    or d.extra("validate", "salt_conc_mM"))
        charge = d.validation.get("net_charge")
        ion_model = d.extra("tleap", "ion_model")
        water_opc = str(water).lower() in ("opc", "opc3")
        # with OPC/OPC3 the salt is Li/Merz's (F108); with metals the citation
        # of the full set goes further down, with the ion model
        cite(str(prot_ff).lower(), str(water).lower(),
             ("iones_lm_opc_mono" if not ion_model else None) if water_opc
             else "iones")

        box = ("un octaedro truncado" if shape == "oct" else "una caja cubica")\
            if es else ("a truncated octahedron" if shape == "oct"
                        else "a cubic box")
        subject_es, subject_en = (("El sistema", "The system")
                                if d.meta.get("no_ligand")
                                else ("El complejo", "The complex"))
        if d.extra("tleap", "membrane"):                         # F391
            P.append(_membrane_sentence(d, subject_es, subject_en,
                                        str(prot_ff), str(water), es, cite))
        else:
            s = (f"{subject_es} se solvato en {box} de agua {str(water).upper()} "
                 f"con un buffer de {_num(buf)} A, usando {prot_ff} para la "
                 f"proteina" if es else
                 f"{subject_en} was solvated in {box} of {str(water).upper()} water "
                 f"with a {_num(buf)} A buffer, using {prot_ff} for the protein")
            P.append(s + ".")
        if ion_model:
            P.append(_metal_ions_sentence(str(ion_model), str(water).upper(),
                                            d.extra("tleap", "c4_mask"), es))
            cite("iones_lm_opc" if water_opc else
                 ("iones_lm_1264" if ion_model == "1264" else "iones_lm_126"))
            if ion_model == "1264":
                cite("pol_miller")

        s2 = []
        if waters:
            s2.append(f"{waters} moleculas de agua" if es
                       else f"{waters} water molecules")
        if pairs:
            salt_f = _salt_formula(d.extra("tleap", "salt_cation"),
                                   d.extra("tleap", "salt_anion"))
            s2.append(f"{pairs} pares de {salt_f}" if es
                       else f"{pairs} {salt_f} pairs")
        if s2:
            sentence = (f"El sistema final contiene {' y '.join(s2)}" if es
                     else f"The final system contains {' and '.join(s2)}")
            if salt_real:
                sentence += (f", una concentracion de sal de {_num(salt_real, 1)} mM"
                          if es else
                          f", a salt concentration of {_num(salt_real, 1)} mM")
                if salt and abs(float(salt_real) - float(salt)) > 0.1:
                    sentence += f" (nominal {_num(salt)} mM)"
            if natom:
                sentence += (f" y {natom} atomos en total" if es
                          else f" and {natom} atoms in total")
            if charge is not None:
                sentence += (f", con carga neta {_num(charge, 0)}" if es
                          else f", with a net charge of {_num(charge, 0)}")
            P.append(sentence + ".")

        # F216: the key 'validate' writes is min_image_gap. With min_gap_A this
        # sentence was NEVER emitted (the datum was there, and the assembly
        # table showed it).
        # F672: only a gap measured on the inpcrd (the simulated coordinates,
        # 'measured_on') is published, with the cutoff it was judged against.
        # "at least": the projection is a lower bound of the atom-atom
        # distance (5G6R: 25.86 against 26.41 A by brute force).
        # A validation.json from before F672 measured complex.pdb, the solute
        # before tleap rotated it (off by 2-17 A on real systems): not stated.
        image = d.validation.get("periodic_image") or {}
        gap = image.get("min_image_gap")
        if gap is not None and image.get("measured_on") == "inpcrd":
            cut = image.get("cutoff")
            P.append(
                f"La separacion minima entre el soluto y su imagen periodica "
                f"en las coordenadas iniciales es de al menos {_num(gap, 2)} A"
                + (f" (corte no enlazante de {_num(cut)} A)" if cut else "")
                + "." if es else
                f"The minimum distance between the solute and its periodic "
                f"image in the starting coordinates is at least {_num(gap, 2)} A"
                + (f" ({_num(cut)} A non-bonded cutoff)" if cut else "")
                + ".")
        elif gap is not None:
            LOG.warning(
                "methods: the solute-image separation of validation.json "
                "(%s A) was measured on complex.pdb, not on the simulated "
                "coordinates (F672); it is not stated. Re-run 'molechestra "
                "validate' to measure it.", gap)

    _sec_md(d, P, cite, es)
    _sec_analysis(d, P, cite, es, cited)

    if not P:
        raise PreflightError(
            "[methods] there is nothing recorded in state.json yet: run at "
            "least 'molechestra all' before asking for the methods section.")
    return P, cited


def _extra_ligands_methods(d: Data, P: list, es: bool) -> None:
    """F327: `--extra-ligand` built a system with SEVERAL different ligands in
    the same site, and the methods section did not say so.

    What has to be in it: which molecules they were (SMILES = the species and
    its protonation, which is what was built), their formal charge, their
    resname in the topology, that they were parameterised with the same recipe
    as the main ligand, and that the Vina affinity is that of the SET and not
    of any one of them (there is no published decomposition and molechestra does
    not invent one).
    """
    extras = d.meta.get("extra_ligands") or []
    params = {str(x.get("resname")): x
              for x in (d.meta.get("extra_ligand_params") or [])}
    if not extras:
        return
    items = []
    for x in extras:
        rn = str(x.get("resname"))
        q = x.get("formal_charge")
        if q is None:
            q = (params.get(rn) or {}).get("charge")
        q_txt = ("" if q is None else
                 ((" carga formal neutra" if es else " formal charge neutral")
                  if int(q) == 0 else
                  (f" carga formal {int(q):+d}" if es
                   else f" formal charge {int(q):+d}")))
        items.append(f"{rn} (`{x.get('smiles')}`{q_txt})")
    joined = ", ".join(items)
    s = (f"Ademas del ligando principal, el sistema se armo con {len(extras)} "
         f"ligando(s) mas en el MISMO sitio ({joined}), dockeados JUNTOS en "
         "la misma caja: cada uno se genero en 3D desde su SMILES -que fija "
         "la especie y su protonacion- con la misma receta que el principal y "
         "entro a la topologia como residuo propio con su resname"
         if es else
         f"Besides the main ligand, the system was built with {len(extras)} "
         f"further ligand(s) in the SAME site ({joined}), docked TOGETHER in "
         "the same box as a set: each one was generated in 3D from its SMILES "
         "-which fixes the species and its protonation- with the same recipe "
         "as the main ligand and entered the topology as a residue of its own "
         "with its resname")
    # Scientific review of 2026-11-24: the charge model of the extra ligands
    # was announced as "the same as the main ligand's" WITHOUT comparing them.
    # They can differ for a real reason: the main one may come from the library
    # with RESP charges while the extra is computed here with ABCG2 because
    # this machine has no Psi4 (s06_param.level_to_compute). Saying "the same"
    # there is a false methods section, so each one is named and the
    # difference, if any, is declared.
    def _qname(model: str) -> str:
        return {"abcg2": "ABCG2", "bcc": "AM1-BCC",
                "resp": "RESP"}.get(model, model)

    levels = {str((params.get(str(x.get("resname"))) or {}).get("charge_model")
                  or "") for x in extras}
    levels.discard("")
    main_level = str(d.meta.get("ligand_charge_model")
                     or d.extra("param", "charge_model") or "")
    if len(levels) == 1:
        model = _qname(next(iter(levels)))
        s += (f", con cargas {model}" if es else f", with {model} charges")
        if main_level and _qname(main_level) != model:
            s += (f" (el ligando principal se parametrizo con "
                  f"{_qname(main_level)}: los niveles de carga del sistema "
                  "NO son el mismo)" if es else
                  f" (the main ligand was parameterised with "
                  f"{_qname(main_level)}: the charge levels of the system are "
                  "NOT the same)")
    elif len(levels) > 1:
        s += (", con cargas " if es else ", with ") + ", ".join(
            f"{_qname((params.get(str(x.get('resname'))) or {}).get('charge_model') or '?')}"
            f" ({x.get('resname')})" for x in extras)
    s += "."
    P.append(s)
    P.append(
        "La afinidad de Vina que se informa es la del CONJUNTO (un solo "
        "`REMARK VINA RESULT` por pose): no esta descompuesta por ligando y "
        "no se la descompone aca. La pose elegida es la pose del conjunto, "
        "la misma para todos."
        if es else
        "The reported Vina affinity is that of the SET (a single "
        "`REMARK VINA RESULT` per pose): it is not decomposed per ligand and "
        "it is not decomposed here. The selected pose is the pose of the set, "
        "the same one for every ligand.")


def _docking_waters_sentence(d: Data, es: bool) -> str:
    """Whether there were conserved crystal waters, and whether they went into
    the docking receptor or not (--dock-waters, F157). Without a recprep record
    (state.json before F157) they did not: that was the only thing it did."""
    from .s08_assemble import DISPLACED_WATER
    n_xtal = int(d.extra("separate", "crystal_waters") or 0)
    if n_xtal <= 0:
        return ""
    n = int(d.extra("recprep", "n_dock_waters") or 0)
    mode = d.extra("recprep", "dock_waters") or "none"
    cutoff = _num(DISPLACED_WATER, 1)
    # F191: how many went in as hydroxide (1 H) and not as H2O (2 H). Without
    # the key (state.json before F191) they all carried 2 H.
    n_oh = int(d.extra("recprep", "n_dock_waters_oh") or 0)
    if not n_oh:
        with_h = " con sus dos hidrogenos" if es else " with both hydrogens"
    elif n_oh >= n:
        with_h = (" como mu-hidroxido (un solo hidrogeno, por puentear dos "
                 "iones metalicos)" if es else
                 " as mu-hydroxide (a single hydrogen, as they bridge two "
                 "metal ions)")
    else:
        with_h = (f", {n_oh} de ellas como mu-hidroxido (un solo hidrogeno, por "
                 "puentear dos iones metalicos) y el resto como H2O" if es else
                 f", {n_oh} of them as mu-hydroxide (a single hydrogen, as "
                 "they bridge two metal ions) and the rest as H2O")
    if n <= 0:
        return (f" Las {n_xtal} aguas cristalograficas conservadas no "
                "entraron al receptor de docking; se agregaron al armar el "
                f"complejo, salvo las que quedaron a menos de {cutoff} A de un "
                "atomo pesado del ligando."
                if es else
                f" The {n_xtal} conserved crystallographic waters were not "
                "included in the docking receptor; they were added when the "
                f"complex was assembled, except those within {cutoff} A of a "
                "ligand heavy atom.")
    if mode == "metal":
        return (f" De las {n_xtal} aguas cristalograficas conservadas, {n} "
                "(las que coordinan un ion metalico no enlazado, sin contar "
                "los alcalinos) entraron al "
                f"receptor rigido del docking,{with_h}; al "
                "armar el complejo se descartaron igual las que quedaron a "
                f"menos de {cutoff} A de un atomo pesado del ligando."
                if es else
                f" Of the {n_xtal} conserved crystallographic waters, {n} "
                "(those coordinating a non-bonded metal ion, excluding alkali "
                "ions) were included in "
                f"the rigid receptor for docking,{with_h}; when the "
                f"complex was assembled, those within {cutoff} A of a ligand "
                "heavy atom were still removed.")
    return (f" Las {n} aguas cristalograficas conservadas entraron al receptor "
            f"rigido del docking,{with_h}; al armar el complejo "
            f"se descartaron igual las que quedaron a menos de {cutoff} A de un "
            "atomo pesado del ligando." if es else
            f" The {n} conserved crystallographic waters were included in the "
            f"rigid receptor for docking,{with_h}; when the complex "
            f"was assembled, those within {cutoff} A of a ligand heavy atom "
            "were still removed.")


def _metal_charge_caveat(mulliken, es: bool) -> str:
    """F403: what has to be DECLARED about the metal charge of an MCPB site.

    molechestra uses the one from the **unrestrained** RESP fit (decision of
    2026-11-25: leave it and declare it). What backs that: on the haem c of
    1HRC, moving the Fe charge by 1.14 e changes the quality of the ESP fit by
    only **1.13 %** in the first stage, and the second one IMPROVES (F400), so
    the ESP does not determine that charge. On the Fe-S clusters it does
    restrain it, by +5 to +20 % per electron (F401). For that same reason
    Henriques et al. 2013 impose the Mulliken charge; molechestra does not, and when
    it has it computed it gives the value so that the reader can judge (F402:
    for 1HRC, Mulliken +1.392 against the RESP +1.568; the paper's +0.666 comes
    from a basis with an ECP on the Fe and is not the same quantity).
    """
    txt = (". La carga del metal es la del ajuste RESP sin restringir: el ESP "
           "determina mal un atomo enterrado (medido: moverla mas de un "
           "electron cambia la calidad del ajuste alrededor de 1 %), y por eso "
           "hay trabajos que la imponen en vez de ajustarla"
           if es else
           ". The metal charge is the one from the unrestrained RESP fit: the "
           "ESP determines a buried atom poorly (measured: moving it by more "
           "than one electron changes the quality of the fit by about 1 %), "
           "which is why some work imposes it instead of fitting it")
    vals = []
    for el, qs in sorted((mulliken or {}).items()):
        for q in qs:
            vals.append(f"{el} {_num(q, 3)}")
    if vals:
        txt += (f". La poblacion de Mulliken del mismo calculo da {', '.join(vals)}"
                if es else
                f". The Mulliken population of the same calculation gives "
                f"{', '.join(vals)}")
    return txt


def _membrane_sentence(d: Data, subject_es: str, subject_en: str,
                       prot_ff: str, water: str, es: bool, cite) -> str:
    """F391: a bilayer system (`--membrane`) was described as a box of water.
    What tleap records: 'lipidos' (the --membrane flag, 'POPC:POPE'),
    'lipid_ratio', 'lipid_ff' (membrane.LIPID_FF) and 'residuos_lipidicos'
    (what PACKMOL actually packed, per lipid). TIP3P is not a choice here: it
    is the water Lipid21 was parameterised and validated with
    (molechestra/membrane.py)."""
    lip = str(d.extra("tleap", "lipids") or "")
    ratio = d.extra("tleap", "lipid_ratio")
    ff = str(d.extra("tleap", "lipid_ff") or "lipid21")
    modular = d.extra("tleap", "lipid_residues") or {}
    leaflets = d.extra("tleap", "phosphorus_per_leaflet") or []
    sep = d.extra("tleap", "leaflet_separation")
    cell = d.extra("tleap", "prmtop_box") or []
    preoriented = bool(d.extra("tleap", "preoriented"))
    offset = d.extra("tleap", "lip_offset")
    ff_txt = "Lipid21" if ff.lower() == "lipid21" else ff
    cite("lipid21", "packmol-memgen", "packmol")

    # F394: with '//' the composition is asymmetric, one group per leaflet
    asymmetric = bool(d.extra("tleap", "asymmetric")) or "//" in lip
    exact = str(d.extra("tleap", "lipid_amount_flag") or "") == "--lipnum"
    if asymmetric:
        groups = [[x for x in g.split(":") if x] for g in lip.split("//")]
        amounts = [[x for x in g.split(":") if x]
                   for g in str(ratio or "").split("//")]
        # F526: packmol-memgen packs the FIRST '//' group in the LOWER half
        # of the box (its --lipids help: "CHL1:DOPC//DOPE for a lower leaflet
        # with CHL1+DOPC and an upper leaflet with DOPE"). Which one faces the
        # cytoplasm depends on how the protein was oriented: "outer/inner"
        # (until 2026-12-06) was a claim nobody had checked.
        side_es = ("inferior (z negativo)", "superior (z positivo)")
        side_en = ("lower (negative z)", "upper (positive z)")
        parts = []
        for i, names_i in enumerate(groups[:2]):
            nums = amounts[i] if i < len(amounts) else []
            if len(nums) == len(names_i):
                items = [f"{n} {lp}" if exact else f"{lp} {n}"
                         for lp, n in zip(names_i, nums)]
            else:
                items = list(names_i)
            where = side_es[i] if es else side_en[i]
            parts.append(f"la monocapa {where} con {_join(items, es)}" if es
                         else f"the {where} leaflet with {_join(items, es)}")
        frag = [f"{subject_es} se inserto en una bicapa asimetrica, "
                f"{_join(parts, es)}" if es else
                f"{subject_en} was embedded in an asymmetric bilayer, "
                f"{_join(parts, es)}"]
        if not exact:
            frag.append(" (proporciones)" if es else " (ratios)")
    else:
        names = [x for x in lip.replace(",", ":").split(":") if x]
        lipids = _join(names, es) or lip
        frag = [f"{subject_es} se inserto en una bicapa de {lipids}" if es
                else f"{subject_en} was embedded in a {lipids} bilayer"]
        if ratio and len(names) > 1:
            frag.append(f" en proporcion {ratio}" if es
                        else f" at a {ratio} ratio")
    # F392 (R1): Lipid21 does not "use" a water model; it was parameterised and
    # validated with TIP3P, which is the claim that holds up (membrane.py:23-29)
    from .membrane import VALIDATED_WATER
    if water.lower() == VALIDATED_WATER:
        frag.append(f", parametrizada con {ff_txt} y armada con PACKMOL-Memgen, "
                    f"e hidratada con agua {water.upper()}, el modelo con el que "
                    f"{ff_txt} fue parametrizado y validado, usando {prot_ff} "
                    f"para la proteina." if es else
                    f", parameterised with {ff_txt} and built with "
                    f"PACKMOL-Memgen, and hydrated with {water.upper()} "
                    f"water, the model {ff_txt} was parameterised and "
                    f"validated with, using {prot_ff} for the protein.")
    else:
        # F665: opt-in --membrane-allow-unvalidated-water. It cannot read as
        # if the combination were the validated one.
        v = VALIDATED_WATER.upper()
        frag.append(f", parametrizada con {ff_txt} y armada con PACKMOL-Memgen, "
                    f"e hidratada con agua {water.upper()}, usando {prot_ff} "
                    f"para la proteina. Esta combinacion NO esta validada: "
                    f"la validacion publicada de {ff_txt} (area por lipido, "
                    f"espesor y parametros de orden) se hizo solo con agua "
                    f"{v}, y {water.upper()} no forma parte de ella." if es
                    else
                    f", parameterised with {ff_txt} and built with "
                    f"PACKMOL-Memgen, and hydrated with {water.upper()} "
                    f"water, using {prot_ff} for the protein. This "
                    f"combination is NOT validated: the published "
                    f"validation of {ff_txt} (area per lipid, thickness and "
                    f"order parameters) used {v} water only, and "
                    f"{water.upper()} is not part of it.")

    # F392 (R4): by default the protein is oriented in the membrane with
    # MEMEMBED; --membrane-preoriented is what skips it
    orient = str(d.extra("tleap", "orientation_method") or "")
    # F730: the side of the bilayer the N-terminus was put on. A state.json
    # from before the flag existed has none and the value then WAS the
    # default, which is what was being built (defaults.membrane_nter)
    nter = str(d.extra("tleap", "n_ter") or value("membrane_nter"))
    if orient == "ppm3":
        # F652: PPM3 run by molechestra; packmol-memgen got it as pre-oriented
        cite("ppm3")
        # F748: declared, not fixed (no multi-start: on 8F6K the lower
        # PPM3 energy is the placement far from OPM)
        frag.append(" La proteina se oriento en la membrana con PPM 3.0 "
                    f"(opcion de N-terminal '{nter}'). En una minoria de "
                    "estructuras la ubicacion de PPM 3.0 depende de la "
                    "orientacion de partida (en el banco de prueba de molechestra, "
                    "5 de 36 entradas de OPM cambiaron mas de 5 grados entre "
                    "dos orientaciones de partida, una hasta 66 grados); la "
                    "unica forma de detectarlo es la comparacion con OPM, "
                    "posible solo si la estructura esta en OPM." if es else
                    " The protein was oriented in the membrane with PPM 3.0 "
                    f"(N-terminus option '{nter}'). For a minority of "
                    "structures the placement of PPM 3.0 depends on the "
                    "starting orientation (on molechestra's benchmark, 5 of 36 OPM "
                    "entries moved more than 5 degrees between two starting "
                    "orientations, one by 66 degrees); the only way to detect "
                    "it is the comparison with OPM, possible only if the "
                    "structure is in OPM.")
    elif preoriented:
        frag.append(" La estructura ya venia orientada en el marco de la "
                    "membrana y no se la reoriento." if es else
                    " The structure was already oriented in the membrane "
                    "frame and was not reoriented.")
    else:
        cite("memembed")
        # F730: AmberTools 26 runs pymemembed, packmol-memgen's Python
        # implementation of MEMEMBED, unless --classic_memembed (main.py);
        # molechestra does not expose that switch, so the text cannot claim the
        # C++ binary
        # F747: since the fix molechestra runs pymemembed itself, seeded, and
        # records it; a system built before has no record and was oriented
        # unseeded by packmol-memgen
        seeded = (d.extra("tleap", "memembed") or {}).get("seed")
        if seeded is not None:
            frag.append(
                " La proteina se oriento en la membrana con MEMEMBED "
                f"(opcion de N-terminal '{nter}'), en la implementacion en "
                "Python de packmol-memgen (pymemembed, AmberTools 26), con "
                f"su algoritmo genetico sembrado (semilla {int(seeded)}, un "
                "hilo); la orientacion es una muestra de una busqueda "
                "estocastica: otra semilla puede dar otra." if es else
                " The protein was oriented in the membrane with MEMEMBED "
                f"(N-terminus option '{nter}'), in packmol-memgen's Python "
                "implementation (pymemembed, AmberTools 26), with its "
                f"genetic algorithm seeded (seed {int(seeded)}, one thread); "
                "the orientation is one sample of a stochastic search, and "
                "another seed can give a different one.")
        else:
            frag.append(
                " La proteina se oriento en la membrana con MEMEMBED "
                f"(opcion de N-terminal '{nter}'; AmberTools 26 corre "
                "por defecto pymemembed, la implementacion en Python de "
                "packmol-memgen). PACKMOL-Memgen no siembra el algoritmo "
                "genetico de pymemembed, asi que la orientacion no es "
                "reproducible entre corridas." if es else
                " The protein was oriented in the membrane with MEMEMBED "
                f"(N-terminus option '{nter}'; AmberTools 26 runs "
                "pymemembed, packmol-memgen's Python implementation of "
                "it, by default). Its genetic algorithm is not seeded "
                "by PACKMOL-Memgen, so the orientation is not "
                "reproducible from run to run.")
    # F749: in an asymmetric bilayer which face looks at which leaflet
    # matters; when nothing checked it against OPM, the text says so
    opm_check = (d.extra("tleap", "orientation_check") or {}).get("opm") or {}
    if asymmetric and opm_check.get("side_verified") is False:
        frag.append(" Que cara de la proteina mira a cada monocapa no se "
                    "verifico contra la topologia de OPM." if es else
                    " Which face of the protein looks at each leaflet was "
                    "not verified against OPM's topology.")

    # F392 (B1): what is MEASURED is the phosphorus per leaflet and their
    # separation (membrane.count_leaflets). The lipid count is NOT derived from
    # `residuos_lipidicos`: Lipid21 is modular and a POPC is written as three
    # residues (PC + PA + OL), so summing them triples it.
    if len(leaflets) == 2:
        a, b = int(leaflets[0]), int(leaflets[1])
        s = (f" La bicapa final tiene {a} + {b} fosfolipidos por monocapa"
             if es else
             f" The final bilayer holds {a} + {b} phospholipids per leaflet")
        if sep:
            s += (f", con las monocapas separadas {_num(sep, 1)} A" if es
                  else f", the leaflets {_num(sep, 1)} A apart")
        frag.append(s + ".")
    if modular:
        per = ", ".join(f"{k} {v}" for k, v in sorted(modular.items()))
        frag.append(f" Contados como residuos modulares de {ff_txt}: {per}."
                    if es else
                    f" Counted as {ff_txt} modular residues: {per}.")
    # F392 (R3): the cell that actually runs; `caja_packmol` is internal QC
    if len(cell) == 3:
        dims = " x ".join(_num(x, 2) for x in cell)
        frag.append(f" La celda simulada mide {dims} A." if es
                    else f" The simulated cell is {dims} A.")
    if offset:
        frag.append(f" Empaquetada con --lip_offset {_num(offset, 2)}." if es
                    else f" Packed with --lip_offset {_num(offset, 2)}.")
    fixed = d.extra("tleap", "dims")
    if fixed and len(fixed) == 3:
        # F667: the box was the user's, not derived from the solute
        dd = " x ".join(_num(x, 1) for x in fixed)
        frag.append(f" Se le pidio a PACKMOL-Memgen una caja fija de {dd} A "
                    "(--dims); la celda simulada es la indicada arriba, la "
                    "que deja tleap." if es else
                    f" PACKMOL-Memgen was asked for a fixed {dd} A box "
                    "(--dims); the simulated cell is the one given above, as "
                    "left by tleap.")
    # F393: membrane.counterion_warning went only to the log. Same content:
    # Lipid21 measured that entirely anionic bilayers with Joung-Cheatham ions
    # condense below the experimental area per lipid; molechestra does not switch.
    from .membrane import ion_frcmod_of
    ions = ion_frcmod_of(water) or ""
    # The sentence is ABOUT the counterion, so it names the real salt (the
    # same `salt_cation`/`salt_anion` of the pairs above: packmol-memgen packs
    # the counterions with them and tleap adds the background salt with them)
    # and it gives the scope of the measurement, as the log warning does:
    # Lipid21, "using either K+, Na+, or Ca2+ counterions and JC parameters,
    # bilayers were observed to condense". Without that, a run with
    # `--salt-cation K+` read as if it had no K+ in it.
    anionic_salt = _salt_formula(d.extra("tleap", "salt_cation"),
                                 d.extra("tleap", "salt_anion"))
    # Scientific review: neutralising puts in only the ion opposite to the net
    # charge, and `--salt-mM 0` (or too few waters) leaves no pairs at all, so
    # neither "counterions AND background salt" nor the formula alone can be
    # claimed unconditionally. `nacl_pairs` is what says which case it is; if
    # it was not recorded, only the salt that was chosen is named.
    anionic_pairs = d.extra("tleap", "nacl_pairs")
    if anionic_pairs:
        salt_note = (f"{anionic_salt}: de esa sal salen tanto los contraiones "
                     "de neutralizacion como la sal de fondo" if es else
                     f"{anionic_salt}: both the neutralising counterions and "
                     "the background salt come from that salt")
    elif anionic_pairs == 0:
        salt_note = (f"de {anionic_salt}, pero la caja no lleva sal de fondo: "
                     "solo los contraiones de neutralizacion" if es else
                     f"from {anionic_salt}, but the box carries no background "
                     "salt: only the neutralising counterions")
    else:
        salt_note = (f"{anionic_salt}, la sal elegida" if es else
                     f"{anionic_salt}, the salt that was chosen")
    if d.extra("tleap", "fully_anionic") and ions and not ions.startswith(
            "frcmod.ionsjc"):
        # F665 review: with OPC/OPC3 the ions are Li/Merz, not JC
        frag.append(
            " La bicapa es enteramente anionica y se simulo con los iones "
            f"Li/Merz 12-6 de {water.upper()} ({salt_note}); "
            "el trabajo de Lipid21 midio "
            "que con iones de Joung-Cheatham (contraiones K+, Na+ o Ca2+) "
            "estas bicapas se condensan por "
            "debajo del area por lipido experimental y recomienda K+ con "
            "parametros de Aqvist/ff99; el comportamiento con iones Li/Merz "
            "no forma parte de esa medicion." if es else
            " The bilayer is entirely anionic and was simulated with the "
            f"Li/Merz 12-6 ions of {water.upper()} ({salt_note}); "
            "the Lipid21 work measured "
            "that with Joung-Cheatham ions (K+, Na+ or Ca2+ counterions) "
            "such bilayers condense below the "
            "experimental area per lipid and recommends K+ with Aqvist/ff99 "
            "parameters; the behaviour with Li/Merz ions is not part of that "
            "measurement.")
    elif d.extra("tleap", "fully_anionic"):
        frag.append(
            " La bicapa es enteramente anionica y se simulo con los iones de "
            f"Joung-Cheatham ({salt_note}); el "
            "trabajo de Lipid21 midio que con esos "
            "parametros (contraiones K+, Na+ o Ca2+) estas bicapas se "
            "condensan por debajo del area por "
            "lipido experimental y recomienda K+ con parametros de "
            "Aqvist/ff99, que molechestra no aplica por su cuenta." if es else
            " The bilayer is entirely anionic and was simulated with the "
            f"Joung-Cheatham ions ({salt_note}); "
            "the Lipid21 work measured that with these "
            "parameters (K+, Na+ or Ca2+ counterions) such bilayers condense "
            "below the experimental area "
            "per lipid and recommends K+ with Aqvist/ff99 parameters, which "
            "molechestra does not apply on its own.")
    # F397: lipids from the BETA extension `lipid_ext` (PI/PIP/PIP2/PIP3,
    # lyso-phospholipids). It goes into a paper: it cannot be left unsaid.
    ext = d.extra("tleap", "lipid_extension") or []
    if ext:
        cite("packmol-memgen")
        names = _join(sorted(ext), es)
        frag.append(
            f" Los parametros de {names} no son de {ff_txt}: salen de la "
            "extension `lipid_ext` de PACKMOL-Memgen, declarada BETA por su "
            "propio frcmod ('AMBER Lipid Force Field Extension BETA'), con "
            "terminos tomados por analogia de Lipid17 y GLYCAM 06j. No estan "
            "publicados ni validados, y su compatibilidad con "
            f"{ff_txt} no fue medida." if es else
            f" The parameters of {names} are not {ff_txt}'s: they come from "
            "PACKMOL-Memgen's `lipid_ext` extension, declared BETA by its own "
            "frcmod ('AMBER Lipid Force Field Extension BETA'), with terms "
            "taken by analogy from Lipid17 and GLYCAM 06j. They are not "
            "published and not validated, and their compatibility with "
            f"{ff_txt} was not measured.")
    return "".join(frag)


def _join(items, es: bool) -> str:
    """'a, b y c' / 'a, b and c' (F392/M3: it was ' y '.join, which with three
    lipids wrote 'POPC y POPE y CHL1')."""
    items = [str(x) for x in items if str(x)]
    if len(items) < 2:
        return "".join(items)
    last = " y " if es else " and "
    return ", ".join(items[:-1]) + last + items[-1]


def _metal_ions_sentence(model: str, water: str, c4: str | None,
                           es: bool) -> str:
    """How the NON-bonded metals were modelled (F105)."""
    name = {"126": "12-6", "1264": "12-6-4", "hfe": "12-6 (HFE)",
              "iod": "12-6 (IOD)"}.get(model, model)
    # with OPC/OPC3 the Li/Merz set also brings the monovalents: the salt of
    # the solution carries those same parameters (and the C4 with 12-6-4)
    salt = water in ("OPC", "OPC3")
    if es:
        s = ("Los iones metalicos no enlazados"
             + (" y los Na+/Cl- de la solucion" if salt else "")
             + f" se modelaron con los parametros {name} de Li y Merz para "
               f"{water}")
        if model == "1264":
            s += (f"; los terminos C4 se agregaron a la topologia con "
                  f"add12_6_4 de ParmEd ({c4}), escalando el C4 ion-atomo con "
                  f"las polarizabilidades de lj_1264_pol.dat de AmberTools")
        return s + "."
    s = ("Non-bonded metal ions"
         + (" and the Na+/Cl- of the solution" if salt else "")
         + f" were modelled with the Li/Merz {name} parameters for {water}")
    if model == "1264":
        s += (f"; the C4 terms were added to the topology with ParmEd "
              f"add12_6_4 ({c4}), scaling the ion-atom C4 by the atomic "
              f"polarizabilities in AmberTools' lj_1264_pol.dat")
    return s + "."


def _bcc_paragraph(det: str, ff: str, cm: str, prot: str, es: bool) -> str:
    """The paragraph of the FALLBACK level (AM1-BCC/ABCG2)."""
    return (
        f"Los residuos modificados {det} no tienen parametros publicados en "
         f"AmberTools y se parametrizaron en este trabajo: la cadena lateral "
         f"con {str(ff).upper()} y cargas {str(cm).upper()} sobre el residuo "
         f"tapado con ACE/NME, y el esqueleto (N, H, CA, HA, C, O) con los "
         f"tipos y las cargas de {prot}, de modo que las torsiones phi/psi son "
         f"las mismas que las del resto de la proteina. La conectividad y los "
         f"ordenes de enlace se tomaron del Chemical Component Dictionary del "
         f"PDB. Se declara que esta combinacion no es un juego de parametros "
         f"ajustado de forma conjunta."
         if es else
         f"The modified residues {det} have no published parameters in "
         f"AmberTools and were parameterised here: the side chain with "
         f"{str(ff).upper()} and {str(cm).upper()} charges on the ACE/NME-"
         f"capped residue, and the backbone (N, H, CA, HA, C, O) with {prot} "
         f"atom types and charges, so that phi/psi torsions match the rest of "
         f"the protein. Connectivity and bond orders were taken from the PDB "
         f"Chemical Component Dictionary. This combination is not a jointly "
         f"fitted parameter set, and this is stated explicitly.")


def _resp_citations() -> list[str]:
    from . import resp as _resp
    return list(_resp.CITATIONS)


def _ligand_resp_paragraph(ff: str, qm: dict, cofactor_too: bool,
                          es: bool) -> str:
    """Paragraph of the ligand (and of the cofactor, if it was RESP too)."""
    from . import resp as _resp
    level = f"{str(qm.get('metodo') or _resp.METHOD).upper()}/"\
            f"{qm.get('base') or _resp.BASE}"
    npts = qm.get("n_puntos")
    geom = qm.get("geometria") or "none"
    g_es, g_en = {
        "full": ("optimizada en fase gas al mismo nivel",
                 "optimised in the gas phase at the same level"),
    }.get(geom, (("de entrada, sin optimizar (RDKit/MMFF para el ligando; "
                 "cristalografica para el cofactor)"),
                 ("input geometry, unoptimised (RDKit/MMFF for the ligand; "
                 "crystallographic for the cofactor)")))
    who_es = "El ligando" + (" y el cofactor" if cofactor_too else "")
    who_en = "The ligand" + (" and the cofactor" if cofactor_too else "")
    verb = "se parametrizaron" if cofactor_too else "se parametrizo"
    # F203: `n_puntos` is the grid of THIS molecule (the ligand's, which is the
    # one 'param' recorded); the cofactor is parameterised separately and its
    # grid does not end up in this state.json. Saying "of N points" in a
    # sentence that talks about both attributes to the cofactor a number that
    # is not its own, so the number goes in a sentence of the ligand's own.
    grid_es = ("" if cofactor_too else
             (f" de {npts} puntos" if npts else ""))
    grid_en = ("" if cofactor_too else
             (f" of {npts} points" if npts else ""))
    extra_es = (f" La grilla del ligando tuvo {npts} puntos."
                if (cofactor_too and npts) else "")
    extra_en = (f" The ligand grid had {npts} points."
                if (cofactor_too and npts) else "")
    return (
        f"{who_es} {verb} con {ff.upper()}. Las cargas atomicas se "
         f"derivaron por ajuste RESP en dos etapas (factores de restriccion "
         f"0,0005 y 0,001; respgen/resp de AmberTools) al potencial "
         f"electrostatico calculado a nivel {level} con Psi4 en una grilla de "
         f"Merz-Singh-Kollman" + grid_es
         + f", sobre la geometria {g_es}; los tipos de atomo y los parametros "
         f"enlazantes se asignaron con antechamber/parmchk2. Se declara que "
         f"el ajuste se hizo sobre una unica conformacion." + extra_es
         if es else
         f"{who_en} {'were' if cofactor_too else 'was'} parameterised "
         f"with {ff.upper()}. Atomic charges were derived by a two-stage RESP "
         f"fit (restraint weights 0.0005 and 0.001; respgen/resp, AmberTools) "
         f"to the electrostatic potential computed at the {level} level with "
         f"Psi4 on a Merz-Singh-Kollman grid" + grid_en
         + f", using the {g_en}; atom types and bonded parameters were "
         f"assigned with antechamber/parmchk2. The fit used a single "
         f"conformation, and this is stated explicitly." + extra_en)


def _resp_paragraph(det: str, info: list, ff: str, prot: str, add_citation,
                  es: bool) -> str:
    """The paragraph of the RESP level: what has to be declarable.

    The level of theory, the fit, WHAT was restrained (which is what makes the
    residue fit into the peptide bond) and on which geometry are stated,
    because all three are decisions and not defaults."""
    from . import resp as _resp

    # the KEYS: the final list is built with CITATIONS[key]
    for c in _resp.CITATIONS:
        add_citation(c)
    qm = next((x.get("resp_qm") for x in info if x.get("resp_qm")), {}) or {}
    fixed = next((x.get("resp_fijas") for x in info if x.get("resp_fijas")),
                 list(_resp.FIXED_BACKBONE))
    level = f"{str(qm.get('metodo', _resp.METHOD)).upper()}/"\
            f"{qm.get('base', _resp.BASE)}"
    npts = qm.get("n_puntos")
    geom = qm.get("geometria", "none")
    geom_txt = {"none": ("la geometria cristalografica, sin optimizar",
                         "the crystallographic geometry, unoptimised"),
                "h-only": (("la geometria cristalografica con los hidrogenos "
                           "relajados"), ("the crystallographic geometry with "
                           "hydrogens relaxed")),
                "full": ("una geometria optimizada en fase gas al mismo nivel",
                         "a gas-phase geometry optimised at the same level")}
    g_es, g_en = geom_txt.get(geom, (geom, geom))
    return (
        f"Los residuos modificados {det} no tienen parametros publicados en "
         f"AmberTools y se parametrizaron en este trabajo. Las cargas "
         f"atomicas se derivaron por ajuste RESP en dos etapas (factores de "
         f"restriccion 0,0005 y 0,001) al potencial electrostatico molecular "
         f"calculado a nivel {level} sobre el residuo tapado con ACE/NME, "
         f"usando una grilla de Merz-Singh-Kollman"
         + (f" de {npts} puntos" if npts else "") + f" y {g_es}. Durante el "
         f"ajuste se restringieron las cargas de los atomos del enlace "
         f"peptidico ({', '.join(fixed)}) a sus valores de {prot} y se obligo "
         f"a cada grupo tapa a sumar carga cero, de modo que el residuo tiene "
         f"carga entera y es electrostaticamente compatible con el resto de la "
         f"cadena. Los tipos de atomo y los parametros de enlace de la cadena "
         f"lateral son de {str(ff).upper()}, completados con parmchk2; la "
         f"conectividad y los ordenes de enlace se tomaron del Chemical "
         f"Component Dictionary del PDB. Se declara que el ajuste se hizo "
         f"sobre una unica conformacion y una unica orientacion."
         if es else
         f"The modified residues {det} have no published parameters in "
         f"AmberTools and were parameterised in this work. Atomic charges were "
         f"derived by a two-stage RESP fit (restraint weights 0.0005 and "
         f"0.001) to the molecular electrostatic potential computed at the "
         f"{level} level on the ACE/NME-capped residue, using a "
         f"Merz-Singh-Kollman grid"
         + (f" of {npts} points" if npts else "") + f" and {g_en}. During the "
         f"fit, the charges of the peptide-bond atoms ({', '.join(fixed)}) "
         f"were restrained to their {prot} values and each capping group was "
         f"constrained to sum to zero charge, so that the residue carries an "
         f"integer charge and is electrostatically compatible with the rest of "
         f"the chain. Side-chain atom types and bonded parameters are from "
         f"{str(ff).upper()}, completed with parmchk2; connectivity and bond "
         f"orders were taken from the PDB Chemical Component Dictionary. The "
         f"fit was performed on a single conformation and a single "
         f"orientation, and this is stated explicitly.")


def _modres_methods(d, P: list, cited: list, es: bool) -> None:
    """Methods sentence for the modified amino acids and the reaction.

    It only asserts what 'separate'/'param' recorded, and it adds the citations
    of the parameter sets that were really used (not those of the whole
    catalogue).
    """
    from . import modres as _modres

    def add_citation(key):
        if key and key not in cited:
            cited.append(key)

    plans = d.extra("separate", "modified_residues") or []
    real = [p for p in plans
              if p.get("policy") not in (None, "estandar")]
    if real:
        converted = [p for p in real if p["policy"] in ("convertir",
                                                              "revertir")]
        amber = [p for p in real if p["policy"] == "amber"]
        own_params = [p for p in real if p["policy"] == "parametrizar"]
        if converted:
            det = ", ".join(f"{p['codigo']} {p['chain']}{p['resseq']} -> "
                            f"{p['parent']}" for p in converted)
            P.append(
                f"Los siguientes residuos modificados se llevaron a su "
                 f"aminoacido estandar: {det}."
                 if es else
                 f"The following modified residues were reverted to their "
                 f"standard parent amino acid: {det}.")
        if amber:
            det = ", ".join(f"{p['codigo']} {p['chain']}{p['resseq']} "
                            f"({p['unit']})" for p in amber)
            libs = {p.get("library") for p in amber}
            for lib in libs:
                if lib == "phosaa":
                    add_citation("homeyer2006")
                    add_citation("steinbrecher2012")
                elif lib == "xfp":
                    add_citation("breyfogle2023")
            P.append(
                f"Los residuos modificados {det} se describieron con los "
                 f"parametros publicados que distribuye AmberTools."
                 if es else
                 f"The modified residues {det} were described with the "
                 f"published parameter sets distributed with AmberTools.")
        if own_params:
            det = ", ".join(f"{p['codigo']} {p['chain']}{p['resseq']} "
                            f"({'estado' if es else 'state'} {p['variante']})"
                            for p in own_params)
            info = d.meta.get("modres_params") or []
            ff = next((x.get("ff") for x in info), "gaff2")
            cm = next((x.get("charge_model") for x in info), "abcg2")
            prot = next((x.get("protein_ff") for x in info), "ff14SB")
            for p in own_params:
                e = _modres.lookup(p["codigo"])
                if e and e.citation:
                    add_citation(e.citation)
            if cm == "resp":
                P.append(_resp_paragraph(det, info, ff, prot, add_citation, es))
            else:
                P.append(_bcc_paragraph(det, ff, cm, prot, es))

    _covalent_methods(d, P, add_citation, es)

    reaction = d.extra("separate", "reaction")
    if not reaction:
        return
    from . import reactions as _rx
    r = _rx.lookup(reaction)
    if r is None:
        return
    if r.citation:
        add_citation(r.citation)
    for c in r.criteria:
        if c.citation:
            add_citation(c.citation)
    P.append(
        f"La coordenada de reaccion se definio a partir de la reaccion "
         f"catalizada ({r.description.lower()}): {_rx.describe(r)}."
         if es else
         f"The reaction coordinate was defined from the catalysed reaction "
         f"({r.description.lower()}): {_rx.describe(r)}.")


def _bilin_text(ad: dict, es: bool) -> str:
    """The two things a bilin adduct has to declare and nothing else in the
    system says: the protonation state of the chromophore, which is not in the
    crystal, and which Cys was merged with the cofactor, which with RESP changes
    the charges around the bond that is cut (F125)."""
    from . import covalent as _cov

    state = _cov.cofactor_state(ad.get("cof_resname", ""), ad.get("estado"))
    if state is None:
        return ""
    source = _cov.CITATIONS.get(state.citation, "")
    out = (f"El estado de protonacion del cromoforo {ad['cof_resname']} no se "
           f"ve en el cristal: se modelo la especie '{state.name}' "
           f"({state.description}), siguiendo a {source}."
           if es else
           f"The protonation state of the {ad['cof_resname']} chromophore is "
           f"not visible in the crystal: the '{state.name}' species was "
           f"modelled ({state.description}), following {source}.")
    if not ad.get("bicovalente"):
        return out
    merged = (ad.get("residuos") or [{}])[0]
    who = (f"{merged.get('resname', '')}{merged.get('resseq', '')}@"
           f"{merged.get('atom_cof', '')}")
    # which ring was merged is NOT fixed: --covalent-fuse can invert it, and
    # saying "ring A" then would contradict the atom named in the same sentence
    u = _cov.lookup(ad["cof_resname"], merged.get("atom_cof", ""),
                    merged.get("resname", ""), merged.get("atom_res", ""))
    letter = u.name.split("ring ")[-1].split()[0] if u else ""
    ring = (f"anillo {letter}" if es else f"ring {letter}") if letter \
        else merged.get("atom_cof", "")
    default = ad.get("particion_por_defecto")
    why_es = (", que es la union canonica y la unica que tienen las bilinas "
              "monounidas" if default else
              ", que NO es la particion por defecto de molechestra (se pidio con "
              "--covalent-fuse)")
    why_en = (", the canonical attachment and the only one singly linked "
              "bilins have" if default else
              ", which is NOT the molechestra default partition (it was asked for "
              "with --covalent-fuse)")
    out += (f" De las dos Cys que lo unen, la fundida con el cofactor en la "
            f"unidad {ad['resname']} es la del {ring} ({who}){why_es}; la "
            f"otra quedo como unidad aparte."
            if es else
            f" Of the two Cys that bind it, the one merged with the cofactor "
            f"into the unit {ad['resname']} is that of {ring} ({who}){why_en}; "
            f"the other one was left as a separate unit.")
    return out


def _covalent_methods(d, P: list, add_citation, es: bool) -> None:
    """Methods sentence for a covalently bound cofactor."""
    from . import covalent as _cov

    adducts = d.extra("separate", "covalent_adducts") or []
    if not adducts:
        return
    info = d.meta.get("modres_params") or []
    sp = next((x.get("sqm_optimizado") for x in info
               if x.get("unidad") in {a.get("resname") for a in adducts}),
              None)
    for ad in adducts:
        det = ", ".join(f"{r['resname']}{r['resseq']}@{r['atom_res']}"
                        for r in ad.get("residuos", []))
        u = None
        for r in ad.get("residuos", []):
            u = _cov.lookup(ad["cof_resname"], r["atom_cof"], r["resname"],
                            r["atom_res"]) or u
        if u and u.citation:
            add_citation(u.citation)
        for key in (u.support if u else ()):
            add_citation(key)
        bilin = _bilin_text(ad, es)
        if bilin:
            state = _cov.cofactor_state(ad["cof_resname"], ad.get("estado"))
            for key in (state.citation, *state.support):
                if key:
                    add_citation(key)
        P.append(
            f"El cofactor {ad['cof_resname']} esta unido covalentemente a "
             f"{det}"
             + (f" ({u.name})" if u else "") +
             f". El aducto se describio como UNA unidad ({ad['resname']}) que "
             f"contiene el residuo y el cofactor, de modo que los parametros "
             f"del enlace, los angulos y los diedros del cruce se generaron "
             f"sobre la propia molecula y no por analogia."
             if es else
             f"The {ad['cof_resname']} cofactor is covalently bound to {det}"
             + (f" ({u.name})" if u else "") +
             f". The adduct was described as a SINGLE unit ({ad['resname']}) "
             f"containing both the residue and the cofactor, so that the bond, "
             f"angle and dihedral parameters across the linkage were derived "
             f"for the actual molecule rather than by analogy.")
        if bilin:
            P.append(bilin)
    if sp is False:
        P.append(
            "Las cargas del aducto se calcularon sobre la GEOMETRIA "
             "CRISTALOGRAFICA (sqm con maxcyc=0), no sobre un minimo de fase "
             "gas: en vacio los fosfatos del cofactor se pliegan sobre el "
             "resto de la molecula buscando puentes de hidrogeno que en la "
             "proteina no existen."
             if es else
             "Adduct charges were computed at the CRYSTALLOGRAPHIC geometry "
             "(sqm with maxcyc=0) rather than at a gas-phase minimum: in "
             "vacuo the cofactor phosphates fold back onto the molecule, "
             "forming intramolecular hydrogen bonds that do not exist in the "
             "protein.")
    parent_chemistry = {
        "CYX": ("un tioeter", "a thioether"),
        "HID": ("imidazol neutro sustituido en el ND1",
                "a neutral ND1-substituted imidazole"),
    }
    for ad in adducts:
        own = next((x for x in info if x.get("unidad") == ad.get("resname")),
                      {})
        seg_info = own.get("segundo") or {}
        imp = own.get("impropios_aromaticos")
        if imp is None and seg_info:
            # meta from before F126: the improper was corrected only on the
            # second bond, and only if its C was aromatic (3D2H: the C6)
            imp = [f"{seg_info.get('enlace', '')}"]
        carbons = sorted({x.split("-")[0] for x in (imp or []) if x})
        imp_sentence_es = (
            f" El impropio del carbono aromatico sustituido "
            f"({', '.join(carbons)}), que GAFF2 no trae, se tomo igual al de "
            f"los sustituyentes aromaticos explicitos de gaff2.dat "
            f"(ca-ca-ca-c3)." if carbons else "")
        imp_sentence_en = (
            f" The improper of the substituted aromatic carbon "
            f"({', '.join(carbons)}), absent from GAFF2, was set equal to "
            f"that of the explicit aromatic substituents in gaff2.dat "
            f"(ca-ca-ca-c3)." if carbons else "")
        if not ad.get("bicovalente"):
            if carbons:
                P.append((imp_sentence_es if es else imp_sentence_en).strip())
            continue
        r1, r2 = ad["residuos"][0], ad["residuos"][1]
        u2 = _cov.second_unit(r2["resname"])
        pc = _cov.second_parent(r2["resname"], r2["atom_res"])
        parent = seg_info.get("padre") or (pc[0] if pc else r2["resname"])
        q_es, q_en = parent_chemistry.get(parent, ("", ""))
        is_default = ad.get("particion_por_defecto")
        if is_default is None:          # state from before --covalent-fuse
            is_default = _cov.default_partition(_cov.Adduct(
                ad["cof_resname"], "", ad.get("cof_num", 0),
                list(ad["residuos"]), ad["resname"]))
        part_sentence_es = "" if is_default else (
            f" La particion en unidades NO es la por defecto de molechestra (se "
            f"pidio fundir {r1['resname']}{r1['resseq']} con "
            f"--covalent-fuse): las cargas RESP cerca del enlace que se corta "
            f"({r2['atom_cof']}-{r2['atom_res']}) dependen de la particion, "
            f"porque la restriccion de carga entera de la unidad aparte se "
            f"compensa en los atomos vecinos (molechestra, ANALISIS F125).")
        part_sentence_en = "" if is_default else (
            f" The partition into units is NOT molechestra's default ("
            f"{r1['resname']}{r1['resseq']} was merged on request, "
            f"--covalent-fuse): RESP charges near the cut bond "
            f"({r2['atom_cof']}-{r2['atom_res']}) depend on the partition, "
            f"because the integer-charge constraint on the separate unit is "
            f"compensated by the neighbouring atoms (molechestra, ANALISIS F125).")
        P.append(
            f"El cofactor es BICOVALENTE. Se fundio con {r1['resname']}"
             f"{r1['resseq']} en la unidad {ad['resname']}; {r2['resname']}"
             f"{r2['resseq']} se describio como una unidad aparte ({u2}) unida "
             f"a la primera por el enlace {r2['atom_cof']}-{r2['atom_res']}. "
             f"Las cargas y los parametros del cruce se obtuvieron sobre UNA "
             f"molecula que contiene los dos residuos (con tapas ACE/NME) y el "
             f"cofactor; el esqueleto de los dos residuos se tomo de ff14SB "
             f"(el de {r2['resname']} como {parent}"
             + (f", {q_es}" if q_es else "") +
             f") y el segundo "
             f"residuo se restringio a carga neta entera para poder partir la "
             f"molecula en las dos unidades. La cadena lateral de "
             f"{r2['resname']}{r2['resseq']} queda con tipos GAFF2 (sus "
             f"torsiones chi1/chi2 no son las de ff14SB)." + imp_sentence_es
             + part_sentence_es
             if es else
             f"The cofactor is BICOVALENTLY bound. It was merged with "
             f"{r1['resname']}{r1['resseq']} into the unit {ad['resname']}; "
             f"{r2['resname']}{r2['resseq']} was described as a separate unit "
             f"({u2}) bonded to the first one through the "
             f"{r2['atom_cof']}-{r2['atom_res']} bond. Charges and the "
             f"parameters across the linkage were derived for a SINGLE "
             f"molecule containing both residues (ACE/NME-capped) and the "
             f"cofactor; the backbone of both residues was taken from ff14SB "
             f"(that of {r2['resname']} as {parent}"
             + (f", {q_en}" if q_en else "") +
             f") and the second "
             f"residue was constrained to an integer net charge so that the "
             f"molecule could be split into the two units. The side chain of "
             f"{r2['resname']}{r2['resseq']} carries GAFF2 types (its chi1/chi2 "
             f"torsions are not those of ff14SB)." + imp_sentence_en
             + part_sentence_en)


#: md-inputs stage token -> how the methods name it
_RST_STAGE_NAMES = {
    "min": ("la minimizacion", "minimisation"),
    "heat": ("el calentamiento", "heating"),
    "eq": ("el equilibrado", "equilibration"),
    "prod": ("la produccion", "production"),
}


def _user_restraints_text(items: list[dict], stages: list[str],
                          es: bool) -> str:
    """The user restraints of md-inputs (--restraint), one clause each, with
    the atoms, the flat-bottom window, the force constants and their units,
    and the stages where they acted. The Amber convention (no 1/2 factor) is
    spelled out: a reader who re-implements it in another engine needs it."""
    kinds = {"dist": ("de distancia", "distance"),
             "angle": ("de angulo", "angle"),
             "torsion": ("de torsion", "torsion")}
    clauses = []
    for r in items:
        u = r.get("units") or {}
        length, force = u.get("r", ""), u.get("rk", "")
        names = list(r.get("atoms") or r.get("masks") or [])
        # F415: a group position is a centre of mass, and that is said in the
        # language of the text (the atom labels come from the prmtop and are
        # not translatable; this phrase is)
        masks = r.get("masks") or []
        for i, g in enumerate(r.get("groups") or []):
            if not g or i >= len(names):
                continue
            mask = masks[i] if i < len(masks) else ""
            names[i] = (f"el centro de masa de {len(g)} atomos ({mask})"
                        if es else
                        f"the centre of mass of {len(g)} atoms ({mask})")
        atoms = ((" y " if es else " and ").join(names) if len(names) == 2
                 else " - ".join(names))
        k_es, k_en = kinds.get(r.get("type"), (r.get("type"), r.get("type")))
        if es:
            clauses.append(
                f"{k_es} entre {atoms} (fondo plano entre {_num(r['r2'], 3)} y "
                f"{_num(r['r3'], 3)} {length}, paredes armonicas con rk2 = "
                f"{_num(r['rk2'], 3)} y rk3 = {_num(r['rk3'], 3)} {force} hasta "
                f"r1 = {_num(r['r1'], 3)} y r4 = {_num(r['r4'], 3)} {length}, "
                f"lineales mas alla)")
        else:
            clauses.append(
                f"a {k_en} restraint between {atoms} (flat bottom between "
                f"{_num(r['r2'], 3)} and {_num(r['r3'], 3)} {length}, harmonic "
                f"walls with rk2 = {_num(r['rk2'], 3)} and rk3 = "
                f"{_num(r['rk3'], 3)} {force} out to r1 = {_num(r['r1'], 3)} and "
                f"r4 = {_num(r['r4'], 3)} {length}, linear beyond)")
    where = [_RST_STAGE_NAMES[s][0 if es else 1] for s in stages
             if s in _RST_STAGE_NAMES]
    if es:
        where_txt = (", ".join(where[:-1]) + " y " + where[-1]
                     if len(where) > 1 else "".join(where))
        return (f"Se aplicaron {len(items)} restraint(s) definidos por el "
                f"usuario durante {where_txt}, como restraints de RMN de "
                f"Amber (nmropt=1, &rst; E = k(r - r2)^2, sin factor 1/2): "
                + "; ".join("restraint " + c for c in clauses) + "."
                + (" La produccion muestrea por lo tanto el ensamble "
                   "restringido." if "prod" in stages else ""))
    where_txt = (", ".join(where[:-1]) + " and " + where[-1]
                 if len(where) > 1 else "".join(where))
    return (f"{len(items)} user-defined restraint(s) were applied during "
            f"{where_txt} as Amber NMR-style restraints (nmropt=1, &rst; "
            f"E = k(r - r2)^2, with no 1/2 factor): "
            + "; ".join(clauses) + "."
            + (" Production therefore samples the restrained ensemble."
               if "prod" in stages else ""))


def _protocol_ntp(work: Path):
    """The `ntp` of md.in, for a run prepared before F392 recorded it in
    state.json. None if the file is not in the directory."""
    from .assembly import read_cntrl
    md = Path(work) / "md.in"
    if not md.is_file():
        return None
    return read_cntrl(md).get("ntp")


def _protocol_from_in_files(work: Path, recorded_cut: float | None = None
                            ) -> tuple[list[float], str, float | None]:
    """(restraint weights of mini1..3, cycles, cutoff) read from the .in files
    md-inputs wrote. If a .in is not in the directory (a run that was moved),
    it is read from where it comes from: MINI_WEIGHTS of md-inputs and the
    template. The number has a single source, not a literal in this text."""
    from .assembly import read_cntrl
    from .s11_mdinputs import MINI_WEIGHTS, TEMPLATES

    def _f(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    weights, cycles = [], set()
    for n, _ in MINI_WEIGHTS:
        c = read_cntrl(work / n)
        if c:
            weights.append(_f(c.get("restraint_wt")))
            cycles.add(c.get("maxcyc"))
    if not weights or None in weights:
        weights = [w for _, w in MINI_WEIGHTS]
        cycles = {read_cntrl(TEMPLATES / "mini.in.tmpl").get("maxcyc")}
    cutoff = _f(read_cntrl(work / "md.in").get("cut"))
    if cutoff is None:
        # F525: the template carries a placeholder now (9 A, or 10 A in a
        # membrane): what md-inputs recorded, or the water default
        from .s11_mdinputs import DEFAULT_CUT
        cutoff = recorded_cut if recorded_cut is not None else DEFAULT_CUT
    cycles_txt = "/".join(sorted(x for x in cycles if x)) or "?"
    return weights, cycles_txt, cutoff


def _first_nac(summary: dict) -> dict:
    for data in (summary.get("replicas") or {}).values():
        for v in (data.get("nac") or {}).values():
            return v
    return {}


# --------------------------------------------------------------------------- #
# Subcommand                                                                   #
# --------------------------------------------------------------------------- #
def methods_cmd(ctx: Ctx) -> None:
    lang = (getattr(ctx.args, "lang", None) or "en").lower()
    if lang not in LANGUAGES:
        raise PreflightError(
            f"--lang has to be one of: {', '.join(LANGUAGES)}.")
    es = lang == "es"

    state = getattr(ctx.state, "data", {}) or {}
    d = Data(ctx.work, state, lang)
    paragraphs, cited = _text(d, lang)

    L = [("# Metodos" if es else "# Methods"), ""]
    L.append("_Generado por `molechestra methods` el "
              f"{datetime.now(timezone.utc).date().isoformat()} a partir de "
              "`state.json`: describe lo que el pipeline REGISTRO, no lo que "
              "esta por defecto._" if es else
              "_Generated by `molechestra methods` on "
              f"{datetime.now(timezone.utc).date().isoformat()} from "
              "`state.json`: it describes what the pipeline actually "
              "RECORDED, not its defaults._")
    L.append("")
    L += [p for para in paragraphs for p in (para, "")]

    # the assembly table (checklist of Commun. Biol. 6:268, 2023): ASSEMBLY.json
    # next to this file and the same table in Markdown inside the text
    from .assembly import write_assembly, assembly_markdown, assembly_table
    from .paths import subdir
    dst = subdir(ctx.work, getattr(ctx.args, "methods_out", None),
                 f"METHODS.{lang}.md")
    prmtop = ctx.paths.prmtop if ctx.paths.prmtop.is_file() else None
    assembly_json, _ = write_assembly(dst.parent, ctx.work, state, prmtop)
    L += assembly_markdown(assembly_table(ctx.work, state, prmtop), lang)

    if d.missing_items:
        L += [("## Falta completar" if es else "## To be completed"), "",
              ("Estos datos no estan en `state.json`, asi que el programa no "
               "los puede afirmar. Reemplazalos a mano:" if es else
               "These data are not recorded in `state.json`, so they cannot be "
               "asserted automatically. Fill them in by hand:"), ""]
        L += [f"- `{MISSING[lang].format(x)}`" for x in d.missing_items]
        L.append("")

    # --------------------------------------------------------- environment --
    env = d.env
    if env:
        # F215: the table of binaries is NOT repeated here: assembly_markdown
        # already emitted it, thirty lines above, with the same rows. What
        # follows is what that table does not carry.
        L += [("## Entorno de computo" if es
               else "## Computing environment"), ""]
        mods = env.get("modulos") or {}
        if mods:
            L += ["", ("Modulos de Python: " if es else "Python modules: ")
                  + ", ".join(f"{k} {v}" for k, v in sorted(mods.items()))
                  + f" (Python {env.get('python', {}).get('version')})."]
        code = (env.get("mdprep") or {}).get("codigo") or {}
        if code:
            L += ["", (f"molechestra {env['mdprep'].get('version')}, digest del "
                       f"codigo `{code.get('digest', '')[:16]}` "
                       f"({code.get('n_archivos')} archivos)." if es else
                       f"molechestra {env['mdprep'].get('version')}, source digest "
                       f"`{code.get('digest', '')[:16]}` "
                       f"({code.get('n_archivos')} files).")]
        gpu = env.get("gpu") or {}
        if gpu:
            L += ["", (f"GPU: {gpu.get('modelo')} ({gpu.get('memoria')}), "
                       f"driver {gpu.get('driver')}.")]
        L.append("")
    else:
        L += ["", ("> Corre `molechestra env` antes de `molechestra methods` para que "
                   "esta seccion traiga las versiones exactas de cada "
                   "programa." if es else
                   "> Run `molechestra env` before `molechestra methods` so that this "
                   "section includes the exact version of each program."), ""]

    # --------------------------------------------------------- citations ----
    if cited:
        L += [("## Referencias" if es else "## References"), "",
              ("Solo las que corresponden a lo que efectivamente se uso:"
               if es else "Only those matching what was actually used:"), ""]
        L += [f"{i}. {CITATIONS[c]}" for i, c in enumerate(cited, 1)]
        L.append("")

    dst.write_text("\n".join(L), encoding="utf-8", newline="\n")

    LOG.info("methods: %d paragraph(s) and %d reference(s) -> %s",
             len(paragraphs), len(cited), dst)
    if d.missing_items:
        LOG.warning("methods: %d datum/data are not in state.json and were "
                    "left as visible placeholders: %s", len(d.missing_items),
                    "; ".join(d.missing_items))
    if not env:
        LOG.warning("methods: without 'molechestra env' there are no program "
                    "versions in the text. Run 'molechestra env' and generate it "
                    "again.")
    ctx.state.record("methods", outputs=[dst, assembly_json],
                     extra={"lang": lang, "n_parrafos": len(paragraphs),
                            "n_citas": len(cited),
                            "faltantes": list(d.missing_items)})
