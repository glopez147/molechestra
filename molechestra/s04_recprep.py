"""Stage 4 - Prepare the receptor for docking (protein + cofactor) (spec §5.4).

  obabel cof_<chain>.pdb -O cof<chain>_H.pdb -p 7.4     # protonate each copy
  (combine ATOM/HETATM of protein_amber_H.pdb + cofactors(H) in recN.pdb)
  obabel recN.pdb -O receptor.pdbqt -xr                 # -xr = rigid receptor

Key idea: the cofactor is part of the (rigid) RECEPTOR, not of the ligand, so
that the pose is referred to the real catalytic site (next to the nicotinamide).
ALL the copies of the cofactor detected in stage 1 are included.

Crystallographic waters (F157): the ones of --keep-waters do NOT enter the
receptor by default (the ligand can displace them; 'assemble' removes the one
left on top, F58). --dock-waters metal puts in only the ones coordinating a
non-bonded ion (--keep-ions) that is NOT an alkali -molechestra does not take a
Li+/Na+/K+ of the crystal as a site: it may be buffer or cryoprotectant
(F192)- and --dock-waters all, all of them. The water of a bonded site (ZAFF,
MCPB) always enters, with the site. Its H are built by molechestra with the TIP3P
geometry (`water.hydrogens`), not `obabel -h`, which is not deterministic
(F188): away from the ion if the water coordinates it, away from ALL of them if
it is a bridging water of a dinuclear site and, if it coordinates none, with a
fixed and arbitrary convention.

How many H each one carries (2 = water, 1 = hydroxide) is decided by
`--metal-water` (F191): 'auto' builds a mu-hydroxide where there is a source
-the bridge of a dinuclear site- and where there is NOT it leaves H2O and WARNS
(it does not abort: for Vina 1 H is the same as 2, it is measured), because the
pKa of a coordinated water is fixed by the site and not by the metal; 'h2o' and
'oh' are the explicit decision of the user. The criterion and the sources are in
`_species_of_each_water`.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from . import inputs as _inputs
from .context import Ctx, has_cofactor
from .errors import PreflightError, StageError
from .preflight import check_files, has_content
from .s02_protonate import ALKALI, ph_of
from .shell import run

LOG = logging.getLogger("molechestra")


def _n_hydrogens(pdb: Path) -> int:
    """H (or D) atoms of a PDB: by the element column (77-78) or, if it is
    empty, by the name. In the name, a one-letter element goes in column 14
    (the 13th blank or a digit: ' HB2', '1HB '); 'HG  ' starting at 13 is
    mercury, not an H."""
    n = 0
    with open(pdb, encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.startswith(("ATOM", "HETATM")):
                continue
            elem = line[76:78].strip().upper()
            if not elem and len(line) > 13 and line[12] in " 0123456789":
                elem = line[13].upper()
            n += elem in ("H", "D")
    return n


def _n_hd(pdbqt: Path) -> int:
    """Atoms with AutoDock type HD (polar H) in a pdbqt: the type is the last
    field of each ATOM/HETATM line."""
    with open(pdbqt, encoding="utf-8", errors="replace") as f:
        return sum(1 for l in f if l.startswith(("ATOM", "HETATM"))
                   and l.split()[-1] == "HD")


#: values of --dock-waters (the first one is the default)
DOCK_WATERS = ("none", "metal", "all")

#: values of --metal-water (the first one is the default): which species a
#: FIRST-SHELL water enters the docking receptor as (F191). 'auto' applies the
#: sourced criterion below and, where there is none, leaves H2O and WARNS; 'h2o'
#: and 'oh' are the explicit decision of the user, just like --zn-water for the
#: ZAFF site.
METAL_WATER = ("auto", "h2o", "oh")


def _mode(args, dest: str, default: str, options) -> str:
    """The value of a closed option, lowercase and checked (F389: it was the
    same body twice). The error names the flag the user types, not the dest."""
    mode = (getattr(args, dest, None) or default).lower()
    if mode not in options:
        flag = "--" + dest.replace("_", "-")
        raise PreflightError(f"{flag} '{mode}' does not exist. Options: "
                             f"{', '.join(options)}.")
    return mode


def _dock_waters_mode(args) -> str:
    return _mode(args, "dock_waters", "none", DOCK_WATERS)


def _metal_water_mode(args) -> str:
    return _mode(args, "metal_water", "auto", METAL_WATER)


def check_dock_waters(ctx) -> None:
    """--dock-waters metal/all without --keep-waters has no waters to put in:
    it aborts before running anything (F157). It goes after inheriting the
    arguments from state.json, like check_no_ligand."""
    a = ctx.args
    mode = _dock_waters_mode(a)
    _metal_water_mode(a)        # F191: a misspelt value aborts in preflight
    if mode == "none":
        return
    if (getattr(a, "keep_waters", None) or "none").lower() == "none":
        raise PreflightError(
            f"--dock-waters {mode} asks to put crystal waters in the docking "
            "receptor, but none is kept (--keep-waters is missing).\n"
            "  --keep-waters site  -> the ones of the site (radius "
            "--water-radius)\n"
            "  --keep-waters all   -> all the ones of the crystal\n"
            "  or drop --dock-waters (by default the docking sees no waters).")


def recprep(ctx: Ctx) -> None:
    a = ctx.args
    p = ctx.paths
    ph = ph_of(a)
    check_dock_waters(ctx)

    protein_h = Path(a.protein_h) if getattr(a, "protein_h", None) else p.protein_amber_H
    check_files([(protein_h, "protein with H renamed (output of 'protonate')")])
    # without H, obabel builds a receptor without polar H (HD) and Vina runs all
    # the same (F110)
    if _n_hydrogens(protein_h) == 0:
        raise PreflightError(
            f"[recprep] {protein_h} has no hydrogen at all: the docking "
            "receptor would be left without polar H (donors). Pass an already "
            "protonated protein with --protein-h, or drop the option to use "
            "the output of 'protonate'.")
    # F232: with --protein-h the protein the docking receptor is built from
    # came from a path outside and nothing was left of it. Same pattern as
    # --ref-pdb (F219): byte-for-byte copy in the work dir, the stage reads
    # the copy, and the original name goes to state.json.
    protein_h_original = None
    if getattr(a, "protein_h", None):
        protein_h_original = protein_h.name
        protein_h = _inputs.persist(
            p.work, protein_h, _inputs.PROTEIN_H_STEM, stage="recprep",
            what="the protonated protein (--protein-h) the docking receptor "
                 "is built from")

    # cofactor chains detected in separate (empty = apo mode)
    apo = not has_cofactor(ctx)
    chains: list[str] = []
    if p.cof_chains_json().exists():
        chains = [c["chain"] for c in json.loads(p.cof_chains_json().read_text())]
    elif not apo:
        raise StageError("[recprep] cof_chains.json does not exist; run "
                         "'separate' first (or provide the cofactors).\n"
                         "  If the protein has no cofactor, run in apo mode: "
                         "--no-cofactor")
    if not chains:
        LOG.info("recprep: receptor WITHOUT a cofactor (apo mode): the protein "
                 "alone. The active site is defined by the docking box "
                 "(fpocket or --center-xyz).")

    cof_h_files = []
    for chain in chains:
        cof_raw = p.cof_raw(chain)
        check_files([(cof_raw, f"cofactor chain {chain} (output of 'separate')")])
        cof_h = p.cof_h(chain)
        run(["obabel", str(cof_raw), "-O", str(cof_h), "-p", str(ph)],
            stage="recprep", tag="obabel")
        if not has_content(cof_h):
            raise StageError(f"[recprep] obabel did not protonate {cof_raw.name}")
        cof_h_files.append(cof_h)
        LOG.info("recprep: cofactor chain %s protonated at pH %s -> %s",
                 chain, ph, cof_h.name)

    # combine ATOM/HETATM: protein(H) + cofactors(H) (0 in apo mode)
    lines = []
    for src in [protein_h, *cof_h_files]:
        with open(src, encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.startswith(("ATOM", "HETATM")):
                    lines.append(line.rstrip("\n"))
    # metals that are going to be in the MD: without them the docking puts the
    # ligand ON TOP of the Zn (measured in 3KS3: ethanol 1.8 A from the OH- of
    # the ZAFF centre)
    lines += _metals_for_docking(ctx)
    # waters of --keep-waters that are asked for in the receptor (F157)
    waters_mode = _dock_waters_mode(a)
    waters = _waters_for_docking(ctx, waters_mode)
    without_waters = list(lines) if waters else []
    n_oh = 0
    if waters:
        water_lines = _waters_with_h(ctx, waters)
        lines += water_lines
        # F191: each water carries 1 H (hydroxide) or 2 (H2O), so the
        # hydroxides come out of the H count, without deciding anything again
        n_oh = 2 * len(waters) - sum(
            1 for x in water_lines if x[76:78].strip().upper() == "H")
    lines.append("END")
    p.receptor_combined.write_text("\n".join(lines) + "\n", encoding="utf-8")
    LOG.info("recprep: combined receptor (%d atoms) -> %s",
             len(lines) - 1, p.receptor_combined.name)

    _receptor_pdbqt(ctx)
    if waters:
        _types_changed_by_the_waters(ctx, without_waters)

    # --flex-residues (opt-in): the SECOND receptor, split into a rigid part
    # and a flexible one. The default one above is untouched (flexres.py).
    flex_out = _flex_receptor(ctx)

    inputs = [protein_h, *(p.cof_raw(c) for c in chains)]
    if waters_mode != "none":
        inputs += [p.waters_pdb, p.ions_pdb]
    ctx.state.record("recprep",
                     inputs=inputs,
                     outputs=[p.receptor_pdbqt, *cof_h_files,
                              *([p.dock_waters_h] if waters else []),
                              *flex_out["outputs"]],
                     extra={"protein_h_copy": (protein_h.name
                                               if protein_h_original
                                               else None),
                            "protein_h_original": protein_h_original,
                            "dock_waters": waters_mode,
                            "n_dock_waters": len(waters),
                            "metal_water": _metal_water_mode(a),
                            "n_dock_waters_oh": n_oh,
                            **flex_out["extra"]})


def _flex_receptor(ctx: Ctx) -> dict:
    """--flex-residues: the rigid/flexible pair, with meeko (flexres.py).

    Returns what has to go into state.json. With no --flex-residues nothing is
    run and nothing is recorded: the default route does not change.
    """
    from . import flexres
    residues = flexres.wanted(ctx.args)
    if not residues:
        return {"outputs": [], "extra": {}}
    LOG.warning(
        "recprep: --flex-residues %s -> the receptor for the docking is "
        "prepared with meeko (%s), NOT with obabel. A run with flexible side "
        "chains therefore differs from the default one in TWO things at once "
        "(the side chains move AND the receptor was prepared by another "
        "tool), so its score is not directly comparable with the rigid runs "
        "nor with the validation of the project (Astex).",
        flexres.normalise_spec(residues), flexres.MEEKO_BIN)
    # a side chain that tleap bonds to something cannot be turned by the
    # docking: the bond would come out stretched and nothing would say so
    flexres.check_not_bonded(ctx, residues)
    rigid, flex = flexres.prepare_receptor(ctx, residues)
    if _n_hd(rigid) == 0:
        raise StageError(
            f"[recprep] {rigid.name} has no polar H at all (type HD): Vina "
            "would not see hydrogen bond donors in the rigid part of the "
            "flexible receptor (the same consequence as F110).")
    LOG.info("recprep: flexible receptor -> %s + %s (%d residue(s): %s)",
             rigid.name, flex.name, len(residues),
             flexres.normalise_spec(residues))
    return {"outputs": [rigid, flex],
            "extra": {"flex_residues": flexres.normalise_spec(residues),
                      "flex_receptor_tool": flexres.MEEKO_BIN,
                      "flex_templates": getattr(ctx.args, "flex_templates",
                                                None)}}


def _site_ions(ions: list) -> tuple[list, list]:
    """Split the ions of `ions_xtal.pdb` into (the ones that count as a SITE
    for `--dock-waters metal`, the ALKALI ones that are taken out) (F192).

    molechestra does NOT take a Li+/Na+/K+ of the crystal as a site to choose the
    waters of the docking receptor: a decision of the project (2026-11-18, on the
    scientific review of F157). The declared reason is that
    an alkali of the crystal MAY come from the buffer, from the crystallisation
    salt or from the cryoprotectant, in which case its first-shell water would
    block the docking site in the RIGID receptor without being part of any site.
    That is a judgement, not a cited datum: the repo has NO source for "most of
    the Na/K of the PDB are not a site" and there are alkali sites that ARE part
    of the chemistry (ANALISIS F192). That is why the mode fails towards the
    permissive side -the docking sees a larger cavity, which is the default
    `none` of all the waters- and the way round is one flag away:
    `--dock-waters all`.

    It is neither a new list nor a new criterion: it is
    `s02_protonate.ALKALI` (Li, Na, K), the same one 'protonate' already uses
    to decide NOT to force the state of a donor that coordinates one of them
    (review of F114). The rest of the criterion -the M-O cutoff per metal- is
    not touched: `_ion_waters` applies it.

    CAREFUL with the scope: this changes which waters the `metal` mode CHOOSES,
    not the chemistry of the water nor the MD system.
      * the H: an alkali is still a cation, so if the water enters all the same
        (mode `all` or because a real metal also coordinates it), its H are
        built away from ALL the ions it coordinates, alkali ones included
        (`_metals_of_each_water`, F188: nothing is filtered there). That also
        means that an alkali near a water of another metal counts for the
        "bridging water" WARNING and for the route of 3 or more ions, which may
        abort (ANALISIS F192, point 5 of the review);
      * the MD: the excluded water and the ion still enter the complex
        (`s08_assemble`, with `--keep-waters` / `--keep-ions`). What is lost is
        resolution of the docking, not chemistry of the system."""
    from . import metalsites as ms
    return ([i for i in ions if ms._elem(i) not in ALKALI],
            [i for i in ions if ms._elem(i) in ALKALI])


def _warn_about_alkalis(alkalis: list, waters: list, chosen: list) -> None:
    """Says WHICH waters the exclusion of the alkalis left out (F192).

    It warns only about what was really lost: a surface alkali without any kept
    water nearby -or one whose water enters all the same because it also
    coordinates a real metal- changes nothing and goes to INFO. The warning
    names the WATERS, which is the datum the user decides with whether it
    matters to them. Asking the alkalis for the cutoff is safe: Li, Na and K
    have a published cutoff (`metalsites.CUTOFF_O_GENERIC`), so `ion_cutoff`
    neither aborts nor warns about them."""
    if not alkalis:
        return
    names = ", ".join(f"{i.resname}{i.resseq}" for i in alkalis)
    already = {id(w) for w in chosen}
    lost = [w for w in _ion_waters(waters, alkalis)
            if id(w) not in already]
    if not lost:
        LOG.info("recprep: --dock-waters metal does not count %d alkali ion(s) "
                 "of the crystal (%s) as a site, but no kept water entered "
                 "through them alone: nothing changes (F192).",
                 len(alkalis), names)
        return
    LOG.warning(
        "recprep: --dock-waters metal leaves %d water(s) (%s) OUT of the "
        "receptor that entered only through an alkali ion (%s). molechestra does not "
        "take a Li+/Na+/K+ of the crystal as a site: it may come from the "
        "buffer, from the crystallisation salt or from the cryoprotectant, and "
        "then its water would block the docking site without being part of any "
        "site (decision of the project, F192; it is the same list for which "
        "'protonate' does not force the state of a donor that coordinates them, "
        "F114). There ARE alkali sites that are part of the chemistry (the "
        "allosteric Na+ of a class A GPCR, the one of thrombin, the "
        "monovalent-activated enzymes): if that is your case, run with "
        "--dock-waters all and that water enters (and all the other ones of "
        "--keep-waters). Neither the ion nor the water is lost from the system: "
        "both go to the MD all the same, when the complex is assembled.",
        len(lost), ", ".join(f"{w.resname}{w.resseq}" for w in lost),
        names)


def _ion_waters(waters: list, ions: list) -> list:
    """The waters whose O is in the first shell of a non-bonded metal ion. It is
    the same criterion with which 'protonate' decides who coordinates an ion of
    --keep-ions (F114): the M-O cutoff of `metalsites.ion_cutoff`
    (Harding 2006 + MESPEUS 2024, per metal) and only the metals of
    `metalsites.MCPB_METALS`
    (an anion does not coordinate). A metal without a published cutoff aborts if
    it has any water nearby.

    Whoever passes it the ions decides which ones to look at: `--dock-waters
    metal` takes the alkalis out first (`_site_ions`, F192) and
    `_metals_of_each_water` (the H, F188) takes none out."""
    from . import metalsites as ms
    metals = [i for i in ions if ms._elem(i) in ms.MCPB_METALS]
    chosen: dict[int, object] = {}
    for m in metals:
        cutoff = ms.ion_cutoff(m, waters, "recprep")
        if cutoff is None:
            continue
        for w in waters:
            if ms._d(w, m) <= cutoff["O"]:
                chosen[id(w)] = w
    return [w for w in waters if id(w) in chosen]


def _waters_for_docking(ctx: Ctx, mode: str) -> list:
    """The O of waters_xtal.pdb that go to the receptor according to
    --dock-waters."""
    from . import pdbio
    p = ctx.paths
    if mode == "none":
        if p.waters_pdb.exists():
            LOG.info("recprep: the kept waters (%s) do NOT go to the docking "
                     "receptor (default; --dock-waters metal or all to put "
                     "them in). If the ligand falls on top of one, 'assemble' "
                     "removes it (F58).", p.waters_pdb.name)
        return []
    if not p.waters_pdb.exists():
        LOG.warning("recprep: --dock-waters %s but 'separate' kept no water at "
                    "all (there is no %s): the receptor goes without waters.",
                    mode, p.waters_pdb.name)
        return []
    everything = list(pdbio.iter_atoms(p.waters_pdb))
    if mode == "all":
        chosen = everything
    else:
        ions = (list(pdbio.iter_atoms(p.ions_pdb))
                if p.ions_pdb.exists() else [])
        of_the_site, alkalis = _site_ions(ions)        # F192
        chosen = _ion_waters(everything, of_the_site)
        _warn_about_alkalis(alkalis, everything, chosen)
        if not chosen:
            LOG.warning("recprep: --dock-waters metal: none of the %d kept "
                        "water(s) coordinates a non-bonded ion (--keep-ions). "
                        "The water of a bonded site (ZAFF, MCPB) already enters "
                        "with the site.%s", len(everything),
                        "" if not alkalis else
                        " The alkalis the crystal carries do not count as a "
                        "site (see the warning above): with --dock-waters all "
                        "their water enters all the same.")
            return []
    LOG.info("recprep: %d of %d kept water(s) go to the docking receptor "
             "(--dock-waters %s): %s", len(chosen), len(everything), mode,
             ", ".join(f"{w.resname}{w.resseq}" for w in chosen))
    LOG.warning("recprep: %d kept water(s) enter the rigid docking receptor "
                "(--dock-waters %s). A water coordinated to a metal is a hard "
                "obstacle for Vina: a ligand that coordinates the metal by "
                "displacing that water (e.g. sulfonamides or hydroxamates in "
                "carbonic anhydrase) cannot occupy that site. In that case use "
                "--dock-waters none ('assemble' removes the displaced water, "
                "F58).", len(chosen), mode)
    return chosen


# --------------------------------------------------------------------------- #
# F191: which species a FIRST-SHELL water enters the receptor as               #
# --------------------------------------------------------------------------- #
#: pKa of the water that BRIDGES two divalent transition metals. It is the
#: HIGHEST (the most conservative) of the ones that could be cited:
#:
#:   * 6.8 in a biomimetic analogue of a binuclear Zn(II) centre -- He &
#:     Lippard, J Am Chem Soc 122 (2000), 184-185; read verbatim from the
#:     Discussion ("Activation of Water", p. 5712-5713) of Aubert, Li & Raushel,
#:     Biochemistry 43 (2004), 5707-5715 (doi 10.1021/bi0497805), which cites
#:     it: "a biomimetic chemical analogue of a binuclear Zn2+ complex has been
#:     reported to have a pKa for the bridging hydroxide of 6.8". The primary
#:     source was NOT read.
#:   * 5.7-6.2 in the enzyme: kinetic pKa of the Zn/Zn phosphotriesterase of
#:     Pseudomonas diminuta (Aubert 2004, Results p. 5710 and Table 2), which
#:     those authors assign to the bridging hydroxide ("It is therefore proposed
#:     that the active site nucleophile is in the form of a hydroxide that
#:     bridges the two divalent cations in the active site of PTE", p. 5713).
#:
#: The decision criterion is NOT a new threshold: it is Henderson-Hasselbalch
#: (OH- is the majority species if and only if pH > pKa) evaluated with the
#: highest cited pKa. With the default --ph 7.4 and pKa 6.8 it gives 80 % of
#: hydroxide; with the 6.2 of the enzyme, 94 %.
PKA_MU_HYDROXIDE = 6.8

#: Metals for which there is a **primary source** that the solvent bridging the
#: two ions of a dinuclear site is a hydroxide, with the ion in the oxidation
#: state the crystal does not say but the enzyme does:
#:
#:   * ZN (Zn(II)): Zn/Zn phosphotriesterase, kinetic pKa 5.7-6.2 assigned to
#:     the bridge -- Aubert, Li & Raushel, Biochemistry 43 (2004), 5707-5715,
#:     doi 10.1021/bi0497805 (full text read).
#:   * NI (Ni(II)): urease of Bacillus pasteurii at 2.0 A -- Benini, Rypniewski,
#:     Wilson, Miletti, Ciurli & Mangani, Structure 7 (1999), 205-216,
#:     doi 10.1016/S0969-2126(99)80026-4: "the coordination sphere of each of
#:     the two nickel ions is completed by a water molecule and a bridging
#:     hydroxide" (abstract).
#:   * MN (Mn(II)): arginase -- Cama, Pethe, Boucher, Han, Emig, Ash, Viola,
#:     Mansuy & Christianson, Biochemistry 43 (2004), 8987-8999,
#:     doi 10.1021/bi0491705: the catalytic nucleophile is the "metal-bridging
#:     hydroxide ion" of the native enzyme (abstract).
#:
#: **Why NI and MN were left OUT** (scientific review of F191; they used to be
#: in). For both there is a primary source that the bridge is a hydroxide
#: -Ni(II) urease: Benini, Rypniewski, Wilson, Miletti, Ciurli & Mangani,
#: Structure 7 (1999), 205-216, doi 10.1016/S0969-2126(99)80026-4 ("the
#: coordination sphere of each of the two nickel ions is completed by a water
#: molecule and a bridging hydroxide"); Mn(II) arginase: Cama, Pethe, Boucher,
#: Han, Emig, Ash, Viola, Mansuy & Christianson, Biochemistry 43 (2004),
#: 8987-8999, doi 10.1021/bi0491705 ("metal-bridging hydroxide ion")- but it is
#: a STRUCTURAL assignment and X-rays do not see that H; of a pKa there is
#: nothing. Using the 6.8 of Zn to decide them is transferring a number from one
#: metal to another, and the source itself measures how much that moves: in the
#: SAME site, going from Zn(II)/Zn(II) to Cd(II)/Cd(II) shifts the pKa of the
#: bridge from 5.7-6.2 to 6.4-8.0 (Aubert 2004, Table 2), that is, up to +1.8
#: units. With a margin of 7.4 - 6.8 = 0.6, that uncertainty alone turns the
#: conclusion round. With a source for the species but not for the pKa, Ni and
#: Mn go out through the WARNING: the user of a urease or an arginase sets
#: `--metal-water oh` with the citation in hand.
#:
#: **Why the others are NOT there** (PROJECT §2: without a source nothing is
#: decided):
#:   * FE: the source of the bridge is the Fe(III)-Zn(II) purple acid
#:     phosphatase (Klabunde, Strater, Frohlich, Witzel & Krebs, J Mol Biol 259
#:     (1996), 737-748, doi 10.1006/jmbi.1996.0354: "a bridging hydroxide ion
#:     completes the coordination spheres of both metal ions"), that is,
#:     Fe(III). The crystal does not say the oxidation state and with Fe(II) the
#:     bridge is LESS acidic: extrapolating would go in the unsafe direction.
#:   * CD: measured and AMBIGUOUS (6.4-8.0, above).
#:   * CU, CO: no primary source of a mu-hydroxide was found.
#:   * MG, CA and the alkalis: no source was found, and the aqua ion in solution
#:     is much less acidic than the transition ones (Purg et al. 2016 gives
#:     9.7 +/- 0.6 already for Co/Fe/Mn/Ni/Zn(II)).
MU_HYDROXIDE_METALS = ("ZN",)


def _species_of_each_water(waters: list, metals: list, mode: str,
                          ph: float) -> list[str]:
    """F191: "h2o" or "oh" for each water that enters the docking receptor.

    `metals[i]` are the ions that coordinate `waters[i]`
    (`_metals_of_each_water`).

    **Why there is no criterion per metal and charge.** The pKa of the water
    coordinated in a PROTEIN is not fixed by the metal: it is fixed by the site.
    Measured, with the same four-coordinate Zn(II):

      * carbonic anhydrase II, Zn(His)3: pKa ~ 7 -- Avvaru et al.,
        Biochemistry 49 (2010), 249-251, doi 10.1021/bi902007b;
      * liver alcohol dehydrogenase, Zn(Cys)2(His): pKa = 9.2 -- Evans &
        Shore, J Biol Chem 255 (1980), 1509-1514 (PMID 6986372), confirmed
        separately by Andersson, Kvassman, Lindstrom, Olden & Pettersson, Eur J
        Biochem 114 (1981), 549-554, doi 10.1111/j.1432-1033.1981.tb05179.x
        (and 7.6 in the complex with NAD+, that is, even the ligand shifts it).

    That is 2.2 units with the same metal and the same charge, **on both sides
    of pH 7.4**: 72 % of hydroxide in one and 1.6 % in the other. The aqua ion
    in solution is no reference either: 9.7 +/- 0.6 for Co(II), Fe(II),
    Mn(II), Ni(II) and Zn(II) (Purg et al., Phil Trans R Soc A 374 (2016),
    20160150, doi 10.1098/rsta.2016.0150), that is, 2.7 units above the site of
    the anhydrase. And the only DIRECT observation of those H -neutron
    diffraction of human carbonic anhydrase II, Fisher, Kovalevsky, Domsic,
    Mustyakimov, Silverman, McKenna & Langan, Acta Cryst D66 (2010), 1178-1183,
    doi 10.1107/S0907444910019700- sees the solvent of the Zn as **D2O**, not as
    OH-, and at a crystallisation pH > 9: "the ZS appears to be an H2O and not
    an OH- as expected".

    That is why `auto` does not guess: it decides only the case with a source
    (the bridge of TWO ions of `MU_HYDROXIDE_METALS`) and in the rest it leaves
    the usual H2O **warning with a WARNING**, which is what the project asked for.

    **Why it warns and does not abort** (scientific review of F191). Aborting is
    the convention of the repo when a parameter that changes a number is missing
    (`--zn-water`, `--heme-state`: there the ZAFF centre, the charges and the MD
    change). Here NONE changes: measured with AutoDock Vina 1.1.2 on the PC
    (`tools/validation/f157_vina_water_h.py`, acetone at 2.8 A, n = 1
    geometry), the receptor with the O and a SINGLE H gives **-0.23245 kcal/mol,
    the exact same value** as with both (without any H it gives +0.27276). It is
    what Vina's XS typing predicts: the donor is a boolean
    (`donor_NorO = bonded_to_HD(a)`), so `OA` + 1 `HD` and `OA` + 2 `HD` both
    fall in `XS_TYPE_O_DA`, and Vina does not score the H. That is, the extra H
    is NOT a donor that does not exist nor does it take up volume for Vina: what
    this entry corrects is **which species is declared** (the receptor, the log
    and the methods section), not the affinity. Stopping the run over that would
    be disproportionate."""
    from . import metalsites as ms
    if mode == "h2o":
        return ["h2o"] * len(waters)
    if mode == "oh":
        return ["oh" if m else "h2o" for m in metals]
    species, without_criterion = [], []
    for i, (w, inside) in enumerate(zip(waters, metals), start=1):
        els = [ms._elem(m) for m in inside]
        names = ", ".join(f"{m.resname}{m.resseq}" for m in inside)
        if not inside:
            # bulk water: it does not deprotonate at any working pH
            species.append("h2o")
        elif len(inside) == 1:
            species.append("h2o")
            without_criterion.append(
                f"WAT{i} ({w.resname}{w.resseq}) coordinates ONE ion ({names}): "
                "the pKa of a terminal water is fixed by the site, not by the "
                "metal (~7 in carbonic anhydrase II and 9.2 in alcohol "
                "dehydrogenase, both Zn(II))")
        elif len(inside) > 2:
            # F191 (review): with 3 or more the only cited pKa (6.8) is of a mu2
            # Zn/Zn bridge and a mu3 O is quite a bit more acidic: choosing 1 H
            # would mean introducing the number that is not there.
            species.append("h2o")
            without_criterion.append(
                f"WAT{i} ({w.resname}{w.resseq}) bridges {len(inside)} ions "
                f"({names}): the cited pKa is of a bridge between TWO, and an O "
                "touching 3 metals is almost certainly oxo or hydroxide (0 or "
                "1 H), but there is no source to say which")
        elif not all(e in MU_HYDROXIDE_METALS for e in els):
            species.append("h2o")
            missing = sorted({e for e in els if e not in MU_HYDROXIDE_METALS})
            without_criterion.append(
                f"WAT{i} ({w.resname}{w.resseq}) bridges 2 ions ({names}), "
                f"and for {'/'.join(missing)} there is no published pKa of the "
                f"bridge (with a source, only {'/'.join(MU_HYDROXIDE_METALS)}; "
                "in Ni(II) urease and Mn(II) arginase the bridge is assigned as "
                "a hydroxide in the crystal, but without a pKa)")
        elif ph <= PKA_MU_HYDROXIDE:
            species.append("h2o")
            without_criterion.append(
                f"WAT{i} ({w.resname}{w.resseq}) bridges 2 ions ({names}), "
                f"but at pH {ph:g} the mu-hydroxide is no longer the majority "
                f"species with the highest cited pKa ({PKA_MU_HYDROXIDE})")
        else:
            species.append("oh")
    if without_criterion:
        LOG.warning(
            "recprep: --metal-water auto leaves %d first-shell water(s) as H2O "
            "(2 H) because there is NO source to decide their protonation "
            "state:\n    %s\n"
            "    At physiological pH a water coordinated to a metal may be H2O "
            "or a hydroxide. For Vina it is the same (measured: the same score "
            "with 1 H and with 2; F191), but the receptor, the log and the "
            "methods section declare a species that may not be the one of the "
            "site. If you know which one it is, say so:\n"
            "      --metal-water h2o  -> neutral water, 2 H (what it does "
            "now)\n"
            "      --metal-water oh   -> hydroxide, 1 H (e.g. carbonic "
            "anhydrase, pKa ~ 7: Avvaru et al. 2010; careful, the only direct "
            "measurement of those H, by neutrons, sees H2O)\n"
            "      --dock-waters none -> the receptor goes without waters "
            "('assemble' puts them in the complex all the same)\n"
            "    It is the same question --zn-water answers for the bonded "
            "ZAFF site, where it does change the MD and that is why it aborts "
            "there.",
            len(without_criterion), "\n    ".join(without_criterion))
    return species


#: F188: distance band of the O-H with which the geometry of the receptor
#: waters is accepted. Their H are built by `water.hydrogens` with
#: r(O-H) = 0.9572 A (TIP3P, Jorgensen et al. 1983, J Chem Phys 79, 926), which
#: is also the H2O tleap builds for WAT; when `obabel -h` put them in they came
#: out at 0.97 A (measured: 2.3.1 on the PC, 3.2.1 on the GPU station). The limits are
#: NOT new numbers: they are the two
#: cutoffs with which the project already decides that two atoms are OVERLAPPING
#: (geometry.OVERLAP_CUTOFF = 0.7 A) or too far apart for there to be a real
#: chemical bond (s10_validate.MAX_BOND = 2.5 A). They are repeated here so
#: that recprep does not drag numpy in; a test of F188 ties them to the
#: originals.
D_OH_MIN, D_OH_MAX = 0.7, 2.5
#: F188 (review): minimum separation between the 2 H of the same water. The band
#: above alone does not look at it, so the 2 H at the SAME point (0.97 A from
#: the O) passed it. The two H are a pair NOT bonded to each other, which is
#: exactly the case `geometry.OVERLAP_CUTOFF` is for (two non-bonded atoms
#: overlapping, geometry.py:48-51): it is not a new number either. It is miles
#: away from any real water: in the TIP3P molechestra builds,
#: d(H-H) = 2*0.9572*sin(104.52/2) = 1.514 A, and in the one obabel returned
#: (0.970 A, 109.46 degrees; measured with 2.3.1 on the PC) 1.584 A. The H-O-H
#: angle is NOT checked (it would need a new tolerance, with a source): a linear
#: water passes.
D_HH_MIN = D_OH_MIN


def _water_geometry(ats: list, expected: dict | None = None
                            ) -> list[str]:
    """F188: that each H is at bonding distance from an O, that each O has the H
    it should and that, if there are 2, they are not overlapping. Returns the
    list of problems (empty if everything is fine).

    `expected` is {resseq: how many H} (F191: a hydroxide carries 1, a water 2).
    Without it, 2 per O are expected, which is what holds for a water.

    Ever since the H are built by molechestra (`water.hydrogens`) and not by
    `obabel -h`, this is a POSTCONDITION, not a check on what somebody else
    returned: it catches a construction error and, above all, the case that does
    not depend on us (two overlapping crystal waters: the H of one end up closer
    to the O of the other, and then one O is left with 4 H and the other with
    0).

    What is NOT checked: the H-O-H angle (it would need a new tolerance, with a
    source) nor where the H point without a metal nearby. An H of a first-shell
    water pointing at the ion is caught by `_h_on_metal_side`."""
    import math

    def _d(a, b):
        return math.dist((a.x, a.y, a.z), (b.x, b.y, b.z))

    oxs = [x for x in ats if x.element.upper() == "O"]
    hs = [x for x in ats if x.element.upper() == "H"]
    if not oxs:
        return ["there is no O at all"]
    bad, own = [], {id(o): [] for o in oxs}
    for h in hs:
        o = min(oxs, key=lambda q: _d(h, q))
        d = _d(h, o)
        own[id(o)].append(h)
        if not D_OH_MIN <= d <= D_OH_MAX:
            bad.append(f"WAT{o.resseq}: an H ended up {d:.3f} A from its O "
                       f"(between {D_OH_MIN} and {D_OH_MAX} A was expected)")
    for o in oxs:
        mine = own[id(o)]
        n = (expected or {}).get(o.resseq, 2)
        if len(mine) != n:
            bad.append(f"WAT{o.resseq}: the O ended up with {len(mine)} H, "
                       f"not {n}")
            continue
        if n < 2:
            continue
        d = _d(*mine)
        if d < D_HH_MIN:
            bad.append(f"WAT{o.resseq}: the 2 H ended up {d:.3f} A from each "
                       f"other (>= {D_HH_MIN} A was expected: they are a "
                       f"non-bonded pair; in a real water they are ~1.5 A "
                       f"apart)")
    return bad


def _metals_of_each_water(waters: list, ions: list) -> list[list]:
    """For each water, ALL the metal ions it coordinates, from the closest to
    the farthest (an empty list if it coordinates none).

    The "first shell" criterion is NOT new: it is the one of `_ion_waters`
    (F114), which is asked water by water and metal by metal so as not to
    duplicate or touch it.

    F188 (review): this used to return **only the closest one** and with that
    the H were oriented -and checked- looking at a single ion. As the azimuth is
    left free, in a dinuclear site with a bridging water or hydroxide
    (metallo-beta-lactamase, arginase, urease, purple acid phosphatase) the
    H-O-H plane could fall on top of the SECOND ion: with d(O-M) = 2.00 A for
    both and M-O-M = 110 degrees (d(Zn-Zn) = 3.277 A), the worst azimuth left an
    H 1.127 A from the second Zn (M2-O-H = 17.7 degrees) and the guard against
    the first one said nothing. Now they all go: `water.hydrogens` builds the
    frame with all the ions and the guard is evaluated against each one.

    The WARNING of the bridging water comes in TWO versions (F188, review 2):
    with 2 ions it promises what holds -M-O-H >= 90 degrees against both, by
    construction- and with 3 or more it says that guarantee **does not exist**
    and that if any H falls on the side of an ion `recprep` aborts. The message
    used to be a single one and with 3 ions it promised a false guarantee two
    lines before the guard aborted."""
    from . import metalsites as ms
    out = []
    for w in waters:
        inside = [m for m in ions if _ion_waters([w], [m])]
        inside.sort(key=lambda m: ms._d(w, m))
        names = ", ".join(f"{m.resname}{m.resseq}" for m in inside)
        if len(inside) == 2:
            LOG.warning(
                "recprep: the water %s%s coordinates 2 ions (%s): it is a "
                "BRIDGING water. Its H are oriented away from BOTH (H-O-H "
                "bisector against the sum of the O->M unit vectors and H-O-H "
                "plane perpendicular to the M-O-M plane), and **with two ions** "
                "that leaves M-O-H = acos(-cos(52.26 degrees) * cos(M-O-M/2)) "
                ">= 90 degrees against each one, whatever the M-O-M is (F188). "
                "If that bridge enters as a mu-hydroxide (F191, --metal-water) "
                "the single H goes on that same bisector.",
                w.resname, w.resseq, names)
        elif len(inside) > 2:
            LOG.warning(
                "recprep: the water %s%s coordinates %d ions (%s): it is a "
                "BRIDGING water of 3 or more. The H-O-H bisector is set against "
                "the sum of the O->M unit vectors all the same, but with 3 or "
                "more ions there is **NO geometric guarantee**: two H cannot "
                "always stay at M-O-H >= 90 degrees from all of them at once "
                "(the guarantee of F188 holds for 2). If any of them ends up on "
                "the side of an ion, recprep aborts with the d(H,M) > d(O,M) "
                "guard instead of accepting it silently. CAREFUL: a bridge "
                "between 3 metals at pH 7.4 is almost certainly oxo or "
                "hydroxide (0 or 1 H), not an H2O with 2 H, and the automatic "
                "criterion of F191 does not cover 3 ions: there you decide with "
                "--metal-water.", w.resname, w.resseq, len(inside), names)
        out.append(inside)
    return out


def _h_on_metal_side(o, hs: list, metal) -> list[str]:
    """F188: a guard WITHOUT parameters for a first-shell water. In a
    coordinated water the O looks at the ion and the H point away, so each H has
    to end up FARTHER from the ion than the O: d(H, M) > d(O, M). The other way
    round is the cation against the proton.

    It introduces no threshold: it comes out of the geometry. By the cosine
    rule, d(H,M)^2 - d(O,M)^2 = r(r - 2 d(O,M) cos(M-O-H)), so if the guard
    fails the cosine is positive and the M-O-H angle is certainly < 90 degrees.
    It is deliberately looser than "M-O-H >= 90": it never complains about an
    acceptable geometry. With the numbers measured in 1CA2 (ANALISIS F188) it
    catches the real case: d(O-Zn) = 2.087 A and the H2 obabel put in, at
    1.457 A."""
    import math

    def _d(a, b):
        return math.dist((a.x, a.y, a.z), (b.x, b.y, b.z))

    d_om = _d(o, metal)
    return [f"WAT{o.resseq}: the {h.name} ended up {_d(h, metal):.3f} A from "
            f"the {metal.resname}{metal.resseq} and the O {d_om:.3f} A, that "
            f"is, on the side of the ion (d(H,M) > d(O,M) was expected)"
            for h in hs if _d(h, metal) <= d_om]


def _waters_with_h(ctx: Ctx, waters: list) -> list[str]:
    """HETATM of the waters (O + 2 H, or O + 1 H if it is a hydroxide) for the
    receptor.

    How many H each one carries is decided by `_species_of_each_water` (F191,
    `--metal-water`): the criterion and the sources are there. Here only the
    geometry is built, with `water.hydrogens`.

    waters_xtal.pdb keeps only the O. Without H, obabel -xr types the O as OA
    and Vina treats it as a pure acceptor; with its two H (type HD) it treats it
    as donor/acceptor, which is what a water is. Vina does not look at the
    position of the H when scoring: it only uses them to type the heavy atom as
    a donor (Trott & Olson 2010, J Comput Chem 31, 455), but `obabel -xr` DOES
    use it to type the receptor (F188). The measurement (vina --score_only of an
    acetone against a water with the H, without them and with the H mirrored) is
    reproduced with tools/validation/f157_vina_water_h.py; the values, in the
    F157 entry of ANALISIS.md.

    The H are built by molechestra, not by `obabel -h` (F188): obabel chose the
    orientation without looking at the environment and the second H came out
    turned at random around the O-H1 axis, so two identical runs gave different
    receptors; in 1CA2 one H ended up 1.46 A from the Zn and obabel -xr typed
    the imidazole coordinating it differently. Now the TIP3P H2O is built with
    `water.hydrogens` (r = 0.9572 A, H-O-H = 104.52 degrees; Jorgensen et al.
    1983, the same function the MCPB QM model uses):

      * first-shell water of ONE ion of --keep-ions: the H away from the ion
        (the metal on the prolongation of the H-O-H bisector), which is an
        orientation compatible with the physics -the idealised C2v-, and it is
        checked with `_h_on_metal_side`. What holds without a source is
        that the H point AWAY from the cation (M-O-H > 90 degrees,
        cation-proton repulsion); that the ion falls exactly on the bisector is
        an idealisation of the repo, not a measured datum (F188). CAREFUL: that
        fixes the M-O-H angle, not the TURN around the O-M axis: what each H
        accepts (the carbonyl next to it, a Thr...) is decided by the convention
        of `water.hydrogens`, not by the chemistry of the site;
      * BRIDGING water (it coordinates 2 or more ions, F188 review): the
        bisector goes against the sum of the O->M unit vectors and the H-O-H
        plane ends up perpendicular to the M-O-M plane. **With TWO ions** that
        leaves M-O-H >= 90 degrees against each one by construction; with 3 or
        more there is no guarantee and that is why the guard is evaluated
        against ALL of them and aborts. That the H-O-H plane ends up
        perpendicular to the M-O-M one is the sp3/lone-pair idealisation of the
        repo (VSEPR), not a measured datum: X-rays do not see those H. If the
        species is a mu-hydroxide (F191) the single H goes on that bisector,
        INSIDE the M-O-M plane -which leaves the O trigonal planar, not
        pyramidal: it is a DECLARED IDEALISATION, with the literature and the
        three reasons in `water._bridge_frame` (decided on 2026-11-19)-;
      * water without any ion nearby: there is no physical axis, so the
        ARBITRARY CONVENTION of `water.NO_METAL_AXIS` is used (bisector on +x).
        It is deterministic, not "correct": it still does not represent the
        environment. With 0 or 1 ions the azimuth is besides NOT invariant under
        the coordinate frame of the input (see the docstring of
        `molechestra/water.py`).

    The waters go with chain "W" and resseq renumbered 1..n (the resseq of the
    crystal may repeat between chains, and they all move to the W); the original
    -> new map is left in the log."""
    from . import water, pdbio
    p = ctx.paths
    ions = list(pdbio.iter_atoms(p.ions_pdb)) if p.ions_pdb.exists() else []
    metals = _metals_of_each_water(waters, ions)
    mode = _metal_water_mode(ctx.args)
    species = _species_of_each_water(waters, metals, mode, ph_of(ctx.args))
    LOG.info("recprep: receptor waters renumbered (chain W), original "
             "-> new: %s", ", ".join(
                 f"{w.chain or '-'}:{w.resname}{w.resseq}->W:WAT{i}"
                 for i, w in enumerate(waters, start=1)))
    pdbio.write_pdb(p.dock_waters_pdb, [
        pdbio.Atom("HETATM", i, "O", "WAT", "W", i, w.x, w.y, w.z, "O")
        for i, w in enumerate(waters, start=1)])
    ats, on_the_ion_side, without_guarantee = [], [], []
    expected = {i: 1 if e == "oh" else 2
                for i, e in enumerate(species, start=1)}
    for i, (w, ms, species_i) in enumerate(zip(waters, metals, species),
                                           start=1):
        o = pdbio.Atom("HETATM", 0, "O", "WAT", "W", i, w.x, w.y, w.z, "O")
        try:
            xyz = water.hydrogens((w.x, w.y, w.z),
                                  [(m.x, m.y, m.z) for m in ms] or None,
                                  species=species_i)
        except ValueError as e:
            raise StageError(
                f"[recprep] the H of WAT{i} could not be built: {e}. The "
                f"O is at ({w.x:.3f}, {w.y:.3f}, {w.z:.3f})"
                + (" and one of the ions "
                   + ", ".join(f"{m.resname}{m.resseq}" for m in ms)
                   + ", at the same point" if ms else "")
                + f": check {p.waters_pdb.name} and {p.ions_pdb.name}.") from e
        hs = [pdbio.Atom("HETATM", 0, n, "WAT", "W", i, *q, "H")
              for n, q in zip(("H1", "H2"), xyz)]
        ats += [o, *hs]
        # F188 (review): against ALL the ions it coordinates, not only the
        # closest one (a bridging water may have an H on top of the second).
        bad = [x for m in ms for x in _h_on_metal_side(o, hs, m)]
        on_the_ion_side += bad
        if bad and len(ms) > 2:
            # F188 (review 2): with 3 or more ions the construction does NOT
            # guarantee M-O-H >= 90 against all of them, so this abort is
            # EXPECTED and there is no overlap to look for.
            without_guarantee.append((i, len(ms)))
    pdbio.write_pdb(p.dock_waters_h, ats)
    way_round = ("\n    Way round: run with --dock-waters none (the waters do "
                 "not enter the docking receptor; 'assemble' puts them in the "
                 "complex all the same).")
    bad_geometry = _water_geometry(ats, expected)
    if bad_geometry:
        raise StageError(
            "[recprep] the H molechestra built for the receptor waters do not pass "
            f"the geometry check ({len(bad_geometry)} problem(s) with the O-H "
            "bond distance or with the separation between the 2 H):"
            "\n    " + "\n    ".join(bad_geometry)
            + f"\n    Check {p.dock_waters_h.name} and {p.dock_waters_pdb.name}:"
            " two overlapping crystal waters give this error (the H of one end "
            "up closer to the O of the other) (F188)." + way_round)
    if on_the_ion_side:
        if without_guarantee:
            # F188 (review 2): a branch documented as WITHOUT a guarantee.
            # Sending someone to look for an overlap here would be sending them
            # to look for something that does not exist, and the only way round
            # cannot be throwing away all the waters.
            diagnosis = (
                "\n    " + ", ".join(f"WAT{i} (coordinates {n} ions)"
                                     for i, n in without_guarantee)
                + ": with 3 or more ions molechestra's construction does **not "
                "guarantee** M-O-H >= 90 degrees against all of them (it only "
                "guarantees it with 2: see `_bridge_frame` in molechestra/water.py), "
                "so this abort is EXPECTED and there is NOTHING overlapping to "
                "look for: an orientation of 2 H moving away from 3 ions spread "
                "around the O does not always exist.\n"
                "    What to do:\n"
                "    1) Check whether those ions really are first shell of that "
                f"water in {p.ions_pdb.name}: partial occupancies, alternative "
                "positions (altloc) or a duplicated ion put three metals inside "
                "the cutoff without the site being one. If any of them is "
                "spurious, take it out of the input PDB or run without "
                "--keep-ions.\n"
                "    2) If the bridge between 3 metals is real (a cluster), "
                "that site does not go through --dock-waters but through "
                "--metal-sites: there the bridging water/OH enters as part of "
                "the bonded site, with its parameter package.\n"
                "    3) Chemically, a bridge between 3 metals at pH 7.4 is "
                "almost certainly oxo or hydroxide (0 or 1 H), not an H2O with "
                "2 H: putting it in the receptor with 2 H would offer Vina a "
                "donor that does not exist. molechestra knows how to build the "
                "hydroxide (--metal-water oh, F191), with the H on the bisector "
                "that moves away from the three ions; the oxo (0 H) it does "
                "not, and with 3 ions the automatic criterion does not apply "
                "because there is no source.")
        else:
            diagnosis = (
                "\n    molechestra builds them that way (F188), that is, with 1 or 2 "
                f"ions this should not happen: look at {p.dock_waters_h.name} "
                f"and check whether the O and the ion are overlapping in "
                f"{p.waters_pdb.name} / {p.ions_pdb.name}.")
        raise StageError(
            f"[recprep] {len(on_the_ion_side)} H of a first-shell water ended "
            "up on the side of the ion:\n    "
            + "\n    ".join(on_the_ion_side)
            + "\n    In a coordinated water the O looks at the ion and both H "
            "point away, so each H has to end up farther from the ion than the "
            "O (otherwise it is the cation against the proton)."
            + diagnosis + way_round)
    with_ion = sum(1 for ms in metals if ms)
    bridging = sum(1 for ms in metals if len(ms) > 1)
    LOG.info("recprep: the H of the %d receptor water(s) are built by molechestra "
             "(not obabel) with the geometry of the TIP3P H2O (r(O-H) = "
             "%s A, H-O-H = %s degrees; Jorgensen et al. 1983): %d water(s) "
             "with the H away from the ion(s) they coordinate (%d of them, "
             "bridging between 2 or more) and %d with molechestra's fixed convention "
             "-> %s (F188).", len(waters), water.R_OH, water.ANG_HOH, with_ion,
             bridging, len(waters) - with_ion, p.dock_waters_h.name)
    if len(waters) - with_ion:
        LOG.warning("recprep: %d receptor water(s) coordinate no ion of "
                    "--keep-ions, so there is no physical axis to orient their "
                    "H: an ARBITRARY CONVENTION of molechestra is used (H-O-H "
                    "bisector on +x). It is reproducible, it is not the "
                    "orientation of the crystal. Vina does not look at the "
                    "position of the H when scoring, but obabel -xr does use it "
                    "to type the receptor (F188).",
                    len(waters) - with_ion)
    _warn_about_the_species(species, mode, ph_of(ctx.args))
    return [pdbio.format_atom(x, serial=i) for i, x in enumerate(ats, start=1)]


def _warn_about_the_species(species: list, mode: str, ph: float) -> None:
    """F191: leave it said in the log which species each water entered as and
    what that decision does NOT prove."""
    oh = [i for i, e in enumerate(species, start=1) if e == "oh"]
    if not oh:
        return
    LOG.info("recprep: %d first-shell water(s) enter as a HYDROXIDE "
             "(a single H, type OA + 1 HD for Vina) through --metal-water %s: "
             "%s (F191).", len(oh), mode, ", ".join(f"WAT{i}" for i in oh))
    if mode == "auto":
        frac = 1.0 / (1.0 + 10 ** (PKA_MU_HYDROXIDE - ph))
        LOG.warning(
            "recprep: the bridging water(s) %s enter as a mu-hydroxide (1 H) "
            "because they bridge TWO ions of %s and the measured pKa of that "
            "bridge is 5.7-6.2 (Zn(II)/Zn(II) phosphotriesterase, Aubert et al. "
            "2004); with the highest value that could be cited (%s) and pH %g, "
            "Henderson-Hasselbalch gives %.0f %% of hydroxide. **Uncertainty "
            "budget:** the margin is only %.1f pKa units, and in the SAME site "
            "changing the metal moves it by up to +1.8 (Zn->Cd, Aubert 2004) "
            "-that is why the automatic criterion is not extended to other "
            "metals-. Besides, X-rays do not see that H: the assignment of the "
            "bridge as a hydroxide is structural, and the only direct "
            "measurement of the H of a coordinated water (neutrons of carbonic "
            "anhydrase II, Fisher et al. 2010) sees H2O. If your site is not "
            "one of those, --metal-water h2o.",
            ", ".join(f"WAT{i}" for i in oh),
            "/".join(MU_HYDROXIDE_METALS), PKA_MU_HYDROXIDE, ph, 100 * frac,
            ph - PKA_MU_HYDROXIDE)
    else:
        LOG.warning(
            "recprep: --metal-water oh: ALL the first-shell waters (%s) enter "
            "as hydroxides, because you asked for it and not because of a "
            "sourced criterion. If the site has more than one, you are putting "
            "several hydroxides in at once and no cited pKa backs that (the "
            "second pKa is much higher). The ones that coordinate no ion are "
            "still H2O. Check that the pKa of YOUR site is below the pH of the "
            "run (F191).",
            ", ".join(f"WAT{i}" for i in oh))


def _metals_for_docking(ctx: Ctx) -> list[str]:
    """HETATM of the bonded metal sites (metal, cluster, water/OH that
    coordinates) and of the ions of --keep-ions, for the docking receptor."""
    from . import metalsites, pdbio
    p = ctx.paths
    out, n = [], 0
    for s in metalsites.load(p.metal_sites_json):
        for r in s["residuos"]:
            for x in r["atoms"]:
                n += 1
                out.append(pdbio.format_atom(pdbio.Atom(
                    "HETATM", n, x["name"], r["resname"], r["chain"],
                    r["resseq"], x["x"], x["y"], x["z"], x["element"]),
                    serial=n))
    if p.ions_pdb.exists():
        for at in pdbio.iter_atoms(p.ions_pdb):
            n += 1
            at.record = "HETATM"
            out.append(pdbio.format_atom(at, serial=n))
    if out:
        LOG.info("recprep: %d atom(s) of metals/metal sites go to the docking "
                 "receptor", len(out))
    return out


def _autodock_types(pdbqt: Path) -> dict[tuple, str]:
    """{(chain, resseq, icode, resname, name): AutoDock type} of a pdbqt.

    The type is the last field of the line (the same as in `_n_hd`). A repeated
    key (two atoms with the same name in the same residue) is dropped: it cannot
    be compared unambiguously."""
    from . import pdbio
    out: dict[tuple, str] = {}
    repeated = set()
    with open(pdbqt, encoding="utf-8", errors="replace") as f:
        for line in f:
            at = pdbio.parse_atom(line)
            if at is None:
                continue
            k = (at.chain, at.resseq, at.icode, at.resname, at.name)
            if k in out:
                repeated.add(k)
            out[k] = line.split()[-1]
    for k in repeated:
        out.pop(k, None)
    return out


def _types_changed_by_the_waters(ctx: Ctx, without_waters: list[str]) -> None:
    """F188: warn if putting the waters in the receptor changed the AutoDock
    type of some atom that is NOT a water.

    The mechanism that originated F188 was exactly that: `obabel -xr` types by
    geometry over the WHOLE receptor, so a badly placed H re-types a neighbour
    (in 1CA2, the NE2 of the HID that coordinates the Zn went from N to NA, that
    is, the nitrogen coordinating the metal was offered to the ligand as a
    hydrogen bond acceptor). The `_h_on_metal_side` guard only covers the
    IONS: for any other heavy atom the risk is still open (with an O...X contact
    of D A, the worst azimuth leaves the H at D - 0.9572 A).

    This check introduces no number and decides no chemistry: it types the SAME
    receptor without the waters and compares. It warns (WARNING), it does not
    abort: a C -> A change is inert for Vina (measured in F102), the one that
    matters is N -> NA.

    **What it does NOT see (F188, review 2):** the comparison is by key
    (chain, resseq, icode, resname, name). If obabel re-perceives the residue
    and changes the resname or the name of the atom, or if the name is repeated
    inside the residue, the key does not match and that atom drops out of the
    comparison. That used to be silent and the check reported success all the
    same (the reviewer reproduced it with real obabel: it said no type had
    changed while the ND1 of a HIS went from N to NA and the imidazole came out
    as a separate fragment). Now the ones not compared are counted and come out
    in a separate WARNING."""
    p = ctx.paths
    p.receptor_no_waters.write_text("\n".join([*without_waters, "END"]) + "\n",
                                    encoding="utf-8")
    _receptor_to_pdbqt(ctx, p.receptor_no_waters, p.receptor_no_waters_pdbqt)
    if not has_content(p.receptor_no_waters_pdbqt):
        LOG.warning("recprep: the receptor without the waters could not be "
                    "typed (%s came out empty): the F188 check of whether the "
                    "waters re-typed any atom of the protein is left undone.",
                    p.receptor_no_waters_pdbqt.name)
        return
    with_w = _autodock_types(p.receptor_pdbqt)
    without_w = _autodock_types(p.receptor_no_waters_pdbqt)
    compared = [k for k in without_w if k in with_w]
    lost = len(without_w) - len(compared)
    if lost:
        # F188 (review 2): an atom whose key disappears drops out of the
        # comparison silently, and without this the check reported success all
        # the same.
        LOG.warning(
            "recprep: F188 check: %d of %d atom(s) of the receptor WITHOUT "
            "waters have no counterpart in the receptor WITH waters (the "
            "chain/resseq/icode/resname/name key does not appear, or it is "
            "repeated inside the residue) and are left OUT of the comparison: "
            "about those atoms this check says nothing. It happens if obabel "
            "re-perceives the residue and changes the name or the resname, "
            "which is exactly what would have to be caught. Look at %s against "
            "%s.", lost, len(without_w),
            p.receptor_no_waters_pdbqt.name, p.receptor_pdbqt.name)
    changed = [(k, without_w[k], with_w[k])
               for k in compared if without_w[k] != with_w[k]]
    if not changed:
        LOG.info("recprep: F188 check: the receptor waters did not change the "
                 "AutoDock type of any of the %d compared "
                 "protein/cofactor/ion atom(s).", len(compared))
        return
    LOG.warning(
        "recprep: the waters that entered the receptor CHANGED the AutoDock "
        "type of %d atom(s) that are not water: %s. obabel -xr types by "
        "geometry over the whole receptor, so an H of a water can re-type a "
        "neighbour (F188: in 1CA2 the NE2 of the HID that coordinates the Zn "
        "went from N to NA, that is, it was offered to the ligand as a hydrogen "
        "bond acceptor). C -> A is inert for Vina (F102); N -> NA or O -> OA is "
        "not. If you did not want that, run with --dock-waters none.",
        len(changed),
        ", ".join(f"{k[3]}{k[1]}{('/' + k[0]) if k[0] else ''}:{k[4]} "
                  f"{old} -> {new}" for k, old, new in changed[:20]))


def _receptor_pdbqt(ctx: Ctx) -> None:
    """recN.pdb -> rigid receptor.pdbqt; aborts if it comes out empty (F103)."""
    p = ctx.paths
    tool = _receptor_to_pdbqt(ctx, p.receptor_combined, p.receptor_pdbqt)
    if not has_content(p.receptor_pdbqt):
        raise StageError(f"[recprep] {tool} did not generate receptor.pdbqt "
                         "(it is missing or came out empty: look at the output "
                         "of obabel).")
    # the consequence that matters (F110): without polar H Vina sees no donors
    if _n_hd(p.receptor_pdbqt) == 0:
        raise StageError(
            "[recprep] receptor.pdbqt has no polar H at all (type HD): Vina "
            "would not see hydrogen bond donors. The input protein arrived "
            "without the H of N/O; pass a protonated one with --protein-h or "
            "drop the option.")
    LOG.info("recprep: rigid receptor -> %s (%s)", p.receptor_pdbqt.name, tool)


def _receptor_to_pdbqt(ctx: Ctx, src: Path, dst: Path) -> str:
    """PDB -> PDBQT of the receptor with Open Babel. Returns what it was done
    with.

    `prepare_receptor` of ADFR used to be preferred (F12) on the assumption that
    it typed better. Measured in 5G6R_holo and 3ZDN_SS against
    `prepare_receptor4` (the same code as MGLTools): the H and the types match
    except for S->SA and some C->A, and the Vina and Vinardo score of 35 poses
    is identical (max |dE| = 0.0 kcal/mol). Vina types by element and neighbours
    and ignores the charges (obabel -xr leaves them at 0). ADFR demands
    registration and did not change the result, so it was taken out (ANALISIS
    F102)."""
    run(["obabel", str(src), "-O", str(dst), "-xr"],
        stage="recprep", tag="obabel")
    return "Open Babel"
