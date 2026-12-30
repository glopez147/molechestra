"""paths.py - canonical file names in the working directory.

The state between stages is files on disk (spec §1/§7). This module
centralises the names so that every stage agrees on them, and so that the
minimal preconditions of each entry point (resume / partial inputs) can be
documented.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

# --------------------------------------------------------------------------- #
# Names written in Spanish before 2026-11-22                                   #
# --------------------------------------------------------------------------- #
#: The files and folders the pipeline produces were renamed to English. Work
#: dirs made before keep their old names, and everything that READS an earlier
#: output has to keep finding them: `legacy()` is the only place that knows the
#: old names. Writers always use the new name; old files are never deleted or
#: renamed.
#:
#: Exact basenames: new -> old.
_LEGACY_EXACT: dict[str, tuple[str, ...]] = {
    # analysis/ and the reports
    "SUMMARY.md": ("RESUMEN.md",),
    "report.html": ("informe.html",),
    "pca_eigenvalues.dat": ("pca_autovalores.dat",),
    "pca_projection.dat": ("pca_proyeccion.dat",),
    "pca_variance.dat": ("pca_varianza.dat",),
    "pca_modes.nmd": ("pca_modos.nmd",),
    "complex.prmtop": ("complejo.prmtop",),
    "ligand.prmtop": ("ligando.prmtop",),
    "complex_no_box.prmtop": ("complejo_sin_caja.prmtop",),
    "no_box.in": ("sin_caja.in",),
    "radii.in": ("radios.in",),
    "topologies.log": ("topologias.log",),
    "energies_per_frame.csv": ("energias_por_frame.csv",),
    "decomp_per_frame.csv": ("decomp_por_frame.csv",),
    # work dir
    "bonds.json": ("enlaces.json",),
    "bonds_tleap.json": ("enlaces_tleap.json",),
    "recN_no_waters.pdb": ("recN_sin_aguas.pdb",),
    "receptor_no_waters.pdbqt": ("receptor_sin_aguas.pdbqt",),
    "protein_no_caps.pdb": ("protein_sin_tapas.pdb",),
    "run_modes.sh": ("correr_modos.sh",),
    "GAMD_README.md": ("GAMD_LEEME.md",),
    "ASSEMBLY.json": ("ARMADO.json",),
    "ASSEMBLY.md": ("ARMADO.md",),
    "CONTENTS.md": ("CONTENIDO.md",),
    "MATRIX.md": ("MATRIZ.md",),
    "matrix.tsv": ("matriz.tsv",),
    "final_coordinates": ("coordenadas_finales",),
}

#: Names built from a variable part: (where, new affix, old affix). `where` is
#: "prefix" or "suffix" of the basename.
_LEGACY_AFFIX: tuple[tuple[str, str, str], ...] = (
    ("suffix", "_rmsd_complex.dat", "_rmsd_complejo.dat"),
    ("suffix", "_rmsd_site.dat", "_rmsd_sitio.dat"),
    ("suffix", "_natcont_natives.dat", "_natcont_nativos.dat"),
    ("suffix", ".no_c4.parm7", ".sin_c4.parm7"),
    ("suffix", "_capped_mix.mol2", "_tapado_mix.mol2"),
    ("suffix", "_capped.mol2", "_tapado.mol2"),
    ("suffix", "_parmchk2_raw.frcmod", "_parmchk2_crudo.frcmod"),
    ("suffix", ".origin", ".origen"),
    ("prefix", "METHODS.", "METODOS."),
)

#: stem of the persisted input structure before 2026-11-22 (`entrada.<ext>`)
LEGACY_INPUT_STEM = "entrada"


def legacy_names(name: str) -> tuple[str, ...]:
    """The old (Spanish) names a file now called `name` may have in a work dir
    made before 2026-11-22. Works on glob patterns too (`METHODS.*.md`)."""
    out = list(_LEGACY_EXACT.get(name, ()))
    for where, new, old in _LEGACY_AFFIX:
        if where == "suffix" and name.endswith(new) and len(name) > len(new):
            out.append(name[:-len(new)] + old)
        elif (where == "prefix" and name.startswith(new)
              and len(name) > len(new)):
            out.append(old + name[len(new):])
    return tuple(out)


def modern_name(name: str) -> str:
    """The inverse of `legacy_names`: the current name of an old file (or the
    name itself if it was never renamed)."""
    for new, olds in _LEGACY_EXACT.items():
        if name in olds:
            return new
    for where, new, old in _LEGACY_AFFIX:
        if where == "suffix" and name.endswith(old) and len(name) > len(old):
            return name[:-len(old)] + new
        if where == "prefix" and name.startswith(old) and len(name) > len(old):
            return new + name[len(old):]
    return name


def legacy(path, *old_names: str) -> Path:
    """The file to READ for `path`: `path` itself if it exists; if not, the
    first old name that exists in the same folder (`old_names`, or the table
    above when none are given); if none exists either, `path`.

    Only for reading an earlier output. Whatever is written goes to `path`.
    """
    path = Path(path)
    if path.exists():
        return path
    for old in old_names or legacy_names(path.name):
        candidate = path.parent / old
        if candidate.exists():
            return candidate
    return path


def legacy_glob(folder, pattern: str) -> list[Path]:
    """`folder.glob(pattern)` plus the files with the OLD name whose new
    equivalent is not there (an old `METODOS.es.md` counts unless there is a
    `METHODS.es.md`)."""
    folder = Path(folder)
    found = sorted(folder.glob(pattern))
    for old_pattern in legacy_names(pattern):
        for f in sorted(folder.glob(old_pattern)):
            if not (folder / modern_name(f.name)).exists():
                found.append(f)
    return found


# --------------------------------------------------------------------------- #
# Environment variables named MDPREP_* before the rename to Molechestra        #
# --------------------------------------------------------------------------- #
#: The software was called mdprep until 2026-12-24 and its environment
#: variables were MDPREP_*. A machine where they are still exported must not
#: fall back IN SILENCE to the defaults (e.g. the parameter cache going to
#: another directory): `getenv()` is the only place that knows the old names.
ENV_PREFIX = "MOLECHESTRA_"
LEGACY_ENV_PREFIX = "MDPREP_"

#: Old names that are not just the prefix swapped: new -> old names, in order
#: of preference. MDPREP_LATIDO was the Spanish name of MDPREP_HEARTBEAT.
_LEGACY_ENV_EXTRA: dict[str, tuple[str, ...]] = {
    "MOLECHESTRA_HEARTBEAT": ("MDPREP_HEARTBEAT", "MDPREP_LATIDO"),
}

#: (new, old) pairs already warned about: one warning per process is enough.
_ENV_WARNED: set[tuple[str, str]] = set()


def legacy_env_names(name: str) -> tuple[str, ...]:
    """The old names of the variable `name` (MOLECHESTRA_X -> MDPREP_X...)."""
    if name in _LEGACY_ENV_EXTRA:
        return _LEGACY_ENV_EXTRA[name]
    if not name.startswith(ENV_PREFIX):
        raise ValueError(f"{name!r} is not a {ENV_PREFIX}* variable")
    return (LEGACY_ENV_PREFIX + name[len(ENV_PREFIX):],)


def _warn_env(key: tuple[str, str], msg: str, *args) -> None:
    if key in _ENV_WARNED:
        return
    _ENV_WARNED.add(key)
    logging.getLogger("molechestra").warning(msg, *args)


def getenv(name: str, default: str | None = None) -> str | None:
    """`os.environ.get(name)` for a MOLECHESTRA_* variable, accepting its old
    MDPREP_* name.

    * only the new one set -> its value, no warning;
    * only the old one set -> its value, with a deprecation warning;
    * both set and different -> the new one wins, with a warning that the old
      one is ignored (same value: no warning).
    An empty value counts as unset, as `os.environ.get(...) or ...` did.
    """
    new = os.environ.get(name)
    olds = [(o, os.environ[o]) for o in legacy_env_names(name)
            if os.environ.get(o)]
    if new:
        for old, value in olds:
            if value != new:
                _warn_env(
                    (name, old),
                    "%s=%r is the deprecated name of %s and is IGNORED: "
                    "%s=%r wins. Unset %s.", old, value, name, name, new, old)
        return new
    if olds:
        old, value = olds[0]
        _warn_env((name, old),
                  "%s is deprecated (the software was renamed to "
                  "Molechestra): using its value %r. Export %s instead.",
                  old, value, name)
        return value
    return default


class Paths:
    def __init__(self, work: Path, system_name: str = "SYS",
                 resname_lib: str = "LIG"):
        self.work = Path(work)
        self.sys = system_name
        self.lig = resname_lib

    # stage 1 - separate
    #: F224: copy of the input structure (the `--structure`). The name is
    #: CANONICAL rather than the original on purpose: an input named like one
    #: of the stage's outputs (`full.pdb`, `protein_raw.pdb`...) would be
    #: overwritten. The original name is recorded in state.json
    #: (`stages.separate.extra.structure_original`). Work dirs made before
    #: 2026-11-22 have it as `entrada.<ext>` (LEGACY_INPUT_STEM).
    INPUT_STEM = "input"

    def input_structure(self, suffix: str) -> Path:
        """Where the copy of the input structure goes, with the original's
        extension: gemmi picks the reader by it (a .cif renamed .pdb cannot be
        read) and the `_chem_comp_bond` that 'param' needs exists only in the
        mmCIF.
        """
        return self.work / f"{self.INPUT_STEM}{suffix}"

    def input_structure_copy(self) -> Path | None:
        """The copy that 'separate' left, or None if there is none: a system
        built before F224 (the input lived only at the command-line path).
        The current name wins over the old `entrada.*`."""
        for stem in (self.INPUT_STEM, LEGACY_INPUT_STEM):
            for p in sorted(self.work.glob(f"{stem}.*")) + [self.work / stem]:
                if p.is_file():
                    return p
        return None

    @property
    def full_pdb(self): return self.work / "full.pdb"
    @property
    def protein_raw(self): return self.work / "protein_raw.pdb"

    @property
    def waters_pdb(self): return self.work / "waters_xtal.pdb"

    @property
    def ions_pdb(self): return self.work / "ions_xtal.pdb"

    @property
    def full_fixed_pdb(self): return self.work / "full_loops.pdb"

    # F555: the loop model of THIS system, made once and reused by every
    # later run of 'separate' (full_loops.pdb is only the scratch output of
    # one modelling and is moved over full.pdb)
    @property
    def loops_model_pdb(self): return self.work / "loops_model.pdb"
    @property
    def loops_model_json(self): return self.work / "loops_model.json"
    @property
    def center_json(self): return self.work / "center.json"

    def cof_raw(self, chain: str) -> Path:
        return self.work / f"cof_{chain}.pdb"

    def cof_chains_json(self): return self.work / "cof_chains.json"

    @property
    def modres_json(self): return self.work / "modres.json"   # modified residues

    @property
    def reaction_json(self): return self.work / "reaction.json"  # --reaction

    @property
    def metal_sites_json(self): return self.work / "metal_sites.json"  # bonded sites (F5)

    @property
    def bonds_json(self): return self.work / "bonds.json"  # inter-residue bonds (F56)

    @property
    def bonds_tleap_json(self): return self.work / "bonds_tleap.json"

    # stage 2 - protonate
    @property
    def protein_amber(self): return self.work / "protein_amber.pdb"        # heavy atoms
    @property
    def protein_amber_H(self): return self.work / "protein_amber_H.pdb"    # with H
    @property
    def protein_pqr(self): return self.work / "protein.pqr"

    # stage 3 - ligprep
    @property
    def lig_sdf(self): return self.work / "lig.sdf"
    @property
    def lig_pdbqt(self): return self.work / "lig.pdbqt"
    @property
    def lig_ref_pdb(self): return self.work / "lig_ref.pdb"   # 3D with H for param

    # --lig-in-str (F840): the pose comes from the input structure. 'separate'
    # writes the heavy atoms of the chosen copy; 'ligprep' puts the chemistry
    # (SMILES or CCD) on them, with H, and 'placepose' reads that as the pose.
    @property
    def lig_struct_raw(self): return self.work / "lig_struct_raw.pdb"
    @property
    def lig_struct_sdf(self): return self.work / "lig_struct.sdf"

    def ccd_component(self, code: str) -> Path:
        """F841: cache of a wwPDB CCD component file (downloaded once)."""
        return self.work / "ccd" / f"{code.upper()}.cif"

    # --extra-ligand (opt-in): a SECOND (third...) different molecule docked in
    # the same box. Everything hangs off its resname so that two ligands never
    # share a file (multilig.py).
    def extra_lig_sdf(self, resname: str) -> Path:
        return self.work / f"lig_{resname.upper()}.sdf"

    def extra_lig_pdbqt(self, resname: str) -> Path:
        return self.work / f"lig_{resname.upper()}.pdbqt"

    def extra_lig_ref_pdb(self, resname: str) -> Path:
        return self.work / f"lig_{resname.upper()}_ref.pdb"

    def extra_lig_mol2(self, resname: str) -> Path:
        return self.work / f"{resname.upper()}.mol2"

    def extra_lig_frcmod(self, resname: str) -> Path:
        return self.work / f"{resname.upper()}.frcmod"

    def extra_lig_lib(self, resname: str) -> Path:
        return self.work / f"{resname.upper()}.lib"

    def extra_dock_out(self, resname: str) -> Path:
        """Poses of ONE of the ligands of the set (the main one keeps using
        dock_out.pdbqt, so nothing downstream changes in a single-ligand
        run)."""
        return self.work / f"dock_out_{resname.upper()}.pdbqt"

    def extra_lig_pose(self, resname: str) -> Path:
        return self.work / f"{resname.upper()}_pose.pdb"

    # stage 4 - recprep
    def cof_h(self, chain: str) -> Path:
        return self.work / f"cof{chain}_H.pdb"
    @property
    def receptor_combined(self): return self.work / "recN.pdb"
    @property
    def receptor_pdbqt(self): return self.work / "receptor.pdbqt"
    # --flex-residues (opt-in): the rigid/flexible PAIR Meeko writes. The
    # default receptor above does NOT change; these two only exist when
    # flexible side chains were asked for.
    @property
    def receptor_meeko_base(self): return self.work / "receptor_mk"
    @property
    def receptor_mk_rigid(self): return self.work / "receptor_mk_rigid.pdbqt"
    @property
    def receptor_mk_flex(self): return self.work / "receptor_mk_flex.pdbqt"
    # --keep-waters waters that go into the receptor with --dock-waters (F157)
    @property
    def dock_waters_pdb(self): return self.work / "dock_waters.pdb"
    @property
    def dock_waters_h(self): return self.work / "dock_waters_H.pdb"
    # F188 control: the SAME receptor without the waters, to compare the
    # AutoDock types with and without them (a built H should not re-type the
    # protein)
    @property
    def receptor_no_waters(self): return self.work / "recN_no_waters.pdb"
    @property
    def receptor_no_waters_pdbqt(self):
        return self.work / "receptor_no_waters.pdbqt"

    # stage 6 - cofactor param (automatic GAFF/AM1-BCC parameterisation)
    def cof_mol2(self, resname: str) -> Path:
        return self.work / f"{resname}.mol2"

    def cof_frcmod(self, resname: str) -> Path:
        return self.work / f"{resname}.frcmod"

    def cof_lib(self, resname: str) -> Path:
        return self.work / f"{resname}.lib"

    def cof_param_ref(self, resname: str) -> Path:
        """Cofactor with H used as the reference geometry for antechamber."""
        return self.work / f"{resname}_param_ref.pdb"

    # stage 5 - dock
    @property
    def dock_out(self): return self.work / "dock_out.pdbqt"
    @property
    def dock_energies(self): return self.work / "dock_energies.json"
    #: --flex-residues: the conformation of each moved side chain, pose by
    #: pose. 'assemble' applies the one of the chosen pose to the complex.
    @property
    def flex_sidechains(self): return self.work / "flex_sidechains.json"

    def dock_out_rank(self, rank: int) -> Path:
        """Poses for one particular pocket (multi-box docking with fpocket)."""
        return self.work / f"dock_out_pocket{rank}.pdbqt"

    def dock_out_run(self, rank: int, run: int) -> Path:
        """Poses of ONE independent run (--dock-runs > 1). All of them are
        kept: they are the artefact that backs the convergence analysis."""
        return self.work / f"dock_out_pocket{rank}_run{run}.pdbqt"

    @property
    def dock_compare(self): return self.work / "dock_candidates.json"

    # fpocket (stage 1 / 'pockets' subcommand)
    @property
    def pockets_json(self): return self.work / "pockets.json"
    @property
    def pockets_input_pdb(self):
        """F350: the PDB `pockets --structure X.cif` converts the CIF to. NOT
        full.pdb, which 'separate' may have replaced with modelled loops."""
        return self.work / "pockets_input.pdb"

    # stage 6 - param
    @property
    def lig_mol2(self): return self.work / f"{self.lig}.mol2"
    @property
    def lig_frcmod(self): return self.work / f"{self.lig}.frcmod"
    @property
    def lig_lib(self): return self.work / f"{self.lig}.lib"

    # stage 7 - placepose
    @property
    def lig_pose(self): return self.work / f"{self.lig}_pose.pdb"
    @property
    def pose_table(self): return self.work / "pose_table.json"

    # stage 8 - assemble
    @property
    def complex_pdb(self): return self.work / "complex.pdb"

    # stage 9 - tleap
    @property
    def solv_p1(self): return self.work / "solv_p1.pdb"
    @property
    def ions_p1(self): return self.work / "ions_p1.pdb"   # after addions (F206)
    @property
    def solv_pdb(self): return self.work / "solv.pdb"
    @property
    def salt_placement_json(self): return self.work / "salt_placement.json"
    @property
    def prmtop(self): return self.work / f"{self.sys}.prmtop"
    @property
    def inpcrd(self): return self.work / f"{self.sys}.inpcrd"
    @property
    def leap_log(self): return self.work / "leap.log"

    # stage 10 - validate
    @property
    def validation_json(self): return self.work / "validation.json"
    @property
    def crystal_waters_json(self): return self.work / "crystal_waters.json"

    # stage 11 - md-inputs
    @property
    def mdinputs_dir(self): return self.work
    @property
    def run_replicas(self): return self.work / "run_replicas.sh"


def subdir(work, given, default: str) -> Path:
    """Output folder of a subcommand: `<work>/<default>`, or what was asked for.

    It exists so as not to repeat a mistake that already happened once with
    `--analysis-dir`: `work` is usually RELATIVE (`systems/X`), so building the
    default as `work / "something"` and then joining it with `work` again gives
    `systems/X/systems/X/something`. Only what came from the command line is
    joined with `work`.
    """
    p = Path(given) if given else (Path(work) / default)
    if p.is_absolute():
        return p
    return (Path(work) / p).resolve() if given else p.resolve()
