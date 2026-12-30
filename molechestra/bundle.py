"""'bundle' subcommand: the package that gets uploaded to Zenodo.

What is needed for somebody else to **repeat** the work, not for them to
download 50 GB: the inputs, the topology, every `.in`, the state, the analysis
and the fingerprint of the environment. The trajectories are left out by
default and have to be asked for with `--include-trajectories`, because they
are 99.9 % of the weight and are almost never what the reviewer needs.

Three things that make it genuinely useful:

* **SHA-256 of everything**, in `CHECKSUMS.sha256`, in the `sha256sum -c`
  format. A deposit without checksums makes it impossible to show that what was
  downloaded is what was uploaded.
* **`zenodo.json`** with the fields the form asks for, already filled in with
  whatever can be deduced; what cannot stays as a visible
  `[TO BE COMPLETED: ...]`.
* **`CONTENTS.md`**, which explains what each file is for. A zip with 40
  unexplained files is not a reproducible deposit.
"""
from __future__ import annotations

import json
import logging
import re
import shutil
import stat
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from .context import Ctx
from .errors import PreflightError
from .state import _sha256 as _state_hash    # F230: the one state.json records
from .paths import legacy_glob
from .shell import copy_file, file_sha256

LOG = logging.getLogger("molechestra")

#: What goes in, in order of importance. (pattern, target folder, what for).
#: The patterns are globs over the working directory.
CONTENTS = (
    # --- what is essential to rebuild the system ---
    ("*.cif", "preparation", "input structure"),
    # F219: the inputs that came in by path and that 'param'/'assemble'/the CLI
    # copied into the work dir with a canonical name. They go before "*.pdb" so
    # that ref_param.pdb is not described as just another intermediate
    # structure, and "*.origin" goes first so that the "<stem>.*" do not catch
    # it. The folder names and the files the pipeline names (`*.origin`,
    # `METHODS.*.md`) were Spanish before 2026-11-22: the old files are still
    # picked up (paths.legacy_glob).
    ("*.origin", "preparation", "original name of each input copied with a "
                            "canonical name"),
    ("ref_param.*", "preparation", "3D reference geometry of the ligand "
                               "(--ref-pdb), the one the charges were computed "
                               "with"),
    ("cofactor_map.*", "preparation", "atom map of the cofactor prep<->PDB "
                                  "(--cofactor-map)"),
    ("config.*", "preparation", "configuration file (--config) the run used"),
    ("restraints_input.*", "preparation", "user restraints file "
                                          "(--restraints-file)"),
    # F232: the protein given by path instead of the output of the previous
    # stage. Before "*.pdb": it is an input of the run, not an intermediate.
    ("protein_input.*", "preparation", "raw protein (--protein) protonated "
                                       "instead of protein_raw.pdb"),
    ("protein_h_input.*", "preparation", "protonated protein (--protein-h) "
                                         "the docking receptor was built "
                                         "from"),
    ("*.pdb", "preparation", "intermediate structures and final complex"),
    # --membrane: without these two the packing of the bilayer can neither be
    # redone (the .inp carries the box and the composition) nor verified (the
    # .log carries PACKMOL's convergence verdict, which since F234 is what
    # decides whether the system is any good). bilayer.pdb already comes in
    # through "*.pdb".
    ("packmol.inp", "preparation", "PACKMOL input: box, composition and "
                               "restrictions the bilayer was packed with"),
    ("packmol.log", "preparation", "PACKMOL output, with its convergence verdict"),
    # F214: without the docking input and its poses, the docking of the deposit
    # can neither be redone nor verified; only reassembled from the complex.
    ("lig.sdf", "docking", "3D ligand generated from the SMILES (input of the "
                           "docking)"),
    ("*.pdbqt", "docking", "docking in PDBQT: rigid receptor, ligand and poses "
                           "of each box and run"),
    ("dock_candidates.json", "docking", "cavities compared"),
    ("state.json", ".", "everything the pipeline recorded while it ran"),
    ("validation.json", ".", "checks of the assembled system"),
    ("center.json", "preparation", "centre and box of the docking"),
    # --- topology and coordinates ---
    ("*.prmtop", "topology", "AMBER topology"),
    ("*.inpcrd", "topology", "initial coordinates"),
    ("*.lib", "topology", "library of the ligand/cofactor"),
    ("*.frcmod", "topology", "missing parameters"),
    ("*.mol2", "topology", "ligand with charges"),
    # --- how it was run ---
    ("*.in", "inputs", ("AMBER inputs (minimisation, heating, equilibration, "
                       "production)")),
    ("run_replicas.sh", "inputs", "orchestrator of the replicas"),
    ("restraints.disang", "inputs", "user restraints (Amber &rst) the .in "
                                    "files name with DISANG="),
    ("submit.slurm", "inputs", "submission to the queue"),
    # --- results ---
    ("dock_energies.json", "results", "docking affinities"),
    ("pose_table.json", "results", "poses evaluated"),
    # F461: whether the ligand was still in the site when production started.
    # Without it a deposit cannot be checked on that point at all: the .rst
    # files of the equilibration do not travel with the bundle.
    ("site_check.json", "results", "was each ligand still in the site at the "
                                   "end of the equilibration?"),
    ("METHODS.*.md", ".", "generated methods section"),
)

#: whole folders that are copied as they are if they exist
FOLDERS = (
    ("environment", ("fingerprint of the environment: versions, conda export, "
                    "container recipe")),
    ("logs", "logs of each run"),
)

#: Of the analysis everything is taken EXCEPT what weighs a lot and adds
#: nothing: the stripped trajectories (they are regenerated) and the leftovers
#: of MMPBSA.py. `reference.frc` is 152 MB per replica of scaffolding that
#: `keep_files=0` does not delete, and without this line it was 88 % of the
#: weight of the deposit.
EXCLUDE_ANALYSIS = ("*.nc", "*_strip.nc", "reference.frc", "_MMPBSA_*")

#: production trajectories (only with --include-trajectories)
TRAJECTORIES = ("rep*/md.nc", "rep*/md.*.nc", "rep*/*.rst")

#: F211. The deposit is PUBLIC: it cannot carry user names. The home of an
#: absolute path is written as `~`, which is what is needed to read it
#: (`~/amber26/bin/pmemd.cuda` still says that pmemd came from a local
#: installation and not from the conda environment; `/usr/bin/cpptraj` does not
#: change).
_RE_HOME = re.compile(r"/(?:home|Users)/[^/\s\"'<>|]+")

#: Not opened for sanitising: binaries (a substitution there would break them)
#: and any file larger than the limit.
_BINARIES = {".nc", ".ncrst", ".npy", ".npz", ".zip", ".gz", ".tar", ".bz2",
             ".xz", ".png", ".jpg", ".pdf", ".frc", ".mdcrd", ".nc4"}
_SANITISE_LIMIT = 64 << 20          # 64 MB: covers prmtop and inpcrd with room


def _size(n: int) -> str:
    for u in ("B", "KB", "MB", "GB"):
        if n < 1024 or u == "GB":
            return f"{n:.1f} {u}" if u != "B" else f"{n} B"
        n /= 1024.0
    return f"{n:.1f} GB"


def _copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    copy_file(src, dst, metadata=True)


#: F348: written in every package as soon as its folder is created. `--force`
#: deletes a folder only if it carries it (or the CHECKSUMS of a bundle made
#: before the marker existed).
MARKER = ".molechestra-bundle"


def _refuse_unsafe_root(root: Path, work: Path) -> None:
    """F348: `--bundle-dir .` (or the work dir, or one of its parents) made
    `--force` run rmtree on the system itself. The package goes in a folder of
    its own, never on top of the work dir or of anything with a state.json."""
    r = Path(root).resolve()
    w = Path(work).resolve()
    if r == w or r in w.parents:
        raise PreflightError(
            f"[bundle] --bundle-dir points at {root}, which is the work dir "
            f"{work} or a folder that contains it. The package needs a folder "
            "of its own (the default is bundle_<name> inside the work dir).")
    # a previous bundle carries a COPY of state.json: that one is not a work dir
    if (r / "state.json").exists() and not _is_own_bundle(r):
        raise PreflightError(
            f"[bundle] {root} has a state.json: it is a work dir of molechestra, "
            "not a package. Choose another --bundle-dir.")


def _is_own_bundle(root: Path) -> bool:
    return (root / MARKER).is_file() or (root / "CHECKSUMS.sha256").is_file()


def bundle_cmd(ctx: Ctx) -> None:
    a = ctx.args
    work = ctx.work
    name = (getattr(a, "system_name", None) or work.name or "molechestra")
    from .paths import subdir
    root = subdir(work, getattr(a, "bundle_dir", None), f"bundle_{name}")
    _refuse_unsafe_root(root, work)
    if root.exists():
        if not getattr(a, "force", False):
            raise PreflightError(
                f"[bundle] {root} already exists. Delete it or run with "
                "--force (a half-made deposit mixed with another one is worse "
                "than none).")
        if not _is_own_bundle(root):
            raise PreflightError(
                f"[bundle] {root} exists and is not a package made by "
                f"'molechestra bundle' (it has neither {MARKER} nor "
                "CHECKSUMS.sha256). --force only replaces a previous bundle; "
                "delete that folder by hand if it really has to go, or choose "
                "another --bundle-dir.")
        shutil.rmtree(root)
    root.mkdir(parents=True)
    # F348: the marker that lets a later --force know this folder is ours
    (root / MARKER).write_text("made by molechestra bundle\n", encoding="utf-8",
                               newline="\n")

    LOG.info("bundle: building the package in %s", root)
    copied: list[tuple[Path, str]] = []        # (target, what for)

    # --- the input structure (F214/F224). It goes BEFORE the patterns so that
    # it is stated that THAT file is the input of the pipeline and not just
    # another one of the intermediate .pdb the glob takes ---
    first_struct = _starting_structure(work,
                                          getattr(ctx.state, "data", {}) or {})
    if first_struct is not None:
        dst = root / "preparation" / first_struct.name
        if not dst.is_file():
            _copy(first_struct, dst)
            copied.append((dst, "input structure: the entry point of the "
                                "pipeline, the one everything is rebuilt "
                                "from"))

    for pattern, sub, what_for in CONTENTS:
        for f in legacy_glob(work, pattern):
            if not f.is_file() or f.name.startswith("bundle_"):
                continue
            dst = root / sub / f.name if sub != "." else root / f.name
            if dst.is_file():          # it already came in through another pattern
                continue
            _copy(f, dst)
            copied.append((dst, what_for))

    for folder, what_for in FOLDERS:
        source = work / folder
        if not source.is_dir():
            continue
        for f in sorted(source.rglob("*")):
            if f.is_file():
                _copy(f, root / folder / f.relative_to(source))
                copied.append((root / folder / f.relative_to(source), what_for))

    # --- analysis: everything but the stripped trajectories ---
    for d in sorted(work.glob("analysis*")):
        if not d.is_dir():
            continue
        for f in sorted(d.rglob("*")):
            if not f.is_file():
                continue
            if any(f.match(p) for p in EXCLUDE_ANALYSIS):
                continue
            rel = f.relative_to(work)
            _copy(f, root / rel)
            copied.append((root / rel, "post-MD analysis"))

    # --- inputs of each replica (the .in with the seed already substituted) ---
    for f in sorted(work.glob("rep*/*.in")):
        _copy(f, root / "inputs" / f.parent.name / f.name)
        copied.append((root / "inputs" / f.parent.name / f.name,
                       "inputs of the replica, with its seed"))

    # --- final coordinates: the last production restart of each replica. They
    # weigh MB (not GB) and the checklist of Commun. Biol. 6:268 (2023) asks
    # for them; they always go in. A .rst.tmp is a chunk cut short: never ---
    for rst in _final_restarts(work):
        dst = root / "final_coordinates" / rst.parent.name / rst.name
        _copy(rst, dst)
        copied.append((dst, "final coordinates of the production (last "
                            "restart of the replica)"))

    # --- trajectories: only if they are asked for ---
    include = bool(getattr(a, "include_trajectories", False))
    traj_size = sum(f.stat().st_size for p in TRAJECTORIES
                    for f in work.glob(p) if f.is_file())
    if include:
        for pattern in TRAJECTORIES:
            for f in sorted(work.glob(pattern)):
                if f.is_file():
                    rel = f.relative_to(work)
                    _copy(f, root / "trajectories" / rel)
                    copied.append((root / "trajectories" / rel,
                                   "production trajectory"))
    elif traj_size:
        LOG.info("bundle: %s of trajectories and restarts are left out. With "
                 "--include-trajectories they go in (and in many cases the "
                 "deposit goes past the 50 GB limit of Zenodo).",
                 _size(traj_size))

    if not copied:
        raise PreflightError(
            f"[bundle] found nothing to package in {work}. Run the pipeline "
            "first.")

    # --- assembly table: it is built here, from the files of the system
    # (after the check above: a package with only the table is not a deposit)
    from .assembly import write_assembly
    state = getattr(ctx.state, "data", {}) or {}
    prmtop = ctx.paths.prmtop if ctx.paths.prmtop.is_file() else None
    for f in write_assembly(root, work, state, prmtop, "es", "ASSEMBLY.md"):
        copied.append((f, "assembly table of the system (box, atoms, "
                          "protonation, restraints, cutoff, thermostat, "
                          "versions)"))

    # --- path sanitising (F211), BEFORE the CONTENTS and the CHECKSUMS ---
    # It goes after ASSEMBLY.md (which is written from the files of the system,
    # with their paths) and before CONTENTS.md (which records the size of each
    # file) and CHECKSUMS (which has to hash the already sanitised file).
    n_paths, n_files = _sanitise_users(root)
    if n_paths:
        LOG.info("bundle: %d user home path(s) in %d file(s) rewritten as `~` "
                 "(the deposit is public; the path still says which "
                 "installation each binary came from).", n_paths, n_files)

    # --- contents, metadata and checksums, IN THAT ORDER ---
    # The CHECKSUMS goes last on purpose: it has to cover CONTENTS.md and
    # zenodo.json as well. If it were written first, a `sha256sum -c` would say
    # "ok" without having verified the two files that explain the deposit and
    # declare its metadata.
    cont = _contents_md(root, copied, name, include, traj_size)
    zen = _zenodo_json(root, ctx, name)
    chk = _checksums(root)

    total = sum(f.stat().st_size for f in root.rglob("*") if f.is_file())
    LOG.info("bundle: %d file(s), %s in total", len(copied) + 3, _size(total))
    LOG.info("bundle: %s, %s and %s written", chk.name, cont.name, zen.name)

    compressed = _compress(root) if getattr(a, "zip", False) else None
    if compressed:
        LOG.info("bundle: compressed -> %s (%s)", compressed.name,
                 _size(compressed.stat().st_size))

    LOG.warning("bundle: before uploading it, fill in the "
                "[TO BE COMPLETED: ...] fields of %s (authors, licence, title).",
                zen.name)
    # FILES are recorded, not the folder: state.record hashes each output and a
    # folder cannot be hashed. The CHECKSUMS sums up the whole package, so its
    # hash changes if anything inside it changes.
    outputs = [chk] + ([compressed] if compressed else [])
    ctx.state.record("bundle", outputs=outputs,
                     extra={"n_archivos": len(copied) + 3,
                            "bytes": total,
                            "carpeta": str(root),
                            "trayectorias": include})


def _final_restarts(work: Path) -> list[Path]:
    """The last production restart of each replica: rep*/md.rst, or with chunks
    the md.NNN.rst with the highest number. The .rst.tmp (a half-finished
    chunk) do not count: run_replicas.sh only renames a finished chunk to
    .rst."""
    out = []
    for rep in sorted(p for p in work.glob("rep*") if p.is_dir()):
        chunks = sorted(rep.glob("md.[0-9]*.rst"),
                        key=lambda p: int(p.name.split(".")[1])
                        if p.name.split(".")[1].isdigit() else -1)
        if chunks:
            out.append(chunks[-1])
        elif (rep / "md.rst").is_file():
            out.append(rep / "md.rst")
    return out


def _starting_structure(work: Path, state: dict) -> Path | None:
    """The structure the pipeline started from (the `--structure` of
    `separate`), if it can be found. `state.json` holds the path as it was
    typed on the console, which may be relative to a directory that no longer
    exists (in 3ZDN_RR_loopv2_m1 it is `systems/3ZDN_A.cif`): it is tried as it
    is, next to the work dir and inside it. If it does not turn up, a warning
    with the name is given: the deposit cannot invent it, but whoever uploads
    it has to know that the input of the pipeline is missing.

    Since F224 'separate' leaves a copy in the work dir (`input.<ext>`, or
    `entrada.<ext>` before 2026-11-22) and
    that one is used: it is the normal case. The search by the console path is
    left for the systems built BEFORE F224, where there is no copy to use."""
    sep = ((state.get("stages") or {}).get("separate") or {})
    copy = (sep.get("extra") or {}).get("structure_copy")
    if copy and (work / copy).is_file():
        return work / copy                       # F224
    path = (sep.get("args") or {}).get("structure")
    inputs = sep.get("inputs") or {}
    recorded = list(inputs.keys())
    name = Path(path).name if path else (recorded[0] if recorded else None)
    if not name or (work / name).is_file():
        return None                 # there was no separate, or the glob has it
    # F230: `path` is the console one and it may be RELATIVE, so it resolves
    # against the directory `molechestra` is run from and not against the system: if
    # there is another file with the same name there, the deposit takes the
    # WRONG input. state.json already holds the hash of the original, so the
    # candidate is only accepted if it matches.
    expected = inputs.get(name)
    for c in ([Path(path), work.parent / path] if path else []) + \
             [work.parent / name]:
        try:
            if not c.is_file():
                continue
            if expected is None:
                LOG.warning(
                    "bundle: the input structure (%s) was taken from %s, but "
                    "state.json did not record its hash: it could NOT be "
                    "verified that it is the input of this run.", name, c)
                return c
            if _state_hash(c) == expected:
                return c
            LOG.warning(
                "bundle: %s has the name of the input structure but is NOT the "
                "one of this run (hash %s, %s was expected): it is discarded.",
                c, _state_hash(c), expected)
        except OSError:             # pragma: no cover - impossible path
            continue
    LOG.warning("bundle: the input structure (%s) is neither in %s nor where "
                "state.json recorded it: the deposit is left without the input "
                "of the pipeline. Copy it into preparation/ by hand.", name, work)
    return None


def _sanitise_users(root: Path) -> tuple[int, int]:
    """F211. Rewrites `/home/<user>` as `~` across the whole deposit (it is
    public). Returns (paths sanitised, files touched)."""
    n_paths = n_files = 0
    for f in sorted(root.rglob("*")):
        if (not f.is_file() or f.suffix.lower() in _BINARIES
                or f.stat().st_size > _SANITISE_LIMIT):
            continue
        try:
            with open(f, encoding="utf-8", newline="") as fh:
                text = fh.read()
        except (OSError, UnicodeDecodeError):      # binary without extension
            continue
        new_text, n = _RE_HOME.subn("~", text)
        if not n:
            continue
        try:
            with open(f, "w", encoding="utf-8", newline="") as fh:
                fh.write(new_text)
        except PermissionError:
            # the copy inherits the permissions of the original (`copy_file`
            # carries the metadata): if it came read-only, THE COPY in the
            # deposit is unlocked, never the file of the system.
            f.chmod(f.stat().st_mode | stat.S_IWUSR)
            with open(f, "w", encoding="utf-8", newline="") as fh:
                fh.write(new_text)
        n_paths += n
        n_files += 1
    return n_paths, n_files


def _checksums(root: Path) -> Path:
    """SHA-256 of everything, in the format `sha256sum -c` understands."""
    lines = []
    for f in sorted(root.rglob("*")):
        if f.is_file():
            rel = str(f.relative_to(root)).replace("\\", "/")
            lines.append(f"{file_sha256(f)}  {rel}")
    dst = root / "CHECKSUMS.sha256"
    dst.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return dst


def _contents_md(root: Path, copied, name: str, with_trajs: bool,
                 trajs_size: int) -> Path:
    per_folder: dict[str, list[tuple[str, str, int]]] = {}
    for dst, what_for in copied:
        rel = dst.relative_to(root)
        folder = str(rel.parent).replace("\\", "/")
        per_folder.setdefault(folder, []).append(
            (rel.name, what_for, dst.stat().st_size))

    L = [f"# Contents of the deposit - {name}", "",
         (f"Generated by `molechestra bundle` on "
         f"{datetime.now(timezone.utc).date().isoformat()}."), "",
         "## How to check that it is complete", "",
         "```bash",
         "sha256sum -c CHECKSUMS.sha256",
         "```", "",
         "## How to rebuild the environment", "",
         "```bash",
         "conda env create -f environment/environment.yml -n molechestra",
         "# or, exactly, with the URLs of each package:",
         "conda create -n molechestra --file environment/conda-explicit.txt",
         "```", "",
         ("`environment/versions.json` has the version **and the path** of "
         "every binary that was used: that shows, for example, whether "
         "`pmemd.cuda` came from a local Amber installation and not from the "
         "conda environment. The user's home is written as `~` across the "
         "whole deposit (logs included): a public deposit does not carry user "
         "names. The digest of the molechestra source acts as a version "
         "identifier: two runs with the same digest ran the same program."),
         "",
         "## Files", ""]

    for folder in sorted(per_folder, key=lambda c: (c != ".", c)):
        title = "root of the deposit" if folder == "." else f"`{folder}/`"
        L += [f"### {title}", "", "| file | what it is | size |",
              "|---|---|---|"]
        seen = set()
        for n, what_for, size in sorted(per_folder[folder]):
            if n in seen:
                continue
            seen.add(n)
            L.append(f"| `{n}` | {what_for} | {_size(size)} |")
        L.append("")

    L += ["### Generated by `molechestra bundle`", "",
          "| file | what it is |", "|---|---|",
          "| `CHECKSUMS.sha256` | fingerprint of each file |",
          "| `CONTENTS.md` | this |",
          "| `zenodo.json` | metadata for the Zenodo form |", ""]

    if not with_trajs and trajs_size:
        L += ["## What is NOT here", "",
              (f"The production trajectories and the intermediate restarts "
              f"({_size(trajs_size)}; the final coordinates of each replica ARE "
              "here, in `final_coordinates/`) were left out on purpose: they "
              "are the bulk of the weight and they are almost never what is "
              "needed to repeat the work. With the topology, the `.in` files "
              "and the seeds of this deposit the MD runs again identically."),
              "",
              "To include them: `molechestra bundle --include-trajectories`.", ""]

    dst = root / "CONTENTS.md"
    dst.write_text("\n".join(L), encoding="utf-8", newline="\n")
    return dst


def _zenodo_json(root: Path, ctx: Ctx, name: str) -> Path:
    """Metadata in the format of the Zenodo API, with visible gaps."""
    state = getattr(ctx.state, "data", {}) or {}
    meta = state.get("meta", {}) or {}
    stages = state.get("stages", {}) or {}
    md = (stages.get("md-inputs", {}).get("extra") or {})
    tleap = (stages.get("tleap", {}).get("extra") or {})

    desc = [(f"Preparation and molecular dynamics simulation data of the "
            f"{name} system, generated with molechestra.")]
    if md.get("replicas") and md.get("prod_ns"):
        desc.append(f"{md['replicas']} replicas of {md['prod_ns']} ns.")
    if tleap.get("protein_ff"):
        desc.append(f"Force field {tleap['protein_ff']} with "
                    f"{str(tleap.get('water', '')).upper()} water.")
    if meta.get("ligand_smiles"):
        desc.append(f"Ligand: {meta['ligand_smiles']}.")
    desc.append("Includes topology, coordinates, AMBER inputs, analysis "
                "results and the full fingerprint of the computing "
                "environment. See CONTENTS.md.")

    keywords = ["molecular dynamics", "AMBER", "molechestra"]
    if tleap.get("protein_ff"):
        keywords.append(str(tleap["protein_ff"]))
    if meta.get("cofactor_lib_resname"):
        keywords.append(str(meta["cofactor_lib_resname"]))

    data = {
        "metadata": {
            "title": f"[TO BE COMPLETED: title] - MD data of {name}",
            "upload_type": "dataset",
            "description": " ".join(desc),
            "creators": [
                {"name": "[TO BE COMPLETED: Surname, Given name]",
                 "affiliation": "[TO BE COMPLETED: institution]",
                 "orcid": "[TO BE COMPLETED: ORCID]"}],
            "license": "[TO BE COMPLETED: e.g. cc-by-4.0]",
            "keywords": keywords,
            "notes": "Generated with molechestra. The matching methods section is "
                     "in METHODS.en.md.",
            "related_identifiers": [
                {"relation": "isSupplementTo",
                 "identifier": "[TO BE COMPLETED: DOI of the article]",
                 "scheme": "doi"}],
        }
    }
    dst = root / "zenodo.json"
    dst.write_text(json.dumps(data, indent=2, ensure_ascii=False),
                   encoding="utf-8", newline="\n")
    return dst


def _compress(root: Path) -> Path:
    dst = root.with_suffix(".zip")
    if dst.exists():
        dst.unlink()
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED,
                         compresslevel=6) as z:
        for f in sorted(root.rglob("*")):
            if f.is_file():
                z.write(f, Path(root.name) / f.relative_to(root))
    return dst
