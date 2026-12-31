#!/usr/bin/env bash
# F387: builds the REAL window (tkinter) for every subcommand under Xvfb and
# checks the new rules on the live widgets. Xvfb comes from the 'guitest' env,
# python from 'molechestra'.
set -uo pipefail
source ~/miniconda3/etc/profile.d/conda.sh
XVFB=$HOME/miniconda3/envs/guitest/bin/Xvfb
"$XVFB" :77 -screen 0 1400x900x24 >/tmp/xvfb77.log 2>&1 &
XPID=$!
sleep 2
set +u; conda activate molechestra; set -u
export DISPLAY=:77 PYTHONPATH=${MOLECHESTRA_SRC:-${MDPREP_SRC:-$HOME/mdprep}} LC_ALL=C
cd $HOME
python - <<'PY'
from molechestra import gui
from molechestra.cli import build_parser

p = build_parser()
w = gui.Window(p)                       # the real tkinter window
print("window built; subcommands:", len(gui.subcommands(p)))

ok = True
for sub in gui.subcommands(p):          # draw every subcommand's panel
    w.sub.set(sub)
    w._rebuild() if hasattr(w, "_rebuild") else None
    w.root.update()
print("every subcommand drawn")

# the F387 rules, on the widgets the window actually shows
w.sub.set("all"); w.root.update()
cs = gui.fields(p, "all")
vals = {c.dest: c.initial for c in cs}
checks = [
    ("gpu_thread", {"dock_engine": "vina-gpu"}, True),
    ("gpu_thread", {"dock_engine": "vina-cpu"}, False),
    ("exhaustiveness", {"dock_engine": "vina-gpu"}, False),
    ("mcpb_fc", {"metal_sites": "mcpb"}, True),
    ("mcpb_fc", {"metal_sites": "auto"}, False),
    ("membrane_ratio", {"membrane": "POPC:POPE"}, True),
]
for dest, upd, expected in checks:
    v = dict(vals, **upd)
    got = gui.active(cs, v).get(dest)
    flag = "ok" if bool(got) == expected else "MISMATCH"
    if flag != "ok":
        ok = False
    print(f"  {dest:22s} {upd} -> active={bool(got)} expected={expected} {flag}")

w.root.destroy()

# F1010: the three options of the grouped GPU screening, which the parser
# shares with every subcommand and only 'batch' reads
cs_b = gui.fields(p, "batch")
vb = {c.dest: c.initial for c in cs_b}
gpu = dict(vb, dock_engine="vina-gpu")
for sub, v, dest, expected in [
        ("batch", dict(vb), "gpu_screen", False),              # vina-cpu
        ("batch", gpu, "gpu_screen", True),
        ("batch", dict(gpu, proteins_file="p.tsv"), "gpu_screen", False),
        ("batch", gpu, "gpu_batch_size", False),               # no --gpu-screen
        ("batch", dict(gpu, gpu_screen=True), "gpu_batch_size", True),
        ("all", dict(gpu, gpu_screen=True), "gpu_batch_size", False)]:
    cs_s = cs_b if sub == "batch" else gui.fields(p, sub)
    got = gui.active(cs_s, v, sub).get(dest)
    flag = "ok" if bool(got) == expected else "MISMATCH"
    if flag != "ok":
        ok = False
    print(f"  {sub} {dest:16s} -> active={bool(got)} expected={expected} {flag}")

# F1012/F1013: 'analyze'. --mmgbsa-extra-ligand needs the set of ligands AND
# the mmgbsa analysis, which is outside 'all'
cs_a = gui.fields(p, "analyze")
va = {c.dest: c.initial for c in cs_a}
for upd, dest, expected in [
        ({"extra_ligand": ["CCO:ETH"], "analyses": "all,mmgbsa"},
         "mmgbsa_extra_ligand", True),
        ({"extra_ligand": None}, "mmgbsa_extra_ligand", False),
        ({"analyses": "rmsd"}, "clusters", False),
        ({"analyses": "cluster"}, "clusters", True),
        ({"cluster_algorithm": "dbscan"}, "cluster_minpoints", True),
        ({"cluster_algorithm": "kmeans"}, "cluster_minpoints", False)]:
    got = gui.active(cs_a, dict(va, **upd), "analyze").get(dest)
    flag = "ok" if bool(got) == expected else "MISMATCH"
    if flag != "ok":
        ok = False
    print(f"  analyze {dest} {upd} -> active={bool(got)} expected={expected} {flag}")

# F1014: the window calls the modules' own validators before launching
for upd, text in [({"cluster_algorithm": "dbscan"}, "--cluster-minpoints"),
                  ({"analyses": "all,mmgbsa", "keep_water": "all"},
                   "--keep-water")]:
    errors = gui.cross_errors(cs_a, dict(va, **upd), "analyze")
    flag = "ok" if any(text in e for e in errors) else "MISMATCH"
    if flag != "ok":
        ok = False
    print(f"  analyze cross_errors {upd} -> {errors} {flag}")
print("rc=0" if ok else "rc=1")
PY
r=$?
kill $XPID 2>/dev/null
echo "exit=$r"
