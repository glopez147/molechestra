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
# --mmgbsa-extra-ligand lives in analyze, not in all
cs_a = gui.fields(p, "analyze")
va = {c.dest: c.initial for c in cs_a}
for upd, expected in [({"extra_ligand": ["CCO:ETH"]}, True), ({"extra_ligand": None}, False)]:
    got = gui.active(cs_a, dict(va, **upd)).get("mmgbsa_extra_ligand")
    flag = "ok" if bool(got) == expected else "MISMATCH"
    if flag != "ok":
        ok = False
    print(f"  analyze mmgbsa_extra_ligand {upd} -> active={bool(got)} expected={expected} {flag}")
print("rc=0" if ok else "rc=1")
PY
r=$?
kill $XPID 2>/dev/null
echo "exit=$r"
