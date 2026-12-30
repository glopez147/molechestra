"""f640_ddx_fixed_density.py - F640: ddCOSMO solvation energy of ONE fixed
density (the broken-symmetry guess orbitals of the MCPB run, the same file
every SCF of f341_pcm_esp.py starts from) for several ddX discretisations,
without an SCF. It isolates which knob makes the energy jump: the energy is
computed the way Psi4 1.11 does it inside the SCF (psi4 DdxInterface with
the options of the Psi4 input, so the solute grid, FMM and the electronic
psi integration are Psi4's own).

    python f640_ddx_fixed_density.py RUN_DIR CASE [CASE ...]

CASE: name=opt:value,opt:value (Psi4 DDX options over f341_pcm_esp.DDX_BASE),
e.g. l12=ddx_lmax:12,ddx_n_lebedev:2030. Prints one JSON line per case with
E_ddx (Ha) and the electronic-only E (elec_only=True).
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def parse_case(text: str) -> tuple[str, dict]:
    name, _, body = text.partition("=")
    opts = {}
    for kv in filter(None, body.split(",")):
        k, _, v = kv.partition(":")
        low = v.lower()
        opts[k] = (True if low == "true" else False if low == "false"
                   else int(v) if v.lstrip("-").isdigit() else float(v))
    return name, opts


def main(run_dir: str, cases: list[str]) -> int:
    import numpy as np
    import psi4
    from psi4.driver.procrouting.solvent import ddx

    pcm = _load("f341_pcm_esp")
    run = Path(run_dir).resolve()
    esp_dir = run / "psi4" / "esp"
    t = json.loads((esp_dir / "esp.json").read_text())
    psi4.core.set_output_file(os.devnull, False)
    psi4.set_memory(t.get("memoria", "10 GB"))
    psi4.set_num_threads(int(os.environ.get("F341_THREADS", "4")))
    body = [f"{t['carga']} {t['mult']}"]
    body += [f"{s} {x:.10f} {y:.10f} {z:.10f}"
             for s, (x, y, z) in zip(t["simbolos"], t["xyz"])]
    body += ["units angstrom", "symmetry c1", "no_reorient", "no_com"]
    mol = psi4.geometry("\n".join(body))
    guess = psi4.core.Wavefunction.from_file(str(esp_dir / "esp_bs_guess.npy"))
    D = guess.Da().clone()
    D.add(guess.Db())
    for case in cases:
        name, extra = parse_case(case)
        psi4.core.clean_options()
        psi4.set_options({"basis": t["base"], **pcm.DDX_BASE, **extra})
        basis = psi4.core.BasisSet.build(mol, "ORBITAL", t["base"])
        if basis.nbf() != D.rows(0):
            raise SystemExit(f"basis {basis.nbf()} != density {D.rows(0)}")
        t0 = time.time()
        iface = ddx.DdxInterface(molecule=mol,
                                 options=ddx.get_ddx_options(mol),
                                 basisset=basis)
        e_tot = iface.get_solvation_contributions(D)[0]
        e_el = iface.get_solvation_contributions(D, elec_only=True)[0]
        print(json.dumps({"case": name, "opts": extra, "E_ddx": e_tot,
                          "E_elec_only": e_el,
                          "n_cav": int(iface.model.n_cav),
                          "seconds": round(time.time() - t0, 1),
                          "finite": bool(np.isfinite(e_tot))}), flush=True)
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1], sys.argv[2:]))
