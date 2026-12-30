"""GaMD (Gaussian accelerated MD) preset for `md-inputs --gamd`.

GaMD adds a harmonic boost potential that lowers the barriers and lets you see
transitions that in conventional MD would not happen in the time available. In
exchange, **the trajectory is no longer in the Boltzmann ensemble**: any
population measured on it -the %NAC included- is biased and has to be
**reweighted** before it is interpreted. That is not a detail: it is the
difference between a result and a made-up number, and that is why the preset
writes the warning next to the files.

The run has three segments, and the order is not negotiable:

1. **cMD** (`ntcmd` steps, igamd=0 in practice): conventional MD that gathers
   the energy statistics -maximum, minimum, mean and standard deviation- the
   boost parameters are computed from. If it is short, the boost is computed on
   bad statistics and the run turns unstable.
2. **Boost equilibration** (`nteb` steps): the boost is already applied, but its
   parameters are still being updated. These data are **NOT used to measure**.
3. **Production** (`igamd` with `irest_gamd=1`): the boost is fixed and only
   here do the data count, once reweighted.

`igamd` picks what the boost is applied to:

    1  the dihedral potential only
    2  the total potential only
    3  both (dual boost)  <- the default, the most used one in protein-ligand

References: Miao, Feher and McCammon (2015) J. Chem. Theory Comput. 11, 3584
(GaMD); Miao et al. (2014) J. Chem. Theory Comput. 10, 2677 (reweighting by
cumulant expansion).
"""
from __future__ import annotations

import logging

LOG = logging.getLogger("molechestra")

VALID_IGAMD = (1, 2, 3)
DEFAULT_IGAMD = 3          # dual boost

#: boost threshold: 1 = sigma0 (gentler, more stable),
#: 2 = the highest possible one (accelerates more, can destabilise)
DEFAULT_IE = 1

#: maximum standard deviation of the boost, in kcal/mol. 6.0 is the value of the
#: original paper and the one almost all the literature uses: raising it
#: accelerates more but widens the boost distribution and makes the reweighting
#: worse.
DEFAULT_SIGMA0 = 6.0

#: how often the energy statistics are recomputed, in steps
DEFAULT_NTAVE_PS = 4.0     # ps

#: default lengths of the two preceding segments, in ns
DEFAULT_CMD_NS = 2.0
DEFAULT_EQ_NS = 8.0


def parameters(a, dt_ps: float, prod_steps: int, temp: float) -> dict:
    """The &cntrl values of the preset, already converted to steps."""
    igamd = int(getattr(a, "igamd", None) or DEFAULT_IGAMD)
    if igamd not in VALID_IGAMD:
        from .errors import PreflightError
        raise PreflightError(
            f"--igamd {igamd} does not exist. Options: 1 (dihedral only), "
            "2 (total only), 3 (dual boost, the default and the most used one "
            "in protein-ligand).")
    cmd_ns = float(getattr(a, "gamd_cmd_ns", None) or DEFAULT_CMD_NS)
    eq_ns = float(getattr(a, "gamd_eq_ns", None) or DEFAULT_EQ_NS)
    sigma0 = float(getattr(a, "gamd_sigma0", None) or DEFAULT_SIGMA0)

    steps = lambda ns: round(ns * 1000.0 / dt_ps)
    ntcmd = steps(cmd_ns)
    nteb = steps(eq_ns)
    ntave = round(DEFAULT_NTAVE_PS / dt_ps)
    # ntcmd and nteb have to be multiples of ntave, or pmemd trims them without
    # warning and the statistics are computed on less data than was asked for
    ntcmd = max(ntave, (ntcmd // ntave) * ntave)
    nteb = max(ntave, (nteb // ntave) * ntave)
    return {
        "igamd": igamd,
        "ie": int(getattr(a, "gamd_ie", None) or DEFAULT_IE),
        "ntcmd": ntcmd,
        "nteb": nteb,
        "ntave": ntave,
        # the preparation is the initial part of each segment that is discarded
        # before starting to accumulate: the manual's convention is 20 %
        "ntcmdprep": (ntcmd // 5 // ntave) * ntave,
        "ntebprep": (nteb // 5 // ntave) * ntave,
        "sigma0p": sigma0,
        "sigma0d": sigma0,
        "cmd_ns": ntcmd * dt_ps / 1000.0,
        "eq_ns": nteb * dt_ps / 1000.0,
        "prod_steps": prod_steps,
        "temp": temp,
    }


def warning(p: dict) -> list[str]:
    """The text written next to the .in files and sent to the log."""
    return [
        ("GaMD: the production trajectory is NOT in the Boltzmann ensemble."),
        f"The boost is igamd={p['igamd']} "
        + {1: "(dihedral only)", 2: "(total only)",
           3: "(dual: dihedral + total)"}[p["igamd"]]
        + f", iE={p['ie']}, sigma0={p['sigma0p']} kcal/mol.",
        (f"Segments: {p['cmd_ns']:g} ns of cMD to gather statistics, "
        f"{p['eq_ns']:g} ns equilibrating the boost (NOT measured) and then "
        "production with the boost fixed."),
        ("ANY population measured on the production -the %NAC included- is "
        "biased and has to be REWEIGHTED with the boost left in gamd.log "
        "(boost potential column, in kT)."),
        ("The standard reweighting is the second-order cumulant expansion "
        "(Miao et al. 2014), the one in PyReweighting. 'molechestra analyze --gamd' "
        "does it: it skips the cMD and the boost equilibration, and gives the "
        "%NAC and the PMFs reweighted, with the dV diagnostic. 'molechestra analyze' "
        "WITHOUT --gamd on this trajectory would give BIASED populations."),
        ("Without reweighting, these data are good for seeing WHICH transitions "
        "happen, not HOW LONG the system spends in each state."),
    ]
