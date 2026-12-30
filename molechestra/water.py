"""Geometry of the explicit H2O that molechestra BUILDS (F188).

Two consumers, which used to solve the same thing separately:

  * `metal_mcpb`: the H of the first-shell water that enters the MCPB QM model
    (if they pointed at the metal, the model would be absurd);
  * `s04_recprep`: the H of the water that enters the rigid docking receptor
    (`--dock-waters`). They used to be asked of `obabel -h`, which is **not
    deterministic**: the first H comes out fixed and the second one spins at
    random around the O-H1 axis (measured with Open Babel 2.3.1 on the PC and
    3.2.1 on the GPU station, F188), so two identical runs gave different
    `receptor.pdbqt` and in 1CA2 one H ended up 1.46 A from the Zn.

There is no new number here: r(O-H) and the H-O-H angle are those of the TIP3P
H2O, which is the water tleap builds for WAT and the one
`metal_mcpb._water_with_h` has used ever since it existed. Everything else is
algebra over the input coordinates.

Since F191 `hydrogens` also knows how to build the **hydroxide**
(`species="oh"`: a single H), which is what bridges two metals in a dinuclear
site. It is the same frame with one H less: no new number either. **When** one
species or the other is used is not decided here but in `s04_recprep`
(`--metal-water`), which is where the criterion and the sources are.

**What the azimuth is NOT (F188, review).** With 0 or 1 metal, the H-O-H plane
is fixed by a reference unit vector chosen by the axis itself
(`_perpendicular_to`), so the result is *deterministic but not invariant under
the coordinate frame*: rotating the structure and then building the H does NOT
give the same as building and then rotating, and an infinitesimal perturbation
crossing the `|u_x| = 0.9` threshold flips the plane. Measured (ANALISIS F188):
up to 1.514 A of RMSD over {H1, H2}, which is the maximum possible (the TIP3P
d(H-H) itself). That is: re-refining or re-aligning the input structure changes
the H. With 2 metals (bridging water) the frame comes entirely from the ions,
so there it is equivariant except in the degenerate case M-O-M = 180 degrees.
"""
from __future__ import annotations

import math

#: TIP3P H2O: r(O-H) in A and H-O-H angle in degrees (Jorgensen, Chandrasekhar,
#: Madura, Impey & Klein 1983, J Chem Phys 79, 926). Same source and same
#: values the MCPB QM model already used.
R_OH = 0.9572
ANG_HOH = 104.52

#: F188: with a metal, the axis that orients the water comes from the physics
#: (the O looks at the ion and the H point away). Without a metal there is NO
#: physical axis to define, so a FIXED one is used to make the result
#: reproducible. **It is an arbitrary convention of the project, not a datum**:
#: the H-O-H bisector lies on +x and both H in the xz plane. It does not claim
#: to represent the environment of the water in the crystal; it only guarantees
#: that the same input of the same version of molechestra always gives the same
#: coordinates.
NO_METAL_AXIS = (1.0, 0.0, 0.0)

#: F191: which species a first-shell water enters the rigid docking receptor
#: as. "h2o" = 2 H; "oh" = hydroxide, a SINGLE H. WHO decides which of the two
#: is `s04_recprep` (flag `--metal-water`, with the criterion and the sources);
#: here there is only the geometry of each one.
SPECIES = ("h2o", "oh")

#: A **numerical** tolerance, not a chemical one: it is not a threshold with a
#: source and it decides nothing about the system, it only separates "exactly
#: degenerate" from "not" before dividing by a norm. There are **two** different
#: degeneracies of the bridging water and they are not the same case (F188,
#: review 2; they used to be decided by a single `or` and got mixed up):
#:
#:   1. **There is no bisector** (-sum(u_i) vanishes): the ions are spread
#:      around the O in such a way that no direction moves away from all of
#:      them. With 2 ions that is M-O-M = 180 degrees. There the H-O-H plane is
#:      set perpendicular to the axis and both H end up 90 degrees from both
#:      ions, which is the best possible; the two branches coincide in the
#:      limit.
#:   2. **There is no M-O-M plane** (all the O->M unit vectors collinear): the
#:      bisector IS defined (with 2 ions in the same direction it is -u1 and
#:      gives M-O-H = 127.74 degrees, just as with a single ion), the only
#:      thing left free is the azimuth around it.
_ALMOST_ZERO = 1e-12


def _norm(v) -> float:
    return math.sqrt(sum(c * c for c in v))


def _cross(a, b) -> list[float]:
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0]]


def _perpendicular_to(u) -> list[float]:
    """A unit vector perpendicular to `u`, chosen by a fixed rule.

    **It is the arbitrary convention of the azimuth** (see the module
    docstring): the reference unit vector is x if the axis is not almost x, and
    y if it is. It is never parallel to `u`, so the cross product is never
    zero, but the result depends on the coordinate frame of the input: it is
    deterministic, not invariant under rotations.
    """
    ref = [1.0, 0.0, 0.0] if abs(u[0]) < 0.9 else [0.0, 1.0, 0.0]
    v = _cross(u, ref)
    return [c / _norm(v) for c in v]


def _metals(metal) -> list[tuple]:
    """Normalise the `metal` argument: None -> [], a triple -> [triple], a
    list/tuple of triples -> that list (bridging water)."""
    if metal is None:
        return []
    if metal and isinstance(metal[0], (int, float)):
        return [tuple(metal)]
    return [tuple(m) for m in metal]


def _unit_vectors_to_metal(o, metals) -> list[list[float]]:
    """The O->M unit vectors, one per ion. Aborts if any of them sits on top of
    the O."""
    out = []
    for m in metals:
        v = [b - a for a, b in zip(o, m)]
        n = _norm(v)
        if n == 0.0:
            raise ValueError("the O of the water and the metal are at the same "
                             "point: there is no O-M axis to orient the H with")
        out.append([c / n for c in v])
    return out


def _plane_normal(us, b) -> list[float] | None:
    """Normal to the M-O-M plane, orthogonalised against the bisector `b`.

    With 2 ions it is `u1 x u2` and nothing else. With 3 or more the pairs are
    walked through until one that **defines** a plane turns up: if u1 and u2 are
    collinear their cross product is zero, but a third ion may define it all the
    same (F188, review 2: that case used to fall into the degenerate branch and
    the frame was built with `us[0]` alone, ignoring the third ion; with
    M1-O-M2 = 180 degrees and M3 perpendicular -d(O-M) = 2.00 A for all three-
    one H ended up 1.374 A from M3 and `recprep` aborted, while a valid
    construction was at hand: b = -u3 and a plane perpendicular to the M1-M2
    axis, which gives 127.74 degrees against M3 and 90 against M1/M2, and
    clears the guard against all three. Measured in the test
    `test_f188_con_tres_iones_colineales_el_marco_no_ignora_al_tercero`; the
    reviewer had measured 1.465 A with their geometry).

    Returns None if no pair defines a plane (all the O->M unit vectors
    collinear) or if the normal that comes out falls on `b`: there the azimuth
    around the bisector is left free and the convention of `_perpendicular_to`
    decides it.
    """
    for i in range(len(us)):
        for j in range(i + 1, len(us)):
            w = _cross(us[i], us[j])
            if _norm(w) <= _ALMOST_ZERO:
                continue
            w = [c / _norm(w) for c in w]
            proj = sum(x * y for x, y in zip(w, b))   # with 2 ions it is already 0
            w = [x - proj * y for x, y in zip(w, b)]
            nw = _norm(w)
            if nw > _ALMOST_ZERO:
                return [c / nw for c in w]
    return None


def _bridge_frame(o, metals) -> tuple[list[float], list[float]]:
    """(bisector, perpendicular) of a BRIDGING water, with >= 2 ions.

    F188 (review): orienting the H away from the NEAREST ion and nothing else
    leaves the H-O-H plane free around the O-M1 axis, and in a dinuclear site
    (metallo-beta-lactamase, arginase, urease, purple acid phosphatase) the
    worst azimuth puts an H on top of the second ion: with d(O-M) = 2.00 A for
    both and M-O-M = 110 degrees, one H ended up **1.127 A** from the second Zn.

    The construction here introduces no new number (it is still the TIP3P H2O
    plus algebra): the H-O-H bisector goes against **-(u1+u2)** (with u_i the
    O->M_i unit vectors), that is, it moves away from both ions equally, and the
    H-O-H plane ends up **perpendicular to the M-O-M plane** (u1 x u2). With
    that both H end up at the same distance from both ions and, for any M-O-M
    between 0 and 180 degrees, the angle M-O-H = acos(-cos(104.52/2) *
    cos(M-O-M/2)) is **always >= 90 degrees**: the d(H,M) > d(O,M) guard of
    `s04_recprep` clears against both by construction (it is measured in the
    F188 tests).

    **What the perpendicular plane is and is not (the same class of caveat as
    the C2v of a single ion).** That the H-O-H plane ends up perpendicular to
    the M-O-M plane is the **sp3 idealisation of the repo**: H2O has its lone
    pairs in the plane perpendicular to the H-O-H one, so in a mu-aqua the two
    metals attack those pairs and the H stay in the perpendicular plane. It is
    VSEPR and it is better founded than the C2v of the single-ion case -the
    M-O-M angle comes from the crystal, it is not manufactured-, but **it
    cannot be said to be "what is observed"**: X-rays do not see those H. What
    holds without a source is still that the H point away from the cations
    (M-O-H > 90 degrees).

    **With 3 or more ions there is NO guarantee.** It is not an impossible
    configuration: it is **uncommon but real**. The Mn4CaO5 cluster of
    photosystem II has five bridging oxygens for five metals (Umena, Kawakami,
    Shen & Kamiya 2011, Nature 473(7345), 55-60, doi:10.1038/nature09913; from
    the abstract, verified in PubMed on 2026-11-18: "five oxygen atoms served
    as oxo bridges linking the five metal atoms"; the core is described as an
    Mn3CaO4 cubane with an exo Mn, that is, with an O touching three metals,
    but the mu3 label of each O was **not** read from the primary source). In
    the multicopper oxidases (laccase, ascorbate oxidase) a mu3-oxo at the
    centre of the trinuclear cluster of the native intermediate is proposed as
    well [to be verified: seen only in secondary summaries, not read from the
    primary source]. And if one day longer per-element first-shell cutoffs come
    in, three metals within the cutoff of the same O becomes more likely. With
    3 or more the bisector is still -(sum of the unit vectors) and the plane is
    orthogonalised against the first pair that defines it, but the result no
    longer guarantees M-O-H >= 90 degrees against all of them; that is why the
    guard of `s04_recprep` is evaluated against ALL the ions all the same and
    **aborts** instead of accepting silently (that decision stands).

    **The mu-hydroxide (F191, implemented).** `hydrogens(..., species="oh")`
    deletes one H and leaves the other on `b`, the external bisector,
    **inside** the M-O-M plane. It is not a new frame: it is the same `b`, and
    the M-O-H angle that comes out is 180 - (M-O-M)/2 >= 90 degrees for any
    M-O-M, so the d(H,M) > d(O,M) guard of `s04_recprep` clears against both
    ions just as with the water.

    **That choice is a DECLARED IDEALISATION, not the observed geometry (F191,
    decision of 2026-11-19 with a source).** With the H on `b` the three angles
    of the O add up to 360 degrees by construction: the O ends up **trigonal
    planar**. A real mu-hydroxide is pyramidal and its H comes out of the M-O-M
    plane. What the literature says, and why the H is left in the plane all the
    same:

    1. The displacement of the H **out of** the M-O-M plane is real and it is a
       recognised structural parameter of mu-hydroxo bridges, but its magnitude
       **is not a constant of the metal pair**; in the best documented case the
       cause is the hydrogen bond that H accepts:
       Doyle, Julve, Lloret,
       Nieuwenhuyzen & Kruger, *Dalton Trans* **2006**, (17), 2081-2088,
       doi 10.1039/b515889c (PubMed abstract, PMID 16625252; the full text was
       not read), measure the strongest ferromagnetic coupling reported for the
       bis(mu-hydroxo) Cu(II) core and attribute it to the
       "significant out-of-plane displacement of the hydrogen atom of the
       hydroxo groups, **brought about through hydrogen bonding** to the
       hydrogenphosphate ligand". The theoretical scans of the same parameter
       walk it between 0 and 60-70 degrees (Lebernegg, *Magneto-structural
       correlations in doubly hydroxo-bridged Cu(II)-dimers*, arXiv:1106.6156,
       **preprint**; and Ruiz, Alemany, Alvarez & Cano, *J Am Chem Soc* **1997**,
       119(6), 1297-1303, doi 10.1021/ja961199b, which comes in **cited** by the
       former, not read first hand). That is: **there is no transferable
       typical value**, there is a range decided by the hydrogen bond that H
       accepts, and molechestra does not know which one it is in `s04`.
    2. **There is no direct observation** of that H in a dinuclear site of a
       protein (only the **PDB** was looked at: the CSD/ICSD, where Doyle 2006
       is, was not consulted). Census of the whole PDB (reproducible with
       `tools/validation/f191_neutron_census_mu_oh.py`, 2026-11-19): of the
       262 neutron diffraction structures, 97 have a metal, and **none** has a
       SOLVENT O bridging two real metal centres with its H/D modelled (the
       candidates that come out are alternate positions of the same metal, or a
       second metal of occupancy 0.07-0.10).
       What there are instead are **7 alcohol oxygens** bridging two metals with
       their D seen -the O3 of the fucose between the two Ca of the LecB lectin
       (PDB 7PRG, 4 copies, *Nat Commun* **2022**, 13, 194,
       doi 10.1038/s41467-021-27871-8) and the O2 of the sugar between M1 and M2
       of xylose isomerase (3KCO/4DVO/4QDW, *Structure* **2010**, 18, 688,
       doi 10.1016/j.str.2010.03.011)-, and all 7 are **pyramidal**: the O-D
       bond falls between **54 and 72 degrees out of the M-O-M plane** and the
       three angles of the O add up to 270-319, never 360. But the O of an
       alcohol has FOUR substituents (C, M1, M2, H) and it is the carbon that
       fixes which side of the plane the H is on; in a mu-hydroxide that place
       is taken by a lone pair, which is not seen and which the input does not
       determine. That is, that 54-72 says "pyramidal, yes", but it gives
       neither a transferable angle nor, above all, a side.
       **The closest case there is, with its caveat:** in 6L46 the same `DOD`
       of the hydroxide of the T2Cu has a SECOND Cu at 2.05 A, of occupancy
       **0.098**. If it is taken as a bridge, Cu-O-Cu = 122.5 degrees,
       Cu-O-D = 114.1 and 106.6, sum = 343.2 and the D **43.5 degrees out of
       the plane**: pyramidal again, and within the 0-70 of the scans. With an
       occupancy of 0.1 it is not a dinuclear site (which is why the census
       discards it), but the number is published all the same so as not to
       report selectively.
    3. Choosing one of the two pyramidal solutions (keeping one of the 2 H of
       the water) introduces a **sign** -which side of the M-O-M plane the H
       falls on- that the input does not determine: the two are mirror images of
       one another and the sign depends on the ORDER the two ions come in. That
       is exactly the non-invariant azimuth defect that closed F188.
       The bisector in the plane is the **average** of those two mirror
       solutions (the normalised sum of the two unit vectors falls on `b`), that
       is, the symmetric representative of what the input leaves undefined.
       **The price, stated with its sign:** that settles the SIDE, not the
       MAGNITUDE. The plane is the extreme (0 degrees) of the range the scans
       walk (0-70) and it is 43-72 degrees away from the only thing observed, so
       it is a known systematic bias in a single direction: molechestra declares the
       O **less** pyramidal than the evidence suggests.
    4. With TODAY's consumers it changes no measurable number: Vina does not
       score the POSITION of the H (the donor character is a boolean of the XS
       typing, F188/F191) and the species does not reach the MD (`s08_assemble`
       puts the water back as WAT). Careful when extending: `hydrogens` also
       feeds the MCPB QM model (`molechestra/metal_mcpb.py`), where the position of
       an H DOES enter numbers (charges, Hessian); today MCPB never asks for
       `species="oh"`, but if one day it did this sentence stops holding.

    The pyramidal alternative (keeping one of the 2 H of the water: M-O-H =
    110.55 degrees with M-O-M = 110, 52.26 degrees out of the plane, also
    equidistant) is left **measured** alongside in the F191 test, so that the
    difference is in plain sight and does not have to be taken on trust. And
    there is a **third** option, which was not implemented and is noted down in
    F191: pyramidal with the side fixed by the nearest hydrogen-bond
    acceptor/donor of the receptor -which is precisely what the source says
    fixes the angle-, or by a QM calculation of the site with its
    hydrogen-bond network.
    """
    us = _unit_vectors_to_metal(o, metals)
    b = [-sum(c) for c in zip(*us)]
    nb = _norm(b)
    if nb <= _ALMOST_ZERO:
        # (1) There is no bisector: -sum(u_i) vanishes, that is, no direction
        # moves away from all the ions (with 2, M-O-M = 180). The H-O-H plane
        # perpendicular to the axis leaves both H 90 degrees from both ions,
        # which is the best possible (d(H,M) = sqrt(d(O,M)^2 + r^2) > d(O,M),
        # that is, the guard clears). The azimuth around the axis is once again
        # the arbitrary convention of `_perpendicular_to`.
        b = _perpendicular_to(us[0])
        w = _cross(us[0], b)
        return b, [c / _norm(w) for c in w]
    b = [c / nb for c in b]
    w = _plane_normal(us, b)
    # (2) There is a bisector but there is no M-O-M plane (ions collinear with
    # the O): the bisector holds all the same -with 2 ions in the same
    # direction it gives the same 127.74 degrees as a single ion, continuous
    # with the limit- and the only free thing is the azimuth, which goes back
    # to the arbitrary convention.
    return (b, _perpendicular_to(b)) if w is None else (b, w)


def hydrogens(o, metal=None, species="h2o") -> list[tuple[float, float, float]]:
    """The H of the first-shell solvent with the O at `o`.

    With `species="h2o"` (default) it returns the **2** H of the water, in the
    order H1, H2. With `species="oh"` it returns **a single one**: the hydroxide
    (F191).

    `o` is a triple (x, y, z). `metal` may be None (a water coordinating
    nothing), a triple (one ion) or a list of triples (**bridging water**: all
    the ions that coordinate it).

    - **One ion:** the H-O-H bisector lies on the O->M axis **coming out of**
      the metal, that is, the metal on the prolongation of the bisector and
      both H pointing away (angle M-O-H = 180 - 104.52/2 = 127.74 degrees). That
      the ion falls exactly on the bisector (C2v) is still an **idealisation of
      the repo**, but it is no longer without a contrast: the only direct
      observation of the D of a water coordinated to a 3d metal in a protein
      that was found -neutrons at 1.50 A (X-rays at 1.3) of the copper nitrite
      reductase of *Geobacillus thermodenitrificans*, Fukuda, Hirano, Kusaka,
      Inoue & Tamada, *PNAS* **2020**, 117(8), 4071-4077,
      doi 10.1073/pnas.1918125117, PDB **6L46**- gives, for the two waters of
      the T2Cu, Cu-O-D = 131.2 and 122.4 degrees (one) and 133.9 and 90.0 (the
      other) [measured over the deposit, n = 2 waters]. The 127.74 of the repo
      falls between the two values of the first one.
      What does hold in general is that the H point **away** from the cation
      (M-O-H > 90 degrees, cation-proton repulsion).
    - **Several ions (bridge):** see `_bridge_frame`. With 3 or more ions the
      construction does **not guarantee** M-O-H >= 90 degrees against all of
      them (the guard of `s04_recprep` catches it).
    - **None:** `NO_METAL_AXIS`, which is an arbitrary convention.

    The azimuth around the axis is also a convention when there are 0 or 1
    metals (`_perpendicular_to`): deterministic, but **not invariant under the
    coordinate frame of the input** (see the module docstring).

    **The hydroxide (`species="oh"`, F191).** It introduces no new number and no
    new frame: it is the same as the water's, with one H less.

    - **Bridging (>= 2 ions):** the single H goes on the external bisector `b`
      of `_bridge_frame`, that is, INSIDE the M-O-M plane and moving away from
      both ions equally (M-O-H = 180 - (M-O-M)/2 with two ions). That leaves the
      O **trigonal planar**, not pyramidal: it is a **declared idealisation**,
      with the literature and the four reasons in `_bridge_frame` (F191,
      decision of 2026-11-19). In short: the H of a real mu-hydroxide comes out
      of the plane, but by how much is not constant and in the measured case it
      is caused by the hydrogen bond that H accepts
      (doi 10.1039/b515889c), there is no direct observation of the dinuclear
      case (PDB census in `tools/validation/`) and choosing a side introduces a
      sign that the input does not determine.
    - **A single ion (terminal hydroxide):** the **H1** of the water is kept,
      that is, M-O-H = 180 - 104.52/2 = 127.74 degrees. It is the same C2v
      idealisation as the water with one ion, and it avoids putting it on the
      O-M axis (M-O-H = 180 degrees), which for a terminal OH- of a divalent 3d
      transition metal -an O with two lone pairs- is not the expectable
      geometry. **Contrast with the direct datum** (F191, 2026-11-19): the
      terminal hydroxides seen by neutrons in the PDB, measured over the
      deposits with `f191_neutron_census_mu_oh.py --terminal`, give

        6L46  Cu(II), T2Cu of the copper nitrite reductase,
              doi 10.1073/pnas.1918125117            M-O-D = 114.1 degrees
        5JPR  Heme Fe, compound II of the
              ascorbate peroxidase                   M-O-D = 142.3 degrees
        7KKS  Mn(III) of the oxidised human MnSOD,
              two sites                              M-O-D = 107.4 and 107.3

      that is, **118 +/- 17 degrees [n = 4, mean +/- sample deviation]**, with
      the 127.74 that molechestra builds **inside** the observed range (107-142) and
      less than 1 sigma from the mean. None of them near the 180 of the O-M
      axis. Caveats: they are four different metals and **none is Zn(II)**; the
      r(O-D) of those deposits is not independent (in 6L46 the seven O-D of the
      coordinated solvent fall between 0.84 and 0.86 A, fixed by the
      restraints), and at r(O-D) = 0.84 A an error of 0.1 A in the position of
      the D is ~7 degrees, so differences of that order are not resolvable.
      **The 127.74 is not changed**: the observed spread swallows it.
      With a single H the direction inside the cone is fixed by the arbitrary
      azimuth of `_perpendicular_to`, without the symmetry of the water that used
      to disguise it.
    - **Without any ion:** ValueError. Bulk water does not deprotonate at any
      working pH; if that happens, it is a mistake of the caller.

    Aborts (ValueError) if the O and a metal are at the same point: there there
    is no axis to orient anything with.
    """
    if species not in SPECIES:
        raise ValueError(f"unknown solvent species '{species}': "
                         f"{', '.join(SPECIES)}")
    ms = _metals(metal)
    if len(ms) >= 2:
        u, v = _bridge_frame(o, ms)
    else:
        u = [a - b for a, b in zip(o, ms[0])] if ms else list(NO_METAL_AXIS)
        n = _norm(u)
        if n == 0.0:
            raise ValueError("the O of the water and the metal are at the same "
                             "point: there is no O-M axis to orient the H with")
        u = [c / n for c in u]
        v = _perpendicular_to(u)
    if species == "oh" and not ms:
        raise ValueError("a water that coordinates no ion does not enter as a "
                         "hydroxide: bulk water does not deprotonate at any "
                         "working pH")
    if species == "oh" and len(ms) >= 2:
        # mu-hydroxide: the single H on the external bisector, in the M-O-M
        # plane (F191). `u` is the `b` that `_bridge_frame` returned.
        return [tuple(ok + R_OH * uk for ok, uk in zip(o, u))]
    th = math.radians(ANG_HOH / 2)
    out = []
    for s in (1, -1):
        d = [math.cos(th) * a + s * math.sin(th) * b for a, b in zip(u, v)]
        out.append(tuple(ok + R_OH * dk for ok, dk in zip(o, d)))
    # terminal hydroxide: the H1 of the water (M-O-H = 127.74 degrees), not the
    # O-M axis
    return out[:1] if species == "oh" else out
