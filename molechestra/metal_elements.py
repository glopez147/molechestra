"""Which elements MCPB.py treats as an ion: the single source in molechestra (F369).

MCPB.py has NO list of "metals" that decides anything by itself: the metal of a
site is whatever atom the input names in ``ion_ids``. What it does have is the
table of ions it can READ (pymsmt/mol/element.py, ``METAL_PDB``, lines 22-124):
``pdbio.get_atominfo_fpdb`` (pymsmt/mol/pdbio.py:41-46) takes the element of an
(resname, atname) pair from that table, and anything that is not in it gets
``element = atname[0]`` (a 'ZN' would become 'Z'). So an ``ion_ids`` atom has to
be in ``METAL_PDB``. Source checked: AmberTools 26 (ambertools-dac 26.4.0 in
the lab server and 26.0.0 on the GPU station, the same element.py, md5 99c86bf3...).

The three lists in molechestra, each with its own job (and a test that keeps them
nested, tests/test_metal_elements.py):

* ``MCPB_CATIONS`` (here): ``METAL_PDB`` minus the four anions pymsmt marks as
  such. It is the net that ``mcpb.active_atoms`` uses to find the metals of the
  small model for the partial Hessian. It is deliberately the WIDE one: an
  extra element only adds displaced atoms (more QM time, the Hessian is still
  exact), a missing one leaves its block at zero and the constant at 0.0 (F83,
  F368). It keeps the metalloids pymsmt lists (Si, Ge, As, Se, Sb, Te...),
  which only match an ion residue of that name (a SE/SE pair): the Se of a
  selenocysteine (SEC/CSE, SE) is not in METAL_PDB, pymsmt writes it as
  atname[0] = 'S' and it does not count as a metal.
* ``metalsites.MCPB_METALS``: the monatomic metals that molechestra's automatic site
  builder sends to MCPB.py by itself; narrower because each one needs a
  first-shell cutoff and a charge with a source (metalsites.py, F190). Another
  ion has to go through ``molechestra mcpb`` with a hand-written input.
* ``s01_separate.METAL_ELEMENTS``: the metals 'separate' refuses to drop
  silently (the buffer alkalis are left out on purpose, ``ALKALIS``).
"""
from __future__ import annotations

#: The elements of pymsmt ``METAL_PDB`` (pymsmt/mol/element.py:22-124,
#: AmberTools 26), upper case, as molechestra compares them. Transcribed whole; the
#: several resnames of one element (FE/FE2, CU/CU1, RH/RH1/RH3, EU/EU3, GD/GD3,
#: HO/HO3, YB/YB2, OS/OS4, IR/IR3, AS/ARS, IOD) collapse into the element.
PYMSMT_ION_ELEMENTS = frozenset({
    "LI", "BE", "F", "NA", "MG", "AL", "SI", "CL", "K", "CA", "SC", "TI", "V",
    "CR", "MN", "FE", "CO", "NI", "CU", "ZN", "GA", "GE", "AS", "SE", "BR",
    "RB", "SR", "Y", "ZR", "NB", "MO", "TC", "RU", "RH", "PD", "AG", "CD",
    "IN", "SN", "SB", "TE", "I", "CS", "BA", "LA", "CE", "PR", "ND", "PM",
    "SM", "EU", "GD", "TB", "DY", "HO", "ER", "TM", "YB", "LU", "HF", "TA",
    "W", "RE", "OS", "IR", "PT", "AU", "HG", "TL", "PB", "BI", "PO", "AT",
    "FR", "RA", "AC", "TH", "PA", "U", "NP", "PU", "AM", "CM", "BK", "CF",
    "ES", "FM", "MD", "NO", "LR",
})

#: The anions of that table, as pymsmt itself classifies them: the only
#: negative entries of the IOD set, 'F-1' 'Cl-1' 'Br-1' 'I-1'
#: (``get_ionljparadict``, element.py:373-376 for tip3p/spce/tip4pew). (The
#: ``Metal1pdb`` of element.py:179-183 says the same, but it sits inside a
#: string literal: dead code, not a source.)
PYMSMT_ANIONS = frozenset({"F", "CL", "BR", "I"})

#: Elements MCPB.py can read as the ion of a site (``ion_ids``) other than an
#: anion: what counts as a metal in the small model (mcpb.active_atoms).
MCPB_CATIONS = PYMSMT_ION_ELEMENTS - PYMSMT_ANIONS

#: Group 1 elements of MCPB_METALS that s01_separate.METAL_ELEMENTS leaves out
#: on purpose (buffer Na+/K+/Li+: tleap puts its own in).
ALKALIS = frozenset({"LI", "NA", "K"})
