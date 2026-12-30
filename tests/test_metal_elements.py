"""F368/F369: the element lists that say which atoms are metals (pymsmt vs
molechestra) and their coherence across modules."""
from molechestra import mcpb, metal_elements as me, metalsites, s01_separate


def test_f369_pymsmt_ion_table_is_transcribed_whole():
    """METAL_PDB of pymsmt (AmberTools 26) has these elements; a few anchors on
    each side of the table and the anions that pymsmt itself marks as such."""
    for el in ("LI", "BE", "ZN", "W", "GD", "TB", "U", "LR", "F", "CL", "BR",
               "I", "SI", "SE"):
        assert el in me.PYMSMT_ION_ELEMENTS
    assert me.PYMSMT_ANIONS == {"F", "CL", "BR", "I"}
    assert me.PYMSMT_ANIONS <= me.PYMSMT_ION_ELEMENTS
    assert not me.MCPB_CATIONS & me.PYMSMT_ANIONS
    # never an organic element of the protein (H, C, N, O, S, P)
    assert not me.MCPB_CATIONS & {"H", "C", "N", "O", "S", "P"}


def test_f369_the_lists_are_nested():
    """What molechestra builds by itself with MCPB is something MCPB accepts; the
    metals 'separate' refuses to drop are all ions MCPB knows; mcpb.py takes
    its metals from the single source."""
    assert metalsites.MCPB_METALS <= me.MCPB_CATIONS
    assert s01_separate.METAL_ELEMENTS <= me.MCPB_CATIONS
    # the alkalis are left out of METAL_ELEMENTS on purpose (buffer ions)
    assert metalsites.MCPB_METALS - me.ALKALIS <= s01_separate.METAL_ELEMENTS
    assert mcpb.METALS is me.MCPB_CATIONS


def test_f368_a_lanthanide_of_a_hand_written_input_is_a_metal_for_the_hessian():
    """`molechestra mcpb` with a hand-written input: a Gd3+ (pymsmt has it, Gd3 of
    the IOD set) was not in the old mcpb.METALS and the small model 'had no
    metal at all'."""
    sim = ["Gd", "O", "C", "H"]
    xyz = [[0, 0, 0], [2.4, 0, 0], [3.6, 0, 0], [8.0, 0, 0]]
    assert mcpb.active_atoms(sim, xyz, 2.8) == [0, 1]


def test_f368_second_metal_of_the_site_gets_its_neighbours_displaced():
    """Zn + Tb in the same small model: with the old list only the Zn sphere
    was displaced and the Tb-O block of the Hessian stayed zero (constant 0.0,
    the F83 symptom)."""
    sim = ["Zn", "N", "Tb", "O", "H"]
    xyz = [[0, 0, 0], [2.0, 0, 0], [10.0, 0, 0], [12.4, 0, 0], [20.0, 0, 0]]
    assert mcpb.active_atoms(sim, xyz, 2.8) == [0, 1, 2, 3]
