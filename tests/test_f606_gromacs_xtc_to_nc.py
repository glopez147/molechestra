"""F606: the README of the GROMACS export told the user to convert the XTC
with `gmx trjconv -o rep1/md.nc`. trjconv does not write NetCDF: the -o
formats of GROMACS 2026.3 (conda-forge, the GPU station, RTX 5080,
2026-12-09) are xtc trr gro g96 pdb tng h5md. The conversion goes through
cpptraj, which reads XTC (`-y`) and writes the AMBER NetCDF trajectory (`-x`)."""
from molechestra.export import _readme_gromacs


def test_f606_readme_does_not_ask_trjconv_for_netcdf(tmp_path):
    txt = _readme_gromacs(tmp_path, {"gamma_ln": 2.0, "cutoff_nm": 0.9},
                          [5.0], 1000).read_text()
    assert "trjconv -f rep1/md.xtc -o rep1/md.nc" not in txt
    assert "cpptraj" in txt and "-y rep1/md.xtc" in txt
    assert "-x rep1/md.nc" in txt
