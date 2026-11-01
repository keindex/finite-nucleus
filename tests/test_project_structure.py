"""Check numerical module independence and caches across the package layout."""
from pathlib import Path
import subprocess
import sys

import numpy as np

from finite_nucleus.axial.axial_hartree import AxialHOBasis
from finite_nucleus.axial.axial_pairing import AxialTMRPairing


ROOT = Path(__file__).resolve().parents[1]


def test_shared_kernels_do_not_import_self_consistent_solvers():
    source = (
        "import sys; "
        f"sys.path.insert(0, {str(ROOT / 'src')!r}); "
        "from finite_nucleus.basis.spherical_basis import DiracOscillatorBasis; "
        "from finite_nucleus.numerics.native import PreparedFock; "
        "from finite_nucleus.numerics.radial import radial_propagator; "
        "assert not any(name.startswith('finite_nucleus.solvers') for name in sys.modules)"
    )
    subprocess.run([sys.executable, "-c", source], check=True, capture_output=True, text=True)


def test_axial_pairing_cache_roundtrip_after_package_migration(tmp_path):
    space = AxialHOBasis(16, shells=2, spacing=.25, radius=10., angular_points=8)
    first = AxialTMRPairing(space, cache_directory=tmp_path)
    second = AxialTMRPairing(space, cache_directory=tmp_path)
    assert first.cache_status == "miss"
    assert second.cache_status == "hit"
    assert first.cache_file == second.cache_file
    for key in first.factors:
        np.testing.assert_array_equal(first.factors[key], second.factors[key])
