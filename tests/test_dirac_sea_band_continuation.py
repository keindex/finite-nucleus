"""Keep a separated sea band empty when its edge crosses zero total energy."""

import numpy as np
import pytest

from finite_nucleus.pairing.dirac_bogoliubov import solve_dirac_bogoliubov


@pytest.mark.parametrize("total_sea_edge", [-2.34, 0., 2.56, 45.72])
@pytest.mark.parametrize("gap", [0., .2])
def test_fixed_sea_band_does_not_refill_at_the_zero_energy_boundary(total_sea_edge, gap):
    mass = 939.
    h = np.diag([total_sea_edge-mass, -16., -4.])
    delta = np.diag([0., gap, gap])
    result = solve_dirac_bogoliubov({1: (h, delta)}, 2., mass, sea_band_counts={1: 1})
    state = result["blocks"][1]
    assert state["sea_state_count"] == 1
    assert state["rho"][0, 0] == pytest.approx(0., abs=1e-14)
    assert state["rho"][1, 1] > .99
    assert abs(result["number_error"]) < 1e-10
    assert result["commutator_error_mev"] < 1e-9
    assert result["canonical_normalization_error"] < 1e-10


def test_explicit_count_matches_threshold_selection_when_no_band_crosses():
    h = np.diag([-1200., -16., -4.])
    delta = np.array([[.1, .02, 0.], [.02, .4, .08], [0., .08, .3]])
    blocks = {1: (h, delta)}
    old = solve_dirac_bogoliubov(blocks, 2., 939.)
    fixed = solve_dirac_bogoliubov(blocks, 2., 939., sea_band_counts={1: 1})
    for key in ("rho", "kappa"):
        np.testing.assert_array_equal(old["blocks"][1][key], fixed["blocks"][1][key])


@pytest.mark.parametrize("counts", [{}, {1: -1}, {1: 4}, {1: True}, {1: .5}, {1: 1, 2: 0}])
def test_invalid_band_dimensions_raise_before_solving(counts):
    h = np.diag([-1200., -16., -4.])
    with pytest.raises(ValueError, match="sea_band_counts"):
        solve_dirac_bogoliubov({1: (h, np.eye(3))}, 2., 939., sea_band_counts=counts)


def test_explicit_band_count_still_requires_spectral_separation():
    h = np.diag([-16.1, -16., -4.])
    with pytest.raises(ValueError, match="not safely separated"):
        solve_dirac_bogoliubov({1: (h, np.eye(3))}, 2., 939., sea_band_counts={1: 1})
