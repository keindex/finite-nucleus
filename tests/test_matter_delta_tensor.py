"""Independent Dirac traces, variations and thermodynamics of added channels."""

from dataclasses import asdict

import numpy as np
from numpy.polynomial.legendre import leggauss
import pytest

from finite_nucleus.constants import HBARC
from finite_nucleus.interactions.delta_channel import (
    ConstantDeltaExtension, ExponentialDeltaExtension,
)
from finite_nucleus.numerics.kernels import (
    channel_kernel, rho_tensor_kernel, rho_vt_kernel,
)
from finite_nucleus.solvers.matter import solve_matter
from finite_nucleus.workflows.benchmark import saturation


def _dirac_vertices():
    pauli = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]],
                      [[1, 0], [0, -1]]], dtype=complex)
    beta = np.diag([1., 1., -1., -1.])
    alpha = np.zeros((3, 4, 4), dtype=complex)
    alpha[:, :2, 2:] = pauli
    alpha[:, 2:, :2] = pauli
    spin = np.zeros_like(alpha)
    spin[:, :2, :2] = pauli
    spin[:, 2:, 2:] = pauli
    magnetic = np.einsum("ij,ajk->aik", beta, spin)
    electric = 1j*np.einsum("ij,ajk->aik", beta, alpha)
    return beta, alpha, magnetic, electric


def _angular_trace_kernels(p, pp, mass, contact):
    """Integrate the actual 4x4 static source vertices, not analytic kernels."""
    beta, alpha, magnetic, electric = _dirac_vertices()
    unit = np.eye(4)
    direction1 = np.array([0., 0., 1.])
    nodes, weights = leggauss(64)
    result = np.zeros(5)
    for x, weight in zip(nodes, weights):
        direction2 = np.array([np.sqrt(1-x*x), 0., x])
        transfer = pp*direction2-p*direction1
        denominator = mass*mass+transfer @ transfer
        time = np.einsum("a,aij->ij", transfer, electric)
        spatial = np.cross(transfer[:, None, None], magnetic,
                           axisa=0, axisb=0, axisc=0)
        vector = [unit, *alpha]
        tensor = [time, *spatial]

        def traces(m1=0., m2=0., h1=0., h2=0.):
            first = (unit+beta*m1+np.einsum("a,aij->ij", direction1, alpha)*h1)/2
            second = (unit+beta*m2+np.einsum("a,aij->ij", direction2, alpha)*h2)/2
            tt = sum(np.trace(v @ second @ v @ first) for v in spatial)
            tt -= np.trace(time @ second @ time @ first)
            tt /= denominator
            if contact == "subtract":
                tt -= sum(2*np.trace(v @ second @ v @ first)/3 for v in magnetic)
                tt += sum(np.trace(v @ second @ v @ first)/3 for v in electric)
            vt = sum(sign*1j*(np.trace(v @ second @ t @ first)
                                  - np.trace(t @ second @ v @ first))
                     for sign, v, t in zip((1, -1, -1, -1), vector, tensor))/denominator
            return float(tt.real), float(vt.real)

        a = traces()[0]
        b = traces(m1=1., m2=1.)[0]-a
        c = traces(h1=1., h2=1.)[0]-a
        left = traces(m1=1., h2=1.)[1]
        right = traces(h1=1., m2=1.)[1]
        result += weight*np.array([a, b, c, left, right])
    # The solver kernels carry the conventional extra factor 1/p.
    return 2*pp*result


@pytest.mark.parametrize("contact", ["retain", "subtract"])
def test_tensor_kernels_against_independent_dirac_source_traces(contact):
    for p, pp in ((.4, .9), (1.1, 1.5), (1.6, .6)):
        mass, vector, tensor = 3.9, 2.4, .8
        trace = _angular_trace_kernels(p, pp, mass, contact)
        tt = [a[0, 0] for a in rho_tensor_kernel([p], [pp], mass, tensor, contact=contact)]
        vt = [a[0, 0] for a in rho_vt_kernel([p], [pp], mass, vector, tensor)]
        np.testing.assert_allclose(tt, tensor*tensor*trace[:3], rtol=2e-10, atol=2e-12)
        np.testing.assert_allclose(vt, vector*tensor*trace[3:], rtol=2e-11, atol=2e-12)


@pytest.mark.parametrize("channel", ["delta", "rho_tensor", "rho_vt"])
def test_each_added_fock_channel_is_the_variation_of_its_energy(channel):
    nodes, weights = leggauss(15)
    p, dp = (nodes+1)*.8, weights*.8
    measure = dp*p*p/np.pi**2
    weight = (p*dp)[None, :]/(16*np.pi**2)
    if channel == "delta":
        matrices = channel_kernel(channel, p, p, 4.9, 4.)
    elif channel == "rho_tensor":
        matrices = rho_tensor_kernel(p, p, 3.9, .8, contact="subtract")
    else:
        matrices = rho_vt_kernel(p, p, 3.9, 2.4, .8)
    matrices = tuple(a*weight for a in matrices)
    angle = .2+.6*p/p.max()
    direction = np.sin(p+.3)

    def evaluate(theta):
        m, h = np.cos(theta), np.sin(theta)
        if channel == "rho_vt":
            left, right = matrices
            scalar, vector = left @ h, right @ m
            energy = .5*measure @ (m*scalar+h*vector)
        else:
            a, b, c = matrices
            scalar, vector = b @ m, c @ h
            energy = .5*measure @ (m*scalar+a.sum(axis=1)+h*vector)
        derivative = measure @ ((-h*scalar+m*vector)*direction)
        return energy, derivative

    step = 2e-6
    numerical = (evaluate(angle+step*direction)[0]-evaluate(angle-step*direction)[0])/(2*step)
    assert abs(numerical-evaluate(angle)[1]) < 2e-11


@pytest.mark.parametrize("name", ["PKO1", "PKO2", "PKO3"])
def test_pko_printed_bulk_regression_and_exact_zero_delta_limit(name):
    assert saturation(name, points=24)["passed"]
    plain = solve_matter(.16, .3, name, points=24)
    zero = solve_matter(.16, .3, name, points=24,
                        delta_extension=ConstantDeltaExtension(coupling=0.))
    assert asdict(plain) == asdict(zero)


def test_delta_hartree_is_scalar_isovector_and_symmetric_matter_direct_term_vanishes():
    extension = ConstantDeltaExtension(coupling=5.4)
    symmetric = solve_matter(.16, 0., "PKO2", mode="rh", points=24,
                             delta_extension=extension)
    assert abs(symmetric.direct_per_particle["delta"]) < 1e-24
    neutron_rich = solve_matter(.16, .4, "PKO2", mode="rh", points=24,
                                delta_extension=extension)
    assert neutron_rich.direct_per_particle["delta"] < 0.
    splitting = (neutron_rich.fermi_self_energies["n"]["S"]
                 - neutron_rich.fermi_self_energies["p"]["S"])/2/HBARC
    assert splitting < 0.
    scalar3 = -splitting*(extension.mass_mev/HBARC)**2/extension.coupling**2
    expected = -.5*extension.coupling**2/(extension.mass_mev/HBARC)**2*scalar3**2*HBARC/.16
    assert abs(expected-neutron_rich.direct_per_particle["delta"]) < 1e-10
    mirror = solve_matter(.16, -.4, "PKO2", mode="rh", points=24,
                          delta_extension=extension)
    assert abs(mirror.energy_per_particle-neutron_rich.energy_per_particle) < 1e-10
    assert abs(mirror.chemical_potentials["p"]-neutron_rich.chemical_potentials["n"]) < 1e-10


@pytest.mark.parametrize("contact", ["retain", "subtract"])
def test_delta_tensor_vt_chemical_potentials_and_pressure_include_rearrangement(contact):
    density, alpha = .16, .35
    extension = ExponentialDeltaExtension(coupling0=5., a=.35)
    options = dict(parameter_set="PKA1", points=24, delta_extension=extension,
                   tensor_contact=contact)
    base = solve_matter(density, alpha, **options)
    assert base.exchange_per_particle["rho_tensor"] != 0.
    assert base.exchange_per_particle["rho_vt"] != 0.
    assert base.rearrangement != 0.
    nn, np_ = density*(1+alpha)/2, density*(1-alpha)/2
    step = 1e-5
    for species in ("n", "p"):
        values = []
        for k in (-2, -1, 1, 2):
            n = nn+(k*step if species == "n" else 0.)
            p = np_+(k*step if species == "p" else 0.)
            values.append(solve_matter(n+p, (n-p)/(n+p), **options).energy_density)
        numerical = (values[0]-8*values[1]+8*values[2]-values[3])/(12*step)
        assert abs(numerical-base.chemical_potentials[species]) < 3e-5
    plus = solve_matter(density+step, alpha, **options).energy_per_particle
    minus = solve_matter(density-step, alpha, **options).energy_per_particle
    numerical_pressure = density*density*(plus-minus)/(2*step)
    assert abs(numerical_pressure-base.pressure) < 3e-6


def test_invalid_added_channel_controls_rejected():
    with pytest.raises(TypeError):
        solve_matter(delta_extension={"coupling": 4.})
    with pytest.raises(ValueError):
        solve_matter(tensor_contact="unknown")
