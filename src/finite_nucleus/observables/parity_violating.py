"""Elastic PV electron scattering from spherical one-body nuclear currents.

The electron is massless, Coulomb scattering is nonperturbative, and the
weak potential is treated to first order. All internal lengths are fm and
all electron wave numbers and potentials are in inverse fm.
"""

from functools import lru_cache

import numpy as np
from scipy.constants import physical_constants
from scipy.integrate import cumulative_simpson, simpson, solve_ivp
from scipy.interpolate import CubicSpline
from scipy.special import eval_legendre, loggamma, spherical_jn

from finite_nucleus.constants import ALPHA, HBARC


# CODATA value, GeV^-2, converted once at the boundary to fm^2.
FERMI_FM2 = physical_constants["Fermi coupling constant"][0] * (HBARC / 1000) ** 2


def integrate_weights(x):
    """Weights for SciPy's Simpson rule, including its even-sample policy."""
    return simpson(np.eye(len(x)), x=x, axis=1)


def nucleon_form_factors(q, mass_mev=938.9):
    """Dipole/Galster prescription, PRC 86, 045503 (2012), Eqs. 30-32."""
    q = np.asarray(q)
    tau = (q * HBARC / (2 * mass_mev)) ** 2
    dipole = (1 + q*q * .769 / 12) ** -2
    electric = np.array([-(q*q * -.116 / 6) / (1 + 4*tau) * dipole, dipole])
    magnetic = np.array([-1.913*dipole, 2.793*dipole])
    return electric, magnetic, tau


def current_transforms(q, r, vector_radial, tensor_radial, *, mass_mev=938.9,
                       weak_charge_n=-.9890, weak_charge_p=.0711,
                       include_spin_orbit=True):
    """Return unnormalized charge and weak Fourier transforms.

    Species order is neutron, proton. vector_radial is 4*pi*r^2*rho;
    tensor_radial is the occupied sum of 2*(2j+1)*G*F. Equations 14-15 of
    Horowitz and Piekarewicz, PRC 86, 045503 (2012), apply also to an HFB
    normal density with fractional occupations. No anomalous current enters.
    """
    q, r = np.asarray(q), np.asarray(r)
    w = integrate_weights(r)
    qr = q[:, None]*r
    fv = np.asarray(vector_radial) @ (spherical_jn(0, qr)*w).T
    ft = np.asarray(tensor_radial) @ (spherical_jn(1, qr)*w).T
    ge, gm, tau = nucleon_form_factors(q, mass_mev)
    correction = tau*fv + q*HBARC/(2*mass_mev)*ft
    if not include_spin_orbit:
        correction = np.zeros_like(correction)
    charge = np.sum(ge*fv + (gm-ge)/(1+tau)*correction, axis=0)
    mix = np.array([[weak_charge_p, weak_charge_n],
                    [weak_charge_n, weak_charge_p]])
    we, wm = mix @ ge, mix @ gm
    weak = np.sum(we*fv + (wm-we)/(1+tau)*correction, axis=0)
    return charge, weak


def inverse_transform(q, transform, r):
    """Inverse spherical Fourier transform; input charge, output fm^-3."""
    return spherical_jn(0, np.outer(r, q)) @ (
        integrate_weights(q)*q*q*transform) / (2*np.pi**2)


def radial_potentials(r, charge_density, weak_density):
    """Electron Coulomb V and axial A=GF*rhoW/(2*sqrt(2)), in fm^-1."""
    r = np.asarray(r)
    if r[0] != 0 or np.any(np.diff(r) <= 0):
        raise ValueError("Potential grid must start at zero and increase")
    charge = 4*np.pi*simpson(r*r*charge_density, x=r)
    enclosed = 4*np.pi*cumulative_simpson(r*r*charge_density, x=r, initial=0)
    outer = 4*np.pi*cumulative_simpson(r*charge_density, x=r, initial=0)
    first = np.divide(enclosed, r, out=np.zeros_like(r), where=r>0)
    v = -ALPHA*(first + outer[-1]-outer)
    a = FERMI_FM2/(2*np.sqrt(2))*np.asarray(weak_density)
    return CubicSpline(r, v), CubicSpline(r, a), float(charge)


def coulomb_s_matrix(n, strength):
    """Massless Dirac S for attractive -strength/r and |kappa|=n."""
    n = np.asarray(n)
    if abs(strength) >= 1:
        raise ValueError("Point Coulomb reference requires |Z alpha| < 1")
    gamma = np.sqrt(n*n-strength*strength)
    return np.exp(1j*np.pi*(n-gamma)+1j*np.arctan(strength/gamma)
                  +loggamma(gamma+1-1j*strength)-loggamma(gamma+1+1j*strength))


@lru_cache(maxsize=16)
def coulomb_jost(wave_number, strength, radius, nmax):
    """Incoming Dirac Coulomb solutions, normalized to unit asymptotic flux.

    The Tricomi U solution avoids subtraction of large regular solutions.
    mpmath is an optional dependency used only for these reference functions.
    """
    import mpmath as mp

    upper, lower = [], []
    with mp.workdps(35):
        a = mp.mpf(strength)
        x = mp.mpf(wave_number)*radius
        z = 2j*x
        for n in range(1, nmax+1):
            gamma = mp.sqrt(n*n-a*a)
            aa = gamma+1j*a
            factor = mp.exp(-1j*x-a*mp.pi/2+1j*gamma*mp.pi/2)*(2*x)**gamma
            u0 = mp.hyperu(aa, 2*gamma+1, z)
            u1 = mp.hyperu(aa+1, 2*gamma+2, z)
            u = factor*u0
            v = aa/n*factor*(u0-z*u1)
            upper.append(complex((u+v)/2))
            lower.append(complex((u-v)/(2j)))
    return np.array(upper), np.array(lower)


def match_coulomb(phi, upper, lower, n):
    """S and d(delta)/d(phi) from the regular spinor's radial angle."""
    numerator = np.cos(phi)*lower.conjugate()-np.sin(phi)*upper.conjugate()
    denominator = upper*lower.conjugate()-lower*upper.conjugate()
    coefficient = numerator/denominator
    s = (-1.)**n*coefficient.conjugate()/coefficient
    derivative = -np.imag((-np.sin(phi)*lower.conjugate()
                          -np.cos(phi)*upper.conjugate())/numerator)
    return s, derivative


def phase_response(wave_number, potential, axial, radius, charge, *, nmax=None,
                   rtol=2e-10, max_step=.04, weak_scale=0.):
    """Regular Dirac phases and their linear response to the weak potential.

    For positive kappa, phi'= -kappa*sin(2phi)/r - (k-V).
    Its derivative psi with respect to the weak strength obeys a linear ODE.
    The initial regular solution has F/G=-(k-V(0))*r/(2*kappa+1).
    weak_scale is only for independent finite-difference verification.
    """
    if wave_number <= 0 or radius <= 0 or not np.isfinite(wave_number+radius):
        raise ValueError("Positive finite wave number and matching radius required")
    nmax = int(np.ceil(wave_number*15)+20) if nmax is None else nmax
    nn = np.arange(1, nmax+1)
    r0 = 1e-5
    phi0 = -(wave_number-potential(0)-weak_scale*axial(0))*r0/(2*nn+1)
    psi0 = axial(0)*r0/(2*nn+1)

    def rhs(r, y):
        phi, psi = y[:nmax], y[nmax:]
        return np.r_[-nn/r*np.sin(2*phi)-wave_number+potential(r)+weak_scale*axial(r),
                     -2*nn/r*np.cos(2*phi)*psi+axial(r)]

    result = solve_ivp(rhs, (r0, radius), np.r_[phi0, psi0], method="DOP853",
                       atol=rtol*.01, rtol=rtol, max_step=max_step)
    if not result.success:
        raise RuntimeError(result.message)
    gj, fj = coulomb_jost(wave_number, ALPHA*charge, radius, nmax)
    s, derivative = match_coulomb(result.y[:nmax, -1], gj, fj, nn)
    return s, derivative*result.y[nmax:, -1]


def coulomb_amplitude(wave_number, strength, angles, *, lmax=4000):
    """Two Yennie reductions of the long-range Coulomb partial-wave series."""
    ls = np.arange(lmax+6)
    sn = coulomb_s_matrix(np.arange(1, len(ls)+2), strength)
    coefficients = (ls+1)*sn[ls]+ls*np.r_[0, sn[:-2]]
    for unused in range(2):
        ll = np.arange(len(coefficients)-1)
        coefficients = (coefficients[:-1]
                        -np.r_[0, ll[1:]/(2*ll[1:]-1)*coefficients[:-2]]
                        -(ll+1)/(2*ll+3)*coefficients[1:])
    x = np.cos(np.atleast_1d(angles))
    return (coefficients[:lmax] @ eval_legendre(np.arange(lmax)[:, None], x)
            / (1-x)**2 / (2j*wave_number))


def scattering_observables(wave_number, charge, s, delta_response, angles, *,
                           coulomb_lmax=4000):
    """Return A_PV in ppb and differential cross section in fm^2/sr."""
    angles = np.atleast_1d(angles)
    nn = np.arange(1, len(s)+1)
    angular = (eval_legendre(nn[:, None], np.cos(angles))
               + eval_legendre(nn[:, None]-1, np.cos(angles)))
    sc = coulomb_s_matrix(nn, ALPHA*charge)
    amplitude = (coulomb_amplitude(wave_number, ALPHA*charge, angles,
                                  lmax=coulomb_lmax)
                 + (nn*(s-sc)) @ angular/(2j*wave_number))
    response = (nn*s*delta_response) @ angular/wave_number
    cross_section = np.abs(amplitude)**2/np.cos(angles/2)**2
    apv = 2*np.real(amplitude.conjugate()*response)/np.abs(amplitude)**2
    return apv*1e9, cross_section


def lab_to_cm(energy_mev, target_mass_mev, angles_lab):
    """Massless electron, exact two-body elastic kinematics and solid angle Jacobian."""
    beta = energy_mev/(target_mass_mev+energy_mev)
    x = np.cos(angles_lab)
    angles_cm = np.arccos((x-beta)/(1-beta*x))
    jacobian = (1-beta*beta)/(1-beta*x)**2
    energy_cm = energy_mev/np.sqrt(1+2*energy_mev/target_mass_mev)
    return energy_cm/HBARC, angles_cm, jacobian


def acceptance_average(angles_lab, acceptance, cross_section_lab, apv_ppb):
    """Bin-center sum for the equal-width official angular acceptance tables."""
    weights = np.sin(angles_lab)*acceptance*cross_section_lab
    if np.any(weights < 0) or not np.isfinite(weights).all() or weights.sum() <= 0:
        raise ValueError("Acceptance weights must be finite, nonnegative and nonzero")
    return float(weights @ apv_ppb/weights.sum())
