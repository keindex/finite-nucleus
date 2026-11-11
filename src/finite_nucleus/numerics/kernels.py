"""Uniform-matter RHF angular kernels.

The returned matrices are the ``A/p``, ``B/p`` and ``C/p`` kernels from the
standard DDRHF nuclear-matter equations.  The extra ``1/p`` is convenient for
the momentum-space self-energy integrals used by :mod:`finite_nucleus.solvers.matter`.
"""

import numpy as np


def _angular_moments_over_p(p, p_prime, mass):
    """Return Theta/p, Phi/p and the x^2 moment/p, including p=0.

    Expanding atanh(z)/z with z=2*p*p'/(m^2+p^2+p'^2) avoids the
    cancellation in Phi and in the tensor x^2 angular moment.
    """
    p = np.asarray(p, dtype=float)[:, None]
    p_prime = np.asarray(p_prime, dtype=float)[None, :]
    a0 = mass * mass + p * p + p_prime * p_prime
    z = 2.0 * p * p_prime / a0
    z2 = z * z
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.arctanh(z) / z
        remainder = (ratio - 1.0) / z2
    series = 1.0 / 15.0
    for denominator in (13, 11, 9, 7, 5, 3):
        series = 1.0 / denominator + z2 * series
    small = np.abs(z) < .05
    remainder = np.where(small, series, remainder)
    ratio = np.where(small, 1.0 + z2 * series, ratio)
    prefactor = 4.0 * p_prime / a0
    return prefactor * ratio, .5 * prefactor * z * remainder, prefactor * remainder


def channel_kernel(channel, p, p_prime, mass, g):
    """Return the three uniform-matter Fock kernels for one channel.

    ``channel`` is one of ``sigma``, ``omega``, ``rho``, ``pi`` or ``delta``.
    The isospin factors are applied by the caller.  The scalar-isovector delta
    channel has the same Dirac kernel as sigma and differs only in isospin.
    """
    p = np.asarray(p, dtype=float)
    p_prime = np.asarray(p_prime, dtype=float)
    theta, phi, _ = _angular_moments_over_p(p, p_prime, float(mass))
    g2 = float(g) ** 2
    if channel in ("sigma", "delta"):
        a = g2 * theta
        b = g2 * theta
        c = -2.0 * g2 * phi
    elif channel in ("omega", "rho"):
        a = 2.0 * g2 * theta
        b = -4.0 * g2 * theta
        c = -4.0 * g2 * phi
    elif channel == "pi":
        a = -g2 * theta
        b = -g2 * theta
        c = 2.0 * g2 / float(mass) ** 2 * (
            (p[:, None] ** 2 + p_prime[None, :] ** 2) * phi
            - p[:, None] * p_prime[None, :] * theta
        )
    else:
        raise ValueError(f"Unknown uniform-matter channel: {channel}")
    return a, b, c


def rho_tensor_kernel(p, p_prime, mass, coupling, *, contact="retain"):
    """Return the uniform-matter rho-T A/B/C kernels.

    ``coupling`` is the natural-unit vertex strength ``f_rho/(2M)``.
    The result uses the same ``1/p`` convention as :func:`channel_kernel`.
    The angular moments through ``cos(theta)^2`` are retained analytically.
    ``contact='subtract'`` adds the local rho-T counterterm used by the
    finite-nucleus functional. ``retain`` returns the unmodified derivative
    interaction. The choice is independent of the radial Yukawa cusp fix.
    """
    if contact not in ("retain", "subtract"):
        raise ValueError("rho tensor contact must be 'retain' or 'subtract'")
    p = np.asarray(p, dtype=float)
    p_prime = np.asarray(p_prime, dtype=float)
    p1 = p[:, None]
    p2 = p_prime[None, :]
    theta, phi, x2 = _angular_moments_over_p(p, p_prime, float(mass))
    pp = p1 * p2

    # The Fock trace is |q x beta*Sigma|^2-|q . i*gamma|^2.
    # It gives q^2*(1+3*M1*M2) plus the spatial spinor contraction.
    # In particular its bare nonrelativistic Fock energy is positive.
    a_trace = (p1 * p1 + p2 * p2) * theta - 4.0 * pp * phi
    b_trace = 3.0 * a_trace
    c_trace = -2.0 * pp * x2 - 4.0 * pp * theta + 6.0 * (p1 * p1 + p2 * p2) * phi
    if contact == "subtract":
        # Independent angular averaging of the local operator
        # -(2*beta*Sigma . beta*Sigma-i*gamma . i*gamma)/3
        # gives A=-4*p*p', B=-12*p*p', C=0 in this normalization.
        a_trace -= 4.0 * p2
        b_trace -= 12.0 * p2
    strength = float(coupling) ** 2
    return strength * a_trace, strength * b_trace, strength * c_trace


def rho_vt_kernel(p, p_prime, mass, vector_coupling, tensor_coupling):
    """Return the two uniform-matter rho-VT mixed kernels.

    The first output multiplies ``M(p) P(p')`` and the second multiplies
    ``P(p) M(p')``.  Both endpoint orderings are kept explicitly so the
    self-energy variation remains transparent.
    """
    p = np.asarray(p, dtype=float)
    p_prime = np.asarray(p_prime, dtype=float)
    p1 = p[:, None]
    p2 = p_prime[None, :]
    theta, phi, _ = _angular_moments_over_p(p, p_prime, float(mass))
    strength = float(vector_coupling) * float(tensor_coupling)
    # The single spatial derivative supplies one momentum-space phase.  Its
    # sign is opposite to the two-derivative rho-T term after the Fock minus
    # sign is included.
    d_trace = 6.0 * (2.0 * p1 * phi - p2 * theta)
    e_trace = 6.0 * (-p1 * theta + 2.0 * p2 * phi)
    return -strength * d_trace, -strength * e_trace
