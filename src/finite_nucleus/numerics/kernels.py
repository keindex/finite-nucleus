"""Uniform-matter RHF angular kernels.

The returned matrices are the ``A/p``, ``B/p`` and ``C/p`` kernels from the
standard DDRHF nuclear-matter equations.  The extra ``1/p`` is convenient for
the momentum-space self-energy integrals used by :mod:`finite_nucleus.solvers.matter`.
"""

import numpy as np


def _theta_phi(p, p_prime, mass):
    """Return the angular Yukawa functions Theta and Phi."""
    p = np.asarray(p, dtype=float)[:, None]
    p_prime = np.asarray(p_prime, dtype=float)[None, :]
    pp = p * p_prime
    q_plus = mass * mass + (p + p_prime) ** 2
    q_minus = mass * mass + (p - p_prime) ** 2
    theta = np.log(q_plus / q_minus)
    with np.errstate(divide="ignore", invalid="ignore"):
        # The angular integral is written as 2 * 4*pi^2/(p*p') * Phi.
        phi = (p * p + p_prime * p_prime + mass * mass) / (4.0 * pp) * theta - 1.0
    zero = pp == 0.0
    if np.any(zero):
        theta = np.where(zero, 0.0, theta)
        phi = np.where(zero, 0.0, phi)
    return theta, phi


def channel_kernel(channel, p, p_prime, mass, g):
    """Return the three uniform-matter Fock kernels for one channel.

    ``channel`` is one of ``sigma``, ``omega``, ``rho``, ``pi`` or ``delta``.
    The isospin factors are applied by the caller.  The scalar-isovector delta
    channel has the same Dirac kernel as sigma and differs only in isospin.
    """
    p = np.asarray(p, dtype=float)
    p_prime = np.asarray(p_prime, dtype=float)
    theta, phi = _theta_phi(p, p_prime, float(mass))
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
    with np.errstate(divide="ignore", invalid="ignore"):
        inv_p = np.divide(1.0, p, out=np.zeros_like(p), where=p != 0.0)[:, None]
    return a * inv_p, b * inv_p, c * inv_p


def rho_tensor_kernel(p, p_prime, mass, coupling):
    """Return the uniform-matter rho-T A/B/C kernels.

    ``coupling`` is the natural-unit vertex strength ``f_rho/(2M)``.
    The result uses the same ``1/p`` convention as :func:`channel_kernel`.
    The angular moments through ``cos(theta)^2`` are retained analytically.
    """
    p = np.asarray(p, dtype=float)
    p_prime = np.asarray(p_prime, dtype=float)
    p1 = p[:, None]
    p2 = p_prime[None, :]
    theta, phi = _theta_phi(p, p_prime, float(mass))
    pp = p1 * p2
    a0 = mass * mass + p1 * p1 + p2 * p2
    with np.errstate(divide="ignore", invalid="ignore"):
        # The angular integral of x^2 has the same prefactor as Theta.
        x2 = (a0 * a0 / (4.0 * pp * pp)) * theta - a0 / pp
    zero = pp == 0.0
    if np.any(zero):
        x2 = np.where(zero, 0.0, x2)

    # Trace of sigma_{nu k} q^k (1) sigma^{nu l} q_l (2),
    # decomposed as A + M1*M2*B + P1*P2*C.  The Fock minus sign
    # is included here, matching the ordinary rho kernel.
    a_trace = -(p1 * p1 + p2 * p2) * theta + 4.0 * pp * phi
    b_trace = -3.0 * ((p1 * p1 + p2 * p2) * theta - 4.0 * pp * phi)
    c_trace = 2.0 * pp * x2 + 4.0 * pp * theta - 6.0 * (p1 * p1 + p2 * p2) * phi
    strength = float(coupling) ** 2
    inv_p = np.divide(1.0, p, out=np.zeros_like(p), where=p != 0.0)[:, None]
    # Two spatial derivatives contribute the extra minus sign in the
    # momentum-space Hamiltonian.  It cancels the Fock minus sign for T.
    return (strength * a_trace * inv_p,
            strength * b_trace * inv_p,
            strength * c_trace * inv_p)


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
    theta, phi = _theta_phi(p, p_prime, float(mass))
    strength = float(vector_coupling) * float(tensor_coupling)
    # The single spatial derivative supplies one momentum-space phase.  Its
    # sign is opposite to the two-derivative rho-T term after the Fock minus
    # sign is included.
    d_trace = 6.0 * (2.0 * p1 * phi - p2 * theta)
    e_trace = 6.0 * (-p1 * theta + 2.0 * p2 * phi)
    inv_p = np.divide(1.0, p, out=np.zeros_like(p), where=p != 0.0)[:, None]
    return -strength * d_trace * inv_p, -strength * e_trace * inv_p
