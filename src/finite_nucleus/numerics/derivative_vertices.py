"""Prepared angular tensors for pion PV and rho T/VT radial exchange.

channel_coefficients returns {(L,left_op,right_op): C[sa,sc,sb,sd]}.
An op acts on its coordinate of K_L(r,r'): I=K, R=K/r, D=partial_r K.
Both endpoint integrations by parts are INCLUDED in these coefficients.
The caller supplies radial products X=g*u_a*u_c (including any varying
coupling); no coupling derivative is discarded by this weak formulation.
The scalar pion geometry is P*P.conj(), excluding its negative bare source
energy sign. Rho includes time-minus-space metric. Overall hbar*c, coupling,
isospin, the pion source-energy sign, and the Fock minus sign are EXCLUDED.

No contact subtraction is hidden in channel_coefficients: derivatives of
the radial Green function must retain their distributional part. Apply a
chosen zero-range counterterm separately using contact_coefficients.
"""

from functools import lru_cache
from math import sqrt

import numpy as np

from .derivative_angular import transition_multipole, vector_transition_multipole
from finite_nucleus.basis.spherical_angular import _valid_kappa, _valid_twice_m


def _arguments(ka, kc, twice_m_a):
    ka, kc = _valid_kappa(ka), _valid_kappa(kc)
    ma = 2*abs(ka)-1 if twice_m_a is None else twice_m_a
    return ka, kc, _valid_twice_m(ka, ma)


def _divergence(ka, ma, kc, mc, j, order, vertex):
    radial = vector_transition_multipole(ka, ma, kc, mc, j, order, vertex=vertex, kind="radial")
    electric = vector_transition_multipole(ka, ma, kc, mc, j, order, vertex=vertex, kind="gradient")
    # r^2 div(X V/r^2) = A X' - sqrt(j(j+1)) E X/r.
    # Integration by parts of the first term moves its derivative to K.
    return {"D": -radial, "R": -sqrt(j*(j+1))*electric}


def _curl(ka, ma, kc, mc, j, order):
    kwargs = dict(vertex="tensor_magnetic")
    radial, electric, magnetic = [
        vector_transition_multipole(ka, ma, kc, mc, j, order, kind=kind, **kwargs)
        for kind in ("radial", "gradient", "curl")]
    root = sqrt(j*(j+1))
    zero = np.zeros((2, 2), complex)
    # Entries are coefficients of X' and X/r BEFORE integration by parts.
    out_r = (zero, -root*magnetic)
    out_e = (-magnetic, magnetic)
    out_b = (electric, -electric-root*radial)
    a, b = sqrt(j/(2*j+1)), sqrt((j+1)/(2*j+1))
    coupled = {
        j-1: tuple(a*x+b*y for x, y in zip(out_r, out_e)),
        j+1: tuple(-b*x+a*y for x, y in zip(out_r, out_e)),
        j: tuple(1j*x for x in out_b),
    }
    # C_{j-1}=a R+b E, C_{j+1}=-b R+a E, C_j=i B.
    return {ell: {"D": -derivative, "R": inverse_r}
            for ell, (derivative, inverse_r) in coupled.items() if ell >= 0}


def _vector_sources(ka, ma, kc, mc, j, order):
    time = {"I": transition_multipole(ka, ma, kc, mc, j, order, "vector")[0]}
    spatial = {ell: {"I": vector_transition_multipole(
        ka, ma, kc, mc, j, order, vertex="vector_spatial", kind="coupled", ell=ell)}
        for ell in range(max(0, j-1), j+2)}
    return time, spatial


def _accumulate(result, ell, left, right, sign):
    for lop, a in left.items():
        for rop, b in right.items():
            if np.any(a) and np.any(b):
                key = ell, lop, rop
                value = sign*np.einsum("ac,bd->acbd", a, b.conj())
                if key in result:
                    result[key] += value
                else:
                    result[key] = value


@lru_cache(maxsize=4096)
def _channel_cached(ka, kc, ma, channel):
    result = {}
    for mc in range(-2*abs(kc)+1, 2*abs(kc), 2):
        order = (mc-ma)//2
        for j in range(max(abs(abs(ka)-abs(kc)), abs(order)), abs(ka)+abs(kc)):
            if channel == "pi":
                source = _divergence(ka, ma, kc, mc, j, order, "axial_spatial")
                _accumulate(result, j, source, source, 1.)
                continue
            ttime = _divergence(ka, ma, kc, mc, j, order, "tensor_electric")
            tspace = _curl(ka, ma, kc, mc, j, order)
            if channel == "rho_t":
                left_time = right_time = ttime
                left_space = right_space = tspace
            else:
                vtime, vspace = _vector_sources(ka, ma, kc, mc, j, order)
                if channel == "rho_vt_left":
                    left_time, right_time, left_space, right_space = vtime, ttime, vspace, tspace
                else:
                    left_time, right_time, left_space, right_space = ttime, vtime, tspace, vspace
            _accumulate(result, j, left_time, right_time, 1.)
            for ell in left_space.keys() & right_space.keys():
                _accumulate(result, ell, left_space[ell], right_space[ell], -1.)
    # Discard only floating-point cancellation residue from forbidden terms.
    result = {key: value for key, value in sorted(result.items())
              if np.max(np.abs(value)) > 2e-15}
    for value in result.values():
        value.setflags(write=False)
    return result


def channel_coefficients(ka, kc, channel, *, twice_m_a=None):
    """Return sparse derivative-kernel tensors, with each mc/M counted once.

    channel is pi, rho_t, rho_vt_left (left V/right T), or rho_vt_right
    (left T/right V). No factor of two combines the mixed endpoints.
    Defaults to m_a=j_a, with no extra degeneracy or m_a average factor;
    a complete occupied mc multiplet is summed, as in angular_coefficients.
    """
    ka, kc, ma = _arguments(ka, kc, twice_m_a)
    if channel not in ("pi", "rho_t", "rho_vt_left", "rho_vt_right"):
        raise ValueError("channel must be pi, rho_t, rho_vt_left or rho_vt_right")
    return {key: value.copy() for key, value in _channel_cached(ka, kc, ma, channel).items()}


@lru_cache(maxsize=4096)
def _contact_cached(ka, kc, ma, kind):
    result = np.zeros((2, 2, 2, 2), complex)
    vertices = (("axial_spatial", 1/3),) if kind == "pi" else (
        ("tensor_magnetic", 2/3), ("tensor_electric", -1/3))
    for vertex, weight in vertices:
        for mc in range(-2*abs(kc)+1, 2*abs(kc), 2):
            # These are Cartesian spin-vector components projected on
            # scalar Y_LM, not coupled vector harmonics. sigma_x/y flip
            # spin, allowing orbital M=mc-ma +/- 1 as well as mc-ma.
            orders = tuple((mc-ma)//2+shift for shift in (-1, 0, 1))
            for ell in range(abs(ka)+abs(kc)+1):
                for order in orders:
                    if abs(order) > ell:
                        continue
                    t = transition_multipole(ka, ma, kc, mc, ell, order, vertex)
                    result += weight*np.einsum("vac,vbd->acbd", t, t.conj())
    result.setflags(write=False)
    return result


def contact_coefficients(ka, kc, kind, *, twice_m_a=None):
    """Local counterterm geometry C[sa,sc,sb,sd], summed over Cartesian L/M.

    pi: +Sigma.Sigma/3; rho_t: (2*betaSigma.betaSigma-iGamma.iGamma)/3,
    where iGamma=tensor_electric=beta*sigma^{0i}=i*gamma^i.
    No coupling, radial delta/r^2, hbar*c, isospin or Fock minus is included.
    These tensors are the counterterm signs, not the bare derivative delta.
    """
    ka, kc, ma = _arguments(ka, kc, twice_m_a)
    if kind not in ("pi", "rho_t"):
        raise ValueError("contact kind must be pi or rho_t")
    return _contact_cached(ka, kc, ma, kind).copy()
