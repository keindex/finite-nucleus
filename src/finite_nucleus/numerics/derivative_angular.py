"""Analytic transition multipoles for spherical derivative-coupled vertices.

U_0=(Omega_kappa,0), U_1=(0,i*Omega_-kappa); these lower-component phases
are INCLUDED. All projections use conjugated scalar/vector harmonics.
No radial wave function, coupling, isospin, metric or exchange sign is
included. Constant Dirac matrices are Hamiltonian vertices V=beta*Gamma.

Integer Racah sums and Gaunt products follow NIST DLMF 34.2.4 and 34.3.22,
https://dlmf.nist.gov/34.2.E4 and https://dlmf.nist.gov/34.3.E22 .
Exact rational finite sums avoid cancellation before conversion to float;
no external Wigner-symbol package or angular quadrature is used here.

Vector harmonics: R=n*Y_JM, E=grad_Omega(Y_JM)/sqrt(J*(J+1)),
B=n cross grad_Omega(Y_JM)/sqrt(J*(J+1)). R exists at J=0; E=B=0.
If a current is f(r)*V(Omega) with projected coefficients A,E,B,
the scalar divergence multipole is A*(f'+2*f/r)-sqrt(J*(J+1))*E*f/r.
For a Dirac radial product f=g(r)*u_a*u_c/r**2, g' belongs in f'.
For current a(r)*R+b(r)*E+c(r)*B, curl has R/E/B coefficients
(-sqrt(J*(J+1))*c/r, -(r*c)'/r, (r*b)'/r-sqrt(J*(J+1))*a/r).
Multiply each coefficient by its density-dependent coupling BEFORE these
derivatives; this module does not drop coupling-derivative terms.
The B projection retains the stated phase; it is not the often used
L*Y/sqrt(J*(J+1)) magnetic harmonic (our B is i times that harmonic).
"""

from fractions import Fraction
from functools import lru_cache
from math import factorial, pi, sqrt
from numbers import Integral

import numpy as np

from finite_nucleus.basis.spherical_angular import orbital_l, _valid_kappa, _valid_twice_m


def _integer(value, label, *, nonnegative=False):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{label} must be an integer")
    value = int(value)
    if nonnegative and value < 0:
        raise ValueError(f"{label} must be nonnegative")
    return value


def _phase(integer):
    return -1 if integer % 2 else 1


@lru_cache(maxsize=32768, typed=True)
def wigner_3j_integer(j1, j2, j3, m1, m2, m3):
    """Condon--Shortley 3j for integer angular momenta; forbidden = exact 0."""
    js = tuple(_integer(j, "j", nonnegative=True) for j in (j1, j2, j3))
    ms = tuple(_integer(m, "m") for m in (m1, m2, m3))
    j1, j2, j3 = js
    m1, m2, m3 = ms
    if (sum(ms) or any(abs(m) > j for j, m in zip(js, ms))
            or not abs(j1-j2) <= j3 <= j1+j2):
        return 0.
    lo = max(0, j2-j3-m1, j1-j3+m2)
    hi = min(j1+j2-j3, j1-m1, j2+m2)
    series = Fraction(0)
    for z in range(lo, hi+1):
        arguments = (z, j1+j2-j3-z, j1-m1-z, j2+m2-z,
                     j3-j2+m1+z, j3-j1-m2+z)
        denominator = 1
        for value in arguments:
            denominator *= factorial(value)
        series += Fraction(_phase(z), denominator)
    if not series:
        return 0.
    prefactor = Fraction(factorial(j1+j2-j3)*factorial(j1-j2+j3)
                         *factorial(-j1+j2+j3), factorial(j1+j2+j3+1))
    for j, m in zip(js, ms):
        prefactor *= factorial(j+m)*factorial(j-m)
    # Multiply as rationals first: separate factorial factors can overflow.
    magnitude = sqrt(float(prefactor*series*series))
    return _phase(j1-j2-m3)*(1 if series > 0 else -1)*magnitude


def clebsch_gordan_integer(j1, m1, j2, m2, total_j, total_m):
    """Integer CG <j1 m1 j2 m2 | total_j total_m>."""
    j1, j2, total_j = (_integer(j, "j", nonnegative=True) for j in (j1, j2, total_j))
    m1, m2, total_m = (_integer(m, "m") for m in (m1, m2, total_m))
    value = wigner_3j_integer(j1, j2, total_j, m1, m2, -total_m)
    return _phase(j1-j2+total_m)*sqrt(2*total_j+1)*value


@lru_cache(maxsize=65536, typed=True)
def gaunt_transition(la, ma, lc, mc, ell, order):
    """Integral Y_ell,order* Y_la,ma* Y_lc,mc dOmega."""
    for j in (la, lc, ell):
        _integer(j, "ell", nonnegative=True)
    for m in (ma, mc, order):
        _integer(m, "order")
    if mc-ma != order or (la+lc+ell) % 2:
        return 0.
    return (_phase(ma+order)*sqrt((2*la+1)*(2*lc+1)*(2*ell+1)/(4*pi))
            *wigner_3j_integer(la, lc, ell, 0, 0, 0)
            *wigner_3j_integer(la, lc, ell, -ma, mc, -order))


def _spin_expansion(kappa, twice_m):
    ell = orbital_l(kappa)
    m = twice_m/2
    coefficients = (
        (-1 if kappa > 0 else 1)*sqrt((kappa+.5-m)/(2*kappa+1)),
        sqrt((kappa+.5+m)/(2*kappa+1)),
    )
    return ell, ((twice_m-1)//2, (twice_m+1)//2), coefficients


def dirac_vertices(vertex):
    """Return fresh V[v,4,4] matrices, with no spacetime metric.

    scalar: beta; pseudoscalar: i*beta*gamma5; vector: (I,alpha_xyz);
    axial: (gamma5,Sigma_xyz); tensor: beta*sigma^{mu nu} with
    sigma^{mu nu}=i[gamma^mu,gamma^nu]/2 and metric (+---), ordered
    (0x,0y,0z,yz,zx,xy). Thus tensor_electric=i*beta*alpha and
    tensor_magnetic=beta*Sigma. All indices in these names are UPPER.
    *_spatial and tensor_electric/tensor_magnetic return three matrices.
    A caller may instead pass its own finite matrix (4,4) or (nv,4,4).
    """
    if not isinstance(vertex, str):
        matrices = np.asarray(vertex, dtype=complex)
        if matrices.shape == (4, 4):
            matrices = matrices[None]
        if (matrices.ndim != 3 or matrices.shape[1:] != (4, 4)
                or not len(matrices) or not np.all(np.isfinite(matrices))):
            raise ValueError("Custom vertex must be finite (4,4) or (nv,4,4)")
        return matrices.copy()
    pauli = np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
    beta = np.diag([1., 1., -1., -1.])
    alpha, sigma = np.zeros((3, 4, 4), complex), np.zeros((3, 4, 4), complex)
    alpha[:, :2, 2:] = alpha[:, 2:, :2] = pauli
    sigma[:, :2, :2] = sigma[:, 2:, 2:] = pauli
    gamma5 = np.zeros((4, 4), complex)
    gamma5[:2, 2:] = gamma5[2:, :2] = np.eye(2)
    choices = {
        "scalar": beta[None], "pseudoscalar": (1j*beta@gamma5)[None],
        "vector": np.concatenate((np.eye(4)[None], alpha)),
        "vector_spatial": alpha, "axial": np.concatenate((gamma5[None], sigma)),
        "axial_spatial": sigma, "tensor_electric": 1j*beta@alpha,
        "tensor_magnetic": beta@sigma,
        "tensor": np.concatenate((1j*beta@alpha, beta@sigma)),
    }
    if vertex not in choices:
        raise ValueError("Unknown Dirac vertex: "+vertex)
    return choices[vertex].copy()


def _validate_transition(ka, ma2, kc, mc2, ell, order):
    ka, kc = _valid_kappa(ka), _valid_kappa(kc)
    ma2, mc2 = _valid_twice_m(ka, ma2), _valid_twice_m(kc, mc2)
    ell = _integer(ell, "ell", nonnegative=True)
    order = _integer(order, "order")
    if abs(order) > ell:
        raise ValueError("|order| must not exceed ell")
    return ka, ma2, kc, mc2, ell, order


def _transition(ka, ma2, kc, mc2, ell, order, matrices):
    result = np.zeros((len(matrices), 2, 2), complex)
    for sa in (0, 1):
        la, orders_a, cg_a = _spin_expansion(ka if sa == 0 else -ka, ma2)
        for sc in (0, 1):
            lc, orders_c, cg_c = _spin_expansion(kc if sc == 0 else -kc, mc2)
            if not abs(la-lc) <= ell <= la+lc or (la+lc+ell) % 2:
                continue
            phase = (-1j)**sa * 1j**sc
            for spin_a in (0, 1):
                for spin_c in (0, 1):
                    block = matrices[:, 2*sa+spin_a, 2*sc+spin_c]
                    if not np.any(block) or cg_a[spin_a] == 0 or cg_c[spin_c] == 0:
                        continue
                    angular = gaunt_transition(la, orders_a[spin_a], lc, orders_c[spin_c], ell, order)
                    result[:, sa, sc] += phase*cg_a[spin_a]*cg_c[spin_c]*angular*block
    return result


@lru_cache(maxsize=32768)
def _transition_cached(ka, ma2, kc, mc2, ell, order, vertex):
    result = _transition(ka, ma2, kc, mc2, ell, order, dirac_vertices(vertex))
    result.setflags(write=False)
    return result


def transition_multipole(ka, ma2, kc, mc2, ell, order, vertex):
    """Integral Y_LM* Ua,sa^dagger V[v] Uc,sc, shape (nv,2,2).

    ma2/mc2 are twice the magnetic quantum numbers. Scalar, spin, and
    orbital selection rules are included; sums over mc/M, degeneracies,
    radial components and metric contractions remain the caller's task.
    """
    args = _validate_transition(ka, ma2, kc, mc2, ell, order)
    if isinstance(vertex, str):
        return _transition_cached(*args, vertex).copy()
    return _transition(*args, dirac_vertices(vertex))


def _spherical_unit(mu):
    return np.array([1, -1j, 0])/sqrt(2) if mu == -1 else (
        np.array([0., 0., 1.]) if mu == 0 else -np.array([1, 1j, 0])/sqrt(2))


def _coupled_projection(ka, ma2, kc, mc2, total_j, order, ell, vertex):
    """Projection on sum CG(ell m,1 mu|JM) Y_ell,m e_mu."""
    result = np.zeros((2, 2), complex)
    if ell < 0 or not abs(ell-1) <= total_j <= ell+1:
        return result
    for mu in (-1, 0, 1):
        m = order-mu
        if abs(m) > ell:
            continue
        cg = clebsch_gordan_integer(ell, m, 1, mu, total_j, order)
        if cg:
            cartesian = transition_multipole(ka, ma2, kc, mc2, ell, m, vertex)
            if len(cartesian) != 3:
                raise ValueError("Vector harmonic projection requires exactly three Cartesian vertices")
            result += cg*np.einsum("v,vac->ac", _spherical_unit(mu).conj(), cartesian)
    return result


def vector_transition_multipole(ka, ma2, kc, mc2, total_j, order, *,
                                vertex="vector_spatial", kind="radial", ell=None):
    """Integral vector-harmonic* dot (Ua^dagger V_xyz Uc), shape (2,2).

    kind=radial/gradient/curl uses R/E/B defined in the module docstring.
    kind=coupled uses an explicit orbital ell and the standard coupled
    harmonic sum <ell m 1 mu|JM> Y_ell,m e_mu. At J=0 the gradient/curl
    functions are identically zero. No imaginary factor is suppressed.
    """
    ka, ma2, kc, mc2, total_j, order = _validate_transition(
        ka, ma2, kc, mc2, total_j, order)
    if dirac_vertices(vertex).shape[0] != 3:
        raise ValueError("Vector harmonic projection requires three Cartesian vertices")
    if kind not in ("radial", "gradient", "curl", "coupled"):
        raise ValueError("kind must be radial, gradient, curl or coupled")
    if kind == "coupled":
        ell = _integer(ell, "ell", nonnegative=True)
    elif ell is not None:
        raise ValueError("ell is only used with kind=coupled")
    # Named spatial vertices transform as rank-one Cartesian vectors;
    # their coupled multipoles have the total-j selection rule. Arbitrary
    # user-supplied triples need not transform this way.
    if isinstance(vertex, str) and (2*order != mc2-ma2 or not
            abs(abs(ka)-abs(kc)) <= total_j <= abs(ka)+abs(kc)-1):
        return np.zeros((2, 2), complex)
    if kind == "coupled":
        return _coupled_projection(ka, ma2, kc, mc2, total_j, order, ell, vertex)
    if total_j == 0 and kind != "radial":
        return np.zeros((2, 2), complex)
    if kind == "curl":
        # B=i*Y_{J,J,M}; conjugating the test harmonic gives -i.
        return -1j*_coupled_projection(ka, ma2, kc, mc2, total_j, order, total_j, vertex)
    minus = _coupled_projection(ka, ma2, kc, mc2, total_j, order, total_j-1, vertex)
    plus = _coupled_projection(ka, ma2, kc, mc2, total_j, order, total_j+1, vertex)
    a, b = sqrt(total_j/(2*total_j+1)), sqrt((total_j+1)/(2*total_j+1))
    return a*minus-b*plus if kind == "radial" else b*minus+a*plus
