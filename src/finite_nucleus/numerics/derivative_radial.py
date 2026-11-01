"""Distributional Yukawa multipole derivatives for derivative vertices.

K_L(r,s)=I_(L+1/2)(m r_<) K_(L+1/2)(m r_>)/sqrt(r s).
The mixed derivative contains +delta(r-s)/r^2. A diagonal matrix 1/(w*r^2)
represents that distribution in the supplied radial quadrature, once only.
Couplings and spinor products multiply these kernels after integration by
parts; differentiating only a wavefunction and dropping dg/dr is avoided.
Optional Euler--Maclaurin cusp corrections improve uniform-grid quadrature.
They change the integration matrices, not the continuum derivative formulas
or the physical contact counterterms.
"""

from numbers import Integral
import numpy as np
from scipy.special import ive, kve


def _uniform_cusp_correction(value, first, mixed, r, w, ell, mass):
    """Remove the interior h^2 trapezoid errors, retaining reciprocity.

    For integration over s at fixed r, the jumps (right minus left) are
      [K_s] = -1/r^2; [K_r] = +1/r^2; [K_rs] = 0;
      [d_s K_rs] = (mass^2 + ell*(ell+1)/r^2)/r^2.
    Thus I = T + h^2 [d_s(kernel*f)]/12, apart from box endpoints.
    The discontinuous K_r uses the arithmetic diagonal limit, so its jump
    multiplies f' rather than f. D below differentiates that full radial
    integration input (including r^2 and density-dependent couplings).

    This scheme assumes the omitted r=0 source limit is regular and the
    outer-box source is negligible. It does not correct endpoint quadrature
    errors: a smooth vector current nonzero at the origin can leave O(h^3)
    in a weak bilinear form, despite the removal of its bulk O(h^2) error.
    """
    if len(r) < 3:
        raise ValueError("Cusp correction needs at least three uniform radial points")
    h = r[1]-r[0]
    atol = 2e-12*max(1., float(r[-1]))
    if (not np.allclose(r, h*np.arange(1, len(r)+1), rtol=2e-12, atol=atol)
            or not np.allclose(w[:-1], h, rtol=2e-12, atol=atol)
            or not (np.isclose(w[-1], h, rtol=2e-12, atol=atol)
                    or np.isclose(w[-1], h/2, rtol=2e-12, atol=atol))):
        raise ValueError("Cusp correction needs r=h,2h,... with dr weights h "
                         "(the final weight may be h/2)")
    derivative = np.zeros_like(value)
    indices = np.arange(1, len(r)-1)
    derivative[indices, indices-1] = -1/(2*h)
    derivative[indices, indices+1] = 1/(2*h)
    derivative[0, :3] = np.array([-3., 4., -1.])/(2*h)
    derivative[-1, -3:] = np.array([1., -4., 3.])/(2*h)
    diagonal = np.diag_indices_from(value)
    # At an optional half-weight box endpoint these conventional diagonal
    # extensions are immaterial only when the input source has decayed.
    value[diagonal] -= h/(12*r*r)
    first += (h*h/(12*r*r))[:, None]*derivative/w[None, :]
    mixed[diagonal] += h/(12*r*r)*(mass*mass+ell*(ell+1)/(r*r))


def yukawa_derivatives(r, w, ell, mass, *, cusp_correction=False):
    """Return K, d_r K, d_s K, and full distributional d_r d_s K.

    mass is in fm^-1; r>0, w>0 are radial dr points and weights. The first
    derivatives at the cusp are arithmetic left/right limits. With the
    default False all smooth entries are analytic. With True, independent
    Euler--Maclaurin corrections are added to K, K_r and K_rs; K_s is kept
    exactly the transpose of K_r. The scalar correction is NOT numerically
    differentiated. True requires r=h,2h,..., uniform dr weights h (optionally
    h/2 at the last point), regular origin behavior and negligible box tails.
    The returned `contact` is unchanged by this quadrature correction.
    """
    r, w = np.asarray(r, float), np.asarray(w, float)
    if (r.ndim != 1 or len(r) < 2 or w.shape != r.shape or
            not np.all(np.isfinite(r)) or not np.all(np.isfinite(w)) or
            np.any(r <= 0) or np.any(w <= 0) or np.any(np.diff(r) <= 0)):
        raise ValueError("Need increasing positive radial points and positive dr weights")
    if isinstance(ell, bool) or not isinstance(ell, Integral) or ell < 0:
        raise ValueError("Multipole ell must be a nonnegative integer")
    if not np.isfinite(mass) or mass < 0:
        raise ValueError("Yukawa mass must be finite and nonnegative")
    if not isinstance(cusp_correction, (bool, np.bool_)):
        raise ValueError("cusp_correction must be boolean")
    lo, hi = np.minimum.outer(r, r), np.maximum.outer(r, r)
    if mass == 0:
        value = (lo/hi)**ell/hi/(2*ell+1)
        left_log, right_log = ell/r, -(ell+1)/r
    else:
        nu = ell+.5
        ii = np.minimum.outer(np.arange(len(r)), np.arange(len(r))); jj = np.maximum.outer(np.arange(len(r)), np.arange(len(r)))
        value = ive(nu,mass*r)[ii]*kve(nu,mass*r)[jj]*np.exp(mass*(lo-hi))/np.sqrt(lo*hi)
        left_log = mass*ive(nu+1,mass*r)/ive(nu,mass*r)+ell/r
        right_log = -mass*kve(nu+1,mass*r)/kve(nu,mass*r)+ell/r
    below = r[:,None] < r[None,:]
    above = r[:,None] > r[None,:]
    first = value*np.where(below,left_log[:,None],np.where(above,right_log[:,None],
                               .5*(left_log+right_log)[:,None]))
    mixed = value*np.where(below,left_log[:,None]*right_log[None,:],
                                 right_log[:,None]*left_log[None,:])
    mixed[np.diag_indices_from(mixed)] += 1/(w*r*r)
    if cusp_correction:
        _uniform_cusp_correction(value, first, mixed, r, w, ell, mass)
    if not all(np.all(np.isfinite(a)) for a in (value, first, mixed)):
        raise FloatingPointError("Nonfinite Yukawa multipole; radial/multipole range unsupported")
    return {"value":value,"left":first,"right":first.T.copy(),"mixed":mixed,
            "contact":np.diag(1/(w*r*r))}


def radial_kernel(r, w, ell, mass, left="I", right="I", *, derivatives=None,
                  cusp_correction=False):
    """Apply I, R=1/r or D=d/dr independently to a scalar Green kernel.

    R and D are alternative vertex terms, never composed on the same side.
    Any derivative sign from integration by parts belongs in angular vertex
    coefficients, not here. Contact counterterms are separate physical terms.
    A supplied derivatives dictionary determines its correction convention;
    cusp_correction is used only when constructing that dictionary here.
    """
    if left not in ("I","R","D") or right not in ("I","R","D"):
        raise ValueError("Kernel operators are I, R, D")
    d = (yukawa_derivatives(r,w,ell,mass,cusp_correction=cusp_correction)
         if derivatives is None else derivatives)
    key = "mixed" if (left,right)==("D","D") else ("left" if left=="D" else
          ("right" if right=="D" else "value"))
    result = d[key].copy()
    if left == "R":
        result /= np.asarray(r)[:,None]
    if right == "R":
        result /= np.asarray(r)[None,:]
    return np.ascontiguousarray(result)


def kernel_collection(r, w, mass, labels, *, cusp_correction=False):
    """Build an ordered stack for unique (ell,left,right) labels."""
    labels = tuple(labels)
    if len(set(labels)) != len(labels):
        raise ValueError("Kernel labels must be unique")
    cache, values = {}, []
    for ell, left, right in labels:
        if ell not in cache:
            cache[ell] = yukawa_derivatives(r,w,ell,mass,
                                           cusp_correction=cusp_correction)
        values.append(radial_kernel(r,w,ell,mass,left,right,derivatives=cache[ell]))
    return np.ascontiguousarray(values)
