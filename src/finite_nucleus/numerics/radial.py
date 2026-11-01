"""Radial Yukawa and Coulomb multipole propagators."""
import numpy as np
from scipy.special import ive, kve


def radial_propagator(r, l, mass, *, diagonal_correction=True):
    """Yukawa multipole in D=sum(Y*_LM Y_LM K_L), mass in fm^-1.

    Uniform trapezoid integration of the derivative cusp overestimates the
    integral by h^2*f(r)/(12*r^2). The diagonal correction removes this
    leading error; convergence is still checked empirically. mass=0 is Coulomb.
    """
    lo = np.minimum(r[:, None], r[None, :])
    hi = np.maximum(r[:, None], r[None, :])
    if mass == 0:
        kernel = (lo/hi)**l/hi/(2*l+1)
    else:
        kernel = ive(l+0.5, mass*lo)*kve(l+0.5, mass*hi)*np.exp(mass*(lo-hi))/np.sqrt(lo*hi)
    if diagonal_correction:
        h = r[1]-r[0]
        kernel[np.diag_indices_from(kernel)] -= h/(12*r*r)
    return kernel
