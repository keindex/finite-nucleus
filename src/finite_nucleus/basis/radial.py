"""Harmonic-oscillator radial functions with analytic derivatives."""
import numpy as np
from scipy.special import eval_genlaguerre, gammaln


def ho_radial(n, l, r, b):
    """Normalized reduced oscillator radial u and analytic du/dr."""
    x = r/b
    z = x*x
    norm = np.exp(0.5*(np.log(2)+gammaln(n+1)-gammaln(n+l+1.5)))/np.sqrt(b)
    polynomial = eval_genlaguerre(n, l+0.5, z)
    derivative = -eval_genlaguerre(n-1, l+1.5, z) if n else np.zeros_like(z)
    prefactor = norm*x**(l+1)*np.exp(-z/2)
    u = prefactor*polynomial
    du = prefactor/b*((((l+1)/x)-x)*polynomial+2*x*derivative)
    return u, du
