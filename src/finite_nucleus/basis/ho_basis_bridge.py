"""Independent spherical/cylindrical isotropic HO single-particle overlaps.

No Gogny interaction or production pairing implementation is imported here.
C[a,s] = <cylindrical a | spherical s>.  Both orbital wavefunctions use
positive Laguerre normalization and the usual Condon--Shortley harmonics.
Spin labels are ns=+1 (up) and -1 (down); magnetic labels are integers 2m.
The physical time-reversal operator is (-i sigma_y) complex conjugation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import (
    eval_genlaguerre, eval_hermite, gammaln, roots_hermite, roots_laguerre,
)
try:
    from scipy.special import sph_harm_y
except ImportError:
    from scipy.special import sph_harm
    def sph_harm_y(ell,order,theta,phi):
        return sph_harm(order,ell,phi,theta)


def _integer(value, name):
    if isinstance(value, (bool, np.bool_)) or int(value) != value:
        raise ValueError(f"{name} must be an integer")
    return int(value)


def orbital_l(kappa):
    kappa = _integer(kappa, "kappa")
    if kappa == 0:
        raise ValueError("kappa must be nonzero")
    return kappa if kappa > 0 else -kappa - 1


def spherical_states(nmax, *, positive_omega=True):
    """All states with 2*n+l<=nmax, one species and either m>0 or all m."""
    nmax = _integer(nmax, "nmax")
    if nmax < 0:
        raise ValueError("nmax must be nonnegative")
    states = []
    for ell in range(nmax + 1):
        kappas = [-(ell + 1)] + ([ell] if ell else [])
        for kappa in kappas:
            twice_j = 2 * abs(kappa) - 1
            for n in range((nmax - ell) // 2 + 1):
                for twice_m in range(-twice_j, twice_j + 1, 2):
                    if not positive_omega or twice_m > 0:
                        states.append(dict(n=n, kappa=kappa, twice_m=twice_m, N=2*n+ell))
    return states


def cylindrical_states(nmax, *, positive_omega=True):
    """All states with nz+2*nr+abs(nl)<=nmax; ns is twice the spin."""
    nmax = _integer(nmax, "nmax")
    if nmax < 0:
        raise ValueError("nmax must be nonnegative")
    states = []
    for nz in range(nmax + 1):
        for nr in range(nmax // 2 + 1):
            for nl in range(-nmax, nmax + 1):
                shell = nz + 2*nr + abs(nl)
                if shell > nmax:
                    continue
                for ns in (-1, 1):
                    twice_omega = 2*nl + ns
                    if not positive_omega or twice_omega > 0:
                        states.append(dict(nz=nz, nr=nr, nl=nl, ns=ns,
                                           twice_omega=twice_omega, N=shell))
    return states


def _cylindrical_label(label):
    nz, nr, nl, ns = (_integer(label[key], key) for key in ("nz", "nr", "nl", "ns"))
    if nz < 0 or nr < 0 or ns not in (-1, 1):
        raise ValueError("Require nz,nr>=0 and ns=+/-1")
    omega, shell = 2*nl+ns, nz+2*nr+abs(nl)
    if "twice_omega" in label and label["twice_omega"] != omega:
        raise ValueError("Inconsistent twice_omega label")
    if "N" in label and label["N"] != shell:
        raise ValueError("Inconsistent cylindrical N label")
    return nz, nr, nl, ns, omega, shell


def _spherical_label(label):
    n, kappa, twice_m = (_integer(label[key], key) for key in ("n", "kappa", "twice_m"))
    ell = orbital_l(kappa)
    twice_j = 2*abs(kappa)-1
    if n < 0 or abs(twice_m) > twice_j or (twice_j-twice_m) % 2:
        raise ValueError("Invalid spherical n,j,m label")
    shell = 2*n+ell
    if "N" in label and label["N"] != shell:
        raise ValueError("Inconsistent spherical N label")
    return n, kappa, twice_m, ell, shell


def _cg(ell, kappa, twice_m, ns):
    m = twice_m/2
    if kappa < 0:
        return np.sqrt((ell + ns*m + .5)/(2*ell+1))
    return (-1 if ns == 1 else 1)*np.sqrt((ell - ns*m + .5)/(2*ell+1))


def overlap_matrix(cyl_labels, spherical_labels, *, oscillator_length=1.0,
                   laguerre_order=32, hermite_order=32):
    """Return real C=<cyl|spherical>, preserving the caller's label order.

    Equal physical oscillator lengths are mandatory.  The common b cancels
    analytically after x=rho^2/b^2, zeta=z/b.  Laguerre and Hermite quadrature
    integrate the polynomial times exp(-x-zeta^2); phi integration is exact.
    Off-shell overlaps are actually integrated, not artificially set to zero.
    Duplicate or inconsistent labels are rejected.  Completeness is checked
    by audit_complete_shell, not imposed on partial rectangular input lists.
    """
    if not np.isfinite(oscillator_length) or oscillator_length <= 0:
        raise ValueError("oscillator_length must be finite and positive")
    laguerre_order = _integer(laguerre_order, "laguerre_order")
    hermite_order = _integer(hermite_order, "hermite_order")
    if min(laguerre_order, hermite_order) < 2:
        raise ValueError("Require at least two points for each quadrature")
    cyl = [_cylindrical_label(label) for label in cyl_labels]
    sph = [_spherical_label(label) for label in spherical_labels]
    if len(set(cyl)) != len(cyl) or len(set(sph)) != len(sph):
        raise ValueError("Duplicate basis labels")
    x, wx = roots_laguerre(laguerre_order)
    zeta, wz = roots_hermite(hermite_order)
    x, zeta = x[:, None], zeta[None, :]
    w = wx[:, None]*wz[None, :]
    r2 = x + zeta*zeta
    theta = np.arccos(zeta/np.sqrt(r2))
    result = np.zeros((len(cyl), len(sph)))
    for a, (nz, nr, nl, ns, twice_omega, _) in enumerate(cyl):
        ll = abs(nl)
        cylindrical_norm = np.exp(.5*(np.log(2)+gammaln(nr+1)-gammaln(nr+ll+1))
                                  -.5*(.5*np.log(np.pi)+nz*np.log(2)+gammaln(nz+1)))
        cylindrical_poly = x**(ll/2)*eval_genlaguerre(nr, ll, x)*eval_hermite(nz, zeta)
        for s, (n, kappa, twice_m, ell, _) in enumerate(sph):
            if twice_omega != twice_m or ll > ell:
                continue
            coefficient = _cg(ell, kappa, twice_m, ns)
            if coefficient == 0:
                continue
            spherical_norm = np.exp(.5*(np.log(2)+gammaln(n+1)-gammaln(n+ell+1.5)))
            harmonic = sph_harm_y(ell, nl, theta, 0.0)
            if np.max(np.abs(harmonic.imag)) > 1e-14:
                raise AssertionError("Unexpected imaginary harmonic at phi=0")
            spherical_poly = r2**(ell/2)*eval_genlaguerre(n, ell+.5, r2)*harmonic.real
            result[a, s] = (np.sqrt(2*np.pi)/2*cylindrical_norm*spherical_norm*coefficient
                            *np.sum(w*cylindrical_poly*spherical_poly))
    return result



