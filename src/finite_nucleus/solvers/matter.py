"""Self-consistent zero-temperature PKO DDRHF for homogeneous n/p matter.

Equations 6-7, 14-26 of Sun, Long, Meng & Lombardo, PRC 78, 065805
(2008), https://arxiv.org/abs/0910.4236. Natural units internally (fm).
The direct/exchange functional is varied before iteration. Rearrangement
is 2*sum((g'/g)*energy_channel); it shifts Sigma_0, not the spinors.
"""

from dataclasses import dataclass
import numpy as np
from numpy.polynomial.legendre import leggauss

from finite_nucleus.numerics.kernels import channel_kernel
from finite_nucleus.interactions.parameters import get_parameters

from finite_nucleus.constants import HBARC
CHANNELS = ("sigma", "omega", "rho", "pi")


@dataclass
class MatterResult:
    parameter_set: str
    density: float
    asymmetry: float
    mode: str
    energy_per_particle: float  # rest mass subtracted, MeV
    energy_density: float  # includes rest mass, MeV fm^-3
    pressure: float  # MeV fm^-3
    scalar_density: float  # fm^-3
    rearrangement: float  # MeV
    chemical_potentials: dict  # MeV, only occupied species
    fermi_self_energies: dict  # S, 0 (including rearrangement), V, MeV
    dirac_mass_ratios: dict  # M*(kF)/M
    kinetic_per_particle: float  # rest mass subtracted, MeV
    direct_per_particle: dict  # MeV
    exchange_per_particle: dict  # MeV
    iterations: int
    residual_mev: float
    quadrature_points: int
    converged: bool


def solve_matter(density=0.152, asymmetry=0.0, parameter_set="PKO1", *,
                 mode="rhf", points=48, tolerance=1e-9, max_iterations=500,
                 mixing=0.35):
    """Solve spin-saturated matter. alpha=(rho_n-rho_p)/rho.

    mode='rh' switches off exchange using the SAME PKO couplings. This is
    a diagnostic Hartree limit, not a separately fitted RMF interaction.
    Nonconvergence raises RuntimeError rather than returning usable data.
    """
    if not np.isfinite(density) or density <= 0:
        raise ValueError("density must be finite and positive (fm^-3)")
    if not np.isfinite(asymmetry) or abs(asymmetry) > 1:
        raise ValueError("asymmetry must lie in [-1, 1]")
    if mode not in ("rh", "rhf"):
        raise ValueError("mode must be 'rh' or 'rhf'")
    if isinstance(points, bool) or not isinstance(points, (int, np.integer)) or points < 8:
        raise ValueError("points must be an integer >= 8")
    if not (0 < mixing <= 1) or not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("mixing must be in (0,1], tolerance must be positive")
    if not isinstance(max_iterations, (int, np.integer)) or max_iterations < 1:
        raise ValueError("max_iterations must be a positive integer")
    par = get_parameters(parameter_set)
    if par.fitted_ph_mode == "rh" and mode != "rh":
        raise ValueError("DD-ME2 is a Hartree functional; use mode='rh'")
    if getattr(par, "f_rho", 0.) != 0.:
        raise ValueError("Uniform matter rho-tensor/VT kernels are not implemented; use a supported PKO set")
    mass = par.M / HBARC
    meson_mass = {c: getattr(par, "m_" + c) / HBARC for c in CHANNELS}
    g, dg = par.couplings(density), par.derivatives(density)
    species_densities = np.array([density*(1+asymmetry)/2, density*(1-asymmetry)/2])
    active = np.flatnonzero(species_densities > 0)
    kf = np.cbrt(3*np.pi**2*species_densities[active])
    x, w = leggauss(points)
    p = np.concatenate([k*(x+1)/2 for k in kf])
    dp = np.concatenate([k*w/2 for k in kf])
    labels = np.repeat(active, points)
    measure = dp*p*p/np.pi**2
    iso3 = density*asymmetry
    equal = labels[:, None] == labels[None, :]
    fock = {}
    if mode == "rhf":
        for c in CHANNELS:
            iso = equal if c in ("sigma", "omega") else 2-equal.astype(float)
            mats = channel_kernel(c, p, p, meson_mass[c], g[c])
            fock[c] = tuple(mat*iso*(p*dp)[None, :]/(16*np.pi**2) for mat in mats)

    def fields(mhat, phat):
        scalar = float(measure @ mhat)
        sd = -g["sigma"]**2/meson_mass["sigma"]**2*scalar
        od = g["omega"]**2/meson_mass["omega"]**2*density
        rd = g["rho"]**2/meson_mass["rho"]**2*iso3
        s = np.full_like(p, sd)
        v = np.zeros_like(p)
        t = od + np.where(labels == 0, rd, -rd)
        by_channel = {}
        for c, (a, b, cc) in fock.items():
            cs, ct, cv = b @ mhat, a.sum(axis=1), cc @ phat
            by_channel[c] = (cs, ct, cv)
            s += cs
            t += ct
            v += cv
        return s, t, v, scalar, by_channel

    s, v = np.full_like(p, -0.35*mass), np.zeros_like(p)
    for iteration in range(1, max_iterations+1):
        effective_mass, effective_p = mass+s, p+v
        if np.any(effective_mass <= 0):
            raise RuntimeError("Nonpositive effective mass; outside validated solver regime")
        effective_e = np.hypot(effective_mass, effective_p)
        mhat, phat = effective_mass/effective_e, effective_p/effective_e
        new_s, t, new_v, scalar, by_channel = fields(mhat, phat)
        residual = float(max(np.max(np.abs(new_s-s)), np.max(np.abs(new_v-v)))*HBARC)
        if residual < tolerance:
            break
        s += mixing*(new_s-s)
        v += mixing*(new_v-v)
    else:
        raise RuntimeError(f"DDRHF failed to converge after {max_iterations} iterations; residual={residual:.6g} MeV")

    direct = {"sigma": -0.5*g["sigma"]**2/meson_mass["sigma"]**2*scalar**2,
              "omega": 0.5*g["omega"]**2/meson_mass["omega"]**2*density**2,
              "rho": 0.5*g["rho"]**2/meson_mass["rho"]**2*iso3**2, "pi": 0.0}
    exchange = {c: 0.0 for c in CHANNELS}
    for c, (cs, ct, cv) in by_channel.items():
        exchange[c] = float(0.5*measure @ (mhat*cs+ct+phat*cv))
    kinetic = float(measure @ (p*phat+mass*mhat))
    energy = kinetic+sum(direct.values())+sum(exchange.values())
    rearrange = sum(2*dg[c]/g[c]*(direct[c]+exchange[c]) for c in CHANNELS if g[c] != 0)

    # Evaluate kernels at kF directly, not by interpolation/extrapolation.
    same = active[:, None] == labels[None, :]
    fs = np.full_like(kf, -g["sigma"]**2/meson_mass["sigma"]**2*scalar)
    ft = (np.full_like(kf, g["omega"]**2/meson_mass["omega"]**2*density+rearrange)
          +np.where(active == 0, 1, -1)*g["rho"]**2/meson_mass["rho"]**2*iso3)
    fv = np.zeros_like(kf)
    if mode == "rhf":
        for c in CHANNELS:
            iso = same if c in ("sigma", "omega") else 2-same.astype(float)
            a, b, cc = (mat*iso*(p*dp)[None, :]/(16*np.pi**2)
                        for mat in channel_kernel(c, kf, p, meson_mass[c], g[c]))
            fs += b @ mhat
            ft += a.sum(axis=1)
            fv += cc @ phat
    mu = np.hypot(mass+fs, kf+fv)+ft
    pressure = float(species_densities[active] @ mu-energy)
    names = ["n" if i == 0 else "p" for i in active]
    return MatterResult(
        par.name, float(density), float(asymmetry), mode, energy/density*HBARC-par.M,
        energy*HBARC, pressure*HBARC, scalar, rearrange*HBARC,
        {n: float(value*HBARC) for n, value in zip(names, mu)},
        {n: {"S": float(ss*HBARC), "0": float(tt*HBARC), "V": float(vv*HBARC)}
         for n, ss, tt, vv in zip(names, fs, ft, fv)},
        {n: float((mass+ss)/mass) for n, ss in zip(names, fs)},
        kinetic/density*HBARC-par.M,
        {c: value/density*HBARC for c, value in direct.items()},
        {c: value/density*HBARC for c, value in exchange.items()},
        iteration, residual, int(points), True)
