"""Self-consistent zero-temperature PKO DDRHF for homogeneous n/p matter.

Equations 6-7, 14-26 of Sun, Long, Meng & Lombardo, PRC 78, 065805
(2008), https://arxiv.org/abs/0910.4236. Natural units internally (fm).
The direct/exchange functional is varied before iteration. Rearrangement
is 2*sum((g'/g)*energy_channel); it shifts Sigma_0, not the spinors.
"""

from dataclasses import dataclass
import numpy as np
from numpy.polynomial.legendre import leggauss

from finite_nucleus.numerics.kernels import channel_kernel, rho_tensor_kernel, rho_vt_kernel
from finite_nucleus.interactions.parameters import get_parameters
from finite_nucleus.interactions.delta_channel import (
    ConstantDeltaExtension, ExponentialDeltaExtension, QuadraticExponentialDeltaExtension,
)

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


@dataclass
class MatterSpectrumResult:
    """Momentum-dependent self-energies on a fixed, converged Fermi sea.

    Momenta and kF are in fm^-1; energies and all self-energy components
    are in MeV. The independent tensor Lorentz coefficient is zero for
    homogeneous, isotropic, parity- and time-reversal-invariant matter.
    Tensor vertices still contribute to S/0/V in the channel decomposition.
    """

    matter: MatterResult
    momenta: np.ndarray
    fermi_momenta: dict
    self_energies: dict
    channel_self_energies: dict
    single_particle_energies: dict
    tensor_self_energies: dict


def solve_matter(density=0.152, asymmetry=0.0, parameter_set="PKO1", *,
                 mode="rhf", points=48, tolerance=1e-9, max_iterations=500,
                 mixing=0.35, delta_extension=None, tensor_contact="subtract"):
    """Solve spin-saturated matter. alpha=(rho_n-rho_p)/rho.

    mode='rh' switches off exchange using the SAME PKO couplings. This is
    a diagnostic Hartree limit, not a separately fitted RMF interaction.
    Nonconvergence raises RuntimeError rather than returning usable data.
    ``delta_extension`` supplies the same immutable vertex profile accepted
    by finite-nucleus solvers. Rho-T and VT are enabled by ``par.f_rho``.
    ``tensor_contact='subtract'`` matches the finite-nucleus local rho-T
    counterterm; ``retain`` is an explicitly different interaction.
    """
    return _solve_matter(density, asymmetry, parameter_set, mode=mode, points=points,
                         tolerance=tolerance, max_iterations=max_iterations,
                         mixing=mixing, delta_extension=delta_extension,
                         tensor_contact=tensor_contact)


def solve_matter_spectrum(momenta, density=0.152, asymmetry=0.0, parameter_set="PKO1", *,
                          mode="rhf", points=48, tolerance=1e-9, max_iterations=500,
                          mixing=0.35, delta_extension=None, tensor_contact="subtract"):
    """Evaluate E(k) and S/0/V directly at arbitrary k >= 0, in fm^-1.

    The occupied sea is solved once, then each requested momentum is
    integrated against its converged spinors. No extrapolation from kF is
    used. E(k) includes the rest mass; Sigma_0 includes rearrangement.
    Direct, exchange and rearrangement contributions are resolved by
    channel, including rho_tensor and rho_vt when their vertices are active.
    Only occupied species are returned. See :func:`solve_matter` for controls.
    """
    momenta = np.asarray(momenta, dtype=float)
    if (momenta.ndim != 1 or momenta.size == 0 or not np.all(np.isfinite(momenta))
            or np.any(momenta < 0)):
        raise ValueError("momenta must be a nonempty finite 1D array with k >= 0 (fm^-1)")
    return _solve_matter(density, asymmetry, parameter_set, mode=mode, points=points,
                         tolerance=tolerance, max_iterations=max_iterations,
                         mixing=mixing, delta_extension=delta_extension,
                         tensor_contact=tensor_contact, momenta=momenta.copy())


def _solve_matter(density, asymmetry, parameter_set, *, mode, points, tolerance,
                  max_iterations, mixing, delta_extension, tensor_contact, momenta=None):
    if not np.isfinite(density) or density <= 0:
        raise ValueError("density must be finite and positive (fm^-3)")
    if not np.isfinite(asymmetry) or abs(asymmetry) > 1:
        raise ValueError("asymmetry must lie in [-1, 1]")
    if mode not in ("rh", "rhf"):
        raise ValueError("mode must be 'rh' or 'rhf'")
    if tensor_contact not in ("retain", "subtract"):
        raise ValueError("tensor_contact must be 'retain' or 'subtract'")
    if isinstance(points, bool) or not isinstance(points, (int, np.integer)) or points < 8:
        raise ValueError("points must be an integer >= 8")
    if not (0 < mixing <= 1) or not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("mixing must be in (0,1], tolerance must be positive")
    if not isinstance(max_iterations, (int, np.integer)) or max_iterations < 1:
        raise ValueError("max_iterations must be a positive integer")
    par = get_parameters(parameter_set)
    if par.fitted_ph_mode == "rh" and mode != "rh":
        raise ValueError("DD-ME2 is a Hartree functional; use mode='rh'")
    delta = ConstantDeltaExtension() if delta_extension is None else delta_extension
    if not isinstance(delta, (ConstantDeltaExtension, ExponentialDeltaExtension,
                              QuadraticExponentialDeltaExtension)):
        raise TypeError("delta_extension must be a supported immutable delta profile")
    channels = CHANNELS + (("delta",) if delta.enabled else ())
    mass = par.M / HBARC
    meson_mass = {c: (delta.mass_mev if c == "delta" else getattr(par, "m_" + c)) / HBARC
                  for c in channels}
    g, dg = par.couplings(density), par.derivatives(density)
    if delta.enabled:
        g["delta"], dg["delta"] = delta.couplings(density), delta.derivative(density)
    species_densities = np.array([density*(1+asymmetry)/2, density*(1-asymmetry)/2])
    active = np.flatnonzero(species_densities > 0)
    kf = np.cbrt(3*np.pi**2*species_densities[active])
    x, w = leggauss(points)
    p = np.concatenate([k*(x+1)/2 for k in kf])
    dp = np.concatenate([k*w/2 for k in kf])
    labels = np.repeat(active, points)
    measure = dp*p*p/np.pi**2
    iso3 = density*asymmetry
    tau = np.where(labels == 0, 1., -1.)
    equal = labels[:, None] == labels[None, :]
    fock = {}
    if mode == "rhf":
        for c in channels:
            iso = equal if c in ("sigma", "omega") else 2-equal.astype(float)
            mats = channel_kernel(c, p, p, meson_mass[c], g[c])
            fock[c] = tuple(mat*iso*(p*dp)[None, :]/(16*np.pi**2) for mat in mats)
        if par.f_rho != 0.:
            iso = 2-equal.astype(float)
            tensor = g["rho_tensor"]/(2*mass)
            weight = iso*(p*dp)[None, :]/(16*np.pi**2)
            fock["rho_tensor"] = tuple(mat*weight for mat in
                                       rho_tensor_kernel(p, p, meson_mass["rho"], tensor,
                                                         contact=tensor_contact))
            fock["rho_vt"] = tuple(mat*weight for mat in
                                   rho_vt_kernel(p, p, meson_mass["rho"], g["rho"], tensor))

    def fields(mhat, phat):
        scalar = float(measure @ mhat)
        sd = -g["sigma"]**2/meson_mass["sigma"]**2*scalar
        od = g["omega"]**2/meson_mass["omega"]**2*density
        rd = g["rho"]**2/meson_mass["rho"]**2*iso3
        s = np.full_like(p, sd)
        if delta.enabled:
            scalar_iso3 = float((measure*tau) @ mhat)
            s += -g["delta"]**2/meson_mass["delta"]**2*scalar_iso3*tau
        v = np.zeros_like(p)
        t = od + np.where(labels == 0, rd, -rd)
        by_channel = {}
        for c, matrices in fock.items():
            if c == "rho_vt":
                left, right = matrices
                cs, ct, cv = left @ phat, np.zeros_like(p), right @ mhat
            else:
                a, b, cc = matrices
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
    if delta.enabled:
        scalar_iso3 = float((measure*tau) @ mhat)
        direct["delta"] = -.5*g["delta"]**2/meson_mass["delta"]**2*scalar_iso3**2
    if par.f_rho != 0.:
        direct.update(rho_tensor=0., rho_vt=0.)
    exchange = {c: 0.0 for c in direct}
    for c, (cs, ct, cv) in by_channel.items():
        exchange[c] = float(0.5*measure @ (mhat*cs+ct+phat*cv))
    kinetic = float(measure @ (p*phat+mass*mhat))
    energy = kinetic+sum(direct.values())+sum(exchange.values())
    rearrange_channels = {c: 2*dg[c]/g[c]*(direct[c]+exchange[c]) if g[c] != 0 else 0.
                          for c in channels}
    if par.f_rho != 0.:
        ratio_tensor = dg["rho_tensor"]/g["rho_tensor"]
        rearrange_channels["rho_tensor"] = 2*ratio_tensor*exchange["rho_tensor"]
        ratio_vector = dg["rho"]/g["rho"] if g["rho"] != 0 else 0.
        rearrange_channels["rho_vt"] = (ratio_vector+ratio_tensor)*exchange["rho_vt"]
    rearrange = sum(rearrange_channels.values())

    def evaluate(q, qlabels):
        same = qlabels[:, None] == labels[None, :]
        zeros = np.zeros_like(q)
        parts = {"direct": {}, "exchange": {}, "rearrangement": {}}
        parts["direct"]["sigma"] = (
            np.full_like(q, -g["sigma"]**2/meson_mass["sigma"]**2*scalar), zeros, zeros)
        parts["direct"]["omega"] = (
            zeros, np.full_like(q, g["omega"]**2/meson_mass["omega"]**2*density), zeros)
        parts["direct"]["rho"] = (
            zeros, np.where(qlabels == 0, 1., -1.)*g["rho"]**2/meson_mass["rho"]**2*iso3, zeros)
        if delta.enabled:
            parts["direct"]["delta"] = (
                -g["delta"]**2/meson_mass["delta"]**2*scalar_iso3*np.where(qlabels == 0, 1., -1.),
                zeros, zeros)
        for c, value in rearrange_channels.items():
            parts["rearrangement"][c] = (zeros, np.full_like(q, value), zeros)
        if mode == "rhf":
            for c in channels:
                iso = same if c in ("sigma", "omega") else 2-same.astype(float)
                a, b, cc = (mat*iso*(p*dp)[None, :]/(16*np.pi**2)
                            for mat in channel_kernel(c, q, p, meson_mass[c], g[c]))
                parts["exchange"][c] = (b @ mhat, a.sum(axis=1), cc @ phat)
            if par.f_rho != 0.:
                weight = (2-same.astype(float))*(p*dp)[None, :]/(16*np.pi**2)
                tensor = g["rho_tensor"]/(2*mass)
                a, b, cc = (mat*weight for mat in
                             rho_tensor_kernel(q, p, meson_mass["rho"], tensor,
                                               contact=tensor_contact))
                parts["exchange"]["rho_tensor"] = (b @ mhat, a.sum(axis=1), cc @ phat)
                left, right = (mat*weight for mat in
                               rho_vt_kernel(q, p, meson_mass["rho"], g["rho"], tensor))
                parts["exchange"]["rho_vt"] = (left @ phat, zeros, right @ mhat)
        total = tuple(sum((values[i] for group in parts.values() for values in group.values()),
                          np.zeros_like(q)) for i in range(3))
        return total, parts

    # Evaluate kernels directly at kF, never by interpolation/extrapolation.
    (fs, ft, fv), _ = evaluate(kf, active)
    mu = np.hypot(mass+fs, kf+fv)+ft
    pressure = float(species_densities[active] @ mu-energy)
    names = ["n" if i == 0 else "p" for i in active]
    result = MatterResult(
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
    if momenta is None:
        return result
    q = np.tile(momenta, len(active))
    qlabels = np.repeat(active, len(momenta))
    (qs, qt, qv), parts = evaluate(q, qlabels)
    fields, resolved, energies, tensor_fields = {}, {}, {}, {}
    for i, name in enumerate(names):
        selection = slice(i*len(momenta), (i+1)*len(momenta))
        fields[name] = {key: values[selection]*HBARC
                        for key, values in zip(("S", "0", "V"), (qs, qt, qv))}
        resolved[name] = {
            group: {channel: {key: values[j][selection]*HBARC
                              for j, key in enumerate(("S", "0", "V"))}
                    for channel, values in group_parts.items()}
            for group, group_parts in parts.items()}
        energies[name] = (np.hypot(mass+qs[selection], momenta+qv[selection])+qt[selection])*HBARC
        tensor_fields[name] = np.zeros_like(momenta)
    return MatterSpectrumResult(result, momenta, dict(zip(names, map(float, kf))),
                                fields, resolved, energies, tensor_fields)
