"""Shared density-matrix PKO/PKA particle-hole functional for RHF and RHFB.

The Fock field depends on the full normal density, including off-diagonal
radial matrix elements. Fractional populations need no BCS approximation.
"""

from dataclasses import dataclass
import numpy as np

from finite_nucleus.constants import HBARC
from finite_nucleus.basis.spherical_angular import angular_coefficients
from finite_nucleus.numerics.radial import radial_propagator
from finite_nucleus.constants import ALPHA
from finite_nucleus.interactions.delta_channel import ConstantDeltaExtension, ExponentialDeltaExtension, QuadraticExponentialDeltaExtension


def python_fock_channel(basis, density, propagators, indices, coefficients, g, w, *, scale=1.):
    """Explicit NumPy reference kernel with the prepared-plan return format."""
    nr, dim = basis.shape[1:]
    kernel = np.zeros((2, 2, nr, nr))
    for (group, l, sa, sc, sb, sd), coefficient in zip(indices, coefficients):
        kernel[sa, sb] += coefficient*propagators[l]*density[group, sc, sd]
    kernel *= scale*g[None, None, :, None]*g[None, None, None, :]
    weighted = basis*w[None, :, None]
    action = np.zeros_like(basis)
    for sa in range(2):
        for sb in range(2):
            action[sa] += kernel[sa, sb] @ weighted[sb]
    matrix = sum(weighted[sa].T @ action[sa] for sa in range(2))
    return matrix, action


def _radial_diagonal(weighted_basis, basis):
    """Return the diagonal of each two-component radial density block.

    In the low-rank exchange path the nonlocal projector is retained by the
    factorized source itself.  The remaining direct and contact expressions
    need only these four radial diagonals, never the full ``r,r'`` array.
    """
    return np.einsum("ari,bri->abr", weighted_basis, basis, optimize=True)


@dataclass
class FieldResult:
    potentials: dict
    density: np.ndarray
    scalar_density: np.ndarray
    direct_energies: dict
    exchange_energies: dict
    kinetic_energy: float
    energy_no_cm: float
    rearrangement: np.ndarray
    backend: str
    derivative_details: dict | None = None


class SphericalFunctional:
    """Shared Python functional with dense automatic Fock evaluation.

    ``auto`` uses NumPy dense contractions. Explicit ``lowrank`` selects
    exact radial recurrences, which are useful for memory-constrained work
    but can cost more time for fractional Bogoliubov occupations in Python.
    """

    def __init__(self, space, *, mode="rhf", backend="auto", threads=1, fock_scale=1., isovector_fock_scale=1.,
                 pion_vertex_scale=1., rho_tensor_vertex_scale=1., derivative_cusp_correction=True,
                 delta_extension=None, fock_acceleration="auto", omega_tensor_extension=None):
        if mode not in ("rh", "rhf") or backend not in ("auto", "python", "native", "fortran"):
            raise ValueError("Unsupported mode/backend")
        if isinstance(threads, bool) or not isinstance(threads, (int, np.integer)) or threads < 1:
            raise ValueError("threads must be a positive integer")
        if not np.isfinite(fock_scale) or fock_scale < 0:
            raise ValueError("fock_scale must be finite and nonnegative")
        if not np.isfinite(isovector_fock_scale) or isovector_fock_scale < 0:
            raise ValueError("isovector_fock_scale must be finite and nonnegative")
        for value in (pion_vertex_scale,rho_tensor_vertex_scale):
            if not np.isfinite(value) or value<0:
                raise ValueError("Derivative vertex scales must be finite and nonnegative")
        if fock_acceleration not in ("auto", "dense", "lowrank"):
            raise ValueError("fock_acceleration must be auto, dense, or lowrank")
        self.space, self.mode = space, mode
        self.requested_thread_budget = int(threads)
        self.threads = self.inner_threads = self.outer_workers = 1
        self.omega_tensor_extension = omega_tensor_extension
        self.delta_extension = ConstantDeltaExtension() if delta_extension is None else delta_extension
        if not isinstance(self.delta_extension, (
                ConstantDeltaExtension, ExponentialDeltaExtension,
                QuadraticExponentialDeltaExtension,
        )):
            raise TypeError("delta_extension must be a supported immutable delta extension profile")
        self.fock_scale = float(fock_scale) if mode == "rhf" else 0.
        self.isovector_fock_scale = float(isovector_fock_scale)
        self.use_exchange = self.fock_scale != 0.
        if getattr(space.parameters, "fitted_ph_mode", "rhf") == "rh" and self.use_exchange:
            raise ValueError(f"{space.parameters.name} is a Hartree functional; use mode='rh' or fock_scale=0")
        self.channels = (("sigma", "omega", "rho", "delta", "coulomb")
                         if self.delta_extension.enabled else ("sigma", "omega", "rho", "coulomb"))
        self.fock_acceleration = fock_acceleration
        self.lowrank_exchange = False
        self.lowrank_ordinary_recurrence_cache = None
        self.lowrank_derivative_recurrence_cache = None
        self.lowrank_diagnostics = None
        self.backend = "python"
        from finite_nucleus.numerics.native import PreparedFock

        # Retain this attribute for extension modules using the prepared-plan API.
        # All plans now execute in Python, including legacy backend aliases.
        self.native_plan_class = PreparedFock
        r, par = space.r, space.parameters
        if self.use_exchange and fock_acceleration == "lowrank":
            from finite_nucleus.numerics.lowrank_fock import LowRankPreparedFock, RadialRecurrenceCache
            self.native_plan_class = LowRankPreparedFock
            # The ordinary radial propagator always contains its standard
            # diagonal correction. Only differentiated kernels honor the
            # public derivative-cusp switch, so they must not share a cache.
            self.lowrank_ordinary_recurrence_cache = RadialRecurrenceCache(
                r, space.w, cusp_correction=True,
            )
            self.lowrank_derivative_recurrence_cache = RadialRecurrenceCache(
                r, space.w, cusp_correction=derivative_cusp_correction,
            )
            self.lowrank_exchange = True
        self.propagators = {}
        self.channel_masses = {}
        max_l = 2*space.kappa_max if self.use_exchange else 0
        for c in self.channels:
            mass = (0.0 if c == "coulomb" else self.delta_extension.mass_mev/HBARC
                    if c == "delta" else getattr(par, "m_"+c)/HBARC)
            self.channel_masses[c] = mass
            self.propagators[c] = np.ascontiguousarray([radial_propagator(r, l, mass) for l in range(max_l+1)])
        self.nonlinear_fields = None
        from finite_nucleus.interactions.parameters import NonlinearParameters
        if isinstance(par, NonlinearParameters):
            if self.use_exchange or self.delta_extension.enabled or omega_tensor_extension is not None:
                raise ValueError("Nonlinear presets require Hartree without added delta/tensor extensions")
            for density in (0., par.rho0):
                if any(v != 0. for v in par.derivatives(density).values()):
                    raise ValueError("Nonlinear meson presets require constant vertices")
                if any(abs(par.couplings(density)[c]-getattr(par,'g_'+c))>1e-12 for c in ('sigma','omega','rho')):
                    raise ValueError("Nonlinear meson preset vertex normalization must remain constant")
            from finite_nucleus.interactions.nonlinear_meson import NonlinearMesonFields
            self.nonlinear_fields = NonlinearMesonFields(space, self.propagators)
        self.angular = {}
        if self.use_exchange:
            for ka in space.kappas:
                for vertex in ("sigma", "omega"):
                    indices, coefficients = [], []
                    for group, kc in enumerate(space.kappas):
                        coef = angular_coefficients(ka, kc, vertex)
                        if np.max(np.abs(coef.imag)) > 1e-10:
                            raise RuntimeError("Complex angular coefficient in time-reversal invariant model")
                        for index in np.argwhere(np.abs(coef) > 1e-11):
                            indices.append((group, *index))
                            coefficients.append(float(coef[tuple(index)].real))
                    self.angular[ka, vertex] = np.asarray(indices, dtype=np.int32), np.asarray(coefficients)
        self.plans = {}
        if self.native_plan_class is not None and self.use_exchange:
            for ka, b in space.basis.items():
                for c in self.channels:
                    vertex = "sigma" if c in ("sigma", "delta") else "omega"
                    indices, coeff = self.angular[ka, vertex]
                    kwargs = {}
                    if self.lowrank_exchange:
                        kwargs = {
                            "radial_labels": tuple((ell, "I", "I") for ell in range(max_l + 1)),
                            "recurrence_cache": self.lowrank_ordinary_recurrence_cache,
                            "mass": self.channel_masses[c],
                        }
                    self.plans[ka, c] = self.native_plan_class(
                        b, self.propagators[c], indices, coeff, space.w,
                        scale=self.fock_scale*HBARC*(1 if c in ("sigma", "delta") else -1), backend="python",
                        threads=self.threads, check_finite=False, **kwargs)
        self.derivative_channels = None
        if space.parameters.f_pi or space.parameters.f_rho:
            from .derivative_channels import DerivativeChannels
            self.derivative_channels = DerivativeChannels(space,backend=self.backend,threads=self.threads,
                fock_scale=self.fock_scale,isovector_fock_scale=self.isovector_fock_scale,
                pion_vertex_scale=pion_vertex_scale,rho_tensor_vertex_scale=rho_tensor_vertex_scale,
                cusp_correction=derivative_cusp_correction,
                plan_class=self.native_plan_class if self.lowrank_exchange else None,
                recurrence_cache=self.lowrank_derivative_recurrence_cache)

        self.omega_tensor_channels = None
        if omega_tensor_extension is not None and omega_tensor_extension.coupling0 != 0.:
            from .omega_tensor_channels import OmegaTensorChannels
            self.omega_tensor_channels = OmegaTensorChannels(space, backend=self.backend,
                threads=self.threads, fock_scale=self.fock_scale,
                cusp_correction=derivative_cusp_correction,
                plan_class=self.native_plan_class if self.lowrank_exchange else None,
                recurrence_cache=self.lowrank_derivative_recurrence_cache)

    def factorized_sources(self, normal):
        """Return current projector sources for the optional low-rank plans."""
        if not self.lowrank_exchange:
            return None
        from finite_nucleus.numerics.lowrank_fock import build_factorized_sources
        result = build_factorized_sources(self.space, normal, self.isovector_fock_scale)
        self.lowrank_diagnostics = {
            "maximum_discarded_occupation": result.maximum_discarded_occupation,
            "algorithm": "factorized-semiseparable",
        }
        return result

    def evaluate(self, normal):
        s, channels = self.space, self.channels
        nr, r, w, par = len(s.r), s.r, s.w, s.parameters
        needs_radial = self.use_exchange or self.derivative_channels is not None or self.omega_tensor_channels is not None
        compact_radial = bool(needs_radial and self.lowrank_exchange)
        radial = (np.empty((2, len(s.kappas), 2, 2, nr, nr))
                  if needs_radial and not compact_radial else None)
        radial_diagonal = (np.empty((2, len(s.kappas), 2, 2, nr))
                           if compact_radial else None)
        density, scalar = np.zeros((2, nr)), np.zeros((2, nr))
        brho = {}
        kinetic = 0.
        for t in (0, 1):
            for group, k in enumerate(s.kappas):
                rho, b = normal[t, k], s.basis[k]
                weighted_basis = b @ rho
                brho[t, k] = weighted_basis
                if radial is not None:
                    for sa in range(2):
                        for sb in range(2):
                            radial[t, group, sa, sb] = weighted_basis[sa] @ b[sb].T
                    upper, lower = np.diag(radial[t, group, 0, 0]), np.diag(radial[t, group, 1, 1])
                elif radial_diagonal is not None:
                    radial_diagonal[t, group] = _radial_diagonal(weighted_basis, b)
                    upper, lower = radial_diagonal[t, group, 0, 0], radial_diagonal[t, group, 1, 1]
                else:
                    upper, lower = np.sum(weighted_basis*b, axis=2)
                factor = 2*abs(k)/(4*np.pi*r*r)
                density[t] += factor*(upper+lower)
                scalar[t] += factor*(upper-lower)
                kinetic += 2*abs(k)*float(np.sum(s.kinetic[k]*rho.T))
        rb, rs, r3, rs3 = (density.sum(axis=0), scalar.sum(axis=0), density[0]-density[1],
                            scalar[0]-scalar[1])
        if np.min(rb) < -1e-10:
            raise ValueError("Normal density is not positive semidefinite")
        gv = [par.couplings(float(x)) for x in np.maximum(rb, 0.)]
        gd = [par.derivatives(float(x)) for x in np.maximum(rb, 0.)]
        g = {c: np.array([values[c] for values in gv]) for c in gv[0]}
        dg = {c: np.array([values[c] for values in gd]) for c in gd[0]}
        if self.delta_extension.enabled:
            g["delta"] = np.array([self.delta_extension.couplings(float(x)) for x in np.maximum(rb, 0.)])
            dg["delta"] = np.array([self.delta_extension.derivative(float(x)) for x in np.maximum(rb, 0.)])
        g["coulomb"] = np.full(nr, np.sqrt(4*np.pi*ALPHA))
        factor_sources = self.factorized_sources(normal)
        sources = {"sigma": rs, "omega": rb, "rho": r3, "coulomb": density[1]}
        if self.delta_extension.enabled:
            sources["delta"] = rs3
        local, direct = {}, {}
        rearr = np.zeros(nr)
        for c in channels:
            sign = -1 if c in ("sigma", "delta") else 1
            source_field = sign*HBARC*(self.propagators[c][0] @ (w*r*r*g[c]*sources[c]))
            local[c] = g[c]*source_field
            direct[c] = float(.5*4*np.pi*(w*r*r) @ (local[c]*sources[c]))
            if c != "coulomb":
                rearr += dg[c]*source_field*sources[c]
        nonlinear_details = None
        if self.nonlinear_fields is not None:
            nonlinear_local, nonlinear_direct, nonlinear_details = self.nonlinear_fields.solve(sources)
            local.update(nonlinear_local)
            direct.update(nonlinear_direct)
        exchange = {c: 0. for c in channels}
        matrices = {(t, k): np.zeros_like(s.kinetic[k]) for t in (0, 1) for k in s.kappas}
        mixed_diagonal = None
        if radial_diagonal is not None:
            mixed_diagonal = np.empty_like(radial_diagonal)
            for t in (0, 1):
                same, other = radial_diagonal[t], radial_diagonal[1-t]
                if self.isovector_fock_scale == 1.:
                    mixed_diagonal[t] = same + 2*other
                else:
                    isoscalar = same + other
                    isovector = self.isovector_fock_scale*(same-other)
                    mixed_diagonal[t] = .5*(3*isoscalar-isovector)
        if self.use_exchange:
            for t in (0, 1):
                if factor_sources is None:
                    if self.isovector_fock_scale == 1.:
                        strong_same, mixed_rho = radial[t], radial[t]+2*radial[1-t]
                    else:
                        isoscalar = radial[t]+radial[1-t]
                        isovector = self.isovector_fock_scale*(radial[t]-radial[1-t])
                        strong_same = .5*(isoscalar+isovector)
                        mixed_rho = .5*(3*isoscalar-isovector)
                for ka, b in s.basis.items():
                    for c in channels:
                        if c == "coulomb" and t == 0:
                            continue
                        vertex = "sigma" if c in ("sigma", "delta") else "omega"
                        indices, coef = self.angular[ka, vertex]
                        if factor_sources is not None:
                            source = factor_sources.ordinary(c, t)
                        else:
                            source = (mixed_rho if c in ("rho", "delta") else
                                      radial[t] if c == "coulomb" else strong_same)
                        scale = self.fock_scale*HBARC*(1 if c in ("sigma", "delta") else -1)
                        if self.native_plan_class is None:
                            mat, action = python_fock_channel(b, source, self.propagators[c], indices, coef, g[c], w, scale=scale)
                        else:
                            mat, action = self.plans[ka, c](source, g[c])
                        if np.max(np.abs(mat-mat.T)) > 1e-7:
                            asym = float(np.max(np.abs(mat-mat.T)))
                            magnitude = float(np.max(np.abs(mat)))
                            raise RuntimeError(
                                f"Non-Hermitian Fock matrix: channel={c}, species={t}, kappa={ka}, "
                                f"asym={asym:.12g}, magnitude={magnitude:.12g}, "
                                f"relative={asym/max(magnitude,1.e-300):.12g}, "
                                f"max_vertex={float(np.max(np.abs(g[c]))):.12g}")
                        matrices[t, ka] += (mat+mat.T)/2
                        deg, rho = 2*abs(ka), normal[t, ka]
                        exchange[c] += .5*deg*float(np.sum(rho*mat.T))
                        if c != "coulomb" and np.any(dg[c]):
                            contraction = deg*np.sum(brho[t, ka]*action, axis=(0, 2))
                            rearr += dg[c]/g[c]*contraction/(4*np.pi*r*r)
        derivative_details = nonlinear_details
        if self.derivative_channels is not None:
            extra,rearr_extra,direct_extra,exchange_extra,derivative_details = self.derivative_channels.evaluate(
                normal, radial, brho, r3, g, dg, factor_sources=factor_sources,
                radial_diagonal=radial_diagonal, mixed_diagonal=mixed_diagonal)
            for key in matrices:
                matrices[key] += extra[key]
            rearr += rearr_extra
            direct.update(direct_extra)
            exchange.update(exchange_extra)
        if self.omega_tensor_channels is not None:
            ext = self.omega_tensor_extension
            g["omega_tensor"] = np.array([ext.couplings(float(x)) for x in np.maximum(rb,0.)])
            dg["omega_tensor"] = np.array([ext.derivative(float(x)) for x in np.maximum(rb,0.)])
            extra, re, de, ex, dt = self.omega_tensor_channels.evaluate(
                normal, radial, brho, rb, g, dg, factor_sources=factor_sources,
                radial_diagonal=radial_diagonal, mixed_diagonal=mixed_diagonal)
            for key in matrices:
                matrices[key] += extra[key]
            rearr += re
            direct.update(de)
            exchange.update(ex)
            derivative_details = dict(derivative_details or {})
            derivative_details["omega_extension"] = dt
        potentials = {}
        for t in (0, 1):
            vector = local["omega"]+(1 if t == 0 else -1)*local["rho"]+rearr
            scalar_field = local["sigma"] + ((1 if t == 0 else -1)*local["delta"]
                                               if self.delta_extension.enabled else 0.)
            if t == 1:
                vector = vector+local["coulomb"]
            for k in s.kappas:
                potentials[t, k] = s.project_local(k, np.array([vector+scalar_field, vector-scalar_field]))+matrices[t, k]
        energy = kinetic+sum(direct.values())+sum(exchange.values())-s.mass_number*par.M
        return FieldResult(potentials, density, scalar, direct, exchange, kinetic, energy, rearr, self.backend,derivative_details)
