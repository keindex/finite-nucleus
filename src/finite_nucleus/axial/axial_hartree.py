"""Reflection-symmetric axial Hartree fields and shared HO representation.

An isotropic HO is a complete basis for deformed states at fixed Nmax: group
its spherical states by positive Omega and parity, and allow every off-diagonal
matrix element within each block. Kramers partners contribute a factor two.
The fields and density depend on r and cos(theta); even multipoles of the
Yukawa/Coulomb Green functions couple different spherical kappa sectors.
This is an axial variational space, not a spherical average or energy correction.
"""
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
import math
import numpy as np
from scipy.linalg import eigh
from scipy.special import eval_legendre, roots_legendre

from finite_nucleus.constants import HBARC
from finite_nucleus.interactions.parameters import get_parameters
from finite_nucleus.constants import ALPHA
from finite_nucleus.basis.radial import ho_radial
from finite_nucleus.numerics.radial import radial_propagator
from finite_nucleus.basis.spherical_angular import orbital_l, spinor_spherical_harmonic
from finite_nucleus.numerics.native import project_local
from finite_nucleus.solvers.scf_mixing import SafeguardedAnderson
from .axial_radial import RadialGreen
from finite_nucleus.interactions.delta_channel import ConstantDeltaExtension, ExponentialDeltaExtension


class AxialHOBasis:
    def __init__(self, mass_number, *, shells=6, spacing=.08, radius=18.,
                 angular_points=20, oscillator_length=None, parameter_set="DD-ME2", local_representation='moments'):
        for value in (mass_number, shells, angular_points):
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise ValueError("A, shells and angular_points must be integers")
        if mass_number < 2 or shells < 2 or angular_points < shells+2:
            raise ValueError("Require A>=2, shells>=2, angular_points>=shells+2")
        if not np.isfinite(spacing) or not 0 < spacing < .5 or not np.isfinite(radius) or radius < 8:
            raise ValueError("Invalid radial grid")
        self.parameters = get_parameters(parameter_set)
        self.mass_number, self.shells = mass_number, shells
        self.b = (np.sqrt(HBARC**2/(self.parameters.M*41*mass_number**(-1/3)))
                  if oscillator_length is None else float(oscillator_length))
        if not np.isfinite(self.b) or self.b <= 0:
            raise ValueError("Oscillator length must be positive and finite")
        nr = round(radius/spacing)
        self.spacing, self.radius = radius/nr, radius
        self.r = np.arange(1, nr+1)*self.spacing
        self.w = np.full(nr, self.spacing)
        self.w[-1] *= .5
        self.mu, self.angular_w = roots_legendre(angular_points)
        self.volume_w = 2*np.pi*self.w[:, None]*self.r[:, None]**2*self.angular_w[None, :]
        self.shape = self.volume_w.shape
        theta = np.arccos(self.mu)
        pieces = {}
        for k in range(-shells-2, shells+3):
            if k == 0:
                continue
            lu, ll = orbital_l(k), orbital_l(-k)
            nu, nl = max(0, (shells-lu)//2+1), max(0, (shells+1-ll)//2+1)
            if nu+nl == 0:
                continue
            # Include pure lower-component sectors at the boundary too.
            up = np.array([ho_radial(i, lu, self.r, self.b)[0] for i in range(nu)]).reshape(nu, nr).T
            low = np.array([ho_radial(i, ll, self.r, self.b)[0] for i in range(nl)]).reshape(nl, nr).T
            dup = np.array([ho_radial(i, lu, self.r, self.b)[1] for i in range(nu)]).reshape(nu, nr).T
            cross = HBARC*low.T @ (self.w[:, None]*(dup+k/self.r[:, None]*up))
            kinetic = np.diag(np.r_[np.full(nu, self.parameters.M), np.full(nl, -self.parameters.M)])
            kinetic[nu:, :nu], kinetic[:nu, nu:] = cross, cross.T
            for m2 in range(1, 2*abs(k), 2):
                key = (m2, (-1)**lu)
                values = np.zeros((4, nr, angular_points, nu+nl))
                for c, kk, radial, sl in ((0, k, up, slice(0, nu)), (2, -k, low, slice(nu, nu+nl))):
                    angular = spinor_spherical_harmonic(kk, m2, theta, np.zeros_like(theta)).real
                    for spin in (0, 1):
                        values[c+spin, :, :, sl] = radial[:, None, :]/self.r[:, None, None]*angular[None, :, spin, None]
                pieces.setdefault(key, []).append((k, nu, nl, values, kinetic))
        self.basis, self.kinetic, self.sectors, self.upper_counts, self.compact = {}, {}, {}, {}, {}
        self.overlap_error = 0.
        for key, parts in sorted(pieces.items()):
            dim = sum(nu+nl for _, nu, nl, _, _ in parts)
            values = np.zeros((4, nr*angular_points, dim))
            kinetic = np.zeros((dim, dim))
            sectors, start = {}, 0
            for k, nu, nl, block, kin in parts:
                stop = start+nu+nl
                sectors[k] = (start, stop, nu)
                values[:, :, start:stop] = block.reshape(4, nr*angular_points, nu+nl)
                kinetic[start:stop, start:stop] = kin
                start = stop
            flat = values.reshape(-1, dim)
            overlap = flat.T @ (np.tile(self.volume_w.ravel(), 4)[:, None]*flat)
            self.overlap_error = max(self.overlap_error, float(np.max(np.abs(overlap-np.eye(dim)))))
            self.basis[key], self.kinetic[key], self.sectors[key] = values, kinetic, sectors
            # Local time-even densities and potentials never mix G/F.
            # Remove structurally zero columns before compiled contractions.
            upper = np.array([i+n for i, j, nu in sectors.values() for n in range(nu)], dtype=int)
            lower = np.array([i+n for i, j, nu in sectors.values() for n in range(nu, j-i)], dtype=int)
            self.compact[key] = [(idx, np.ascontiguousarray(values[2*c:2*c+2][:, :, idx]))
                                 for c, idx in enumerate((upper, lower))]
            self.upper_counts[key] = sum(nu for _, nu, _, _, _ in parts)
        if self.overlap_error > 2e-6:
            raise ValueError("Axial basis not normalized; enlarge box/refine grids")
        expected_upper = math.comb(shells+3, 3)
        expected_lower = math.comb(shells+4, 3)
        if sum(self.upper_counts.values()) != expected_upper or sum(v.shape[0] for v in self.kinetic.values()) != expected_upper+expected_lower:
            raise RuntimeError("Incomplete axial HO space")
        if local_representation not in ('moments', 'grid'):
            raise ValueError('Local representation must be moments or grid')
        self.moments = None
        if local_representation == 'moments':
            from .axial_moments import AxialLocalMoments
            self.moments = AxialLocalMoments(self)

    def project(self, key, upper, lower, backend="python"):
        """Project both spin slots with NumPy matrix products."""
        if self.moments is not None:
            return self.moments.project(key, upper, lower)
        result = np.zeros_like(self.kinetic[key])
        for field, (idx, b) in zip((upper, lower), self.compact[key]):
            if len(idx):
                diagonal = np.broadcast_to(field, self.shape).ravel()
                result[np.ix_(idx, idx)] = project_local(b, self.volume_w.ravel(),
                    np.array([diagonal, diagonal]), backend=backend)
        return result

    def settings(self):
        return {"basis": "axial Omega/parity blocks of complete isotropic HO", "shells": self.shells,
                "lower_shells": self.shells+1, "oscillator_length": self.b,
                "spacing": self.spacing, "radius": self.radius, "angular_points": len(self.mu),
                "positive_omega_blocks": len(self.basis), "upper_dimension": sum(self.upper_counts.values()),
                "full_dimension": sum(h.shape[0] for h in self.kinetic.values()), "overlap_error": self.overlap_error,
                "local_representation": 'moments' if self.moments is not None else 'grid',
                "local_moment_count": len(self.moments.labels) if self.moments is not None else None}


class AxialHartreeFunctional:
    def __init__(self, space, *, multipole_max=12, backend="python", radial_backend=None, radial_cusp_order=2,
                 delta_extension=None):
        if space.parameters.name not in ("DD-ME2", "PKO1", "PKO2", "PKO3", "PKA1"):
            raise ValueError("Axial ordinary Hartree supports DD-ME2, PKO1/2/3 and PKA1")
        if (isinstance(multipole_max, bool) or not isinstance(multipole_max, (int, np.integer))
                or multipole_max < 0 or multipole_max % 2 or multipole_max >= len(space.mu)):
            raise ValueError("Even multipole_max>=0 and <angular_points required")
        if backend not in ("auto", "fortran", "python"):
            raise ValueError("Unsupported axial projection backend")
        if radial_backend not in (None,'auto','python','fortran','dense'):
            raise ValueError('Unsupported radial backend')
        self.space, self.backend = space, "python"
        self.delta_extension = ConstantDeltaExtension() if delta_extension is None else delta_extension
        if not isinstance(self.delta_extension, (ConstantDeltaExtension, ExponentialDeltaExtension)):
            raise TypeError("delta_extension must be a supported immutable delta extension profile")
        self.ells = np.arange(0, multipole_max+1, 2)
        self.harmonics = np.array([np.sqrt((2*l+1)/(4*np.pi))*eval_legendre(l, space.mu) for l in self.ells])
        self.radial_backend = ('dense' if radial_backend == 'dense' else 'python')
        channels = (("sigma", "omega", "rho", "delta", "coulomb") if self.delta_extension.enabled
                    else ("sigma", "omega", "rho", "coulomb"))
        self.greens = {c: RadialGreen(space.r, self.ells,
                       0. if c == "coulomb" else self.delta_extension.mass_mev/HBARC
                       if c == "delta" else getattr(space.parameters, "m_"+c)/HBARC,
                       backend=self.radial_backend, cusp_order=radial_cusp_order) for c in channels}

    def densities(self, normal):
        s = self.space
        expected = {(t, key) for t in (0, 1) for key in s.basis}
        if normal.keys() != expected:
            raise ValueError("Normal density must supply every species/Omega/parity block")
        vector, scalar = np.zeros((2, *s.shape)), np.zeros((2, *s.shape))
        moment_density = np.zeros((2, 2, len(s.moments.labels))) if s.moments is not None else None
        kinetic = 0.
        for (t, key), rho in normal.items():
            b = s.basis[key]
            if (np.iscomplexobj(rho) or rho.shape != s.kinetic[key].shape
                    or not np.all(np.isfinite(rho)) or not np.allclose(rho, rho.T, atol=1e-11, rtol=1e-10)):
                raise ValueError("Invalid axial normal density")
            if s.moments is not None:
                moment_density[t] += s.moments.density(key, rho)
            else:
                for component, (idx, wave) in enumerate(s.compact[key]):
                    if len(idx):
                        den = np.sum((wave @ rho[np.ix_(idx, idx)])*wave, axis=(0, 2)).reshape(s.shape)
                        vector[t] += 2*den
                        scalar[t] += (2 if component == 0 else -2)*den
            kinetic += 2*np.sum(s.kinetic[key]*rho.T)
        if s.moments is not None:
            components = (moment_density @ s.moments.functions.reshape(len(s.moments.labels), -1)).reshape(2, 2, *s.shape)
            vector = 2*components.sum(axis=1)
            scalar = 2*(components[:, 0]-components[:, 1])
        return vector, scalar, float(kinetic)

    def evaluate(self, normal):
        s, par = self.space, self.space.parameters
        density, scalar, kinetic = self.densities(normal)
        rb, rs, r3, rs3 = (density.sum(axis=0), scalar.sum(axis=0), density[0]-density[1],
                            scalar[0]-scalar[1])
        if np.min(rb) < -1e-10:
            raise ValueError("Negative baryon density")
        ratio = np.maximum(rb, 0)/par.rho0
        g, dg = {}, {}
        for c in ("sigma", "omega"):
            a, b, cc, d = (getattr(par, v+"_"+c) for v in ("a", "b", "c", "d"))
            x = ratio+d
            g[c] = getattr(par, "g_"+c)*a*(1+b*x*x)/(1+cc*x*x)
            dg[c] = getattr(par, "g_"+c)*2*a*x*(b-cc)/(par.rho0*(1+cc*x*x)**2)
        g["rho"] = par.g_rho*np.exp(-par.a_rho*ratio)
        dg["rho"] = -par.a_rho*g["rho"]/par.rho0
        if self.delta_extension.enabled:
            g["delta"] = np.vectorize(self.delta_extension.couplings, otypes=[float])(np.maximum(rb, 0.))
            dg["delta"] = np.vectorize(self.delta_extension.derivative, otypes=[float])(np.maximum(rb, 0.))
        g["coulomb"] = np.full(s.shape, np.sqrt(4*np.pi*ALPHA))
        sources = {"sigma": rs, "omega": rb, "rho": r3, "coulomb": density[1]}
        if self.delta_extension.enabled:
            sources["delta"] = rs3
        rearr, fields, direct = np.zeros(s.shape), {}, {}
        for c, source in sources.items():
            multipoles = 2*np.pi*((g[c]*source*s.angular_w) @ self.harmonics.T).T
            radial_field = self.greens[c].apply(multipoles*(s.w*s.r**2))
            field = (-1 if c in ("sigma", "delta") else 1)*HBARC*g[c]*(radial_field.T @ self.harmonics)
            fields[c] = field
            direct[c] = float(.5*np.sum(s.volume_w*field*source))
            if c != "coulomb":
                rearr += dg[c]/g[c]*field*source
        potentials = {}
        for t in (0, 1):
            v = fields["omega"]+(1 if t == 0 else -1)*fields["rho"]+rearr+(fields["coulomb"] if t else 0)
            scalar_field = fields["sigma"] + ((1 if t == 0 else -1)*fields["delta"]
                                                if self.delta_extension.enabled else 0.)
            if s.moments is not None:
                potentials.update({(t, key): mat for key, mat in s.moments.project_many(v+scalar_field, v-scalar_field).items()})
            else:
                for key in s.basis:
                    potentials[t, key] = s.project(key, v+scalar_field, v-scalar_field, backend=self.backend)
        return {"potentials": potentials, "density": density, "scalar_density": scalar,
                "direct_energies": direct, "kinetic_energy": kinetic,
                "energy_no_cm": kinetic+sum(direct.values())-s.mass_number*par.M,
                "rearrangement": rearr, "local_fields": fields}


@dataclass
class AxialHartreeResult:
    nucleus: dict
    mode: str
    converged: bool
    iterations: int
    energy_no_cm: float
    particle_numbers: dict
    rms_radii_fm: dict
    quadrupole_moments_fm2: dict
    beta2: dict
    direct_energies: dict
    diagnostics: dict
    settings: dict
    validation_status: str


def solve_axial_hartree(z=10, n=10, *, shells=6, spacing=.08, radius=18., angular_points=20,
                        multipole_max=12, oscillator_length=None, seed_beta=.3, tolerance=2e-6,
                        max_iterations=400, mixing=.3, backend="python", checkpoint=None, progress=None,
                        parameter_set="DD-ME2", delta_extension=None):
    for value in (z, n, max_iterations):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError("N,Z,max_iterations must be integers")
    if min(z, n) < 2 or z % 2 or n % 2 or max_iterations < 1:
        raise ValueError("Positive even N,Z required")
    if (not all(np.isfinite(v) for v in (seed_beta, tolerance, mixing))
            or abs(seed_beta) > .8 or tolerance <= 0 or not 0 < mixing <= 1):
        raise ValueError("Invalid axial iteration controls")
    start = perf_counter()
    s = AxialHOBasis(n+z, shells=shells, spacing=spacing, radius=radius, angular_points=angular_points,
                    oscillator_length=oscillator_length, parameter_set=parameter_set)
    f = AxialHartreeFunctional(s, multipole_max=multipole_max, backend=backend, delta_extension=delta_extension)
    surface = 1.2*(n+z)**(1/3)*(1+seed_beta*np.sqrt(5/(4*np.pi))*eval_legendre(2, s.mu))
    ws = 1/(1+np.exp((s.r[:, None]-surface[None, :])/.65))
    initial = {key: s.project(key, -60*ws, 700*ws, backend=backend) for key in s.basis}
    fields = {(t, key): mat.copy() for t in (0, 1) for key, mat in initial.items()}
    mixer = SafeguardedAnderson(rates=mixing, scales=100.)
    setup = perf_counter()-start
    history, timings = [], {"diagonalization": 0., "functional": 0.}
    for iteration in range(1, max_iterations+1):
        tick = perf_counter()
        normal, occupied = {}, {}
        for t, count in ((0, n), (1, z)):
            candidates = []
            for key in s.basis:
                h = s.kinetic[key]+fields[t, key]
                energy, vectors = eigh(h, check_finite=False)
                normal[t, key] = np.zeros_like(h)
                for i in np.flatnonzero(energy > 0):
                    candidates.append((float(energy[i]), key, vectors[:, i]))
            candidates.sort(key=lambda row: row[0])
            if count//2 > len(candidates):
                raise ValueError("N/Z exceeds basis capacity")
            occupied[t] = candidates[:count//2]
            for energy, key, v in occupied[t]:
                normal[t, key] += np.outer(v, v)
        timings["diagonalization"] += perf_counter()-tick
        tick = perf_counter()
        fresh = f.evaluate(normal)
        timings["functional"] += perf_counter()-tick
        residual = max(float(np.max(np.abs(fresh["potentials"][key]-value))) for key, value in fields.items())
        row = {"iteration": iteration, "energy_no_cm": fresh["energy_no_cm"], "field_residual_mev": residual}
        history.append(row)
        if progress:
            progress(row)
        if residual < tolerance:
            break
        fields = mixer.update(fields, fresh["potentials"], iteration)
    else:
        raise RuntimeError(f"Axial Hartree not converged: {residual:g} MeV after {max_iterations} iterations")
    densities = np.array([fresh["density"][0], fresh["density"][1], fresh["density"].sum(axis=0)])
    counts = np.sum(s.volume_w*densities, axis=(1, 2))
    r2 = np.sum(s.volume_w*densities*s.r[:, None]**2, axis=(1, 2))/counts
    quad = np.sum(s.volume_w*densities*s.r[:, None]**2*(3*s.mu**2-1), axis=(1, 2))
    beta = np.sqrt(5*np.pi)*quad/(3*counts*(1.2*(n+z)**(1/3))**2)
    commutator = max(float(np.max(np.abs((s.kinetic[key]+fresh["potentials"][t, key]) @ rho
                         -rho @ (s.kinetic[key]+fresh["potentials"][t, key])))) for (t, key), rho in normal.items())
    idempotency = max(float(np.max(np.abs(rho @ rho-rho))) for rho in normal.values())
    if checkpoint:
        path = Path(checkpoint)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"r": s.r, "w": s.w, "mu": s.mu, "angular_w": s.angular_w, "density": fresh["density"]}
        for (t, (m, p)), rho in normal.items():
            payload[f"rho_{t}_{m}_{p}"] = rho
        np.savez_compressed(path, **payload)
    labels = ("n", "p", "total")
    result = AxialHartreeResult({"N": n, "Z": z, "A": n+z}, "axial_rh", True, iteration,
        fresh["energy_no_cm"], dict(zip(labels, counts.tolist())), dict(zip(labels, np.sqrt(r2).tolist())),
        dict(zip(labels, quad.tolist())), dict(zip(labels, beta.tolist())), fresh["direct_energies"],
        {"field_residual_mev": residual, "fresh_commutator_mev": commutator, "idempotency_error": idempotency},
        s.settings() | {"parameter_set": parameter_set, "multipole_max": multipole_max, "seed_beta": seed_beta,
                       "pairing": "off", "fock": "off", "backend": f.backend, "tolerance": tolerance,
                       "delta_extension": f.delta_extension.settings(),
                       "timings_seconds": timings | {"setup": setup, "total": perf_counter()-start}},
        "Experimental axial Hartree branch; pp and Fock not implemented; CM excluded; see axial_branch_validation.md")
    return result, history
