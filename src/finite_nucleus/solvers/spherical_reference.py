"""Spherical, closed-shell PKO2 DDRHF prototype in a Dirac oscillator basis.

Original implementation. No DIRHB source is incorporated. Static sigma,
omega, rho-vector and photon direct/Fock terms; local density dependence
and direct/Fock rearrangement. No pion, rho tensor, pairing or deformation.
Finite-basis results must be assessed with radial/basis convergence scans.
"""

from dataclasses import asdict
from functools import lru_cache
import numpy as np
from scipy.linalg import eigh

from finite_nucleus.constants import ALPHA, HBARC
from finite_nucleus.interactions.parameters import get_parameters
from finite_nucleus.basis.spherical_angular import angular_coefficients, orbital_l

from finite_nucleus.basis.radial import ho_radial
from finite_nucleus.numerics.radial import radial_propagator
from .results import SphericalResult
def solve_spherical(z=8, n=8, *, mode="rhf", shells=8, kappa_max=3,
                    spacing=0.12, radius=14.4, oscillator_length=None,
                    mixing=0.25, tolerance=2e-6, max_iterations=250,
                    progress=None, check_variation=False, checkpoint=None):
    """Solve PKO2 closed-shell spherical nuclei (Z,N in 2,8,20).

    Energy includes rest-mass subtraction. Report both no-CM energy and
    a clearly labeled oscillator CM estimate, never conflate that estimate
    with the microscopic CM correction used in Long's published fit.
    """
    if any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in (z, n, shells, kappa_max, max_iterations)):
        raise ValueError("Particle numbers, shell cutoffs and iteration limit must be integers")
    if z not in (2, 8, 20) or n not in (2, 8, 20):
        raise ValueError("This prototype supports closed particle counts 2, 8, 20 only")
    if mode not in ("rh", "rhf") or shells < 2 or kappa_max < 2:
        raise ValueError("mode rh/rhf, shells>=2 and kappa_max>=2 required")
    if max(z, n) == 20 and kappa_max < 3:
        raise ValueError("Particle count 20 requires kappa_max>=3 to include 1d5/2")
    if (not all(np.isfinite(v) for v in (spacing, radius, mixing, tolerance))
            or not 0 < spacing < 0.5 or radius < 8 or not 0 < mixing <= 1 or tolerance <= 0):
        raise ValueError("Invalid radial/iteration settings")
    if max_iterations < 1:
        raise ValueError("max_iterations must be positive")
    par = get_parameters("PKO2")
    a = z+n
    b = oscillator_length or np.sqrt(HBARC**2/(par.M*41*a**(-1/3)))
    if not np.isfinite(b) or b <= 0:
        raise ValueError("oscillator_length must be finite and positive")
    nr = int(round(radius/spacing))
    h = radius/nr
    r = np.arange(1, nr+1)*h
    w = np.full(nr, h)
    w[-1] *= 0.5
    channels = ("sigma", "omega", "rho", "coulomb")
    masses = {c: getattr(par, "m_"+c)/HBARC for c in channels[:-1]}
    masses["coulomb"] = 0.0
    bases, basis_derivatives, basis_p2, kinetic = {}, {}, {}, {}
    for k in range(-kappa_max, kappa_max+1):
        if k == 0:
            continue
        l, lb = orbital_l(k), orbital_l(-k)
        nu, nl = (shells-l)//2+1, (shells+1-lb)//2+1
        if min(nu, nl) <= 0:
            continue
        u = np.array([ho_radial(i, l, r, b)[0] for i in range(nu)]).T
        low = np.array([ho_radial(i, lb, r, b)[0] for i in range(nl)]).T
        du = np.array([ho_radial(i, l, r, b)[1] for i in range(nu)]).T
        dl = np.array([ho_radial(i, lb, r, b)[1] for i in range(nl)]).T
        # <lower | (d/dr+kappa/r) | upper>; its transpose guarantees Hermiticity.
        cross = HBARC*low.T @ (w[:, None]*(du+k/r[:, None]*u))
        dim = nu+nl
        t = np.zeros((dim, dim))
        t[:nu, :nu] = par.M*np.eye(nu)
        t[nu:, nu:] = -par.M*np.eye(nl)
        t[nu:, :nu], t[:nu, nu:] = cross, cross.T
        basis = np.zeros((2, nr, dim))
        basis[0, :, :nu], basis[1, :, nu:] = u, low
        basis_d = np.zeros_like(basis)
        basis_d[0, :, :nu], basis_d[1, :, nu:] = du, dl
        p2_basis = np.zeros_like(basis)
        p2_basis[0, :, :nu] = u*((4*np.arange(nu)+2*l+3)[None, :]/b**2-r[:, None]**2/b**4)
        p2_basis[1, :, nu:] = low*((4*np.arange(nl)+2*lb+3)[None, :]/b**2-r[:, None]**2/b**4)
        # The finite-box oscillator basis must remain orthonormal.
        overlap = np.einsum("sri,r,srj->ij", basis, w, basis)
        if np.max(np.abs(overlap-np.eye(dim))) > 2e-6:
            raise ValueError("Oscillator basis not normalized in the box; increase radius/refine spacing")
        bases[k], kinetic[k] = basis, t
        basis_derivatives[k] = basis_d
        basis_p2[k] = p2_basis

    @lru_cache(maxsize=None)
    def propagator(channel, l):
        return radial_propagator(r, l, masses[channel])

    # Sparse angular coefficient lists avoid repeated zero component work.
    angular = {}
    if mode == "rhf":
        for ka in bases:
            for kc in bases:
                for vertex in ("sigma", "omega"):
                    coeff = angular_coefficients(ka, kc, vertex)
                    if np.max(np.abs(coeff.imag)) > 1e-10:
                        raise RuntimeError("Unexpected imaginary spherical angular coefficient")
                    angular[ka, kc, vertex] = [(tuple(index), float(coeff[tuple(index)].real))
                                              for index in np.argwhere(np.abs(coeff) > 1e-11)]

    def diagonalize(potentials):
        occupied = []
        for species, count in ((0, n), (1, z)):
            candidates = []
            for k, basis in bases.items():
                eig, vec = eigh(kinetic[k]+potentials[species, k])
                for idx in np.flatnonzero(eig > 0):
                    candidates.append((eig[idx], k, vec[:, idx]))
            candidates.sort(key=lambda item: item[0])
            remaining = count
            for eigenvalue, k, vector in candidates:
                deg = 2*abs(k)
                if remaining < deg:
                    raise RuntimeError("Level crossing would require open-shell filling; unsupported")
                radial = np.einsum("sri,i->sr", bases[k], vector)
                radial_derivative = np.einsum("sri,i->sr", basis_derivatives[k], vector)
                radial_p2 = np.einsum("sri,i->sr", basis_p2[k], vector)
                occupied.append({"species": species, "kappa": k, "degeneracy": deg,
                                 "energy": eigenvalue, "vector": vector, "radial": radial,
                                 "radial_derivative": radial_derivative, "radial_p2": radial_p2})
                remaining -= deg
                if remaining == 0:
                    break
            if remaining:
                raise RuntimeError("Insufficient positive-energy basis states")
        return occupied

    def build_fields(occupied):
        density = np.zeros((2, nr))
        scalar = np.zeros_like(density)
        for orbit in occupied:
            gg, ff = orbit["radial"]**2
            factor = orbit["degeneracy"]/(4*np.pi*r*r)
            density[orbit["species"]] += factor*(gg+ff)
            scalar[orbit["species"]] += factor*(gg-ff)
        rb, rs, r3 = density.sum(axis=0), scalar.sum(axis=0), density[0]-density[1]
        gv = [par.couplings(float(rho)) for rho in rb]
        gd = [par.derivatives(float(rho)) for rho in rb]
        g = {c: np.array([values[c] for values in gv]) for c in channels[:-1]}
        dg = {c: np.array([values[c] for values in gd]) for c in channels[:-1]}
        g["coulomb"] = np.full(nr, np.sqrt(4*np.pi*ALPHA))
        sources = {"sigma": rs, "omega": rb, "rho": r3, "coulomb": density[1]}
        local = {}
        direct_energy = {}
        rearr = np.zeros(nr)
        for c in channels:
            sign = -1 if c == "sigma" else 1
            local[c] = sign*HBARC*g[c]*(propagator(c, 0) @ (w*r*r*g[c]*sources[c]))
            direct_energy[c] = float(0.5*4*np.pi*(w*r*r) @ (local[c]*sources[c]))
            if c != "coulomb":
                rearr += dg[c]/g[c]*local[c]*sources[c]

        exchange_matrix = {(t, k, c): np.zeros_like(kinetic[k])
                           for t in (0, 1) for k in bases for c in channels}
        exchange_energy = {c: 0.0 for c in channels}
        # Only occupied target blocks contribute to local Fock rearrangement.
        target_orbits = {(t, k): [o for o in occupied if o["species"] == t and o["kappa"] == k]
                         for t in (0, 1) for k in bases}
        if mode == "rhf":
            for t in (0, 1):
                for ka, basis in bases.items():
                    for c in channels:
                        vertex = "sigma" if c == "sigma" else "omega"
                        if c == "coulomb" and t == 0:
                            continue
                        # Four reduced-radial blocks, K(sa,sb,r,r').
                        kernel = np.zeros((2, 2, nr, nr))
                        for orbit in occupied:
                            tc, kc, radial = orbit["species"], orbit["kappa"], orbit["radial"]
                            if c in ("sigma", "omega"):
                                iso = float(t == tc)
                            elif c == "rho":
                                iso = 1.0 if t == tc else 2.0
                            else:
                                iso = float(t == tc == 1)
                            if not iso:
                                continue
                            for (l, sa, sc, sb, sd), coefficient in angular[ka, kc, vertex]:
                                kernel[sa, sb] += (iso*coefficient*propagator(c, l)
                                                   *radial[sc, :, None]*radial[sd, None, :])
                        sign = 1 if c == "sigma" else -1
                        kernel *= sign*HBARC*g[c][None, None, :, None]*g[c][None, None, None, :]
                        action_basis = np.einsum("abrs,s,bsi->ari", kernel, w, basis, optimize=True)
                        matrix = np.einsum("ari,r,arj->ij", basis, w, action_basis, optimize=True)
                        if np.max(np.abs(matrix-matrix.T)) > 1e-7:
                            raise RuntimeError("Non-Hermitian Fock matrix")
                        exchange_matrix[t, ka, c] = (matrix+matrix.T)/2
                        for orbit in target_orbits[t, ka]:
                            vector = orbit["vector"]
                            action = np.einsum("ari,i->ar", action_basis, vector)
                            expectation_r = orbit["degeneracy"]*np.sum(orbit["radial"]*action, axis=0)
                            exchange_energy[c] += float(0.5*w @ expectation_r)
                            if c != "coulomb":
                                rearr += dg[c]/g[c]*expectation_r/(4*np.pi*r*r)

        potentials = {}
        for t in (0, 1):
            vector_local = local["omega"]+(1 if t == 0 else -1)*local["rho"]+rearr
            if t == 1:
                vector_local = vector_local+local["coulomb"]
            for k, basis in bases.items():
                diagonal = np.array([vector_local+local["sigma"], vector_local-local["sigma"]])
                potential = np.einsum("sri,r,sr,srj->ij", basis, w, diagonal, basis, optimize=True)
                potential += sum(exchange_matrix[t, k, c] for c in channels)
                potentials[t, k] = potential
        return potentials, density, direct_energy, exchange_energy

    # Woods-Saxon initial local fields; iterations operate on actual matrix residuals.
    ws = 1/(1+np.exp((r-1.2*a**(1/3))/0.65))
    potentials = {}
    for t in (0, 1):
        for k, basis in bases.items():
            diagonal = np.array([-60*ws, 700*ws])
            potentials[t, k] = np.einsum("sri,r,sr,srj->ij", basis, w, diagonal, basis, optimize=True)
    history = []
    for iteration in range(1, max_iterations+1):
        occupied = diagonalize(potentials)
        fresh, density, de, ee = build_fields(occupied)
        residual = max(float(np.max(np.abs(fresh[key]-potentials[key]))) for key in potentials)
        kinetic_energy = sum(o["degeneracy"]*float(o["vector"] @ kinetic[o["kappa"]] @ o["vector"])
                             for o in occupied)
        energy = kinetic_energy+sum(de.values())+sum(ee.values())-a*par.M
        history.append({"iteration": iteration, "energy_no_cm": energy, "residual_mev": residual})
        if progress:
            progress(history[-1])
        if residual < tolerance:
            break
        for key in potentials:
            potentials[key] += mixing*(fresh[key]-potentials[key])
    else:
        raise RuntimeError(f"Spherical DDRHF did not converge: residual {residual:g} MeV")

    numbers = 4*np.pi*np.sum(w*r*r*density, axis=1)
    if checkpoint is not None:
        from pathlib import Path
        checkpoint = Path(checkpoint)
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(checkpoint, r=r, w=w,
                            species=[o["species"] for o in occupied],
                            kappa=[o["kappa"] for o in occupied],
                            degeneracy=[o["degeneracy"] for o in occupied],
                            radial=[o["radial"] for o in occupied],
                            radial_derivative=[o["radial_derivative"] for o in occupied],
                            radial_p2=[o["radial_p2"] for o in occupied])
    rms = np.sqrt(4*np.pi*np.sum(w*r**4*density, axis=1)/numbers)
    cm = -0.75*41*a**(-1/3)
    from finite_nucleus.observables.spherical_cm import center_of_mass
    microscopic_cm = center_of_mass(occupied, r, w, par.M, a, z)
    intrinsic_rn = float(np.sqrt(rms[0]**2+microscopic_cm["neutron_r2_correction"]))
    intrinsic_rp = float(np.sqrt(rms[1]**2+microscopic_cm["proton_r2_correction"]))
    variation = None
    if check_variation:
        # Probe a nonstationary normalized orbital rotation. The numerical
        # derivative uses energy alone; the analytic side uses h including
        # rearrangement. Orthogonality to other occupied orbitals is preserved.
        target = occupied[0]
        k, t = target["kappa"], target["species"]
        direction = np.cos(np.arange(target["vector"].size)+0.37)
        for orbit in occupied:
            if orbit["kappa"] == k and orbit["species"] == t:
                direction -= (direction @ orbit["vector"])*orbit["vector"]
        direction /= np.linalg.norm(direction)

        def rotated(angle):
            orbit = dict(target)
            vector = np.cos(angle)*target["vector"]+np.sin(angle)*direction
            orbit["vector"] = vector
            orbit["radial"] = np.einsum("sri,i->sr", bases[k], vector)
            orbit["radial_derivative"] = np.einsum("sri,i->sr", basis_derivatives[k], vector)
            orbit["radial_p2"] = np.einsum("sri,i->sr", basis_p2[k], vector)
            return [orbit]+occupied[1:]

        def functional(orbits):
            ff, _, dd, xx = build_fields(orbits)
            ek = sum(o["degeneracy"]*float(o["vector"] @ kinetic[o["kappa"]] @ o["vector"]) for o in orbits)
            return ek+sum(dd.values())+sum(xx.values())-a*par.M, ff

        angle, step = 0.037, 1e-5
        probe = rotated(angle)
        _, probe_fields = functional(probe)
        tangent = -np.sin(angle)*target["vector"]+np.cos(angle)*direction
        predicted = 2*target["degeneracy"]*float(tangent @ (kinetic[k]+probe_fields[t, k]) @ probe[0]["vector"])
        numerical = (functional(rotated(angle+step))[0]-functional(rotated(angle-step))[0])/(2*step)
        variation = {"analytic_derivative_mev": predicted, "numerical_derivative_mev": numerical,
                     "error_mev": predicted-numerical, "passed": abs(predicted-numerical) < 2e-5}
    result = SphericalResult(
        {"Z": z, "N": n, "A": a}, "PKO2", mode, True, iteration, residual,
        energy, cm, energy+cm, microscopic_cm["energy_cm_mev"], energy+microscopic_cm["energy_cm_mev"],
        energy+microscopic_cm["energy_cm_long2006_componentwise_mev"],
        float(rms[0]), float(rms[1]), float(np.sqrt(rms[1]**2+0.64)),
        float(np.sqrt(intrinsic_rp**2+0.64)), intrinsic_rn, intrinsic_rp, microscopic_cm,
        {"n": float(numbers[0]), "p": float(numbers[1])}, de, ee,
        [{"species": "n" if o["species"] == 0 else "p", "kappa": o["kappa"],
          "degeneracy": o["degeneracy"], "energy_minus_mass": float(o["energy"]-par.M)} for o in occupied],
        {"shells": shells, "kappa_max": kappa_max, "spacing": h, "radius": radius,
         "oscillator_length": b, "mixing": mixing, "tolerance": tolerance,
         "radial_cusp_correction": True},
        "PKO2 closed-shell prototype with microscopic PAV CM; benchmark separately with convergence scans", variation)
    profiles = {"r_fm": r, "rho_n_fm3": density[0], "rho_p_fm3": density[1]}
    return result, profiles, history
