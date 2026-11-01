"""Reusable Dirac oscillator basis for RHF and RHFB."""

import numpy as np
from scipy.linalg import eigh

from finite_nucleus.constants import HBARC
from finite_nucleus.interactions.parameters import get_parameters
from .radial import ho_radial
from finite_nucleus.numerics.radial import radial_propagator
from .spherical_angular import orbital_l


class DiracOscillatorBasis:
    def __init__(self, mass_number, *, shells=8, kappa_max=3, spacing=.12,
                 radius=14.4, oscillator_length=None, parameter_set="PKO2"):
        if any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in (mass_number, shells, kappa_max)):
            raise ValueError("A and basis cutoffs must be integers")
        if mass_number < 2 or shells < 2 or kappa_max < 1:
            raise ValueError("A>=2, shells>=2, kappa_max>=1 are required")
        if not np.isfinite(spacing) or not 0 < spacing < .5 or not np.isfinite(radius) or radius < 8:
            raise ValueError("Require 0<spacing<0.5 fm and radius>=8 fm")
        self.parameters = get_parameters(parameter_set)
        self.mass_number, self.shells, self.kappa_max = mass_number, shells, kappa_max
        self.b = (np.sqrt(HBARC**2/(self.parameters.M*41*mass_number**(-1/3)))
                  if oscillator_length is None else float(oscillator_length))
        if not np.isfinite(self.b) or self.b <= 0:
            raise ValueError("Oscillator length must be finite and positive")
        nr = int(round(radius/spacing))
        self.spacing, self.radius = radius/nr, radius
        self.r = np.arange(1, nr+1)*self.spacing
        self.w = np.full(nr, self.spacing)
        self.w[-1] *= .5
        self.basis, self.derivative, self.p2, self.kinetic = {}, {}, {}, {}
        r, w, b = self.r, self.w, self.b
        for k in range(-kappa_max, kappa_max+1):
            if not k:
                continue
            lu, ll = orbital_l(k), orbital_l(-k)
            nu, nl = (shells-lu)//2+1, (shells+1-ll)//2+1
            if min(nu, nl) <= 0:
                continue
            up = np.array([ho_radial(i, lu, r, b)[0] for i in range(nu)]).T
            low = np.array([ho_radial(i, ll, r, b)[0] for i in range(nl)]).T
            dup = np.array([ho_radial(i, lu, r, b)[1] for i in range(nu)]).T
            dlow = np.array([ho_radial(i, ll, r, b)[1] for i in range(nl)]).T
            dim = nu+nl
            basis = np.zeros((2, nr, dim))
            derivative, p2 = np.zeros_like(basis), np.zeros_like(basis)
            basis[0, :, :nu], basis[1, :, nu:] = up, low
            derivative[0, :, :nu], derivative[1, :, nu:] = dup, dlow
            p2[0, :, :nu] = up*((4*np.arange(nu)+2*lu+3)[None, :]/b**2-r[:, None]**2/b**4)
            p2[1, :, nu:] = low*((4*np.arange(nl)+2*ll+3)[None, :]/b**2-r[:, None]**2/b**4)
            cross = HBARC*low.T @ (w[:, None]*(dup+k/r[:, None]*up))
            kinetic = np.diag(np.r_[np.full(nu, self.parameters.M), np.full(nl, -self.parameters.M)])
            kinetic[nu:, :nu], kinetic[:nu, nu:] = cross, cross.T
            flat = basis.reshape(2*nr, dim)
            overlap = flat.T @ (np.tile(w, 2)[:, None]*flat)
            if np.max(np.abs(overlap-np.eye(dim))) > 2e-6:
                raise ValueError("Basis is not normalized; enlarge the box/refine the grid")
            self.basis[k], self.derivative[k], self.p2[k], self.kinetic[k] = basis, derivative, p2, kinetic
        self.kappas = tuple(self.basis)

    def initial_potentials(self):
        ws = 1/(1+np.exp((self.r-1.2*self.mass_number**(1/3))/.65))
        diagonal = np.array([-60*ws, 700*ws])
        return {(t, k): self.project_local(k, diagonal) for t in (0, 1) for k in self.kappas}

    def project_local(self, k, diagonal):
        b = self.basis[k]
        flat = b.reshape(-1, b.shape[-1])
        return flat.T @ ((diagonal*self.w).reshape(-1, 1)*flat)

    def normal_from_orbits(self, occupied):
        result = {(t, k): np.zeros_like(self.kinetic[k]) for t in (0, 1) for k in self.kappas}
        for orbit in occupied:
            v = orbit["vector"]
            result[orbit["species"], orbit["kappa"]] += orbit.get("occupation", 1.0)*np.outer(v, v)
        return result

    def orbital(self, t, k, vector, *, occupation=1.0, energy=None):
        result = {"species": t, "kappa": k, "degeneracy": 2*abs(k),
                  "vector": vector, "occupation": occupation,
                  "radial": self.basis[k] @ vector,
                  "radial_derivative": self.derivative[k] @ vector,
                  "radial_p2": self.p2[k] @ vector}
        if energy is not None:
            result["energy"] = energy
        return result

    def fill_hartree_fock(self, potentials, neutron_number, proton_number, *, fractional=False):
        occupied = []
        for t, count in ((0, neutron_number), (1, proton_number)):
            candidates = []
            for k in self.kappas:
                ev, vectors = eigh(self.kinetic[k]+potentials[t, k], check_finite=False)
                candidates += [(float(ev[i]), k, vectors[:, i]) for i in np.flatnonzero(ev > 0)]
            candidates.sort(key=lambda item: item[0])
            left = count
            for energy, k, vector in candidates:
                deg = 2*abs(k)
                if left < deg and not fractional:
                    raise RuntimeError("Open-shell occupation requires RHFB or explicit equal filling")
                occ = min(1., left/deg)
                occupied.append(self.orbital(t, k, vector, occupation=occ, energy=energy))
                left -= deg*occ
                if left < 1e-12:
                    break
            if left > 1e-10:
                raise ValueError("Particle count exceeds available basis")
        return occupied

    def settings(self):
        return {"parameter_set":self.parameters.name,"shells": self.shells, "kappa_max": self.kappa_max, "spacing": self.spacing,
                "radius": self.radius, "oscillator_length": self.b, "radial_cusp_correction": True}
