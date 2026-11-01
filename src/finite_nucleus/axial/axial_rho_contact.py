"""Isolated axial rho-T zero-range counterterm, including Hartree and Fock.

This is a validation operator, NOT a complete rho-T/VT or PKA1 functional.
The bare differentiated propagator must retain its distribution before this
counterterm is added once. VT has no such counterterm. Units/conventions are
documented in docs/derivative_channels_theory.md (Wang 2020, Eq. A2b).
All four Dirac components, both Kramers partners and both species are kept.
No occupation cutoff or upper-component approximation is made.
"""
from time import perf_counter
import numpy as np
from finite_nucleus.constants import HBARC


def contact_vertices():
    """(weight, P^dagger Gamma P), P=diag(1,1,i,i) for stored real waves.

    Sum weights Gamma x Gamma = 2 betaSigma.betaSigma - iGamma.iGamma.
    The lower i phase is essential for the electric tensor's GF coherences.
    """
    zero = np.zeros((2, 2), complex)
    result = []
    for sigma in (np.array([[0, 1], [1, 0]]),
                  np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])):
        result.append((2., np.block([[sigma, zero], [zero, -sigma]])))
        result.append((-1., np.block([[zero, -sigma], [-sigma, zero]])))
    return tuple(result)


class AxialRhoTensorContact:
    def __init__(self, space, *, vertex_scale=1., fock_scale=1.):
        for value in (vertex_scale, fock_scale):
            if isinstance(value, (bool, np.bool_)) or not np.isfinite(value) or value < 0:
                raise ValueError('Require finite nonnegative vertex and Fock scales')
        self.space, self.scale, self.fock_scale = space, float(vertex_scale), float(fock_scale)
        self.vertices = contact_vertices()
        self.waves = {}
        for key, values in space.basis.items():
            positive = values.transpose(1, 0, 2)
            negative = positive[:, [1, 0, 3, 2]].copy()
            negative[:, [0, 3]] *= -1
            self.waves[key] = (positive, negative)

    def local_dirac_density(self, normal):
        """Density at phi=0 in the real-amplitude Dirac convention."""
        s = self.space
        expected = {(t, k) for t in (0, 1) for k in s.basis}
        if normal.keys() != expected:
            raise ValueError('Require all species/Omega/parity density blocks')
        points = s.volume_w.size
        local_density = np.zeros((2, points, 4, 4))
        for (t, key), rho in normal.items():
            if (np.iscomplexobj(rho) or rho.shape != s.kinetic[key].shape
                    or not np.all(np.isfinite(rho))
                    or not np.allclose(rho, rho.T, atol=1e-11, rtol=1e-10)):
                raise ValueError('Require finite real symmetric normal matrices')
            eig = np.linalg.eigvalsh(rho)
            if eig[0] < -1e-9 or eig[-1] > 1+1e-9:
                raise ValueError('Unphysical normal occupations')
            for wave in self.waves[key]:
                local_density[t] += (wave@rho)@wave.transpose(0, 2, 1)
        return local_density

    def evaluate(self, normal):
        tick = perf_counter()
        s, par = self.space, self.space.parameters
        local_density = self.local_dirac_density(normal)
        density = np.trace(local_density, axis1=-2, axis2=-1)
        if density.min() < -1e-12:
            raise ValueError('Negative local particle density')
        c = self.scale*HBARC/(2*par.M)*par.f_rho*np.exp(
            -par.a_rho_tensor*np.maximum(density.sum(axis=0), 0.)/par.rho0)
        strength = HBARC*c*c/3
        local_fields = {part: np.zeros_like(local_density, dtype=complex)
                        for part in ('direct', 'exchange')}
        isovector = local_density[0]-local_density[1]
        for weight, gamma in self.vertices:
            moment = np.einsum('pij,ji->p', isovector, gamma)
            for t, tau in ((0, 1.), (1, -1.)):
                local_fields['direct'][t] += (tau*weight*strength*moment)[:, None, None]*gamma
                source = local_density[t]+2*local_density[1-t]
                local_fields['exchange'][t] -= (
                    self.fock_scale*weight*strength[:, None, None]*(gamma@source@gamma))
        local_energy = {part: .5*np.einsum('tpij,tpji->p', local_density, field).real
                        for part, field in local_fields.items()}
        energy = {part: float(s.volume_w.ravel()@value) for part, value in local_energy.items()}
        rearr = -2*par.a_rho_tensor/par.rho0*sum(local_energy.values())
        matrices = {part: {} for part in local_fields}
        imaginary, hermitian = 0., 0.
        for part, field in local_fields.items():
            for t, key in normal:
                wave = self.waves[key][0]
                mat = np.einsum('pia,pij,pjb,p->ab', wave, field[t], wave,
                                s.volume_w.ravel(), optimize=True)
                imaginary = max(imaginary, float(np.max(np.abs(mat.imag))))
                hermitian = max(hermitian, float(np.max(np.abs(mat-mat.conj().T))))
                matrices[part][t, key] = .5*(mat.real+mat.real.T)
        closure = max(abs(energy[part]-sum(float(np.sum(normal[k]*mat))
                          for k, mat in fields.items())) for part, fields in matrices.items())
        if max(imaginary, hermitian, closure) > 2e-8:
            raise RuntimeError('Contact reality, Hermiticity or trace/local closure failed')
        rearr = rearr.reshape(s.shape)
        potentials = {key: matrices['direct'][key]+matrices['exchange'][key]
                      +s.project(key[1], rearr, rearr, backend='python') for key in normal}
        return dict(energy_mev=sum(energy.values()), direct_mev=energy['direct'],
                    exchange_mev=energy['exchange'], potentials=potentials,
                    matrices=matrices, rearrangement=rearr,
                    local_energy={k: v.reshape(s.shape) for k, v in local_energy.items()},
                    density=density.reshape(2, *s.shape),
                    diagnostics=dict(imaginary_error=imaginary, hermitian_error=hermitian,
                                     local_energy_error=closure, evaluate_seconds=perf_counter()-tick,
                                     scope='rho-T contact only; no finite range or VT; not SCF'))
