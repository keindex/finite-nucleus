"""Axial finite-range rho-T/VT Fock in a Cartesian weak-multipole reference.

All Dirac components and Kramers partners are retained. Scalar T sources are
div(cT*t), spatial T sources curl(cT*m), with a time-minus-space metric and
the Fock minus sign. This module excludes VV and the contact counterterm.
Both mixed endpoints are computed explicitly; no extra factor two is used.
Dense radial kernels deliberately provide a small-space validation backend.
"""
from time import perf_counter
import numpy as np
from scipy.linalg import eigh
from .axial_rho_contact import AxialRhoTensorContact, contact_vertices
from finite_nucleus.numerics.derivative_radial import yukawa_derivatives
from finite_nucleus.basis.spherical_angular import _scipy_harmonic
from finite_nucleus.constants import HBARC


def vector_vertices():
    """P^dagger (1,alpha) P, P=diag(1,1,i,i)."""
    zero = np.zeros((2, 2), complex)
    result = [np.eye(4)]
    for sigma in (np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])):
        result.append(np.block([[zero, 1j*sigma], [-1j*sigma, zero]]))
    return np.array(result)


class AxialRhoTensorFock:
    def __init__(self, space, *, vertex_scale=1., multipole_max=8, orbital_batch=4,
                 occupation_cutoff=0., cusp_correction=True, build_dense_kernels=True):
        if space.shells not in (2, 3, 4, 5, 6, 7): raise ValueError('Reference rho Fock supports NF2 through NF7')
        if (isinstance(multipole_max, (bool, np.bool_)) or not isinstance(multipole_max, (int, np.integer))
                or not 0 <= multipole_max < len(space.mu)):
            raise ValueError('Require integer multipole_max below angular_points')
        if (isinstance(orbital_batch, (bool, np.bool_)) or not isinstance(orbital_batch, (int, np.integer))
                or orbital_batch < 1): raise ValueError('Require a positive integer orbital batch')
        if isinstance(occupation_cutoff, (bool, np.bool_)) or not np.isfinite(occupation_cutoff) or occupation_cutoff < 0:
            raise ValueError('Require finite nonnegative occupation cutoff')
        if not isinstance(build_dense_kernels, (bool, np.bool_)):
            raise ValueError('build_dense_kernels must be boolean')
        self.contact = AxialRhoTensorContact(space, vertex_scale=vertex_scale)
        self.space, self.scale = space, float(vertex_scale)
        self.lmax, self.batch, self.cutoff = int(multipole_max), int(orbital_batch), float(occupation_cutoff)
        self.dense_radial_bytes = 5*(self.lmax+1)*len(space.r)**2*8
        if build_dense_kernels and self.dense_radial_bytes > 300*1024**2:
            raise ValueError('Reference radial kernels exceed 300 MiB')
        self.kernels = ([yukawa_derivatives(space.r, space.w, ell, space.parameters.m_rho/HBARC,
                                           cusp_correction=cusp_correction) for ell in range(self.lmax+1)]
                        if build_dense_kernels else [])
        self.v = vector_vertices()
        self.electric = np.array([g for weight, g in contact_vertices() if weight == -1.])
        self.magnetic = np.array([g for weight, g in contact_vertices() if weight == 2.])
        self.angular = {}

    def _plan(self, m, parity):
        """Analytic phi integration of rotated Cartesian currents.

        A_delta = integral Rz(phi) exp(-i delta phi) dphi/(2pi).
        Curl weak moments are -grad(Y*) cross M. Project each Cartesian
        output on its scalar harmonic M=m+delta, so its propagator is K_L,
        not the total-J kernel of a vector spherical harmonic.
        """
        key = m, parity
        if key in self.angular: return self.angular[key]
        s = self.space; mu = s.mu; sine = np.sqrt(1-mu*mu); theta = np.arccos(mu)
        n = np.stack((sine, np.zeros_like(mu), mu), axis=-1)
        et = np.stack((mu, np.zeros_like(mu), -sine), axis=-1)
        ep = np.stack((np.zeros_like(mu), np.ones_like(mu), np.zeros_like(mu)), axis=-1)
        rotations = {0: np.diag([0., 0., 1.]).astype(complex)}
        rotations[1] = np.array([[1, 1j, 0], [-1j, 1, 0], [0, 0, 0]])/2
        rotations[-1] = rotations[1].conj()
        plans = []
        for kind in ('electric', 'magnetic'):
            for delta in ((0,) if kind == 'electric' else (-1, 0, 1)):
                order = m+delta
                for ell in range(abs(order), self.lmax+1):
                    if (-1)**ell != (parity if kind == 'electric' else -parity): continue
                    y = _scipy_harmonic(ell, order, theta, np.zeros_like(theta)).real
                    dy = order*mu/sine*y
                    if order < ell:
                        dy += np.sqrt((ell-order)*(ell+order+1))*_scipy_harmonic(ell, order+1, theta, np.zeros_like(theta)).real
                    grad = dy[:, None]*et-1j*order*y[:, None]/sine[:, None]*ep
                    if kind == 'electric':
                        cv = np.zeros((len(mu), 1, 4), complex); cv[:, 0, 0] = y
                        cd, ci = -(y[:, None]*n)[:, None, :], -grad[:, None, :]
                        metric = 1.
                    else:
                        rot = rotations[delta]
                        cv = np.zeros((len(mu), 3, 4), complex); cv[:, :, 1:] = y[:, None, None]*rot
                        cross_n = np.cross(n[:, None, :], np.eye(3)[None]).transpose(0, 2, 1)
                        cross_grad = np.cross(grad[:, None, :], np.eye(3)[None]).transpose(0, 2, 1)
                        cd, ci = -y[:, None, None]*(rot@cross_n), -(rot@cross_grad)
                        metric = -1.
                    plans.append((kind, ell, metric, cv, cd, ci))
        self.angular[key] = plans
        return plans

    def evaluate(self, normal):
        tick = perf_counter(); s, par = self.space, self.space.parameters
        local_density = self.contact.local_dirac_density(normal)
        density = np.trace(local_density, axis1=-2, axis2=-1).reshape(2, *s.shape)
        ratio = np.maximum(density.sum(axis=0), 0.)/par.rho0
        g = par.g_rho*np.exp(-par.a_rho*ratio)
        c = self.scale*HBARC*par.f_rho/(2*par.M)*np.exp(-par.a_rho_tensor*ratio)
        orbitals = []; dropped = 0.
        for (species, key), rho in normal.items():
            occ, coeff = eigh(rho, check_finite=False); keep = np.abs(occ) > self.cutoff
            dropped += 2*float(np.sum(np.abs(occ[~keep])))
            occ, coeff = occ[keep], coeff[:, keep]
            for i in range(0, len(occ), self.batch): orbitals.append((species, key, occ[i:i+self.batch], coeff[:, i:i+self.batch]))
        names = ('tt_electric', 'tt_magnetic', 'vt_left', 'vt_right')
        matrices = {name: {key: np.zeros_like(rho, dtype=complex) for key, rho in normal.items()} for name in names}
        local = {name: np.zeros(s.shape) for name in names}
        r, w = s.r, s.w; nr = len(r)
        for target in s.basis:
            basis = self.contact.waves[target][0]; dim = basis.shape[-1]
            transformed = {name: np.einsum('vij,pja->pvia', vertex, basis)
                           for name, vertex in (('vector', self.v), ('electric', self.electric), ('magnetic', self.magnetic))}
            for source_t, source, occ, coeff in orbitals:
                rho_target = normal[source_t, target]+2*normal[1-source_t, target]
                for partner, source_basis in enumerate(self.contact.waves[source]):
                    sw = source_basis@coeff
                    currents = {name: np.einsum('pio,pvia->poav', sw, value).reshape(*s.shape, len(occ), dim, -1)
                                for name, value in transformed.items()}
                    m = (target[0]-(1 if partner == 0 else -1)*source[0])//2
                    for kind, ell, metric, cv, cd, ci in self._plan(m, target[1]*source[1]):
                        tv = np.einsum('tqv,rtoav->rtoqa', cv, currents['vector'], optimize=True)
                        td = np.einsum('tqv,rtoav->rtoqa', cd, currents[kind], optimize=True)
                        ti = np.einsum('tqv,rtoav->rtoqa', ci, currents[kind], optimize=True)
                        fv = 2*np.pi*r[:, None, None, None]**2*np.einsum('t,rt,rtoqa->roqa', s.angular_w, g, tv, optimize=True)
                        fd = 2*np.pi*r[:, None, None, None]**2*np.einsum('t,rt,rtoqa->roqa', s.angular_w, c, td, optimize=True)
                        fi = 2*np.pi*r[:, None, None, None]*np.einsum('t,rt,rtoqa->roqa', s.angular_w, c, ti, optimize=True)
                        k = self.kernels[ell]
                        def action(label, moment):
                            return (k[label]@(w[:, None]*moment.reshape(nr, -1))).reshape(moment.shape)
                        pd, pi = action('mixed', fd)+action('left', fi), action('right', fd)+action('value', fi)
                        dv, pv = action('left', fv), action('value', fv)
                        factor = -HBARC*metric
                        def contract(left, right):
                            weighted = right*w[:, None, None, None]*occ[None, :, None, None]
                            return factor*(left.reshape(-1, dim).conj().T@weighted.reshape(-1, dim))
                        pieces = {'tt_'+kind: contract(fd, pd)+contract(fi, pi),
                                  'vt_left': contract(fv, pi), 'vt_right': contract(fd, dv)+contract(fi, pv)}
                        for name, mat in pieces.items():
                            matrices[name][source_t, target] += mat
                            matrices[name][1-source_t, target] += 2*mat
                        def loc(current, propagated):
                            return np.real(np.sum(current.conj()*(propagated@rho_target)[:, None]*occ[None, None, :, None, None], axis=(2, 3, 4)))
                        local['tt_'+kind] += factor*c*(loc(td, pd)+loc(ti, pi)/r[:, None])
                        local['vt_left'] += factor*g*loc(tv, pi)
                        local['vt_right'] += factor*c*(loc(td, dv)+loc(ti, pv)/r[:, None])
        energies = {name: sum(float(np.sum(normal[key]*mat.real)) for key, mat in fields.items()) for name, fields in matrices.items()}
        closure = max(abs(energies[name]-float(np.sum(s.volume_w*loc))) for name, loc in local.items())
        rearr = -2/par.rho0*(par.a_rho_tensor*(local['tt_electric']+local['tt_magnetic']+local['vt_right'])+par.a_rho*local['vt_left'])
        fields = {}; imaginary = 0.; hermitian = 0.
        for key in normal:
            total = sum(matrices[name][key] for name in names)
            imaginary = max(imaginary, float(np.max(np.abs(total.imag))))
            hermitian = max(hermitian, float(np.max(np.abs(total-total.conj().T))))
            fields[key] = .5*(total.real+total.real.T)+s.project(key[1], rearr, rearr, backend='python')
        if max(closure, imaginary, hermitian) > 2e-8:
            raise RuntimeError(f'Rho Fock closure/reality/Hermiticity failed: {closure}, {imaginary}, {hermitian}')
        return dict(energy_mev=sum(energies.values()), energies=energies, potentials=fields,
                    matrices={name: {k: v.real for k, v in mats.items()} for name, mats in matrices.items()},
                    rearrangement=rearr, local_energy=local,
                    diagnostics=dict(local_energy_error=closure, imaginary_error=imaginary, hermitian_error=hermitian,
                        dropped_occupation_l1=dropped, evaluate_seconds=perf_counter()-tick,
                        scope='finite-range rho-T/VT Fock reference only; excludes contact, Hartree and VV; not SCF'))


class AxialRhoTensorReference:
    """Complete added rho-T/VT HF reference, excluding ordinary rho-VV.

    Hartree already contains its contact contribution, so only the exchange
    part of the contact operator is added alongside finite-range Fock.
    This composition does not enable an axial PKA1 self-consistency driver.
    """
    def __init__(self, space, *, vertex_scale=1., multipole_max=8, orbital_batch=4,
                 occupation_cutoff=0., cusp_correction=True, fock=None):
        from .axial_rho_hartree import AxialRhoTensorHartree
        self.hartree = AxialRhoTensorHartree(space, vertex_scale=vertex_scale,
            multipole_max=multipole_max, cusp_correction=cusp_correction)
        if fock is not None and not hasattr(fock, 'contact'):
            raise TypeError('Injected rho Fock evaluator must provide its contact operator')
        self.fock = (AxialRhoTensorFock(space, vertex_scale=vertex_scale, multipole_max=multipole_max,
            orbital_batch=orbital_batch, occupation_cutoff=occupation_cutoff, cusp_correction=cusp_correction)
            if fock is None else fock)

    def evaluate(self, normal):
        tick = perf_counter()
        hartree, fock = self.hartree.evaluate(normal), self.fock.evaluate(normal)
        contact_hf = self.fock.contact.evaluate(normal)
        contact_h = self.hartree.contact.evaluate(normal)
        fields = {k: hartree['potentials'][k]+fock['potentials'][k]
                      +contact_hf['potentials'][k]-contact_h['potentials'][k] for k in normal}
        return dict(energy_mev=hartree['energy_mev']+fock['energy_mev']+contact_hf['exchange_mev'],
            direct=dict(rho_tensor=hartree['tensor_bare_mev']+hartree['tensor_contact_mev'], rho_vt=hartree['vt_mev']),
            exchange=dict(rho_tensor=fock['energies']['tt_electric']+fock['energies']['tt_magnetic']+contact_hf['exchange_mev'],
                          rho_vt=fock['energies']['vt_left']+fock['energies']['vt_right']),
            potentials=fields, rearrangement=hartree['rearrangement']+fock['rearrangement']
                +contact_hf['rearrangement']-contact_h['rearrangement'],
            diagnostics=dict(evaluate_seconds=perf_counter()-tick, fock=fock['diagnostics'],
                             hartree=hartree['diagnostics'], scope='complete added rho-T/VT reference; excludes VV; not SCF'))
