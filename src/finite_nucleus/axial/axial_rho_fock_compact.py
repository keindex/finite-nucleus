"""Exact rank-one Cartesian-output reduction of the rho Fock reference.

Each Fourier component of Rz(phi) is a rank-one orthogonal projector. All
three Cartesian output arrays therefore share a fixed unit vector. Keeping
its scalar coefficient preserves every norm, mixed product and local adjoint,
without a density-dependent truncation or altered Green function.
"""
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from time import perf_counter
from scipy.linalg import eigh
from finite_nucleus.constants import HBARC
from .axial_rho_fock_reference import AxialRhoTensorFock


class AxialRhoTensorFockCompact(AxialRhoTensorFock):
    def __init__(self, *args, workers=1, **kwargs):
        if isinstance(workers,(bool,np.bool_)) or not isinstance(workers,(int,np.integer)) or not 1 <= workers <= 16:
            raise ValueError('rho workers must be an integer from 1 through 16')
        self.workers=int(workers)
        super().__init__(*args, **kwargs)
        self.compact_angular = {}
        self.factorization_error = 0.

    def _plan(self, m, parity):
        key = m, parity
        if key not in self.compact_angular:
            plans = []
            for kind, ell, metric, cv, cd, ci in super()._plan(m, parity):
                if kind == 'magnetic':
                    columns = cv.transpose(1, 0, 2).reshape(3, -1)
                    pivot = columns[:, np.argmax(np.sum(np.abs(columns)**2, axis=0))]
                    unit = pivot/np.linalg.norm(pivot)
                    reduced = []
                    for coefficient in (cv, cd, ci):
                        scalar = np.einsum('q,tqv->tv', unit.conj(), coefficient)
                        error = float(np.max(np.abs(coefficient-unit[None, :, None]*scalar[:, None, :])))
                        self.factorization_error = max(self.factorization_error, error)
                        if error > 2e-13*max(1., float(np.max(np.abs(coefficient)))):
                            raise RuntimeError('Cartesian Fourier component is not rank one')
                        reduced.append(np.ascontiguousarray(scalar[:, None, :]))
                    cv, cd, ci = reduced
                plans.append((kind, ell, metric, cv, cd, ci))
            self.compact_angular[key] = plans
        return self.compact_angular[key]

    def _propagate(self, ell, fd, fi, fv):
        k, w, nr = self.kernels[ell], self.space.w, len(self.space.r)
        def action(label, moment):
            return (k[label]@(w[:, None]*moment.reshape(nr, -1))).reshape(moment.shape)
        return (action('mixed', fd)+action('left', fi),
                action('right', fd)+action('value', fi),
                action('left', fv), action('value', fv))

    def _project(self,cv,cd,ci,currents,kind,g,c):
        s,r=self.space,self.space.r
        tv=np.einsum('tqv,rtoav->rtoqa',cv,currents['vector'],optimize=True)
        td=np.einsum('tqv,rtoav->rtoqa',cd,currents[kind],optimize=True)
        ti=np.einsum('tqv,rtoav->rtoqa',ci,currents[kind],optimize=True)
        fv=2*np.pi*r[:,None,None,None]**2*np.einsum('t,rt,rtoqa->roqa',s.angular_w,g,tv,optimize=True)
        fd=2*np.pi*r[:,None,None,None]**2*np.einsum('t,rt,rtoqa->roqa',s.angular_w,c,td,optimize=True)
        fi=2*np.pi*r[:,None,None,None]*np.einsum('t,rt,rtoqa->roqa',s.angular_w,c,ti,optimize=True)
        return tv,td,ti,fv,fd,fi

    def _local(self,tv,td,ti,pd,pi,dv,pv,rho_target,occ,g,c,factor):
        r=self.space.r
        def loc(current,propagated):
            return np.real(np.sum(current.conj()*(propagated@rho_target)[:,None]*occ[None,None,:,None,None],axis=(2,3,4)))
        return factor*c*(loc(td,pd)+loc(ti,pi)/r[:,None]),factor*g*loc(tv,pi),factor*c*(loc(td,dv)+loc(ti,pv)/r[:,None])

    def _prepare_target(self,basis):
        return {name:np.einsum('vij,pja->pvia',vertex,basis) for name,vertex in
            (('vector',self.v),('electric',self.electric),('magnetic',self.magnetic))}

    def _currents(self,basis,source,transformed):
        return {name:np.einsum('pio,pvia->poav',source,value).reshape(*self.space.shape,source.shape[-1],basis.shape[-1],-1)
            for name,value in transformed.items()}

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
            for source in s.basis:
                for sign in (1,-1):
                    self._plan((target[0]-sign*source[0])//2,target[1]*source[1])
        def evaluate_target(target):
            local = {name: np.zeros(s.shape) for name in names}
            basis = self.contact.waves[target][0]; dim = basis.shape[-1]
            transformed = self._prepare_target(basis)
            for source_t, source, occ, coeff in orbitals:
                rho_target = normal[source_t, target]+2*normal[1-source_t, target]
                for partner, source_basis in enumerate(self.contact.waves[source]):
                    sw = source_basis@coeff
                    currents = self._currents(basis,sw,transformed)
                    m = (target[0]-(1 if partner == 0 else -1)*source[0])//2
                    for kind, ell, metric, cv, cd, ci in self._plan(m, target[1]*source[1]):
                        tv,td,ti,fv,fd,fi = self._project(cv,cd,ci,currents,kind,g,c)
                        pd, pi, dv, pv = self._propagate(ell, fd, fi, fv)
                        factor = -HBARC*metric
                        def contract(left, right):
                            weighted = right*w[:, None, None, None]*occ[None, :, None, None]
                            return factor*(left.reshape(-1, dim).conj().T@weighted.reshape(-1, dim))
                        pieces = {'tt_'+kind: contract(fd, pd)+contract(fi, pi),
                                  'vt_left': contract(fv, pi), 'vt_right': contract(fd, dv)+contract(fi, pv)}
                        for name, mat in pieces.items():
                            matrices[name][source_t, target] += mat
                            matrices[name][1-source_t, target] += 2*mat
                        ett,evl,evr = self._local(tv,td,ti,pd,pi,dv,pv,rho_target,occ,g,c,factor)
                        local['tt_'+kind] += ett
                        local['vt_left'] += evl
                        local['vt_right'] += evr
            return local
        context = ThreadPoolExecutor(max_workers=self.workers,thread_name_prefix='rho-target') if self.workers > 1 else nullcontext(None)
        with context as pool:
            contributions = pool.map(evaluate_target,s.basis) if pool is not None else map(evaluate_target,s.basis)
            for contribution in contributions:
                for name in names: local[name] += contribution[name]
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
        result = dict(energy_mev=sum(energies.values()), energies=energies, potentials=fields,
                    matrices={name: {k: v.real for k, v in mats.items()} for name, mats in matrices.items()},
                    rearrangement=rearr, local_energy=local,
                    diagnostics=dict(local_energy_error=closure, imaginary_error=imaginary, hermitian_error=hermitian,
                        dropped_occupation_l1=dropped, evaluate_seconds=perf_counter()-tick,
                        scope='finite-range rho-T/VT Fock reference only; excludes contact, Hartree and VV; not SCF'))
        result['diagnostics'].update(cartesian_outputs='rank-one scalar coefficients',factorization_error=self.factorization_error,workers=self.workers)
        return result
