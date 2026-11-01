"""NumPy multipole-loop fusion, preserving the independent complex reference."""
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from time import perf_counter
from scipy.linalg import eigh
from finite_nucleus.constants import HBARC
from .axial_rho_fock_real import AxialRhoTensorFockReal
from .axial_rho_batch_native import Plan

class AxialRhoTensorFockBatch(AxialRhoTensorFockReal):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.native_plans={}

    def _batch_plan(self,m,parity):
        key=m,parity
        if key not in self.native_plans:
            self.native_plans[key]=Plan(self._plan(m,parity),self.radial,self.space.shape[1])
        return self.native_plans[key]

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
                    self._batch_plan((target[0]-sign*source[0])//2,target[1]*source[1])
        def evaluate_target(target):
            local = {name: np.zeros(s.shape) for name in names}
            basis = self.contact.waves[target][0]; dim = basis.shape[-1]
            transformed = self._prepare_target(basis)
            for source_t, source, occ, coeff in orbitals:
                rho_target = normal[source_t, target]+2*normal[1-source_t, target]
                for partner, source_basis in enumerate(self.contact.waves[source]):
                    sw = source_basis@coeff
                    m = (target[0]-(1 if partner == 0 else -1)*source[0])//2
                    mats,locs=self._batch_plan(m,target[1]*source[1]).apply(basis,sw,s.angular_w,g,c,rho_target,occ)
                    for index,name in enumerate(names):
                        matrices[name][source_t,target] += mats[index]
                        matrices[name][1-source_t,target] += 2*mats[index]
                        local[name] += locs[index]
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
        result['diagnostics'].update(contraction_backend='numpy-plan-batch',scalar_phase_error=self.scalar_phase_error,radial_backend='python-recursive',radial_storage_bytes=self.radial.storage_bytes)
        return result
