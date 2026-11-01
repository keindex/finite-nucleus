"""Small-space axial pion-PV reference operator in weak radial form.

Static time-even, parity-conserving states have zero pion Hartree source.
Fock uses both Kramers partners, nn/pp weight 1 and np/pn weight 2.
The mixed Yukawa derivative retains its delta distribution; the explicit
Sigma.Sigma/3 counterterm is subtracted ONCE in exchange. Couplings stay
inside the weak transition moments, including their spatial variation.
Real transition phases and batched angular synthesis avoid complex contractions.
"""
from time import perf_counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import numpy as np
from scipy.linalg import eigh
from finite_nucleus.numerics.derivative_radial import yukawa_derivatives
from finite_nucleus.basis.spherical_angular import _scipy_harmonic
from finite_nucleus.constants import HBARC


class AxialPionPV:
    def __init__(self, space, *, vertex_scale=1., occupation_cutoff=1e-14,
                 cusp_correction=True, orbital_batch=2, multipole_max=None, radial_backend='auto',
                 contraction_backend='auto', source_wave_cache_mib=0., workers=1):
        if space.shells not in (2,3,4,5,6,7): raise ValueError('Pion operator supports NF2 through NF7')
        if (isinstance(source_wave_cache_mib,(bool,np.bool_))
                or not isinstance(source_wave_cache_mib,(int,float,np.integer,np.floating))
                or not 0 <= source_wave_cache_mib <= 1024):
            raise ValueError('source_wave_cache_mib must be a finite number from 0 through 1024')
        self.source_cache_bytes = int(source_wave_cache_mib*1024**2)
        if isinstance(workers,(bool,np.bool_)) or not isinstance(workers,(int,np.integer)) or not 1 <= workers <= 16:
            raise ValueError('Pion workers must be an integer from 1 through 16')
        self.workers=int(workers)
        self.lmax = 2*space.shells+3 if multipole_max is None else multipole_max
        if (isinstance(self.lmax,(bool,np.bool_)) or not isinstance(self.lmax,(int,np.integer))
                or self.lmax < 0 or len(space.mu) <= self.lmax):
            raise ValueError('Require integer multipole_max >= 0 below angular_points')
        if not np.isfinite(vertex_scale) or vertex_scale < 0: raise ValueError('Require nonnegative finite vertex scale')
        if not np.isfinite(occupation_cutoff) or occupation_cutoff < 0: raise ValueError('Invalid occupation cutoff')
        if isinstance(orbital_batch,bool) or not isinstance(orbital_batch,(int,np.integer)) or orbital_batch < 1:
            raise ValueError('Require positive integer orbital batch')
        from finite_nucleus.numerics.derivative_radial_native import DerivativeGreen
        from . import axial_pion_native
        if contraction_backend not in ('auto','python','numpy','fortran'):raise ValueError('Use python or numpy contractions')
        self.contraction_backend='numpy'
        self.native=axial_pion_native
        if radial_backend not in ('auto','python','dense','fortran'): raise ValueError('Use python or dense radial backend')
        self.radial_backend='dense' if radial_backend=='dense' else 'python'
        if self.radial_backend=='dense' and 5*(self.lmax+1)*len(space.r)**2*8 > 300*1024**2:
            raise ValueError('Reference radial kernels exceed 300 MiB')
        self.space,self.scale,self.cutoff,self.batch = space,float(vertex_scale),float(occupation_cutoff),int(orbital_batch)
        tick = perf_counter()
        self.radial = (DerivativeGreen(space.r,space.w,range(self.lmax+1),space.parameters.m_pi/HBARC,
            cusp_correction=cusp_correction) if self.radial_backend=='python' else None)
        self.kernels = ([yukawa_derivatives(space.r,space.w,l,space.parameters.m_pi/HBARC,
            cusp_correction=cusp_correction) for l in range(self.lmax+1)] if self.radial is None else None)
        self.cusp = bool(cusp_correction)
        self.angular = {}
        self.waves = {}
        for key,values in space.basis.items():
            positive = values.reshape(4,*space.shape,values.shape[-1])
            negative = positive[[1,0,3,2]].copy(); negative[[0,3]] *= -1
            self.waves[key] = (positive,negative)
        self.sigma = []
        # At phi=0, Jx/Jz are real and Jy=i*Cy. Store Cy as real;
        # its conjugate product in the contact term has positive metric.
        for pauli in (np.array([[0,1],[1,0]]),np.array([[0,-1],[1,0]]),np.diag([1,-1])):
            mat = np.zeros((4,4)); mat[:2,:2] = mat[2:,2:] = pauli
            self.sigma.append(mat)
        self.setup_seconds = perf_counter()-tick

    def _plan(self,m,parity):
        key = m,parity
        if key not in self.angular:
            s = self.space; mu = s.mu; sin = np.sqrt(1-mu*mu); theta = np.arccos(mu)
            normal = np.stack((sin,np.zeros_like(mu),mu),axis=1)
            tangent = np.stack((mu,np.zeros_like(mu),-sin),axis=1)
            azimuth = np.stack((np.zeros_like(mu),np.ones_like(mu),np.zeros_like(mu)),axis=1)
            plans = []
            for l in range(abs(m),self.lmax+1):
                if (-1)**l != parity: continue
                y = _scipy_harmonic(l,m,theta,np.zeros_like(theta)).real
                dy = m*mu/sin*y
                if m < l:
                    dy += np.sqrt((l-m)*(l+m+1))*_scipy_harmonic(l,m+1,theta,np.zeros_like(theta)).real
                # Projections on conjugated Y and grad_Omega Y.
                bd = -normal*y[:,None]
                # (i*m*Y/sin(theta))*Jy = -m*Y*Cy/sin(theta).
                bi = -tangent*dy[:,None]-m*azimuth*y[:,None]/sin[:,None]
                plans.append((l,bd,bi))
            if plans:
                ls,bd,bi=zip(*plans)
                bd=np.asarray(bd); bi=np.asarray(bi)
                self.angular[key]=(ls,bd.reshape(len(ls),-1),bi.reshape(len(ls),-1),
                    (bd*s.angular_w[None,:,None]).reshape(len(ls),-1),
                    (bi*s.angular_w[None,:,None]).reshape(len(ls),-1))
            else:
                self.angular[key]=None
        return self.angular[key]

    def evaluate(self, normal):
        start = perf_counter(); s = self.space
        expected = {(t,k) for t in (0,1) for k in s.basis}
        if normal.keys() != expected: raise ValueError('Require all species/Omega/parity density blocks')
        density = np.zeros((2,*s.shape)); orbitals = []; dropped = 0.
        cached_bytes, cached_blocks = 0, 0
        source_spin=np.zeros((2,*s.shape,4,4));target_spin=np.zeros_like(source_spin)
        for (t,k),rho in normal.items():
            if (np.iscomplexobj(rho) or rho.shape != s.kinetic[k].shape or not np.all(np.isfinite(rho))
                    or not np.allclose(rho,rho.T,atol=1e-11,rtol=1e-10)):
                raise ValueError('Require finite real symmetric density matrices')
            occupations,coeff = eigh(rho,check_finite=False)
            if occupations[0] < -1e-9 or occupations[-1] > 1+1e-9: raise ValueError('Unphysical normal occupations')
            density[t] += 2*np.sum((self.waves[k][0]@rho)*self.waves[k][0],axis=(0,3))
            keep = np.abs(occupations)>self.cutoff
            dropped += 2*float(np.sum(np.abs(occupations[~keep])))
            occupations,coeff = occupations[keep],coeff[:,keep]
            # Contact exchange is local. Sum source orbitals once, retaining
            # the exact same occupation cutoff as the nonlocal bare term.
            b=self.waves[k][0].transpose(1,2,0,3)
            target_spin[t]+=(b@rho)@b.swapaxes(-1,-2)
            # The contact contraction already constructs every occupied source
            # wave. Retain contiguous orbital batches for all target blocks,
            # when the per-call byte budget permits; never reuse across rho.
            block_bytes = 2*4*np.prod(s.shape)*len(occupations)*8
            cache_block = bool(len(occupations) and cached_bytes+block_bytes <= self.source_cache_bytes)
            source_batches = []
            for wave in self.waves[k]:
                source_wave=wave@coeff
                v=source_wave.transpose(1,2,0,3)
                source_spin[t]+=(v*occupations)@v.swapaxes(-1,-2)
                if cache_block:
                    source_batches.append([np.ascontiguousarray(source_wave[...,i:i+self.batch])
                        for i in range(0,len(occupations),self.batch)])
            if cache_block:
                cached_bytes += int(block_bytes); cached_blocks += 1
            for i in range(0,len(occupations),self.batch):
                saved=tuple(chunks[i//self.batch] for chunks in source_batches) if cache_block else None
                orbitals.append((t,k,occupations[i:i+self.batch],coeff[:,i:i+self.batch],saved))
        par = s.parameters
        g = self.scale*HBARC/par.m_pi*par.f_pi*np.exp(-par.a_pi*np.maximum(0,density.sum(axis=0))/par.rho0)
        matrices = {part:{key:np.zeros_like(rho) for key,rho in normal.items()} for part in ('bare','contact')}
        local = {part:np.zeros(s.shape) for part in matrices}
        contact_fields=[]
        for t in (0,1):
            effective=source_spin[t]+2*source_spin[1-t]
            spin_field=sum(vertex.T@effective@vertex for vertex in self.sigma)
            contact_fields.append(spin_field)
            local['contact']-=HBARC/3*g*g*np.sum(target_spin[t]*spin_field,axis=(-1,-2))
        contact_weights=-HBARC/3*s.volume_w*g*g
        radial_w = s.w; radial_seconds=0.
        def evaluate_target(target):
            matrices={part:{(t,target):np.zeros_like(normal[t,target]) for t in (0,1)} for part in ('bare','contact')}
            local_bare=np.zeros(s.shape); radial_seconds=0.
            basis = self.waves[target][0]; dim = basis.shape[-1]
            transformed = None if self.native else [(v@basis.reshape(4,-1)).reshape(basis.shape) for v in self.sigma]
            for t in (0,1):
                if self.native:
                    matrices['contact'][t,target]=self.native.contact(basis,contact_fields[t],contact_weights)
                else:
                    temp=np.einsum('rtcd,drtb->crtb',contact_fields[t],basis,optimize=True)
                    matrices['contact'][t,target]=basis.reshape(-1,dim).T@(temp*contact_weights[None,:,:,None]).reshape(-1,dim)
            for source_t,source,occ,coeff,saved in orbitals:
                destinations = ((source_t,1),(1-source_t,2))
                rho_target = normal[source_t,target]+2*normal[1-source_t,target]
                for partner,source_basis in enumerate(self.waves[source]):
                    sw = source_basis@coeff if saved is None else saved[partner]
                    # r,theta,Cartesian component,source orbital,target basis.
                    current = (self.native.current(basis,sw) if self.native else
                        np.stack([sw.transpose(1,2,3,0)@v.transpose(1,2,0,3) for v in transformed],axis=2))
                    m = (target[0]-(1 if partner == 0 else -1)*source[0])//2
                    # Divergence of an axial vector has opposite spatial parity.
                    plan=self._plan(m,-target[1]*source[1])
                    nr,nt,_,no,_=current.shape
                    if plan is not None:
                        ls,bd,bi,bdw,biw=plan
                        weighted=(current*g[:,:,None,None,None]).reshape(nr,nt*3,-1)
                        fd=(bdw@weighted).transpose(1,0,2)*(2*np.pi*s.r*s.r)[None,:,None]
                        fi=(biw@weighted).transpose(1,0,2)*(2*np.pi*s.r)[None,:,None]
                        tick=perf_counter()
                        if self.radial is not None:
                            pd,pi=self.radial.apply(fd*radial_w[None,:,None],fi*radial_w[None,:,None],ls)
                        else:
                            pd=np.empty_like(fd); pi=np.empty_like(fi)
                            for index,l in enumerate(ls):
                                kernel=self.kernels[l]
                                wd=radial_w[:,None]*fd[index]; wi=radial_w[:,None]*fi[index]
                                pd[index]=kernel['mixed']@wd+kernel['left']@wi
                                pi[index]=kernel['right']@wd+kernel['value']@wi
                        radial_seconds+=perf_counter()-tick
                        weights=radial_w[None,:,None,None]*occ[None,None,:,None]
                        mat=HBARC*(fd.reshape(-1,dim).T@(pd.reshape(len(ls),nr,no,dim)*weights).reshape(-1,dim)
                                  +fi.reshape(-1,dim).T@(pi.reshape(len(ls),nr,no,dim)*weights).reshape(-1,dim))
                        for t,weight in destinations: matrices['bare'][t,target] += weight*mat
                        # Synthesize once after summing all L, retaining the
                        # local energy required by density-dependent rearrangement.
                        rd=(pd.reshape(len(ls),nr,no,dim)@rho_target).reshape(len(ls),nr,-1).transpose(1,0,2)
                        ri=(pi.reshape(len(ls),nr,no,dim)@rho_target).reshape(len(ls),nr,-1).transpose(1,0,2)
                        rebuilt=(bd.T@rd+bi.T@ri/s.r[:,None,None]).reshape(current.shape)
                        local_bare += HBARC*g*np.einsum('rtqoa,rtqoa,o->rt',current,rebuilt,occ,optimize=False)
            return target,matrices,local_bare,radial_seconds

        if self.workers > 1:
            # Prepare shared read-only angular and radial subsets before any
            # worker starts. All contraction outputs remain task-local.
            for target in s.basis:
                for source in {item[1] for item in orbitals}:
                    for sign in (1,-1):
                        plan=self._plan((target[0]-sign*source[0])//2,-target[1]*source[1])
                        if plan is not None and self.radial is not None:
                            self.radial.prepare(plan[0])
        with (ThreadPoolExecutor(max_workers=self.workers,thread_name_prefix='pion-target')
              if self.workers > 1 else nullcontext()) as pool:
            results=map(evaluate_target,s.basis) if pool is None else pool.map(evaluate_target,s.basis)
            for target,parts,bare,elapsed in results:
                for part in matrices:matrices[part].update(parts[part])
                # Ordered reduction follows the original target order.
                local['bare']+=bare; radial_seconds+=elapsed
        energies = {}; hermitian = 0.
        for part in matrices:
            energies[part] = 0.
            for key,mat in matrices[part].items():
                hermitian = max(hermitian,float(np.max(np.abs(mat-mat.T))))
                mat[:] = (mat+mat.T)/2
                energies[part] += float(np.sum(normal[key]*mat))
        closure = max(abs(energies[part]-np.sum(s.volume_w*local[part])) for part in matrices)
        if max(closure,hermitian) > 2e-8: raise RuntimeError('Pion trace/local energy or Hermiticity failed')
        rearrangement = -2*par.a_pi/par.rho0*(local['bare']+local['contact'])
        fields = {key:matrices['bare'][key]+matrices['contact'][key]
                      +s.project(key[1],rearrangement,rearrangement,backend='python') for key in normal}
        return dict(energy_mev=sum(energies.values()),exchange_bare_mev=energies['bare'],exchange_contact_mev=energies['contact'],
            direct_mev=0.,potentials=fields,exchange_matrices=matrices,rearrangement=rearrangement,density=density,
            diagnostics=dict(hermitian_error=hermitian,imaginary_error=0.,local_energy_error=closure,dropped_occupation_l1=dropped,
                             multipole_max=self.lmax,angular_points=len(s.mu),radial_points=len(s.r),
                             setup_seconds=self.setup_seconds,evaluate_seconds=perf_counter()-start,
                             radial_backend=self.radial_backend,radial_seconds=radial_seconds,
                             contraction_backend=self.contraction_backend,contact_representation='local source-spin density with original occupation cutoff',
                             source_wave_cache_bytes=cached_bytes,source_wave_cached_blocks=cached_blocks,
                             source_wave_cache_budget_bytes=self.source_cache_bytes,
                             workers=self.workers,parallel_reduction='ordered target-block partial local energies',
                             radial_storage_bytes=self.radial.storage_bytes if self.radial is not None else sum(a.nbytes for k in self.kernels for a in k.values()),
                             representation='real Cartesian phases, batched angular projection/synthesis',
                             scope='NF2-NF6 static time-even pion operator; auxiliary contraction implementation'))
