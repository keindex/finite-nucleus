"""Small-space axial rho-T/VT Hartree reference, not a RHFB SCF backend.

S0=g_rho*rho3+div(cT*t3), with the complete varying couplings inside the
weak moments. Time-even vector-spatial and tensor-magnetic direct currents
vanish, but the electric tensor t3 does not. Ordinary rho-VV is excluded.
The derivative Green distribution and a single explicit rho-T counterterm
are retained. Finite-range rho-T/VT Fock is NOT implemented here.
"""
from time import perf_counter
import numpy as np
from scipy.special import eval_legendre
from .axial_rho_contact import AxialRhoTensorContact, contact_vertices
from finite_nucleus.numerics.derivative_radial import yukawa_derivatives
from finite_nucleus.constants import HBARC


class AxialRhoTensorHartree:
    def __init__(self, space, *, vertex_scale=1., multipole_max=8, cusp_correction=True):
        if space.shells not in (2, 3, 4, 5, 6, 7):
            raise ValueError('Reference rho Hartree supports NF2 through NF7')
        if (isinstance(multipole_max, (bool, np.bool_))
                or not isinstance(multipole_max, (int, np.integer))
                or not 0 <= multipole_max < len(space.mu)):
            raise ValueError('Require integer multipole_max below angular_points')
        self.contact = AxialRhoTensorContact(space, vertex_scale=vertex_scale, fock_scale=0.)
        self.space, self.scale = space, float(vertex_scale)
        self.lmax, self.cusp = int(multipole_max), bool(cusp_correction)
        if 5*(self.lmax//2+1)*len(space.r)**2*8 > 300*1024**2:
            raise ValueError('Reference radial kernels exceed 300 MiB')
        mu = space.mu; sine = np.sqrt(1-mu*mu)
        self.n = np.stack((sine, np.zeros_like(mu), mu), axis=-1)
        self.tangent = np.stack((mu, np.zeros_like(mu), -sine), axis=-1)
        self.plans = []
        for ell in range(0, self.lmax+1, 2):
            y = np.sqrt((2*ell+1)/(4*np.pi))*eval_legendre(ell, mu)
            dy = (np.sqrt((2*ell+1)/(4*np.pi))*ell
                  *(mu*eval_legendre(ell, mu)-eval_legendre(ell-1, mu))/sine
                  if ell else np.zeros_like(mu))
            kernels = yukawa_derivatives(space.r, space.w, ell, space.parameters.m_rho/HBARC,
                                         cusp_correction=self.cusp)
            self.plans.append((y, dy, kernels))
        self.electric = [gamma for weight, gamma in contact_vertices() if weight == -1.]

    def evaluate(self, normal):
        tick = perf_counter(); s, par = self.space, self.space.parameters
        local = self.contact.local_dirac_density(normal)
        density = np.trace(local, axis1=-2, axis2=-1).reshape(2, *s.shape)
        r3 = density[0]-density[1]
        iso = local[0]-local[1]
        t3 = np.stack([np.einsum('pij,ji->p', iso, gamma).real for gamma in self.electric], axis=-1).reshape(*s.shape, 3)
        ratio = np.maximum(density.sum(axis=0), 0.)/par.rho0
        g = par.g_rho*np.exp(-par.a_rho*ratio)
        c = self.scale*HBARC*par.f_rho/(2*par.M)*np.exp(-par.a_rho_tensor*ratio)
        gv, ct = g*r3, c[..., None]*t3
        uv = np.zeros(s.shape); ut = np.zeros(s.shape)
        gradv = np.zeros((*s.shape, 3)); gradt = np.zeros_like(gradv)
        tt, vt = 0., 0.
        for y, dy, kernel in self.plans:
            fv = 2*np.pi*s.r**2*np.einsum('t,t,rt->r', s.angular_w, y, gv)
            fd = -2*np.pi*s.r**2*np.einsum('t,t,tq,rtq->r', s.angular_w, y, self.n, ct)
            fi = -2*np.pi*s.r*np.einsum('t,t,tq,rtq->r', s.angular_w, dy, self.tangent, ct)
            v = kernel['value']@(s.w*fv)
            dv = kernel['left']@(s.w*fv)
            t = kernel['right']@(s.w*fd)+kernel['value']@(s.w*fi)
            dt = kernel['mixed']@(s.w*fd)+kernel['left']@(s.w*fi)
            uv += v[:, None]*y; ut += t[:, None]*y
            gradv += dv[:, None, None]*y[None, :, None]*self.n+v[:, None, None]/s.r[:, None, None]*dy[None, :, None]*self.tangent
            gradt += dt[:, None, None]*y[None, :, None]*self.n+t[:, None, None]/s.r[:, None, None]*dy[None, :, None]*self.tangent
            tt += .5*HBARC*float(s.w@(fd*dt+fi*t))
            vt += .5*HBARC*float(s.w@(fv*t+fd*dv+fi*v))
        # The two VT endpoint contributions are both retained, with no extra 2.
        local_tt = -.5*HBARC*np.sum(ct*gradt, axis=-1)
        local_vt = .5*HBARC*(gv*ut-np.sum(ct*gradv, axis=-1))
        rearr = HBARC*(-par.a_rho/par.rho0*gv*ut
                       +par.a_rho_tensor/par.rho0*np.sum(ct*(gradv+gradt), axis=-1))
        contact = self.contact.evaluate(normal)
        fields = {}; imaginary = 0.
        for (species, key) in normal:
            tau = 1 if species == 0 else -1
            wave = self.contact.waves[key][0]
            electric_field = -HBARC*tau*c[..., None]*(gradv+gradt)
            field = np.einsum('pq,qij->pij', electric_field.reshape(-1, 3), self.electric)
            mat = np.einsum('pia,pij,pjb,p->ab', wave, field, wave, s.volume_w.ravel(), optimize=True)
            imaginary = max(imaginary, float(np.max(np.abs(mat.imag))))
            vector = HBARC*tau*g*ut+rearr
            fields[species, key] = mat.real+s.project(key, vector, vector, backend='python')+contact['potentials'][species, key]
        closure = max(abs(tt-float(np.sum(s.volume_w*local_tt))), abs(vt-float(np.sum(s.volume_w*local_vt))))
        hermitian = max(float(np.max(np.abs(v-v.T))) for v in fields.values())
        if max(closure, imaginary, hermitian) > 2e-8:
            raise RuntimeError('Rho Hartree local closure, reality or Hermiticity failed')
        return dict(energy_mev=tt+vt+contact['energy_mev'], tensor_bare_mev=tt,
                    tensor_contact_mev=contact['energy_mev'], vt_mev=vt,
                    potentials=fields, rearrangement=rearr+contact['rearrangement'],
                    diagnostics=dict(local_energy_error=closure, imaginary_error=imaginary,
                        hermitian_error=hermitian, evaluate_seconds=perf_counter()-tick,
                        multipole_max=self.lmax, scope='rho-T/VT Hartree only; no finite-range Fock; not SCF'))
