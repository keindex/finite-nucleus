"""Exploratory isoscalar tensor module. Inherits rho short-range subtraction convention.
Not an independent published omega parameterization.
"""
import numpy as np

from finite_nucleus.constants import HBARC
from finite_nucleus.numerics.native import PreparedFock
from finite_nucleus.numerics.derivative_radial import kernel_collection, yukawa_derivatives
from finite_nucleus.numerics.derivative_vertices import channel_coefficients, contact_coefficients


def _real_coefficients(values):
    values = np.asarray(values)
    if np.max(np.abs(values.imag), initial=0.) > 1e-10:
        raise RuntimeError("Derivative angular tensor is not real in the spherical phase")
    return np.ascontiguousarray(values.real)


class OmegaTensorChannels:
    def __init__(self, space, *, backend="python", threads=1, fock_scale=1.,
                 isovector_fock_scale=1., pion_vertex_scale=1., rho_tensor_vertex_scale=1.,
                 cusp_correction=True, plan_class=None, recurrence_cache=None):
        self.space, self.backend = space, backend
        self.fock_scale, self.eta = fock_scale, isovector_fock_scale
        self.pi_scale, self.tensor_scale = pion_vertex_scale, rho_tensor_vertex_scale
        self.has_pi = False
        self.has_tensor = True
        self.plan_class = PreparedFock if plan_class is None else plan_class
        self.recurrence_cache = recurrence_cache
        self.channels = (["pi"] if self.has_pi else [])+(["omega_tensor","omega_vt"] if self.has_tensor else [])
        self.parts, self.contacts = [], {}
        self.hartree_kernels = (yukawa_derivatives(space.r,space.w,0,space.parameters.m_omega/HBARC,
                                cusp_correction=cusp_correction) if self.has_tensor else None)
        specifications = []
        if self.has_pi and pion_vertex_scale:
            specifications.append(("pi","pi","pi","pi",space.parameters.m_pi/HBARC,1.))
        if self.has_tensor and rho_tensor_vertex_scale:
            specifications.extend([
                ("omega_tensor","rho_t","omega_tensor","omega_tensor",space.parameters.m_omega/HBARC,-1.),
                ("omega_vt","rho_vt_left","omega","omega_tensor",space.parameters.m_omega/HBARC,-1.),
                ("omega_vt","rho_vt_right","omega_tensor","omega",space.parameters.m_omega/HBARC,-1.),
            ])
        if not fock_scale:
            return
        for output, geometry, left, right, mass, sign in specifications:
            tables = {(ka,kc):channel_coefficients(ka,kc,geometry)
                      for ka in space.kappas for kc in space.kappas}
            labels = sorted({label for table in tables.values() for label in table})
            label_index = {label:index for index,label in enumerate(labels)}
            propagators = kernel_collection(space.r,space.w,mass,labels,cusp_correction=cusp_correction)
            plans = {}
            for ka,basis in space.basis.items():
                indices, coefficients = [], []
                for group,kc in enumerate(space.kappas):
                    for label,tensor in tables[ka,kc].items():
                        tensor = _real_coefficients(tensor)
                        for index in np.argwhere(np.abs(tensor)>2e-14):
                            indices.append((group,label_index[label],*index))
                            coefficients.append(tensor[tuple(index)])
                kwargs = {}
                if recurrence_cache is not None:
                    kwargs = {
                        "radial_labels": labels,
                        "recurrence_cache": recurrence_cache,
                        "mass": mass,
                    }
                plans[ka] = self.plan_class(
                    basis,propagators,np.asarray(indices,dtype=np.int32).reshape(-1,6),
                    coefficients,space.w,scale=fock_scale*HBARC*sign,backend=backend,
                    threads=threads,check_finite=False,**kwargs)
            self.parts.append({"output":output,"left":left,"right":right,"plans":plans})
        for output,kind in (("pi","pi"),("omega_tensor","rho_t")):
            if not any(part["output"]==output for part in self.parts):
                continue
            self.contacts[output] = {ka:_real_coefficients(np.stack([
                contact_coefficients(ka,kc,kind) for kc in space.kappas])) for ka in space.kappas}

    def evaluate(self, normal, radial, brho, r3, g, dg, *, factor_sources=None,
                 radial_diagonal=None, mixed_diagonal=None):
        s, r, w = self.space, self.space.r, self.space.w
        nr, par = len(r), s.parameters
        wr2 = w*r*r
        cp = self.pi_scale*HBARC/par.m_pi*g["pi"]
        dcp = self.pi_scale*HBARC/par.m_pi*dg["pi"]
        ct = self.tensor_scale*HBARC/(2*par.M)*g.get("omega_tensor",np.zeros(nr))
        dct = self.tensor_scale*HBARC/(2*par.M)*dg.get("omega_tensor",np.zeros(nr))
        coupling = {"pi":cp,"omega_tensor":ct,"omega":g["omega"]}
        derivative = {"pi":dcp,"omega_tensor":dct,"omega":dg["omega"]}
        ratios = {c:np.divide(derivative[c],coupling[c],out=np.zeros(nr),where=coupling[c]!=0)
                  for c in coupling}
        direct = {c:0. for c in self.channels}
        exchange = {c:0. for c in self.channels}
        details = {"exchange_bare":dict(exchange),"exchange_contact":dict(exchange),
                   "direct_bare":dict(direct),"direct_contact":dict(direct)}
        matrices = {key:np.zeros_like(rho) for key,rho in normal.items()}
        rearr = np.zeros(nr)
        if radial_diagonal is None:
            radial_diagonal = np.diagonal(radial, axis1=-2, axis2=-1)
        # Spherical rho Hartree source: S0=g*rho3 + div(cT*t3*rhat).
        if self.has_tensor and self.tensor_scale:
            tensor3 = np.zeros(nr)
            for group,k in enumerate(s.kappas):
                cross = sum(radial_diagonal[0,group,a,b]+radial_diagonal[1,group,a,b]
                            for a,b in ((0,1),(1,0)))
                tensor3 += 2*abs(k)/(4*np.pi*r*r)*cross
            kernels = self.hartree_kernels
            vector_source, tensor_source = g["omega"]*r3, ct*tensor3
            uv = kernels["value"] @ (wr2*vector_source)
            ut = -kernels["right"] @ (wr2*tensor_source)
            duv = kernels["left"] @ (wr2*vector_source)
            dut = -kernels["mixed"] @ (wr2*tensor_source)
            tensor_bare = -.5*4*np.pi*HBARC*float(wr2 @ (tensor_source*dut))
            mixed = .5*4*np.pi*HBARC*float(wr2 @ (vector_source*ut-tensor_source*duv))
            contact = -4*np.pi*HBARC/6*float(wr2 @ (ct*ct*tensor3*tensor3))
            direct["omega_tensor"], direct["omega_vt"] = tensor_bare+contact, mixed
            details["direct_bare"].update(omega_tensor=tensor_bare,omega_vt=mixed)
            details["direct_contact"]["omega_tensor"] = contact
            vector_field = HBARC*g["omega"]*ut
            tensor_field = -HBARC*(ct*(duv+dut)+ct*ct*tensor3/3)
            rearr += HBARC*(dg["omega"]*r3*ut-dct*tensor3*(duv+dut)-ct*dct*tensor3*tensor3/3)
            for t in (0,1):
                tau = 1
                for k,b in s.basis.items():
                    matrices[t,k] += s.project_local(k,np.array([tau*vector_field,tau*vector_field]))
                    cross = b[0].T @ ((w*tau*tensor_field)[:,None]*b[1])
                    matrices[t,k] += cross+cross.T
        if self.fock_scale:
            for t in (0,1):
                if mixed_diagonal is None:
                    source = radial[t]
                    diag_source = np.diagonal(source,axis1=-2,axis2=-1)
                else:
                    diag_source = radial_diagonal[t]
                fock_source = factor_sources.coulomb[t] if factor_sources is not None else source
                for part in self.parts:
                    output,left,right = part["output"],part["left"],part["right"]
                    for k,plan in part["plans"].items():
                        mat,action = (plan(fock_source,coupling[left]) if left==right else
                                      plan(fock_source,coupling[left],coupling[right]))
                        matrices[t,k] += mat
                        energy = .5*2*abs(k)*float(np.sum(normal[t,k]*mat.T))
                        exchange[output] += energy
                        details["exchange_bare"][output] += energy
                        contraction = 2*abs(k)*np.sum(brho[t,k]*action,axis=(0,2))/(4*np.pi*r*r)
                        rearr += ratios[left]*contraction
                # Counterterms are local: avoid assembling a dense zero-filled delta kernel.
                for output,tables in self.contacts.items():
                    for k,coeff in tables.items():
                        b = s.basis[k]
                        local = np.einsum("gacbd,gcdr->abr",coeff,diag_source,optimize=True)
                        local *= (-self.fock_scale*HBARC*coupling[output]**2/(r*r))[None,None,:]
                        action = np.einsum("abr,bri->ari",local,b,optimize=True)
                        mat = sum((b[a]*w[:,None]).T @ action[a] for a in range(2))
                        matrices[t,k] += mat
                        energy = .5*2*abs(k)*float(np.sum(normal[t,k]*mat.T))
                        exchange[output] += energy
                        details["exchange_contact"][output] += energy
                        contraction = 2*abs(k)*np.sum(brho[t,k]*action,axis=(0,2))/(4*np.pi*r*r)
                        rearr += ratios[output]*contraction
        for key,mat in matrices.items():
            if np.max(np.abs(mat-mat.T))>2e-7:
                raise RuntimeError("Non-Hermitian derivative-channel field")
            matrices[key] = .5*(mat+mat.T)
        return matrices,rearr,direct,exchange,details
