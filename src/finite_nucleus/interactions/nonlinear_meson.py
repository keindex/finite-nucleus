"""Finite-nucleus nonlinear Hartree fields in the FSU convention.

L_NL = -kappa Phi^3/6-lambda Phi^4/24+zeta W^4/24+Lambda_v W^2 B^2.
Phi=gs*sigma, W=gv*omega, B=2*g_rho(API)*rho, all in MeV.
The field B uses neutron-minus-proton density (opposite to the paper's b);
the potential is +B/2 for neutrons. All energy terms are invariant to that sign.
Use the same symmetric Yukawa quadrature as the linear functional, so the
discretized field equations and energy derivatives remain consistent.
"""
import numpy as np
from scipy.optimize import root
from finite_nucleus.constants import HBARC


class NonlinearMesonFields:
    def __init__(self, space, propagators):
        self.space = space
        self.kernels = {c: propagators[c][0]*(space.w*space.r**2)[None,:]
                        for c in ('sigma','omega','rho')}
        self.previous = None

    def solve(self, sources):
        p=self.space.parameters
        ks,kw,kr=(self.kernels[c] for c in ('sigma','omega','rho'))
        gs2,gw2,gr2=p.g_sigma**2,p.g_omega**2,(2*p.g_rho)**2
        kap,lam,zeta,lv=p.kappa_sigma_mev,p.lambda_sigma,p.zeta_omega,p.lambda_omega_rho
        nr=len(self.space.r)
        rhs=np.concatenate((HBARC*gs2*(ks@sources['sigma']),
                            HBARC*gw2*(kw@sources['omega']),
                            HBARC*gr2/2*(kr@sources['rho'])))
        def residual(x):
            phi,w,b=x.reshape(3,nr)
            return x-rhs+np.concatenate((gs2/HBARC**2*(ks@(kap*phi**2/2+lam*phi**3/6)),
                gw2/HBARC**2*(kw@(zeta*w**3/6+2*lv*w*b*b)),
                gr2/HBARC**2*(kr@(2*lv*w*w*b))))
        def jacobian(x):
            phi,w,b=x.reshape(3,nr)
            j=np.eye(3*nr)
            j[:nr,:nr]+=gs2/HBARC**2*ks*(kap*phi+lam*phi**2/2)[None,:]
            j[nr:2*nr,nr:2*nr]+=gw2/HBARC**2*kw*(zeta*w*w/2+2*lv*b*b)[None,:]
            j[nr:2*nr,2*nr:]+=gw2/HBARC**2*kw*(4*lv*w*b)[None,:]
            j[2*nr:,nr:2*nr]+=gr2/HBARC**2*kr*(4*lv*w*b)[None,:]
            j[2*nr:,2*nr:]+=gr2/HBARC**2*kr*(2*lv*w*w)[None,:]
            return j
        guess=self.previous if self.previous is not None else .6*rhs
        solution=root(residual,guess,jac=jacobian,method='hybr',options={'xtol':1e-10})
        error=float(np.max(np.abs(residual(solution.x))))
        if not np.all(np.isfinite(solution.x)) or error>2e-8:
            raise RuntimeError(f'Nonlinear meson fields did not converge: {error:g} MeV; {solution.message}')
        self.previous=solution.x.copy()
        phi,w,b=solution.x.reshape(3,nr)
        local={'sigma':-phi,'omega':w,'rho':b/2}
        weight=4*np.pi*self.space.w*self.space.r**2
        direct={c:float(.5*weight@(local[c]*sources[c])) for c in local}
        direct['sigma_nonlinear']=float(weight@(-kap*phi**3/12-lam*phi**4/24)/HBARC**3)
        direct['omega_nonlinear']=float(weight@(zeta*w**4/24)/HBARC**3)
        direct['omega_rho_mixed']=float(weight@(lv*w*w*b*b)/HBARC**3)
        return local,direct,{'residual_mev':error,'field_solver':'analytic-Jacobian Yukawa equations',
                            'kappa_sigma_mev':kap,'lambda_sigma':lam,'zeta_omega':zeta,'lambda_omega_rho':lv}
