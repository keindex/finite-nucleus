"""Nonlinear field-energy consistency and linear limit, independent sources."""
from dataclasses import replace
from types import SimpleNamespace
import unittest
import numpy as np
from finite_nucleus.interactions.parameters import get_parameters
from finite_nucleus.interactions.nonlinear_meson import NonlinearMesonFields
from finite_nucleus.numerics.radial import radial_propagator
from finite_nucleus.constants import HBARC

class NonlinearTests(unittest.TestCase):
    def geometry(self,p):
        r=.16*np.arange(1,81);w=np.full_like(r,.16);w[-1]/=2
        space=SimpleNamespace(r=r,w=w,parameters=p)
        propagators={c:np.array([radial_propagator(r,0,getattr(p,'m_'+c)/HBARC)]) for c in ('sigma','omega','rho')}
        sources={'sigma':.14/(1+np.exp((r-3.7)/.5)),
                 'omega':.16/(1+np.exp((r-3.7)/.5)),
                 'rho':.035/(1+np.exp((r-4.)/.55))}
        return space,propagators,sources

    def test_linear_limit(self):
        p=replace(get_parameters('FSUGOLD'),kappa_sigma_mev=0.,lambda_sigma=0.,zeta_omega=0.,lambda_omega_rho=0.)
        s,k,rho=self.geometry(p)
        local,energy,_=NonlinearMesonFields(s,k).solve(rho)
        for c in rho:
            expected=(-1 if c=='sigma' else 1)*HBARC*getattr(p,'g_'+c)**2*(k[c][0]@(s.w*s.r*s.r*rho[c]))
            np.testing.assert_allclose(local[c],expected,rtol=1e-12,atol=1e-10)
        self.assertEqual(energy['omega_rho_mixed'],0.)

    def test_nonlinear_energy_gradient(self):
        s,k,rho=self.geometry(get_parameters('FSUGOLD'))
        solver=NonlinearMesonFields(s,k)
        local,_,details=solver.solve(rho)
        self.assertLess(details['residual_mev'],2e-8)
        direction=np.exp(-((s.r-3)/1.2)**2)
        step=2e-6
        for c in rho:
            plus=dict(rho);minus=dict(rho)
            plus[c]=rho[c]+step*direction;minus[c]=rho[c]-step*direction
            numerical=(sum(solver.solve(plus)[1].values())-sum(solver.solve(minus)[1].values()))/(2*step)
            analytic=4*np.pi*(s.w*s.r*s.r)@(local[c]*direction)
            self.assertLess(abs(numerical-analytic),2e-4)

if __name__=='__main__':unittest.main()
