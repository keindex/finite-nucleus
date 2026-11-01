"""Configuration safety and optimized radial kernels against archived formulas."""
import copy
import importlib.util
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run
import radial_reference
from finite_nucleus.numerics.derivative_radial import yukawa_derivatives

class ProductionTests(unittest.TestCase):
    def test_radial_optimized_agrees_with_original(self):
        r = .12*np.arange(1, 101)
        w = np.full_like(r, .12)
        w[-1] *= .5
        for mass in (0., .7, 2.7, 4.):
            for ell in (0, 1, 3, 6):
                for cusp in (False, True):
                    old = radial_reference.yukawa_derivatives(r,w,ell,mass,cusp_correction=cusp)
                    new = yukawa_derivatives(r,w,ell,mass,cusp_correction=cusp)
                    for key in old:
                        np.testing.assert_allclose(new[key],old[key],rtol=3e-12,atol=2e-10)

    def test_all_examples_resolve(self):
        import json
        for path in (ROOT/'examples').glob('*.json'):
            run.resolve(json.loads(path.read_text()))

    def test_fock_off_and_bad_modes(self):
        _,call,_ = run.resolve({'calculation':'rhb','solver':{'parameter_set':'DD-ME2'}})
        self.assertEqual(call['fock_scale'],0)
        for bad in ({'solver':{'misspelled':3}}, {'geometry':'axial'},
                    {'calculation':'rh','solver':{'fock_scale':1}},
                    {'calculation':'rhf','solver':{'parameter_set':'DD-ME2'}}, {'solver':{'z':9}},
                    {'output':{'profiles':'false'}}):
            with self.assertRaises(ValueError):run.resolve(bad)

    def test_hartree_presets_and_ddlz1_normalization(self):
        from finite_nucleus.interactions.parameters import get_parameters
        for name in ('DD-ME1','DD-ME2','DD-LZ1'):
            _,call,resolved=run.resolve({'solver':{'parameter_set':name}})
            self.assertEqual(resolved['calculation'],'rh')
            self.assertEqual(call['fock_scale'],0.)
        p=get_parameters('DD-LZ1')
        for x in (0.,.3,1.,2.):
            rho=x*p.rho0
            expected=12.001429*1.062748*(1+1.763627*(x+.379957)**2)/(1+2.308928*(x+.379957)**2)
            self.assertAlmostEqual(p.couplings(rho)['sigma'],expected,places=12)
            step=1e-6
            if x>0:
                derivative=(p.couplings(rho+step)['sigma']-p.couplings(rho-step)['sigma'])/(2*step)
                self.assertAlmostEqual(p.derivatives(rho)['sigma'],derivative,places=6)

if __name__=='__main__': unittest.main()
