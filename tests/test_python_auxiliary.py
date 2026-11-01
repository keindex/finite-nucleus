"""Numerical checks for portable radial and axial contraction implementations."""
import unittest
import numpy as np
from numpy.testing import assert_allclose

from finite_nucleus.axial.axial_radial import RadialGreen
from finite_nucleus.numerics.derivative_radial import yukawa_derivatives
from finite_nucleus.numerics.derivative_radial_native import DerivativeGreen
from finite_nucleus.axial import axial_pion_native, axial_rho_native, axial_rho_real_native


class PythonAuxiliaryTests(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(214)
        self.r=.12*np.arange(1,25)
        self.w=np.full_like(self.r,.12);self.w[-1]*=.5

    def test_recursive_radial_matches_dense_for_both_cusp_orders(self):
        source=self.rng.normal(size=(3,len(self.r),2))+1j*self.rng.normal(size=(3,len(self.r),2))
        for mass in (0.,1.5):
            for order in (2,4):
                portable=RadialGreen(self.r,[0,1,3],mass,backend='fortran',cusp_order=order)
                dense=RadialGreen(self.r,[0,1,3],mass,backend='dense',cusp_order=order)
                self.assertEqual(portable.backend,'python')
                assert_allclose(portable.apply(source),dense.apply(source),rtol=2e-13,atol=3e-13)

    def test_distributional_derivative_action_matches_dense(self):
        xd=self.rng.normal(size=(2,len(self.r),2))+1j*self.rng.normal(size=(2,len(self.r),2))
        xi=self.rng.normal(size=xd.shape)
        for mass in (0.,1.4):
            for cusp in (False,True):
                radial=DerivativeGreen(self.r,self.w,(0,1,3),mass,cusp_correction=cusp)
                pd,pi=radial.apply(xd,xi,(3,0))
                for j,ell in enumerate((3,0)):
                    kernels=yukawa_derivatives(self.r,self.w,ell,mass,cusp_correction=cusp)
                    assert_allclose(pd[j],kernels['mixed']@xd[j]+kernels['left']@xi[j],rtol=2e-12,atol=5e-12)
                    assert_allclose(pi[j],kernels['right']@xd[j]+kernels['value']@xi[j],rtol=2e-12,atol=5e-12)

    def test_pion_contractions_against_explicit_components(self):
        basis=self.rng.normal(size=(4,3,5,2));source=self.rng.normal(size=(4,3,5,3))
        field=self.rng.normal(size=(3,5,4,4));weight=self.rng.normal(size=(3,5))
        sigma=[np.array([[0,1],[1,0]]),np.array([[0,-1],[1,0]]),np.diag([1,-1])]
        expected=[]
        for vertex in sigma:
            full=np.kron(np.eye(2),vertex)
            transformed=(full@basis.reshape(4,-1)).reshape(basis.shape)
            expected.append(source.transpose(1,2,3,0)@transformed.transpose(1,2,0,3))
        assert_allclose(axial_pion_native.current(basis,source),np.stack(expected,axis=2),atol=2e-14)
        transformed=np.einsum('rtcd,drtb->crtb',field,basis)
        expected=basis.reshape(-1,2).T@(transformed*weight[None,:,:,None]).reshape(-1,2)
        assert_allclose(axial_pion_native.contact(basis,field,weight),expected,atol=2e-14)

    def test_real_rho_currents_reconstruct_complex_phases(self):
        basis=self.rng.normal(size=(7,4,2));source=self.rng.normal(size=(7,4,3))
        complex_values=axial_rho_native.current(basis,source)
        real_values=axial_rho_real_native.current(basis,source)
        for name,phase in (('vector',[1,1j,1,1j]),('electric',[1,1j,1]),('magnetic',[1,1j,1])):
            assert_allclose(real_values[name]*np.asarray(phase),complex_values[name],atol=2e-14)

    def test_legacy_pairing_backend_uses_python(self):
        from finite_nucleus.axial.axial_hartree import AxialHOBasis
        from finite_nucleus.axial.axial_pairing import AxialTMRPairing
        space=AxialHOBasis(16,shells=2,spacing=.25,radius=10.,angular_points=8)
        reference=AxialTMRPairing(space,backend='python')
        migrated=AxialTMRPairing(space,backend='fortran')
        self.assertEqual(migrated.backend,'python')
        for key in reference.factors:assert_allclose(migrated.factors[key],reference.factors[key],atol=0,rtol=0)

    def test_scipy_dirac_drivers_preserve_full_spectral_branch(self):
        from finite_nucleus.pairing.dirac_bogoliubov import solve_dirac_bogoliubov
        blocks={-1:(np.diag([-1800.,-2.,1.]),np.diag([.05,.8,.6])),
                -2:(np.diag([-1850.,-.5,2.]),np.diag([.04,.7,.5]))}
        reference=solve_dirac_bogoliubov(blocks,4.4,939.)
        migrated=solve_dirac_bogoliubov(blocks,4.4,939.,block_backend='fortran',block_driver='evd',block_workers=2)
        self.assertLess(abs(migrated['number_error']),1e-10)
        for key in blocks:
            assert_allclose(migrated['blocks'][key]['rho'],reference['blocks'][key]['rho'],atol=2e-12,rtol=2e-12)
            assert_allclose(migrated['blocks'][key]['kappa'],reference['blocks'][key]['kappa'],atol=2e-12,rtol=2e-12)


class AxialFunctionalMigrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from finite_nucleus.axial.axial_hartree import AxialHOBasis
        cls.space=AxialHOBasis(16,shells=2,spacing=.25,radius=10.,angular_points=8,parameter_set='PKA1')
        cls.normal={}
        for key,hamiltonian in cls.space.kinetic.items():
            upper=[i+n for i,j,nu in cls.space.sectors[key].values() for n in range(nu)]
            lower=[i+n for i,j,nu in cls.space.sectors[key].values() for n in range(nu,j-i)]
            vector=np.zeros(len(hamiltonian))
            if upper:
                vector[upper[0]]=1.
                if len(upper)>1:vector[upper[1]]=.12
                if lower:vector[lower[0]]=.08
                vector/=np.linalg.norm(vector)
            # Unequal species occupations test isovector weights. Coherences
            # between Dirac components exercise electric/magnetic and VT terms.
            for species,occupation in ((0,.2),(1,.16)):
                cls.normal[species,key]=occupation*np.outer(vector,vector)

    def assert_nested_close(self,actual,expected):
        if isinstance(expected,dict):
            self.assertEqual(actual.keys(),expected.keys())
            for key,value in expected.items():
                with self.subTest(output=key):self.assert_nested_close(actual[key],value)
        else:
            assert_allclose(actual,expected,rtol=2e-12,atol=2e-12)

    def test_rho_complete_evaluate_matches_independent_complex_reference(self):
        from finite_nucleus.axial.axial_rho_fock_reference import AxialRhoTensorFock
        from finite_nucleus.axial.axial_rho_fock_fused import AxialRhoTensorFockFused
        from finite_nucleus.axial.axial_rho_fock_real import AxialRhoTensorFockReal
        from finite_nucleus.axial.axial_rho_fock_batch import AxialRhoTensorFockBatch
        options=dict(multipole_max=3,orbital_batch=2)
        reference=AxialRhoTensorFock(self.space,**options).evaluate(self.normal)
        for value in reference['energies'].values():self.assertGreater(abs(value),1e-8)
        for evaluator in (AxialRhoTensorFockFused,AxialRhoTensorFockReal,AxialRhoTensorFockBatch):
            with self.subTest(implementation=evaluator.__name__):
                migrated=evaluator(self.space,**options).evaluate(self.normal)
                for output in ('energy_mev','energies','potentials','matrices','local_energy','rearrangement'):
                    with self.subTest(output=output):self.assert_nested_close(migrated[output],reference[output])
                for error in ('local_energy_error','imaginary_error','hermitian_error'):
                    self.assertLess(migrated['diagnostics'][error],2e-10)

    def test_pion_complete_evaluate_matches_dense_radial_reference(self):
        from finite_nucleus.axial.axial_pion import AxialPionPV
        options=dict(multipole_max=3,orbital_batch=2)
        reference=AxialPionPV(self.space,radial_backend='dense',**options).evaluate(self.normal)
        migrated=AxialPionPV(self.space,radial_backend='python',**options).evaluate(self.normal)
        self.assertEqual(migrated['diagnostics']['radial_backend'],'python')
        for output in ('exchange_bare_mev','exchange_contact_mev'):self.assertGreater(abs(reference[output]),1e-8)
        for output in ('energy_mev','exchange_bare_mev','exchange_contact_mev','direct_mev',
                       'potentials','exchange_matrices','rearrangement','density'):
            with self.subTest(output=output):self.assert_nested_close(migrated[output],reference[output])
        for error in ('local_energy_error','imaginary_error','hermitian_error'):
            self.assertLess(migrated['diagnostics'][error],2e-10)

    def test_gogny_reports_actual_and_requested_pairing_threads(self):
        from finite_nucleus.axial.axial_dirac_gogny import AxialDiracGognyPairing
        with AxialDiracGognyPairing(self.space,threads=4,quadrature_order=12) as pairing:
            settings=pairing.settings()
            self.assertEqual(settings['pairing_threads'],1)
            self.assertEqual(settings['requested_pairing_threads'],4)


if __name__=='__main__':unittest.main()
