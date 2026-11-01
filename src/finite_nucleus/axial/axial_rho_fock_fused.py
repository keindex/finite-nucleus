"""Candidate fused NumPy projection and local contractions with rho recursion."""
from .axial_rho_fock_recursive import AxialRhoTensorFockRecursive
from . import axial_rho_native

class AxialRhoTensorFockFused(AxialRhoTensorFockRecursive):
    def _prepare_target(self,basis):
        return None

    def _currents(self,basis,source,transformed):
        return {name:value.reshape(*self.space.shape,*value.shape[1:])
            for name,value in axial_rho_native.current(basis,source).items()}

    def _project(self,cv,cd,ci,currents,kind,g,c):
        s=self.space
        return axial_rho_native.project(cv,cd,ci,currents['vector'],currents[kind],s.r,s.angular_w,g,c,_prepared_currents=True)

    def _local(self,tv,td,ti,pd,pi,dv,pv,rho_target,occ,g,c,factor):
        return axial_rho_native.local(tv,td,ti,pd,pi,dv,pv,rho_target,occ,self.space.r,g,c,factor)

    def evaluate(self,normal):
        value=super().evaluate(normal)
        value['diagnostics']['contraction_backend']='numpy-fused'
        return value
