"""Exact fixed-phase scalar moments; full electric/magnetic TT and both VT."""
import numpy as np
from .axial_rho_fock_recursive import AxialRhoTensorFockRecursive
from . import axial_rho_real_native as native


class AxialRhoTensorFockReal(AxialRhoTensorFockRecursive):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.real_angular={};self.scalar_phase_error=0.

    def _plan(self,m,parity):
        key=m,parity
        if key not in self.real_angular:
            result=[]
            for kind,ell,metric,cv,cd,ci in super()._plan(m,parity):
                phase=1. if kind=='electric' else 1j
                coefficients=[]
                for coefficient,components in ((cv,np.array([1,1j,1,1j])),(cd,np.array([1,1j,1])),(ci,np.array([1,1j,1]))):
                    reduced=coefficient*components/phase
                    error=float(np.max(np.abs(reduced.imag)))/max(1.,float(np.max(np.abs(reduced))))
                    self.scalar_phase_error=max(self.scalar_phase_error,error)
                    if error>2e-13:raise RuntimeError('Weak moments do not share the required phase')
                    coefficients.append(np.ascontiguousarray(reduced.real))
                result.append((kind,ell,metric,*coefficients))
            self.real_angular[key]=result
        return self.real_angular[key]

    def _prepare_target(self,basis):return None

    def _currents(self,basis,source,transformed):
        return {name:value.reshape(*self.space.shape,*value.shape[1:]) for name,value in native.current(basis,source).items()}

    def _project(self,cv,cd,ci,currents,kind,g,c):
        s=self.space
        return native.project(cv,cd,ci,currents['vector'],currents[kind],s.r,s.angular_w,g,c,_prepared_currents=True)

    def _local(self,tv,td,ti,pd,pi,dv,pv,rho_target,occ,g,c,factor):
        return native.local(tv,td,ti,pd,pi,dv,pv,rho_target,occ,self.space.r,g,c,factor)

    def evaluate(self,normal):
        value=super().evaluate(normal)
        value['diagnostics'].update(contraction_backend='numpy-fixed-phase-real',scalar_phase_error=self.scalar_phase_error)
        return value
