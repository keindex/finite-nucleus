"""NumPy fixed-phase real scalar rho currents and contractions."""
import numpy as np
from . import axial_rho_native as complex_backend


def current(basis,source):
    values=complex_backend.current(basis,source)
    phases={'vector':np.asarray([1,1j,1,1j]),'electric':np.asarray([1,1j,1]),
            'magnetic':np.asarray([1,1j,1])}
    result={}
    for name,value in values.items():
        reduced=value/phases[name]
        if np.max(np.abs(reduced.imag))>2e-13*max(1.,float(np.max(np.abs(reduced)))):
            raise FloatingPointError('Unexpected current phase')
        result[name]=np.ascontiguousarray(reduced.real)
    return result


def project(cv,cd,ci,vector,current,r,wt,g,c,*,_prepared_currents=False):
    for value in (cv,cd,ci,vector,current):
        complex_backend._array(value)
    return tuple(np.ascontiguousarray(value.real) for value in complex_backend.project(
        cv,cd,ci,vector,current,r,wt,g,c,_prepared_currents=_prepared_currents))


def local(tv,td,ti,pd,pi,dv,pv,rho,occ,r,g,c,factor):
    for value in (tv,td,ti,pd,pi,dv,pv):complex_backend._array(value)
    return complex_backend.local(tv,td,ti,pd,pi,dv,pv,rho,occ,r,g,c,factor)
