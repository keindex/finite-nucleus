"""Checked NumPy multipole plans for scalar rho tensor contractions."""
import numpy as np
from finite_nucleus.constants import HBARC
from . import axial_rho_real_native as contractions

BACKENDS=('auto','python','reference','compact','recursive','fused','real','batch')


def available():return True


def resolve_backend(requested):
    if requested not in BACKENDS:raise ValueError('Unknown rho tensor backend')
    return 'batch' if requested in ('auto','python') else requested


def array(value):
    if np.iscomplexobj(value):raise ValueError('Real inputs required')
    result=np.ascontiguousarray(value,dtype=float)
    if not np.all(np.isfinite(result)):raise ValueError('Finite inputs required')
    return result


class Plan:
    def __init__(self,plans,radial,angular_points):
        self.nr,self.nt,self.np,self.radial=len(radial.r),angular_points,len(plans),radial
        self.plans=[]
        for kind,ell,metric,cv,cd,ci in plans:
            if kind not in ('electric','magnetic') or ell not in radial.ells:raise ValueError('Invalid multipole plan')
            self.plans.append((kind,ell,-HBARC*metric,*[array(a) for a in (cv,cd,ci)]))

    def apply(self,basis,source,wt,g,c,rho,occ):
        b,s,wt,g,c,rho,occ=map(array,(basis,source,wt,g,c,rho,occ))
        nr,nt=self.nr,self.nt
        if b.ndim!=3 or s.ndim!=3 or b.shape[:2]!=(nr*nt,4) or s.shape[:2]!=b.shape[:2]:
            raise ValueError('Full real Dirac waves required')
        na,no=b.shape[-1],s.shape[-1]
        if min(na,no)<1 or wt.shape!=(nt,) or g.shape!=(nr,nt) or c.shape!=g.shape or rho.shape!=(na,na) or occ.shape!=(no,):
            raise ValueError('Inconsistent batch shapes')
        if np.max(np.abs(rho-rho.T))>2e-12:raise ValueError('Symmetric target density required')
        matrices=np.zeros((4,na,na));local=np.zeros((4,nr,nt))
        currents={name:value.reshape(nr,nt,*value.shape[1:]) for name,value in contractions.current(b,s).items()}
        weight=self.radial.w[:,None,None,None]
        for kind,ell,factor,cv,cd,ci in self.plans:
            tv,td,ti,fv,fd,fi=contractions.project(cv,cd,ci,currents['vector'],currents[kind],self.radial.r,wt,g,c)
            xd=np.stack((weight*fd,np.zeros_like(fd)),axis=-1)[None]
            xi=np.stack((weight*fi,weight*fv),axis=-1)[None]
            propagated_d,propagated_i=self.radial.apply(xd,xi,(ell,))
            pd,pi,dv,pv=propagated_d[0,...,0],propagated_i[0,...,0],propagated_d[0,...,1],propagated_i[0,...,1]
            def contract(left,right):
                return factor*left.reshape(-1,na).T@(right*weight*occ[None,:,None,None]).reshape(-1,na)
            index=0 if kind=='electric' else 1
            matrices[index]+=contract(fd,pd)+contract(fi,pi)
            matrices[2]+=contract(fv,pi);matrices[3]+=contract(fd,dv)+contract(fi,pv)
            ett,evl,evr=contractions.local(tv,td,ti,pd,pi,dv,pv,rho,occ,self.radial.r,g,c,factor)
            local[index]+=ett;local[2]+=evl;local[3]+=evr
        if not np.all(np.isfinite(matrices)) or not np.all(np.isfinite(local)):raise FloatingPointError('Nonfinite batch result')
        return matrices,local
