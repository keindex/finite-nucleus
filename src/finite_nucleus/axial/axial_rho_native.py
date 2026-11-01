"""NumPy complex scalar rho projection and rearrangement contractions."""
import numpy as np

def _array(value,complex_=False,check_finite=True):
    if not complex_ and np.iscomplexobj(value): raise ValueError('Real input required')
    result=np.ascontiguousarray(value,dtype=np.complex128 if complex_ else np.float64)
    if check_finite and not np.all(np.isfinite(result)): raise ValueError('Finite arrays required')
    return result

def current(basis,source):
    b,s=_array(basis),_array(source)
    if b.ndim!=3 or s.ndim!=3 or b.shape[:2]!=s.shape[:2] or b.shape[1]!=4 or min(*b.shape,*s.shape)<1:
        raise ValueError('Require real (points,4,target/source) waves')
    from .axial_rho_fock_reference import vector_vertices
    from .axial_rho_contact import contact_vertices
    vertices=dict(vector=vector_vertices(),electric=np.asarray([v for weight,v in contact_vertices() if weight==-1]),
                  magnetic=np.asarray([v for weight,v in contact_vertices() if weight==2]))
    result={name:np.einsum('pio,vij,pja->poav',s,vertex,b,optimize=True) for name,vertex in vertices.items()}
    if not all(np.all(np.isfinite(a)) for a in result.values()):raise FloatingPointError('Nonfinite currents')
    return result

def project(cv,cd,ci,vector,current,r,wt,g,c,*,_prepared_currents=False):
    cv,cd,ci=(_array(v,True) for v in (cv,cd,ci))
    # Internal use only: current() already checked each complete source batch.
    # Dtype/contiguity conversion and every shape check remain active here.
    vector,current=(_array(v,True,check_finite=not _prepared_currents) for v in (vector,current))
    r,wt,g,c=(_array(v) for v in (r,wt,g,c))
    if vector.ndim!=5 or vector.shape[-1]!=4 or min(vector.shape)<1: raise ValueError('Vector shape must be (nr,nt,no,na,4)')
    nr,nt,no,na,_=vector.shape
    if (current.shape!=(nr,nt,no,na,3) or cv.shape!=(nt,1,4) or cd.shape!=(nt,1,3)
        or ci.shape!=(nt,1,3) or r.shape!=(nr,) or wt.shape!=(nt,) or g.shape!=(nr,nt)
        or c.shape!=(nr,nt) or np.any(r<=0)): raise ValueError('Inconsistent scalar projection shapes')
    tv=np.einsum('tqv,rtoav->rtoqa',cv,vector,optimize=True)
    td=np.einsum('tqv,rtoav->rtoqa',cd,current,optimize=True)
    ti=np.einsum('tqv,rtoav->rtoqa',ci,current,optimize=True)
    fv=2*np.pi*r[:,None,None,None]**2*np.einsum('t,rt,rtoqa->roqa',wt,g,tv,optimize=True)
    fd=2*np.pi*r[:,None,None,None]**2*np.einsum('t,rt,rtoqa->roqa',wt,c,td,optimize=True)
    fi=2*np.pi*r[:,None,None,None]*np.einsum('t,rt,rtoqa->roqa',wt,c,ti,optimize=True)
    return tv,td,ti,fv,fd,fi

def local(tv,td,ti,pd,pi,dv,pv,rho,occ,r,g,c,factor):
    tv,td,ti,pd,pi,dv,pv=(_array(v,True) for v in (tv,td,ti,pd,pi,dv,pv))
    rho,occ,r,g,c=(_array(v) for v in (rho,occ,r,g,c))
    if tv.ndim!=5 or tv.shape[3]!=1 or min(tv.shape)<1: raise ValueError('Scalar current shape required')
    nr,nt,no,_,na=tv.shape
    if (td.shape!=tv.shape or ti.shape!=tv.shape or any(v.shape!=(nr,no,1,na) for v in (pd,pi,dv,pv))
        or rho.shape!=(na,na) or occ.shape!=(no,) or r.shape!=(nr,) or g.shape!=(nr,nt) or c.shape!=g.shape
        or np.any(r<=0) or not np.isfinite(factor)): raise ValueError('Inconsistent local contraction shapes')
    def contraction(moment,propagated):
        return np.real(np.sum(moment.conj()*(propagated@rho)[:,None]*occ[None,None,:,None,None],axis=(2,3,4)))
    return (factor*c*(contraction(td,pd)+contraction(ti,pi)/r[:,None]),
            factor*g*contraction(tv,pi),factor*c*(contraction(td,dv)+contraction(ti,pv)/r[:,None]))
