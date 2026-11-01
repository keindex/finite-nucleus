"""NumPy Cartesian currents and contact projection, with legacy module name."""
import numpy as np

def _array(value):
    if np.iscomplexobj(value):raise ValueError('Real arrays required')
    result=np.ascontiguousarray(value,dtype=np.float64)
    if not np.all(np.isfinite(result)):raise ValueError('Finite arrays required')
    return result

def current(basis,source):
    b=_array(basis);s=_array(source)
    if b.ndim!=4 or s.ndim!=4 or b.shape[:3]!=s.shape[:3] or b.shape[0]!=4 or min(*b.shape,*s.shape)<1:
        raise ValueError('Require (4,nr,nt,nb/no) wave arrays')
    vertices=[]
    for sigma in (np.array([[0,1],[1,0]]),np.array([[0,-1],[1,0]]),np.diag([1,-1])):
        vertex=np.zeros((4,4));vertex[:2,:2]=vertex[2:,2:]=sigma
        vertices.append(vertex)
    return np.einsum('crto,qcd,drta->rtqoa',s,np.asarray(vertices),b,optimize=True)

def contact(basis,spin_field,weights):
    b=_array(basis);y=_array(spin_field);w=_array(weights)
    if b.ndim!=4 or b.shape[0]!=4 or min(b.shape)<1 or y.shape!=(*b.shape[1:3],4,4) or w.shape!=b.shape[1:3]:
        raise ValueError('Inconsistent contact field/grid dimensions')
    return np.einsum('crta,rtcd,drtb,rt->ab',b,y,b,w,optimize=True)
