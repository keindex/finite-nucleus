"""Linear-cost action of the same distributional kernels as derivative_radial.

K=a(r_<)b(r_>) is propagated using scaled Bessel ratios, avoiding overflow.
The derivative block shares two sweeps. Diagonal delta and compact cusp
corrections are added explicitly, including the transpose of the left term.
"""
from numbers import Integral
import numpy as np
from scipy.special import ive,kve

class DerivativeGreen:
    def __init__(self,r,w,ells,mass,*,cusp_correction=True):
        r=np.asarray(r,float); w=np.asarray(w,float); ells=tuple(ells)
        if (r.ndim!=1 or len(r)<2 or w.shape!=r.shape or not np.all(np.isfinite(r))
                or not np.all(np.isfinite(w)) or np.any(r<=0) or np.any(w<=0) or np.any(np.diff(r)<=0)
                or not np.isfinite(mass) or mass<0 or not ells
                or any(isinstance(l,(bool,np.bool_)) or not isinstance(l,Integral) or l<0 for l in ells)
                or len(set(ells))!=len(ells)):
            raise ValueError('Need increasing positive radial grid/weights and unique nonnegative integer multipoles')
        if not isinstance(cusp_correction,(bool,np.bool_)): raise ValueError('Cusp correction must be boolean')
        self.r=r.copy(); self.w=w.copy(); self.ells=ells; self.cache={}
        nr=len(r); shape=(len(ells),nr)
        diagonal,down,up,ll,rr,mixed=[np.zeros(shape) for _ in range(6)]
        value=np.zeros(nr); cols=np.tile(np.arange(nr)[:,None],(1,3)); cv=np.zeros((nr,3))
        mixed[:]=1/(w*r*r)
        if cusp_correction:
            h=r[1]-r[0]; atol=2e-12*max(1.,float(r[-1]))
            if (nr<3 or not np.allclose(r,h*np.arange(1,nr+1),rtol=2e-12,atol=atol)
                or not np.allclose(w[:-1],h,rtol=2e-12,atol=atol)
                or not (np.isclose(w[-1],h,rtol=2e-12,atol=atol) or np.isclose(w[-1],h/2,rtol=2e-12,atol=atol))):
                raise ValueError('Cusp correction requires uniform r=h,2h,... and weights h (optional half endpoint)')
            value[:]=-h/(12*r*r)
            for i in range(nr):
                if i==0: ix=[0,1,2]; coefficients=np.array([-3.,4.,-1.])/(2*h)
                elif i==nr-1: ix=[nr-3,nr-2,nr-1]; coefficients=np.array([1.,-4.,3.])/(2*h)
                else: ix=[i-1,i,i+1]; coefficients=np.array([-1.,0.,1.])/(2*h)
                cols[i]=ix; cv[i]=h*h/(12*r[i]**2)*coefficients/w[ix]
        for index,l in enumerate(ells):
            if mass==0:
                diagonal[index]=1/((2*l+1)*r)
                down[index,:-1]=(r[:-1]/r[1:])**(l+1)
                up[index,1:]=(r[:-1]/r[1:])**l
                ll[index]=l/r; rr[index]=-(l+1)/r
            else:
                x=mass*r; iv=ive(l+.5,x); kv=kve(l+.5,x); decay=np.exp(-np.diff(x))
                diagonal[index]=iv*kv/r
                down[index,:-1]=kv[1:]/kv[:-1]*np.sqrt(r[:-1]/r[1:])*decay
                up[index,1:]=iv[:-1]/iv[1:]*np.sqrt(r[1:]/r[:-1])*decay
                ll[index]=mass*ive(l+1.5,x)/iv+l/r
                rr[index]=-mass*kve(l+1.5,x)/kv+l/r
            if cusp_correction: mixed[index]+=h/(12*r*r)*(mass*mass+l*(l+1)/(r*r))
        self.coefficients=tuple(np.ascontiguousarray(a) for a in (diagonal,down,up,ll,rr,mixed))
        self.value=np.ascontiguousarray(value); self.cols=np.ascontiguousarray(cols+1,dtype=np.int32); self.cv=np.ascontiguousarray(cv)
        if not all(np.all(np.isfinite(a)) for a in (*self.coefficients,self.cv)):
            raise FloatingPointError('Multipoles/grid exceed stable scaled-Bessel range')

    @property
    def storage_bytes(self):
        return sum(a.nbytes for a in (*self.coefficients,self.value,self.cols,self.cv)) + sum(a.nbytes for plan in self.cache.values() for a in plan)

    def prepare(self,ells):
        """Prepare an immutable subset before concurrent apply calls."""
        selected=tuple(ells)
        if not selected or any(l not in self.ells for l in selected):
            raise ValueError('Require available radial multipoles')
        if selected not in self.cache:
            ix=[self.ells.index(l) for l in selected]
            self.cache[selected]=tuple(np.ascontiguousarray(a[ix]) for a in self.coefficients)

    def apply(self,xd,xi,ells=None):
        """Return (mixed@xd+left@xi, right@xd+value@xi); inputs include dr weights."""
        xd=np.asarray(xd); xi=np.asarray(xi); selected=self.ells if ells is None else tuple(ells)
        if (xd.shape!=xi.shape or xd.ndim<2 or xd.shape[:2]!=(len(selected),len(self.r))
                or not selected or any(l not in self.ells for l in selected)
                or not np.all(np.isfinite(xd)) or not np.all(np.isfinite(xi))):
            raise ValueError('Finite source leading dimensions must be (selected multipoles,radial)')
        if np.iscomplexobj(xd) or np.iscomplexobj(xi):
            rd,ri=self.apply(xd.real,xi.real,selected); id,ii=self.apply(xd.imag,xi.imag,selected)
            return rd+1j*id,ri+1j*ii
        self.prepare(selected)
        shape=xd.shape; d=np.ascontiguousarray(xd,dtype=float).reshape(*shape[:2],-1)
        i=np.ascontiguousarray(xi,dtype=float).reshape(*shape[:2],-1)
        diagonal,down,up,ll,rr,mixed=self.cache[selected]
        def sweeps(source):
            lower=np.zeros_like(source);upper=np.zeros_like(source)
            for j in range(1,len(self.r)):
                lower[:,j]=down[:,j-1,None]*(lower[:,j-1]+diagonal[:,j-1,None]*source[:,j-1])
            for j in range(len(self.r)-2,-1,-1):
                upper[:,j]=up[:,j+1,None]*(upper[:,j+1]+diagonal[:,j+1,None]*source[:,j+1])
            return lower,upper
        ld,_=sweeps(ll[:,:,None]*d);_,ui=sweeps(rr[:,:,None]*d)
        pd=rr[:,:,None]*ld+ll[:,:,None]*ui+(diagonal*ll*rr+mixed)[:,:,None]*d
        pi=ld+ui+(.5*diagonal*(ll+rr))[:,:,None]*d
        lower,upper=sweeps(i)
        pd+=rr[:,:,None]*lower+ll[:,:,None]*upper+(.5*diagonal*(ll+rr))[:,:,None]*i
        pi+=lower+upper+(diagonal+self.value[None,:])[:,:,None]*i
        for j,columns in enumerate(self.cols-1):
            pd[:,j]+=np.sum(self.cv[j][None,:,None]*i[:,columns],axis=1)
            for k,column in enumerate(columns):
                pi[:,column]+=self.cv[j,k]*d[:,j]
        return pd.reshape(shape),pi.reshape(shape)
