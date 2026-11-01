"""O(nr) discrete radial Green action with optional high-order cusp correction."""
import numpy as np
from scipy.special import ive, kve
from finite_nucleus.numerics.radial import radial_propagator


class RadialGreen:
    def __init__(self, r, ells, mass, *, backend='python', cusp_order=2):
        r=np.asarray(r,float)
        self.r, self.ells = np.asarray(r, float), np.asarray(ells, int)
        if (self.r.ndim != 1 or len(self.r) < 2 or np.any(self.r <= 0) or np.any(np.diff(self.r) <= 0)
                or not np.allclose(np.diff(self.r), self.r[1]-self.r[0], rtol=1e-10, atol=1e-12)
                or self.ells.ndim != 1 or np.any(self.ells < 0) or not np.isfinite(mass) or mass < 0):
            raise ValueError('Require positive uniform radial grid, nonnegative multipoles/mass')
        if backend not in ('python', 'auto', 'fortran', 'dense'):
            raise ValueError('Radial backend must be python or dense')
        self.backend, self.mass = ('dense' if backend=='dense' else 'python'), mass
        if cusp_order not in (2, 4):
            raise ValueError('Supported cusp correction orders are 2 and 4')
        self.cusp_order = cusp_order
        self.diagonal, self.down, self.up = [np.zeros((len(self.ells), len(r))) for _ in range(3)]
        self.correction = -(r[1]-r[0])/(12*r*r)
        for i, l in enumerate(self.ells):
            if mass == 0:
                self.diagonal[i] = 1/((2*l+1)*r)
                self.down[i, :-1] = (r[:-1]/r[1:])**(l+1)
                self.up[i, 1:] = (r[:-1]/r[1:])**l
            else:
                x = mass*r
                iv, kv = ive(l+.5, x)/np.sqrt(r), kve(l+.5, x)/np.sqrt(r)
                decay = np.exp(-np.diff(x))
                self.diagonal[i] = iv*kv
                self.down[i, :-1] = kv[1:]/kv[:-1]*decay
                self.up[i, 1:] = iv[:-1]/iv[1:]*decay
        if not all(np.all(np.isfinite(a)) for a in (self.diagonal, self.down, self.up)):
            raise ValueError('Multipoles exceed stable scaled-Bessel range')
        self.kernels = (np.array([radial_propagator(r, int(l), mass) for l in self.ells]) if backend == 'dense' else None)
        if cusp_order == 4:
            self.high_diagonal, self.high_off = self._fourth_coefficients()

    def _fourth_coefficients(self):
        # Euler--Maclaurin split at r=r': add h^4/720 times
        # [m^2+L(L+1)/r^2+3*d2/dr2+6/r*d/dr] applied to the source f.
        # x contains quadrature weights and r^2. A symmetric compact matrix
        # represents 3/r*d2(r*f)/dr2; finite-box endpoint tails are checked.
        r, h = self.r, self.r[1]-self.r[0]
        diagonal = (h**3/720*(self.mass**2+self.ells[:, None]*(self.ells[:, None]+1)/r**2)-h/120)/r**2
        # For regular L=2 f=c*r^2+O(r^4), the next EM cusp jump is
        # 144*c/r^2: B6/6! times it leaves h^6*c/(210*r^2).
        # Remove this nonuniform origin term with a symmetric diagonal.
        diagonal[self.ells == 2] -= h**5/(210*r**6)
        # L=3 f=c*r^3: the EM6 and EM8 origin terms are
        # +(2/63)c*h^6/r -(1/210)c*h^8/r^3, respectively.
        diagonal[self.ells == 3] += -2*h**5/(63*r**6)+h**7/(210*r**8)
        off = h/(240*r[:-1]*r[1:])
        return np.ascontiguousarray(diagonal), np.ascontiguousarray(off)

    def _fourth_order(self, x):
        diagonal, off = self.high_diagonal, self.high_off
        result = diagonal[:, :, None]*x
        result[:, :-1] += off[None, :, None]*x[:, 1:]
        result[:, 1:] += off[None, :, None]*x[:, :-1]
        return result

    def apply(self, source):
        source = np.asarray(source)
        if source.shape[:2] != self.diagonal.shape or not np.all(np.isfinite(source)):
            raise ValueError('Source leading dimensions must be (multipoles,radial)')
        if np.iscomplexobj(source):
            return self.apply(source.real)+1j*self.apply(source.imag)
        shape = source.shape
        x = np.ascontiguousarray(source, dtype=float).reshape(*shape[:2], -1)
        if self.backend == 'dense':
            y = self.kernels @ x
            if self.cusp_order == 4:
                y += self._fourth_order(x)
            return y.reshape(shape)
        y=(self.diagonal+self.correction[None,:])[:,:,None]*x
        lower=np.zeros_like(x[:,0]);upper=np.zeros_like(lower)
        for j in range(1,len(self.r)):
            lower=self.down[:,j-1,None]*(lower+self.diagonal[:,j-1,None]*x[:,j-1])
            y[:,j]+=lower
        for j in range(len(self.r)-2,-1,-1):
            upper=self.up[:,j+1,None]*(upper+self.diagonal[:,j+1,None]*x[:,j+1])
            y[:,j]+=upper
        if self.cusp_order == 4:y+=self._fourth_order(x)
        return y.reshape(shape)
