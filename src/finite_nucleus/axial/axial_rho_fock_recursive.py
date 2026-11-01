"""Candidate: fused TT/VT action with the Python derivative Green."""
import numpy as np
from .axial_rho_fock_compact import AxialRhoTensorFockCompact
from finite_nucleus.numerics.derivative_radial_native import DerivativeGreen
from finite_nucleus.constants import HBARC


class AxialRhoTensorFockRecursive(AxialRhoTensorFockCompact):
    def __init__(self, *args, **kwargs):
        if 'build_dense_kernels' in kwargs:
            raise TypeError('Recursive rho Fock selects its radial representation internally')
        super().__init__(*args, build_dense_kernels=False, **kwargs)
        s=self.space
        self.radial=DerivativeGreen(s.r,s.w,range(self.lmax+1),s.parameters.m_rho/HBARC,
            cusp_correction=kwargs.get('cusp_correction',True))
        for ell in range(self.lmax+1): self.radial.prepare((ell,))
        self.avoided_dense_radial_bytes=self.dense_radial_bytes

    def _propagate(self, ell, fd, fi, fv):
        shape=(len(self.space.r),)+(1,)*(fd.ndim-1)
        weights=self.space.w.reshape(shape)
        xd=np.stack((weights*fd,np.zeros_like(fd)),axis=-1)[None]
        xi=np.stack((weights*fi,weights*fv),axis=-1)[None]
        pd,pi=self.radial.apply(xd,xi,(ell,))
        return pd[0,...,0],pi[0,...,0],pd[0,...,1],pi[0,...,1]

    def evaluate(self, normal):
        value=super().evaluate(normal)
        value['diagnostics'].update(radial_backend='python-recursive',
            radial_storage_bytes=self.radial.storage_bytes,
            discarded_dense_radial_bytes=self.avoided_dense_radial_bytes,
            avoided_dense_radial_bytes=self.avoided_dense_radial_bytes)
        return value
