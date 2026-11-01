"""Full GG/GF/FG/FF Gogny pairing in the finite axial Dirac HO basis.

The antisymmetric pair Gram retains Pauli-spin exchange and both Kramers
partners. Python polynomial Gaussian integrals retain every Cartesian spin
channel and the physical lower-component phase.
"""
from time import perf_counter
import numpy as np
from .axial_pairing import AxialTMRPairing
from finite_nucleus.pairing.pairing import D1S, GognyParameters
from .axial_dirac_gogny_native import native_gram


class AxialDiracGognyPairing:
    components='dirac'
    _validate=AxialTMRPairing._validate
    energy=AxialTMRPairing.energy

    def __init__(self,space,*,parameters=D1S,strength=1.,quadrature_order=32,threads=1):
        if not isinstance(parameters,GognyParameters) or not np.isfinite(strength) or strength<0:
            raise ValueError('Require GognyParameters and finite nonnegative strength')
        if isinstance(threads,(bool,np.bool_)) or not isinstance(threads,(int,np.integer)) or not 1<=threads<=64:
            raise ValueError('threads must be an integer in [1,64]')
        tick=perf_counter();self.dimensions={k:len(h) for k,h in space.kinetic.items()}
        self.parameters,self.strength=parameters,float(strength)
        self.requested_threads=int(threads)
        self.threads=1
        self.gram,self.entries,self.native=native_gram(space,parameters=parameters,quadrature_order=quadrature_order,components=self.components)
        self._closed=False;self.setup_seconds=perf_counter()-tick
        expected=[(k,i,j) for k,d in self.dimensions.items() for i in range(d) for j in range(d)]
        if self.entries!=expected:raise RuntimeError('Pair Gram packing order differs')
        if not np.all(np.isfinite(self.gram)) or np.max(np.abs(self.gram-self.gram.T))>2e-10:
            raise RuntimeError('Pair Gram is not finite symmetric')

    def _pack(self,blocks):return np.concatenate([blocks[k].ravel() for k in self.dimensions])

    def _unpack(self,vector):
        out={};offset=0
        for k,d in self.dimensions.items():
            value=vector[offset:offset+d*d].reshape(d,d);out[k]=(value+value.T)*.5;offset+=d*d
        return out

    def apply(self,kappa):
        if self._closed:raise RuntimeError('Dirac Gogny evaluator is closed')
        source=self._pack(self._validate(kappa))
        return self._unpack(-.5*self.strength*(self.gram@source))

    def apply_species(self,kappas):
        if self._closed:raise RuntimeError('Dirac Gogny evaluator is closed')
        if kappas.keys()!={0,1}:raise ValueError('Require both species')
        source=np.stack([self._pack(self._validate(kappas[t])) for t in (0,1)])
        result=-.5*self.strength*(source@self.gram.T)
        return {t:self._unpack(result[t]) for t in (0,1)}

    def settings(self):
        return dict(pairing_force='Gogny-D1S',pairing_components=self.components,pairing_spin='full',
            pairing_strength=self.strength,pairing_backend='python-cartesian-gaussian-gram',
            pairing_threads=self.threads,requested_pairing_threads=self.requested_threads,pairing_species_batch=True,
            pairing_parameters={n:list(getattr(self.parameters,n)) for n in ('mu','W','B','H','M')},
            pairing_setup_seconds=self.setup_seconds,pairing_native_setup_seconds=self.native['native_setup_seconds'],
            pairing_native_gram_seconds=self.native['native_gram_seconds'],
            pairing_transform_orthogonality_error=self.native['transform_error'],
            pairing_library_sha256=self.native['library_sha256'],pairing_gram_bytes=self.gram.nbytes)

    def close(self):
        self._closed=True;self.gram=np.empty((0,0))

    def __enter__(self):return self
    def __exit__(self,*args):self.close()
