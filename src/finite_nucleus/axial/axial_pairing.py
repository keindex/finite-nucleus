"""TMR upper-component singlet pairing in the axial isotropic-HO space.

Independent Cartesian relative-coordinate Gaussian integration. No vendor
Talmi-Moshinsky routines, diagonal BCS approximation, or spherical averaging.
Kappa is symmetric in the physical time-reversed positive-Omega basis.
"""
from collections.abc import Mapping
import hashlib
import json
import os
from pathlib import Path
import tempfile
from time import perf_counter
import numpy as np
import scipy
from scipy.special import roots_hermite, roots_laguerre, eval_genlaguerre, gammaln
from finite_nucleus.basis.spherical_angular import orbital_l, spinor_spherical_harmonic


def folded_hermite(order):
    """Exact reflection folding; retain the zero node once, positive nodes twice."""
    x, w = roots_hermite(order)
    select = x >= 0
    return x[select], w[select]*np.where(x[select] > 0, 2., 1.)


class AxialTMRPairing:
    def __init__(self, space, *, G=728., a_squared=.415, strength=1., extra_order=0, quadrature='folded', cache_directory=None,
                 backend='auto', threads=1):
        start = perf_counter()
        if (not all(np.isfinite(v) for v in (G, a_squared, strength))
                or min(G, a_squared) <= 0 or strength < 0):
            raise ValueError("Require finite G,a^2>0 and strength>=0")
        if isinstance(extra_order, bool) or not isinstance(extra_order, (int, np.integer)) or extra_order < 0:
            raise ValueError("extra_order must be a nonnegative integer")
        if backend not in ('auto', 'python', 'fortran'):
            raise ValueError('Pairing backend must be python or auto (legacy fortran is accepted)')
        if isinstance(threads, bool) or not isinstance(threads, (int, np.integer)) or not 1 <= threads <= 256:
            raise ValueError('Pairing threads must be an integer in [1,256]')
        self.backend = 'python'
        self.threads = 1
        self.G, self.a_squared, self.strength = float(G), float(a_squared), float(strength)
        if quadrature not in ('full', 'folded'):
            raise ValueError('Pairing quadrature must be full or folded')
        self.quadrature_representation = quadrature
        self.cache_status = 'disabled' if cache_directory is None else 'miss'
        self.cache_file = None
        self.dimensions = {k: h.shape[0] for k, h in space.kinetic.items()}
        self.upper_indices = {key: np.array([i+n for i, j, nu in sectors.values() for n in range(nu)], dtype=int)
                              for key, sectors in space.sectors.items()}
        # Extract exp(-R^2/b^2) from each amplitude and combine the relative
        # HO Gaussian with P(s). Remaining integrands are polynomials.
        N, b = space.shells, space.b
        qrel, qrho, qz = N+1+extra_order, N+1+extra_order, 2*N+1+extra_order
        x, wx = roots_hermite(qrel)
        hx, hw = folded_hermite(qrel) if quadrature == 'folded' else (x, wx)
        xx, yy, zz = np.meshgrid(hx, hx, x, indexing="ij")
        relative_weights = (hw[:, None, None]*hw[None, :, None]*wx[None, None, :]).ravel()
        ae = np.sqrt(a_squared*b*b/(a_squared+b*b))
        dx, dy, dz = [ae*v.ravel()[None, :] for v in (xx, yy, zz)]
        xp, wp = roots_laguerre(qrho)
        uz, wz = folded_hermite(qz) if quadrature == 'folded' else roots_hermite(qz)
        rp, rz = np.meshgrid(b*np.sqrt(xp/2), b*uz/np.sqrt(2), indexing="ij")
        rp, rz = rp.ravel()[:, None], rz.ravel()[:, None]
        self.rank = len(rp)
        outer_weights = np.sqrt(np.pi*b**3/(2*np.sqrt(2))*(wp[:, None]*wz[None, :]).ravel())
        prefactor = (ae/np.sqrt(a_squared))**3/np.pi**1.5
        self.quadrature = {"relative_hermite": qrel, "cm_laguerre": qrho, "cm_hermite": qz}
        metadata = None
        if cache_directory is not None:
            source = Path(__file__).resolve().parent.parent
            metadata = json.dumps(dict(schema=2, shells=N, b=b, a_squared=float(a_squared), extra_order=extra_order,
                quadrature=quadrature, numpy=np.__version__, scipy=scipy.__version__,
                backend=self.backend,
                sources={name: hashlib.sha256((source/name).read_bytes()).hexdigest()
                         for name in ('axial/axial_pairing.py', 'axial/axial_hartree.py',
                                      'basis/spherical_angular.py', 'basis/radial.py')},
                sectors=[(key, list(sectors.items())) for key, sectors in space.sectors.items()]), sort_keys=True, default=int)
            directory = Path(cache_directory)
            directory.mkdir(parents=True, exist_ok=True)
            self.cache_file = directory/('tmr-v1-'+hashlib.sha256(metadata.encode()).hexdigest()+'.npz')
            if self.cache_file.exists():
                self._read_cache(metadata)
                self.cache_status = 'hit'
                self.setup_seconds = perf_counter()-start
                return

        self._construct_python(space, b, rp, rz, dx, dy, dz, relative_weights,
                               prefactor, outer_weights, quadrature)
        if max(self.imaginary_error, self.symmetry_error) > 1e-10:
            raise RuntimeError("Axial singlet integral violates reality/symmetry")
        if self.cache_file is not None:
            self._write_cache(metadata)
        self.setup_seconds = perf_counter()-start

    def _construct_python(self, space, b, rp, rz, dx, dy, dz, relative_weights, prefactor, outer_weights, quadrature):
        def coordinates(xv, yv, zv):
            r2 = (xv*xv+yv*yv+zv*zv)/b**2
            cosine = np.divide(zv, b*np.sqrt(r2), out=np.zeros_like(r2), where=r2 > 0)
            return r2, np.arccos(np.clip(cosine, -1., 1.)), np.arctan2(yv, xv)

        coord1, coord2 = coordinates(rp+dx, dy, rz+dz), coordinates(rp-dx, -dy, rz-dz)
        self.factors = {}
        self.imaginary_error = self.symmetry_error = 0.
        for key, sectors in space.sectors.items():
            m2 = key[0]
            nu_total = len(self.upper_indices[key])
            if nu_total == 0:
                self.factors[key] = np.zeros((self.rank, 0, 0))
                continue
            waves = []
            for r2, theta, phi in (coord1, coord2):
                columns = []
                for k, (i, j, nu) in sectors.items():
                    if nu == 0:
                        continue
                    l = orbital_l(k)
                    angular = spinor_spherical_harmonic(k, m2, theta, phi)
                    for n in range(nu):
                        norm = np.exp(.5*(np.log(2)+gammaln(n+1)-gammaln(n+l+1.5)))/b**1.5
                        radial = norm*r2**(l/2)*eval_genlaguerre(n, l+.5, r2)
                        columns.append(radial[:, :, None]*angular)
                waves.append(np.stack(columns, axis=-1))
            left, right = waves
            factor = np.zeros((self.rank, nu_total, nu_total), dtype=complex if quadrature == 'full' else float)
            # Each CM node is a small compiled BLAS product over relative
            # coordinates and spin. Python does not loop over matrix elements.
            spin_weights = np.repeat(relative_weights, 2)[:, None]
            for q in range(self.rank):
                a = left[q].reshape(-1, nu_total)
                c = right[q].reshape(-1, nu_total)
                if quadrature == 'full':
                    factor[q] = a.T @ (spin_weights*c.conj())
                else:
                    # y reflection is complex conjugation. Full relative
                    # inversion exchanges the two endpoints, so x reflection
                    # is restored by the final matrix symmetrization. CM z
                    # reflection is even within a fixed Omega/parity block.
                    factor[q] = a.real.T @ (spin_weights*c.real)+a.imag.T @ (spin_weights*c.imag)
            factor *= (prefactor*outer_weights)[:, None, None]
            self.imaginary_error = max(self.imaginary_error, float(np.max(np.abs(factor.imag))))
            # A half-x integral need not be symmetric before reconstruction.
            if quadrature == 'full':
                self.symmetry_error = max(self.symmetry_error, float(np.max(np.abs(factor-factor.transpose(0, 2, 1)))))
            self.factors[key] = np.ascontiguousarray((factor.real+factor.real.transpose(0, 2, 1))*.5)

    def _read_cache(self, metadata):
        try:
            with np.load(self.cache_file, allow_pickle=False) as saved:
                if str(saved['metadata']) != metadata:
                    raise ValueError('metadata mismatch')
                factors = {}
                for key, indices in self.upper_indices.items():
                    name = f'factor_{key[0]}_{key[1]}'
                    value = saved[name]
                    if (value.dtype != np.dtype('float64') or value.shape != (self.rank, len(indices), len(indices))
                            or not np.all(np.isfinite(value))
                            or hashlib.sha256(value.tobytes()).hexdigest() != str(saved[name+'_sha256'])
                            or not np.allclose(value, value.transpose(0, 2, 1), atol=1e-14, rtol=0)):
                        raise ValueError('invalid factor '+name)
                    factors[key] = np.ascontiguousarray(value)
                imaginary, symmetry = float(saved['imaginary_error']), float(saved['symmetry_error'])
                if not np.all(np.isfinite([imaginary, symmetry])) or min(imaginary, symmetry) < 0 or max(imaginary, symmetry) > 1e-10:
                    raise ValueError('invalid diagnostics')
                self.factors, self.imaginary_error, self.symmetry_error = factors, imaginary, symmetry
        except Exception as exc:
            raise ValueError(f'Invalid TMR cache {self.cache_file}: {exc}') from exc

    def _write_cache(self, metadata):
        payload = dict(metadata=metadata, imaginary_error=self.imaginary_error, symmetry_error=self.symmetry_error)
        for key, value in self.factors.items():
            name = f'factor_{key[0]}_{key[1]}'
            payload[name] = value
            payload[name+'_sha256'] = hashlib.sha256(value.tobytes()).hexdigest()
        # Atomic replacement keeps concurrent readers away from partial files.
        with tempfile.NamedTemporaryFile(dir=self.cache_file.parent, suffix='.npz', delete=False) as stream:
            temporary = Path(stream.name)
        try:
            np.savez_compressed(temporary, **payload)
            os.replace(temporary, self.cache_file)
        finally:
            temporary.unlink(missing_ok=True)

    def _validate(self, matrices):
        if not isinstance(matrices, Mapping) or matrices.keys() != self.dimensions.keys():
            raise ValueError("Require every constructor Omega/parity block")
        out = {}
        for key, dimension in self.dimensions.items():
            value = matrices[key]
            if np.iscomplexobj(value):
                raise ValueError("Require real symmetric matrices")
            value = np.asarray(value, dtype=float)
            if (value.shape != (dimension, dimension) or not np.all(np.isfinite(value))
                    or not np.allclose(value, value.T, atol=1e-11, rtol=1e-10)):
                raise ValueError(f"Invalid matrix in block {key}")
            out[key] = (value+value.T)*.5
        return out

    def apply(self, kappa):
        blocks = self._validate(kappa)
        source = np.zeros(self.rank)
        for key, factor in self.factors.items():
            indices = self.upper_indices[key]
            if len(indices):
                source += factor.reshape(self.rank, -1) @ blocks[key][np.ix_(indices, indices)].ravel()
        source *= self.G*self.strength
        result = {}
        for key, factor in self.factors.items():
            indices = self.upper_indices[key]
            mat = np.zeros((self.dimensions[key],)*2)
            if len(indices):
                mat[np.ix_(indices, indices)] = (source @ factor.reshape(self.rank, -1)).reshape(len(indices), len(indices))
            result[key] = mat
        return result

    def energy(self, kappa, delta=None):
        kappa = self._validate(kappa)
        delta = self.apply(kappa) if delta is None else self._validate(delta)
        return float(-sum(np.sum(kappa[key]*delta[key]) for key in kappa))

    def settings(self):
        return {"pairing_force": "TMR", "pairing_components": "upper", "pairing_spin": "singlet",
                "pairing_G_mev_fm3": self.G, "pairing_a_squared_fm2": self.a_squared,
                "pairing_strength": self.strength, "pairing_quadrature": self.quadrature,
                "pairing_quadrature_representation": self.quadrature_representation,
                "pairing_cache": self.cache_status,
                "pairing_backend": self.backend, "pairing_threads": self.threads,
                "pairing_factor_rows": self.rank, "pairing_setup_seconds": self.setup_seconds,
                "pairing_integral_imaginary_error": self.imaginary_error,
                "pairing_integral_symmetry_error": self.symmetry_error}
