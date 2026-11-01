"""Python radial Fock kernels, retaining the historical module import path.

No project-specific shared library or compiler is required. Legacy backend
names native and fortran are accepted as aliases for python.
"""
from numbers import Integral
import os
import numpy as np

_DEFAULT_THREADS = 1


def _threads(value):
    if value is None:
        value = int(os.environ.get("RHF_NUM_THREADS", _DEFAULT_THREADS))
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError("threads must be a positive integer")
    return int(value)


def set_num_threads(threads):
    """Set the legacy thread budget; each radial assembly remains serial.

    RHF_NUM_THREADS overrides this budget. Concurrent Fock plans are scheduled
    by fock_outer_workers on the enclosing functional.
    """
    global _DEFAULT_THREADS
    _DEFAULT_THREADS = _threads(threads)


def native_available():
    """No project-specific native extension is used."""
    return False


def lowrank_fock_available():
    """The factorized-source implementation is included in the Python package."""
    return True


lowrank_grouped_fock_available = lowrank_fock_available
lowrank_grouped_fused_fock_available = lowrank_fock_available
lowrank_grouped_fused_ragged_fock_available = lowrank_fock_available


def backend_info():
    """Describe the actual runtime without probing shared libraries."""
    return {"backend": "python", "available": True, "native_available": False,
            "library": None, "error": None, "assembly_threads": 1,
            "requested_thread_budget": _threads(None),
            "blas_threads": None, "blas_config": None, "abi_version": None,
            "cross_coupling_available": True, "lowrank_fock_available": True,
            "lowrank_grouped_fock_available": True,
            "lowrank_grouped_fused_fock_available": True,
            "lowrank_grouped_fused_ragged_fock_available": True}


def _backend(name):
    if name not in ("auto", "python", "native", "fortran"):
        raise ValueError("backend must be auto, python, native, or fortran")
    return "python"


def _real_array(value, name, ndim=None, check_finite=True):
    raw = np.asarray(value)
    if np.iscomplexobj(raw):
        raise ValueError(f"{name} must be real")
    array = np.ascontiguousarray(raw, dtype=np.float64)
    if ndim is not None and array.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} dimensions")
    if check_finite and not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains nonfinite values")
    return array


class PreparedFock:
    """Static geometry for repeated evaluations of one target/channel block.

    basis: (2,nr,dim), propagators: (nL,nr,nr), w: (nr,).
    indices: integer (nterms,6), each row [group,L,sa,sc,sb,sd], all zero-based.
    coefficients: (nterms,), including angular metric and optional isospin.
    scale: normally +HBARC for sigma, -HBARC for omega/rho/Coulomb.

    evaluate takes density[group,sc,sd,r,rprime] and the left coupling g[r].
    Optional g_right[rprime] gives g(r)*g_right(rprime); omitted, it uses
    g(r)*g(rprime). Coupling units are
    determined by the caller's operator (e.g. a tensor vertex may include
    hbar*c/(2*M)); no mass/derivative factors are added by this kernel.
    A directed cross-coupling result is not forced to be symmetric.
    Density includes occupation per magnetic substate, never an extra 2*j+1:
    the angular coefficients already contain the internal m_c sum.
    Arrays supplied as static geometry must not be mutated while in use.
    check_finite=False skips scans of dynamic density/g only; use it when the
    enclosing solver already validates its density matrices and couplings.
    """

    def __init__(self, basis, propagators, indices, coefficients, w, *, scale=1.0,
                 backend="auto", threads=None, check_finite=True):
        self.basis = _real_array(basis, "basis", 3)
        if self.basis.shape[0] != 2 or min(self.basis.shape[1:]) < 1:
            raise ValueError("basis must have shape (2,nr,dim) with positive nr,dim")
        self.nr, self.dim = self.basis.shape[1:]
        self.propagators = _real_array(propagators, "propagators", 3)
        if self.propagators.shape[1:] != (self.nr, self.nr) or len(self.propagators) < 1:
            raise ValueError("propagators must have shape (nL,nr,nr)")
        raw_indices = np.asarray(indices)
        if raw_indices.ndim != 2 or raw_indices.shape[1] != 6 or not np.issubdtype(raw_indices.dtype, np.integer):
            raise ValueError("indices must be an integer array with shape (nterms,6)")
        if (np.any(raw_indices < 0) or np.any(raw_indices > np.iinfo(np.int32).max)
                or np.any(raw_indices[:, 1] >= len(self.propagators)) or np.any(raw_indices[:, 2:] > 1)):
            raise ValueError("indices contain an out-of-range group, L, or spinor component")
        self.indices = np.ascontiguousarray(raw_indices, dtype=np.int32)
        self.coefficients = _real_array(coefficients, "coefficients", 1)
        if len(self.coefficients) != len(self.indices):
            raise ValueError("coefficients and indices must have the same length")
        self.w = _real_array(w, "w", 1)
        if self.w.shape != (self.nr,) or np.any(self.w <= 0):
            raise ValueError("w must contain nr positive quadrature weights")
        self.weighted_basis = np.ascontiguousarray(self.basis * self.w[None, :, None])
        self.scale = float(scale)
        if not np.isfinite(self.scale):
            raise ValueError("scale must be finite")
        self.backend, self.threads = _backend(backend), _threads(threads)
        self.check_finite = bool(check_finite)

    def evaluate(self, density, g, g_right=None):
        density = _real_array(density, "density", 5, self.check_finite)
        if density.shape[1:] != (2, 2, self.nr, self.nr):
            raise ValueError("density must have shape (n_groups,2,2,nr,nr)")
        if len(self.indices) and np.max(self.indices[:, 0]) >= len(density):
            raise ValueError("indices refer to a missing density group")
        coupling = _real_array(g, "g", 1, self.check_finite)
        if coupling.shape != (self.nr,):
            raise ValueError("g must contain nr coupling values")
        right = coupling if g_right is None else _real_array(g_right, "g_right", 1, self.check_finite)
        if right.shape != (self.nr,):
            raise ValueError("g_right must contain nr coupling values")
        kernel = np.zeros((2, 2, self.nr, self.nr))
        for (group, ell, sa, sc, sb, sd), coefficient in zip(self.indices, self.coefficients):
            kernel[sa, sb] += coefficient * self.propagators[ell] * density[group, sc, sd]
        kernel *= self.scale * coupling[None, None, :, None] * right[None, None, None, :]
        action = np.einsum("abrs,s,bsi->ari", kernel, self.w, self.basis, optimize=True)
        matrix = np.einsum("ari,r,arj->ij", self.basis, self.w, action, optimize=True)
        return matrix, action

    __call__ = evaluate


def fock_channel(basis, density, propagators, indices, coefficients, g, w, *,
                 g_right=None, scale=1.0, backend="auto", threads=None):
    """One-shot checked API; returns (matrix[dim,dim], action[2,nr,dim]).

    Prefer PreparedFock for iteration to avoid repeated static validation.
    g_right=None preserves the original same-coupling behavior. When supplied,
    the kernel uses g(r)*g_right(rprime). The output is not symmetrized:
    Hermiticity, or adding the second rho-VT orientation, belongs to the caller.
    """
    return PreparedFock(basis, propagators, indices, coefficients, w,
                        scale=scale, backend=backend, threads=threads)(density, g, g_right)


def project_local(basis, w, diagonal, *, backend="auto"):
    """Project a diagonal local field into a real two-component radial basis."""
    basis = _real_array(basis, "basis", 3)
    if basis.shape[0] != 2 or min(basis.shape[1:]) < 1:
        raise ValueError("basis must have shape (2,nr,dim)")
    nr, nd = basis.shape[1:]
    w = _real_array(w, "w", 1)
    diagonal = _real_array(diagonal, "diagonal", 2)
    if w.shape != (nr,) or diagonal.shape != (2, nr):
        raise ValueError("w or diagonal has the wrong radial shape")
    _backend(backend)
    return np.einsum("ari,r,ar,arj->ij", basis, w, diagonal, basis, optimize=True)


def _radial_apply(arrays, values):
    """Apply a semiseparable radial kernel to any trailing value axes."""
    diagonal, forward, backward, row_lo, row_hi, col_lo, col_hi, diag, band = arrays
    shape = values.shape
    values = np.asarray(values, dtype=np.float64).reshape(len(diagonal), -1)
    output = diag[:, None] * values
    for offset in range(-2, 3):
        rows = slice(max(0, -offset), min(len(diagonal), len(diagonal) - offset))
        columns = slice(max(0, offset), min(len(diagonal), len(diagonal) + offset))
        output[rows] += band[rows, offset + 2, None] * values[columns]
    accumulator = np.zeros(values.shape[1])
    for i in range(1, len(diagonal)):
        accumulator = forward[i - 1] * (accumulator + diagonal[i - 1] * col_lo[i - 1] * values[i - 1])
        output[i] += row_lo[i] * accumulator
    accumulator.fill(0.0)
    for i in range(len(diagonal) - 2, -1, -1):
        accumulator = backward[i] * (accumulator + diagonal[i + 1] * col_hi[i + 1] * values[i + 1])
        output[i] += row_hi[i] * accumulator
    return output.reshape(shape)


def lowrank_fock_batch(records, ranks, sides, coefficients, coupling_left, action, *, nr, nd, threads):
    """Evaluate array records instead of the historical raw-pointer tables.

    Each record is (recurrence arrays, left orbitals, right orbitals,
    occupations, right-coupled weighted target basis).
    """
    _threads(threads)
    action.fill(0.0)
    for record, rank, side, coefficient in zip(records, ranks, sides, coefficients, strict=True):
        if not rank or coefficient == 0.0:
            continue
        arrays, left, right, occupations, target = record
        radial = _radial_apply(arrays, right[:, :, None] * target[:, None, :])
        action[side] += coefficient * np.einsum("rq,q,rqd->rd", left, occupations, radial, optimize=True)
    action *= coupling_left[None, :, None]


def _grouped_action(record, coefficients, *, fused):
    arrays, orbitals, right, occupations, target = record
    nr, nd = target.shape
    factors = np.einsum("lrq,lo,q->orq", orbitals, coefficients, occupations, optimize=True)
    if not fused:
        radial = _radial_apply(arrays, right[:, :, None] * target[:, None, :])
        return np.einsum("orq,rqd->ord", factors, radial, optimize=True)
    diagonal, forward, backward, row_lo, row_hi, col_lo, col_hi, diag, band = arrays
    result = np.einsum("orq,rq->or", factors, right)[:, :, None] * (diag[:, None] * target)
    # Reduce ranks before applying the target basis, including the short band.
    for offset in range(-2, 3):
        rows = slice(max(0, -offset), min(nr, nr - offset))
        columns = slice(max(0, offset), min(nr, nr + offset))
        local = np.einsum("orq,rq->or", factors[:, rows], right[columns])
        result[:, rows] += local[:, :, None] * (band[rows, offset + 2, None] * target[columns])
    # Reduce the rank axis during each scan, avoiding a radial-by-rank workspace.
    accumulator = np.zeros((len(occupations), nd))
    for i in range(1, nr):
        accumulator = forward[i - 1] * (
            accumulator + diagonal[i - 1] * col_lo[i - 1] * right[i - 1, :, None] * target[i - 1])
        result[:, i] += row_lo[i] * (factors[:, i] @ accumulator)
    accumulator.fill(0.0)
    for i in range(nr - 2, -1, -1):
        accumulator = backward[i] * (
            accumulator + diagonal[i + 1] * col_hi[i + 1] * right[i + 1, :, None] * target[i + 1])
        result[:, i] += row_hi[i] * (factors[:, i] @ accumulator)
    return result


def _grouped_batch(records, ranks, coefficients, coupling_left, action, *, threads, fused):
    _threads(threads)
    action.fill(0.0)
    for record, rank, values in zip(records, ranks, coefficients, strict=True):
        if rank:
            action += _grouped_action(record, values, fused=fused)
    action *= coupling_left[None, :, None]


def lowrank_grouped_fock_batch(records, ranks, coefficient_matrices, coupling_left, action, *, nr, nd, threads):
    """Share recurrence actions across output and left spinor components."""
    _grouped_batch(records, ranks, coefficient_matrices, coupling_left, action, threads=threads, fused=False)


def lowrank_grouped_fused_fock_batch(records, ranks, coefficient_matrices, coupling_left, action, *, nr, nd, threads):
    """Reduce occupied-orbital ranks during the radial scans."""
    _grouped_batch(records, ranks, coefficient_matrices, coupling_left, action, threads=threads, fused=True)


def lowrank_grouped_fused_ragged_fock_batch(
        records, ranks, coefficient_matrices, core_nr, core_nd, core_plan,
        couplings, actions, *, max_nr, max_nd, plans, threads):
    """Evaluate grouped records with independent radial and basis dimensions."""
    _threads(threads)
    for action in actions:
        action.fill(0.0)
    for record, rank, values, nr, nd, plan in zip(
            records, ranks, coefficient_matrices, core_nr, core_nd, core_plan, strict=True):
        if record[-1].shape != (nr, nd):
            raise ValueError("Ragged target dimensions do not match the record")
        if rank:
            actions[plan] += _grouped_action(record, values, fused=True)
    for coupling, action in zip(couplings, actions, strict=True):
        action *= coupling[None, :, None]
