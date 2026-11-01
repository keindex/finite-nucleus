"""Factorized-source, semiseparable radial Fock acceleration.

Closed-shell spherical HF supplies a projector in each ``kappa`` block.  Its
nonzero spectrum contains only the occupied radial orbitals, so the radial
density entering Fock exchange is a short sum of outer products.  Yukawa
multipoles on the uniform production grid have an exact lower/diagonal/upper
recurrence representation.  Combining those two facts removes the repeated
dense radial-kernel assembly while retaining every occupied (or fractional)
orbital and the original angular coefficients, couplings, and quadrature.

The dense :class:`~finite_nucleus.numerics.native.PreparedFock` path remains available for
arbitrary input arrays.  ``LowRankPreparedFock`` accepts a ``FactorizedSource``
using the same Python radial recurrence for every supported platform.
"""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import numpy as np
from scipy.special import ive, kve

from .native import PreparedFock, _real_array, lowrank_fock_available, lowrank_fock_batch, lowrank_grouped_fock_available, lowrank_grouped_fock_batch, lowrank_grouped_fused_fock_available, lowrank_grouped_fused_fock_batch, lowrank_grouped_fused_ragged_fock_available, lowrank_grouped_fused_ragged_fock_batch


_OPERATORS = ("I", "R", "D")
_MACHINE_FACTOR = 512 * np.finfo(float).eps


@dataclass(frozen=True)
class _FactorBlock:
    """One source-kappa orbital expansion in reduced radial coordinates."""

    orbitals: np.ndarray  # (2, nr, rank), C contiguous
    occupations: np.ndarray  # (rank,), includes any isospin mixing weight


class FactorizedSource:
    """Immutable grouped radial density represented by orbital outer products."""

    def __init__(self, blocks: tuple[_FactorBlock, ...]):
        if not blocks:
            raise ValueError("A factorized source needs at least one kappa block")
        first = _real_array(blocks[0].orbitals, "orbitals", 3)
        nr = first.shape[1]
        if nr < 1:
            raise ValueError("A factorized source needs positive radial-grid length")
        normalized = []
        ranks = np.empty(len(blocks), dtype=np.int32)
        for group, block in enumerate(blocks):
            orbitals = _real_array(block.orbitals, "orbitals", 3)
            occupations = _real_array(block.occupations, "occupations", 1)
            if (orbitals.ndim != 3 or orbitals.shape[:2] != (2, nr)
                    or occupations.shape != (orbitals.shape[2],)
                    or not np.all(np.isfinite(orbitals))
                    or not np.all(np.isfinite(occupations))):
                raise ValueError("Invalid factorized radial source block")
            orbitals.flags.writeable = False
            occupations.flags.writeable = False
            normalized.append(_FactorBlock(orbitals, occupations))
            ranks[group] = orbitals.shape[2]
        self.blocks = tuple(normalized)
        self.nr = nr
        ranks.flags.writeable = False
        self.ranks = ranks

    def __len__(self):
        return len(self.blocks)


@dataclass(frozen=True)
class FactorizedSources:
    """The three linear source combinations used by spherical RHF exchange."""

    strong: dict[int, FactorizedSource]
    mixed: dict[int, FactorizedSource]
    coulomb: dict[int, FactorizedSource]
    maximum_discarded_occupation: float

    def ordinary(self, channel: str, species: int) -> FactorizedSource:
        if channel == "coulomb":
            return self.coulomb[species]
        return self.mixed[species] if channel in ("rho", "delta") else self.strong[species]


def _factorize_normal(space, normal, *, cutoff: float) -> tuple[dict[tuple[int, int], _FactorBlock], float]:
    """Diagonalize each small orbital-space density block once per field call."""
    factors: dict[tuple[int, int], _FactorBlock] = {}
    maximum_discarded = 0.0
    for species in (0, 1):
        for kappa in space.kappas:
            density = np.asarray(normal[species, kappa], dtype=np.float64)
            if (density.shape != space.kinetic[kappa].shape or not np.all(np.isfinite(density))
                    or np.max(np.abs(density - density.T), initial=0.0) > 1.e-10):
                raise ValueError("Factorized Fock needs real Hermitian normal-density blocks")
            values, vectors = np.linalg.eigh(density)
            local_cutoff = max(cutoff, _MACHINE_FACTOR * max(1.0, float(np.linalg.norm(density, ord=np.inf))))
            keep = np.abs(values) > local_cutoff
            if np.any(~keep):
                maximum_discarded = max(maximum_discarded, float(np.max(np.abs(values[~keep]))))
            orbitals = np.ascontiguousarray(space.basis[kappa] @ vectors[:, keep], dtype=np.float64)
            occupations = np.ascontiguousarray(values[keep], dtype=np.float64)
            factors[species, kappa] = _FactorBlock(orbitals, occupations)
    return factors, maximum_discarded


def _combine_blocks(first: _FactorBlock, first_weight: float,
                    second: _FactorBlock, second_weight: float) -> _FactorBlock:
    """Concatenate two independent orbital expansions without approximation."""
    pieces, weights = [], []
    if first_weight != 0.0 and first.occupations.size:
        pieces.append(first.orbitals)
        weights.append(first_weight * first.occupations)
    if second_weight != 0.0 and second.occupations.size:
        pieces.append(second.orbitals)
        weights.append(second_weight * second.occupations)
    if not pieces:
        return _FactorBlock(
            np.empty((2, first.orbitals.shape[1], 0), dtype=np.float64),
            np.empty(0, dtype=np.float64),
        )
    return _FactorBlock(
        np.ascontiguousarray(np.concatenate(pieces, axis=2)),
        np.ascontiguousarray(np.concatenate(weights)),
    )


def build_factorized_sources(space, normal, eta: float, *, cutoff: float = 1.e-13) -> FactorizedSources:
    """Build exact isoscalar/isovector source sums from current normal blocks.

    Values below ``cutoff`` are numerical zero modes of an otherwise
    idempotent projector.  Their largest magnitude is returned for the
    caller's equivalence receipt; no finite occupation is intentionally
    truncated to reach the fast path.
    """
    if not np.isfinite(eta) or eta < 0.0 or not np.isfinite(cutoff) or cutoff < 0.0:
        raise ValueError("Invalid factorized-source settings")
    factors, discarded = _factorize_normal(space, normal, cutoff=float(cutoff))

    def source(species: int, own: float, other: float) -> FactorizedSource:
        return FactorizedSource(tuple(
            _combine_blocks(factors[species, kappa], own,
                            factors[1 - species, kappa], other)
            for kappa in space.kappas
        ))

    # These coefficients reproduce the dense source mixing in functional.py.
    strong = {species: source(species, .5 * (1.0 + eta), .5 * (1.0 - eta))
              for species in (0, 1)}
    mixed = {species: source(species, .5 * (3.0 - eta), .5 * (3.0 + eta))
             for species in (0, 1)}
    coulomb = {species: source(species, 1.0, 0.0) for species in (0, 1)}
    return FactorizedSources(strong, mixed, coulomb, discarded)


@dataclass(frozen=True)
class RadialRecurrence:
    """Semiseparable form of one existing radial kernel collection entry."""

    arrays: tuple[np.ndarray, ...]


def _uniform_grid(r, w):
    r = np.ascontiguousarray(r, dtype=np.float64)
    w = np.ascontiguousarray(w, dtype=np.float64)
    if r.ndim != 1 or len(r) < 3 or w.shape != r.shape or np.any(r <= 0.0):
        raise ValueError("A positive uniform radial grid is required")
    h = float(r[1] - r[0])
    tolerance = 2.e-12 * max(1.0, float(r[-1]))
    if (not np.isfinite(r).all() or not np.isfinite(w).all() or h <= 0.0
            or not np.allclose(r, h * np.arange(1, len(r) + 1), rtol=2.e-12, atol=tolerance)
            or not np.allclose(w[:-1], h, rtol=2.e-12, atol=tolerance)
            or not (np.isclose(w[-1], h, rtol=2.e-12, atol=tolerance)
                    or np.isclose(w[-1], h / 2.0, rtol=2.e-12, atol=tolerance))):
        raise ValueError("Low-rank Fock requires the production uniform quadrature")
    return r, w, h


def radial_recurrence(r, w, ell: int, mass: float, left: str = "I", right: str = "I", *,
                      cusp_correction: bool = True) -> RadialRecurrence:
    """Encode ``radial_propagator``/``radial_kernel`` without materializing it.

    The formula mirrors the dense production kernels, including the
    Euler--Maclaurin diagonal and derivative-cusp corrections.  It changes
    only how the same matrix is multiplied by an orbital outer product.
    """
    if (isinstance(ell, bool) or not isinstance(ell, (int, np.integer)) or ell < 0
            or not np.isfinite(mass) or mass < 0.0 or left not in _OPERATORS
            or right not in _OPERATORS or not isinstance(cusp_correction, (bool, np.bool_))):
        raise ValueError("Invalid radial-recurrence specification")
    r, w, h = _uniform_grid(r, w)
    if mass == 0.0:
        diagonal = 1.0 / ((2 * int(ell) + 1) * r)
        advance_right = (r[:-1] / r[1:]) ** (int(ell) + 1)
        advance_left = (r[:-1] / r[1:]) ** int(ell)
        lower_log = int(ell) / r
        upper_log = -(int(ell) + 1) / r
    else:
        order = int(ell) + .5
        lower = ive(order, mass * r) / np.sqrt(r)
        upper = kve(order, mass * r) / np.sqrt(r)
        diagonal = lower * upper
        attenuation = np.exp(-mass * np.diff(r))
        advance_left = lower[:-1] / lower[1:] * attenuation
        advance_right = upper[1:] / upper[:-1] * attenuation
        lower_log = mass * ive(order + 1.0, mass * r) / ive(order, mass * r) + int(ell) / r
        upper_log = -mass * kve(order + 1.0, mass * r) / kve(order, mass * r) + int(ell) / r
    ones = np.ones_like(r)
    # In the forward recurrence the row radius is the larger coordinate, so
    # a left derivative uses the upper (K-Bessel) logarithmic derivative.
    # The backward recurrence has the opposite ordering.  Column factors use
    # the complementary ordering for a right derivative.
    row_lower = upper_log if left == "D" else 1.0 / r if left == "R" else ones
    row_upper = lower_log if left == "D" else 1.0 / r if left == "R" else ones
    column_lower = lower_log if right == "D" else 1.0 / r if right == "R" else ones
    column_upper = upper_log if right == "D" else 1.0 / r if right == "R" else ones
    band = np.zeros((len(r), 5), dtype=np.float64)

    if left == right == "D":
        diagonal_term = diagonal * lower_log * upper_log + 1.0 / (w * r * r)
        if cusp_correction:
            diagonal_term += h / (12.0 * r * r) * (mass * mass + int(ell) * (int(ell) + 1) / (r * r))
    elif "D" in (left, right):
        diagonal_term = diagonal * .5 * (lower_log + upper_log)
        if "R" in (left, right):
            diagonal_term = diagonal_term / r
        if cusp_correction:
            for i in range(len(r)):
                entries = ((0, -3.0 / (2.0 * h)), (1, 4.0 / (2.0 * h)), (2, -1.0 / (2.0 * h))) if i == 0 else (
                    ((len(r) - 3, 1.0 / (2.0 * h)), (len(r) - 2, -4.0 / (2.0 * h)),
                     (len(r) - 1, 3.0 / (2.0 * h))) if i == len(r) - 1 else
                    ((i - 1, -1.0 / (2.0 * h)), (i + 1, 1.0 / (2.0 * h)))
                )
                for j, value in entries:
                    row, column = (i, j) if left == "D" else (j, i)
                    correction = h * h / (12.0 * r[i] * r[i]) * value / w[j]
                    if left == "R":
                        correction /= r[row]
                    if right == "R":
                        correction /= r[column]
                    band[row, column - row + 2] += correction
    else:
        diagonal_term = diagonal.copy()
        if left == "R":
            diagonal_term /= r
        if right == "R":
            diagonal_term /= r
        if cusp_correction:
            correction = h / (12.0 * r * r)
            if left == "R":
                correction /= r
            if right == "R":
                correction /= r
            diagonal_term -= correction

    arrays = tuple(np.ascontiguousarray(value, dtype=np.float64) for value in (
        diagonal, advance_right, advance_left, row_lower, row_upper,
        column_lower, column_upper, diagonal_term, band,
    ))
    if not all(np.all(np.isfinite(value)) for value in arrays):
        raise FloatingPointError("Nonfinite radial recurrence coefficients")
    for value in arrays:
        value.flags.writeable = False
    return RadialRecurrence(arrays)


class RadialRecurrenceCache:
    """Per-functional immutable recurrence tables shared by every target plan."""

    def __init__(self, r, w, *, cusp_correction: bool = True):
        self.r, self.w, _ = _uniform_grid(r, w)
        self.cusp_correction = bool(cusp_correction)
        self._tables: dict[tuple[float, int, str, str], RadialRecurrence] = {}

    def get(self, mass: float, label: tuple[int, str, str]) -> RadialRecurrence:
        ell, left, right = label
        key = (float(mass), int(ell), str(left), str(right))
        if key not in self._tables:
            self._tables[key] = radial_recurrence(
                self.r, self.w, int(ell), float(mass), str(left), str(right),
                cusp_correction=self.cusp_correction,
            )
        return self._tables[key]


def _apply_recurrence_numpy(recurrence: RadialRecurrence, values: np.ndarray) -> np.ndarray:
    """Reference matrix action used by the narrow equivalence tests."""
    diagonal, advance_right, advance_left, row_lower, row_upper, column_lower, column_upper, diagonal_term, band = recurrence.arrays
    values = np.ascontiguousarray(values, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] != len(diagonal):
        raise ValueError("Radial recurrence input has the wrong shape")
    output = diagonal_term[:, None] * values
    for offset in range(-2, 3):
        if offset < 0:
            output[-offset:] += band[-offset:, offset + 2, None] * values[:offset]
        elif offset > 0:
            output[:-offset] += band[:-offset, offset + 2, None] * values[offset:]
        else:
            output += band[:, 2, None] * values
    accumulator = np.zeros(values.shape[1], dtype=np.float64)
    for i in range(1, len(diagonal)):
        accumulator = advance_right[i - 1] * (accumulator + diagonal[i - 1] * column_lower[i - 1] * values[i - 1])
        output[i] += row_lower[i] * accumulator
    accumulator.fill(0.0)
    for i in range(len(diagonal) - 2, -1, -1):
        accumulator = advance_left[i] * (accumulator + diagonal[i + 1] * column_upper[i + 1] * values[i + 1])
        output[i] += row_upper[i] * accumulator
    return output


class LowRankPreparedFock(PreparedFock):
    """Exact orbital-factorized Fock action using Python recurrence scans."""

    def __init__(self, *args, radial_labels, recurrence_cache: RadialRecurrenceCache, mass: float, **kwargs):
        super().__init__(*args, **kwargs)
        labels = tuple(tuple(label) for label in radial_labels)
        if len(labels) != len(self.propagators):
            raise ValueError("Every propagator needs one radial recurrence label")
        if recurrence_cache.r.shape != (self.nr,):
            raise ValueError("Radial recurrence grid does not match the Fock plan")
        self._lowrank_ready = True
        self._lowrank_grouped_ready = True
        self._lowrank_grouped_fused_ready = True
        self._recurrences = tuple(recurrence_cache.get(float(mass), label) for label in labels)
        self._lowrank_sides = np.ascontiguousarray(self.indices[:, 2], dtype=np.int32)
        self._lowrank_coefficients = np.ascontiguousarray(self.scale * self.coefficients, dtype=np.float64)
        # Share K[right_source * target] across all output and left components.
        core_index = {}
        core_rows = []
        coefficient_matrices = []
        for index, coefficient in zip(self.indices, self.coefficients, strict=True):
            group, label, output, left, target, right = (int(value) for value in index)
            key = (group, label, right, target)
            core = core_index.get(key)
            if core is None:
                core = len(core_rows)
                core_index[key] = core
                core_rows.append(key)
                coefficient_matrices.append(np.zeros((2, 2)))
            coefficient_matrices[core][left, output] += self.scale * coefficient
        retained = [(row, values) for row, values in zip(core_rows, coefficient_matrices, strict=True)
                    if np.any(values != 0.0)]
        self._lowrank_core_rows = tuple(row for row, _ in retained)
        self._lowrank_core_groups = np.asarray([row[0] for row, _ in retained], dtype=np.int32)
        self._lowrank_core_coefficients = np.asarray(
            [values for _, values in retained], dtype=np.float64).reshape(-1, 2, 2)

    def _couplings(self, density, g, g_right):
        if density.nr != self.nr or (len(self.indices) and np.max(self.indices[:, 0]) >= len(density)):
            raise ValueError("Factorized source does not match the Fock plan")
        coupling = _real_array(g, "g", 1, self.check_finite)
        if coupling.shape != (self.nr,):
            raise ValueError("g must contain nr coupling values")
        right = coupling if g_right is None else _real_array(g_right, "g_right", 1, self.check_finite)
        if right.shape != (self.nr,):
            raise ValueError("g_right must contain nr coupling values")
        return coupling, right

    def _grouped_records(self, density, right):
        targets = tuple(np.ascontiguousarray(right[:, None] * self.weighted_basis[side]) for side in (0, 1))
        return tuple(
            (self._recurrences[label].arrays, density.blocks[group].orbitals,
             density.blocks[group].orbitals[right_component], density.blocks[group].occupations,
             targets[target_component])
            for group, label, right_component, target_component in self._lowrank_core_rows
        )

    def evaluate(self, density, g, g_right=None):
        if not isinstance(density, FactorizedSource):
            return super().evaluate(density, g, g_right)
        coupling, right = self._couplings(density, g, g_right)
        action = np.zeros_like(self.basis)
        if self._lowrank_grouped_ready:
            records = self._grouped_records(density, right)
            ranks = density.ranks[self._lowrank_core_groups]
            function = (lowrank_grouped_fused_fock_batch if self._lowrank_grouped_fused_ready
                        else lowrank_grouped_fock_batch)
            function(records, ranks, self._lowrank_core_coefficients, coupling, action,
                     nr=self.nr, nd=self.dim, threads=self.threads)
        else:
            targets = tuple(np.ascontiguousarray(right[:, None] * self.weighted_basis[side]) for side in (0, 1))
            records = tuple(
                (self._recurrences[label].arrays, density.blocks[group].orbitals[left],
                 density.blocks[group].orbitals[right_side], density.blocks[group].occupations, targets[target])
                for group, label, _output, left, target, right_side in self.indices
            )
            lowrank_fock_batch(records, density.ranks[self.indices[:, 0]], self._lowrank_sides,
                              self._lowrank_coefficients, coupling, action,
                              nr=self.nr, nd=self.dim, threads=self.threads)
        matrix = self.weighted_basis[0].T @ action[0] + self.weighted_basis[1].T @ action[1]
        return matrix, action

    __call__ = evaluate


def evaluate_grouped_fused_ragged(records, *, threads):
    """Evaluate independent grouped-fused plans with different grid dimensions.

    Each record is (plan, factorized source, left coupling, right coupling).
    None for the right coupling means the same coupling on both vertices.
    Results preserve the record order and the usual (matrix, action) API.
    """
    if not isinstance(threads, Integral) or isinstance(threads, bool) or threads < 1:
        raise ValueError("threads must be a positive integer")
    records = tuple(records)
    if not records:
        return ()
    cores, ranks, coefficients, core_nr, core_nd, core_plan = [], [], [], [], [], []
    couplings, actions = [], []
    for plan_index, record in enumerate(records):
        if len(record) != 4:
            raise ValueError("Each ragged Fock record must contain plan, source, left and right couplings")
        plan, source, left_value, right_value = record
        if not isinstance(plan, LowRankPreparedFock):
            raise TypeError("Ragged Fock records require LowRankPreparedFock plans")
        if not isinstance(source, FactorizedSource):
            raise TypeError("Ragged Fock records require a factorized source")
        left, right = plan._couplings(source, left_value, right_value)
        local_cores = plan._grouped_records(source, right)
        cores.extend(local_cores)
        ranks.extend(source.ranks[plan._lowrank_core_groups])
        coefficients.extend(plan._lowrank_core_coefficients)
        core_nr.extend([plan.nr] * len(local_cores))
        core_nd.extend([plan.dim] * len(local_cores))
        core_plan.extend([plan_index] * len(local_cores))
        couplings.append(left)
        actions.append(np.zeros_like(plan.basis))
    lowrank_grouped_fused_ragged_fock_batch(
        cores, ranks, coefficients, core_nr, core_nd, core_plan, couplings, actions,
        max_nr=max(plan.nr for plan, *_ in records), max_nd=max(plan.dim for plan, *_ in records),
        plans=len(records), threads=threads)
    return tuple(
        (plan.weighted_basis[0].T @ action[0] + plan.weighted_basis[1].T @ action[1], action)
        for (plan, _source, _left, _right), action in zip(records, actions, strict=True)
    )
