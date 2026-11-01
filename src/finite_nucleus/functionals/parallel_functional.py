"""Validated outer-task parallel spherical Fock functional.

The numerical expressions and ordered reductions are identical to
``SphericalFunctional``.  Only independent radial projections and Fock plan
calls are scheduled through a Python thread pool. Reductions retain their
serial order, and the caller's thread budget bounds concurrent plan calls.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np

from .functional import FieldResult, SphericalFunctional, _radial_diagonal
from finite_nucleus.constants import HBARC


# The old four-task ceiling came from the first shared development machine,
# rather than an algorithmic restriction.  A single low-rank plan can run
# serially, so a wider machine may safely execute more independent plans.
# Keep a deliberate process-local ceiling: batch-level concurrency must still
# reserve cores for other candidates rather than multiplying without bound.
_MAX_FOCK_TASK_THREADS = 32


def _run_plan(plan, source, left, right):
    return plan(source, left) if right is None else plan(source, left, right)


def _plan_cost(record):
    """Static work proxy used only to order independent executor submissions."""
    plan = record["plan"]
    return (len(plan.indices) * plan.nr * plan.nr
            + 2 * plan.dim * plan.nr * (plan.dim + 2 * plan.nr))


def _submit_ordered(executor, records, coupling):
    """Run longest plans first while preserving the caller's reduction order."""
    results = [None] * len(records)
    jobs = sorted(enumerate(records), key=lambda item: _plan_cost(item[1]), reverse=True)
    futures = [
        (index, executor.submit(
            _run_plan, record["plan"], record["source"], coupling[record["left"]],
            None if record["left"] == record["right"] else coupling[record["right"]],
        ))
        for index, record in jobs
    ]
    for index, future in futures:
        results[index] = future.result()
    return results


def _parallel_derivative_evaluate(owner, normal, radial, brho, r3, g, dg, executor,
                                  mixed_sources, factor_sources=None, *,
                                  radial_diagonal=None, mixed_diagonal=None):
    """Evaluate derivative-channel plan calls concurrently, then reduce in order."""
    dc = owner.derivative_channels
    s, r, w = dc.space, dc.space.r, dc.space.w
    nr, par = len(r), s.parameters
    wr2 = w * r * r
    cp = dc.pi_scale * HBARC / par.m_pi * g["pi"]
    dcp = dc.pi_scale * HBARC / par.m_pi * dg["pi"]
    ct = dc.tensor_scale * HBARC / (2 * par.M) * g.get("rho_tensor", np.zeros(nr))
    dct = dc.tensor_scale * HBARC / (2 * par.M) * dg.get("rho_tensor", np.zeros(nr))
    coupling = {"pi": cp, "rho_tensor": ct, "rho": g["rho"]}
    derivative = {"pi": dcp, "rho_tensor": dct, "rho": dg["rho"]}
    ratios = {
        channel: np.divide(
            derivative[channel], coupling[channel], out=np.zeros(nr),
            where=coupling[channel] != 0,
        )
        for channel in coupling
    }
    direct = {channel: 0.0 for channel in dc.channels}
    exchange = {channel: 0.0 for channel in dc.channels}
    details = {
        "exchange_bare": dict(exchange), "exchange_contact": dict(exchange),
        "direct_bare": dict(direct), "direct_contact": dict(direct),
    }
    matrices = {key: np.zeros_like(rho) for key, rho in normal.items()}
    rearr = np.zeros(nr)
    if radial_diagonal is None:
        radial_diagonal = np.diagonal(radial, axis1=-2, axis2=-1)

    if dc.has_tensor and dc.tensor_scale:
        tensor3 = np.zeros(nr)
        for group, kappa in enumerate(s.kappas):
            cross = sum(
                radial_diagonal[0, group, a, b] - radial_diagonal[1, group, a, b]
                for a, b in ((0, 1), (1, 0))
            )
            tensor3 += 2 * abs(kappa) / (4 * np.pi * r * r) * cross
        kernels = dc.hartree_kernels
        vector_source, tensor_source = g["rho"] * r3, ct * tensor3
        uv = kernels["value"] @ (wr2 * vector_source)
        ut = -kernels["right"] @ (wr2 * tensor_source)
        duv = kernels["left"] @ (wr2 * vector_source)
        dut = -kernels["mixed"] @ (wr2 * tensor_source)
        tensor_bare = -0.5 * 4 * np.pi * HBARC * float(wr2 @ (tensor_source * dut))
        mixed = 0.5 * 4 * np.pi * HBARC * float(
            wr2 @ (vector_source * ut - tensor_source * duv)
        )
        contact = -4 * np.pi * HBARC / 6 * float(wr2 @ (ct * ct * tensor3 * tensor3))
        direct["rho_tensor"], direct["rho_vt"] = tensor_bare + contact, mixed
        details["direct_bare"].update(rho_tensor=tensor_bare, rho_vt=mixed)
        details["direct_contact"]["rho_tensor"] = contact
        vector_field = HBARC * g["rho"] * ut
        tensor_field = -HBARC * (ct * (duv + dut) + ct * ct * tensor3 / 3)
        rearr += HBARC * (
            dg["rho"] * r3 * ut
            - dct * tensor3 * (duv + dut)
            - ct * dct * tensor3 * tensor3 / 3
        )
        for species in (0, 1):
            tau = 1 if species == 0 else -1
            for kappa, basis in s.basis.items():
                matrices[species, kappa] += s.project_local(
                    kappa, np.array([tau * vector_field, tau * vector_field])
                )
                cross = basis[0].T @ ((w * tau * tensor_field)[:, None] * basis[1])
                matrices[species, kappa] += cross + cross.T

    if dc.fock_scale:
        records = []
        for species in (0, 1):
            dense_source = mixed_sources[species] if mixed_diagonal is None else None
            fock_source = (
                factor_sources.mixed[species] if factor_sources is not None else dense_source
            )
            for part_index, part in enumerate(dc.parts):
                output, left, right = part["output"], part["left"], part["right"]
                for kappa, plan in part["plans"].items():
                    records.append({
                        "species": species, "part_index": part_index, "output": output,
                        "left": left, "right": right, "kappa": kappa, "plan": plan,
                        "source": fock_source,
                    })
        results = _submit_ordered(executor, records, coupling)
        by_species = {species: [] for species in (0, 1)}
        for record, result in zip(records, results, strict=True):
            by_species[record["species"]].append((record, result))

        for species in (0, 1):
            diag_source = (np.diagonal(mixed_sources[species], axis1=-2, axis2=-1)
                           if mixed_diagonal is None else mixed_diagonal[species])
            for record, (matrix, action) in by_species[species]:
                output, left, kappa = record["output"], record["left"], record["kappa"]
                matrices[species, kappa] += matrix
                energy = 0.5 * 2 * abs(kappa) * float(
                    np.sum(normal[species, kappa] * matrix.T)
                )
                exchange[output] += energy
                details["exchange_bare"][output] += energy
                contraction = (
                    2 * abs(kappa) * np.sum(brho[species, kappa] * action, axis=(0, 2))
                    / (4 * np.pi * r * r)
                )
                rearr += ratios[left] * contraction
            for output, tables in dc.contacts.items():
                for kappa, coefficients in tables.items():
                    basis = s.basis[kappa]
                    local = np.einsum("gacbd,gcdr->abr", coefficients, diag_source, optimize=True)
                    local *= (-dc.fock_scale * HBARC * coupling[output] ** 2 / (r * r))[None, None, :]
                    action = np.einsum("abr,bri->ari", local, basis, optimize=True)
                    matrix = sum((basis[a] * w[:, None]).T @ action[a] for a in range(2))
                    matrices[species, kappa] += matrix
                    energy = 0.5 * 2 * abs(kappa) * float(
                        np.sum(normal[species, kappa] * matrix.T)
                    )
                    exchange[output] += energy
                    details["exchange_contact"][output] += energy
                    contraction = (
                        2 * abs(kappa) * np.sum(brho[species, kappa] * action, axis=(0, 2))
                        / (4 * np.pi * r * r)
                    )
                    rearr += ratios[output] * contraction

    for key, matrix in matrices.items():
        if np.max(np.abs(matrix - matrix.T)) > 2e-7:
            raise RuntimeError("Non-Hermitian derivative-channel field")
        matrices[key] = 0.5 * (matrix + matrix.T)
    return matrices, rearr, direct, exchange, details


class OuterParallelSphericalFunctional(SphericalFunctional):
    """Python spherical functional with concurrent independent Fock plans."""

    def __init__(self, space, *, outer_workers=4, inner_threads=1, **kwargs):
        if (isinstance(outer_workers, bool) or not isinstance(outer_workers, (int, np.integer))
                or isinstance(inner_threads, bool) or not isinstance(inner_threads, (int, np.integer))
                or outer_workers < 1 or inner_threads < 1):
            raise ValueError("outer_workers and inner_threads must be positive integers")
        if outer_workers * inner_threads > _MAX_FOCK_TASK_THREADS:
            raise ValueError(
                f"At most {_MAX_FOCK_TASK_THREADS} Fock task threads are allowed"
            )
        super().__init__(space, threads=1, **kwargs)
        self.outer_workers = outer_workers
        self.requested_thread_budget = int(outer_workers * inner_threads)
        self._outer_executor = (
            ThreadPoolExecutor(max_workers=outer_workers, thread_name_prefix="rhf-fock")
            if outer_workers > 1 else None
        )

    def close(self):
        executor = getattr(self, "_outer_executor", None)
        if executor is not None:
            executor.shutdown(wait=True)
            self._outer_executor = None

    def evaluate(self, normal):
        if self.outer_workers == 1:
            return SphericalFunctional.evaluate(self, normal)
        tick = perf_counter()
        self.stage_profile = {}

        def mark(name):
            nonlocal tick
            stamp = perf_counter()
            self.stage_profile[name] = stamp - tick
            tick = stamp

        s, channels = self.space, self.channels
        nr, r, w, par = len(s.r), s.r, s.w, s.parameters
        compact_radial = self.lowrank_exchange
        radial = (None if compact_radial
                  else np.empty((2, len(s.kappas), 2, 2, nr, nr)))
        radial_diagonal = (np.empty((2, len(s.kappas), 2, 2, nr))
                           if compact_radial else None)
        density, scalar = np.zeros((2, nr)), np.zeros((2, nr))
        brho = {}
        kinetic = 0.0
        records = [
            (species, group, kappa) for species in (0, 1)
            for group, kappa in enumerate(s.kappas)
        ]

        def project(record):
            species, group, kappa = record
            rho, basis = normal[species, kappa], s.basis[kappa]
            weighted_basis = basis @ rho
            if radial is None:
                radial_diagonal[species, group] = _radial_diagonal(weighted_basis, basis)
            else:
                for sa in range(2):
                    for sb in range(2):
                        radial[species, group, sa, sb] = weighted_basis[sa] @ basis[sb].T
            return weighted_basis

        for (species, group, kappa), weighted_basis in zip(
            records, self._outer_executor.map(project, records), strict=True
        ):
            rho = normal[species, kappa]
            brho[species, kappa] = weighted_basis
            if radial is None:
                upper = radial_diagonal[species, group, 0, 0]
                lower = radial_diagonal[species, group, 1, 1]
            else:
                upper = np.diag(radial[species, group, 0, 0])
                lower = np.diag(radial[species, group, 1, 1])
            factor = 2 * abs(kappa) / (4 * np.pi * r * r)
            density[species] += factor * (upper + lower)
            scalar[species] += factor * (upper - lower)
            kinetic += 2 * abs(kappa) * float(np.sum(s.kinetic[kappa] * rho.T))
        mark("radial_projection")

        mixed_diagonal = None
        if radial is None:
            mixed_diagonal = np.empty_like(radial_diagonal)
            for species in (0, 1):
                same, other = radial_diagonal[species], radial_diagonal[1 - species]
                if self.isovector_fock_scale == 1.0:
                    mixed_diagonal[species] = same + 2.0 * other
                else:
                    isoscalar = same + other
                    isovector = self.isovector_fock_scale * (same - other)
                    mixed_diagonal[species] = 0.5 * (3 * isoscalar - isovector)
            mixed_sources = {species: None for species in (0, 1)}
            strong_sources = {species: None for species in (0, 1)}
        else:
            mixed_radial = np.empty_like(radial)
            strong_radial = radial if self.isovector_fock_scale == 1.0 else np.empty_like(radial)

            def mix(record):
                species, group, _ = record
                same, other = radial[species, group], radial[1 - species, group]
                if self.isovector_fock_scale == 1.0:
                    np.multiply(other, 2.0, out=mixed_radial[species, group])
                    np.add(same, mixed_radial[species, group], out=mixed_radial[species, group])
                else:
                    isoscalar = same + other
                    isovector = self.isovector_fock_scale * (same - other)
                    strong_radial[species, group] = 0.5 * (isoscalar + isovector)
                    mixed_radial[species, group] = 0.5 * (3 * isoscalar - isovector)

            list(self._outer_executor.map(mix, records))
            mixed_sources = {species: mixed_radial[species] for species in (0, 1)}
            strong_sources = {species: strong_radial[species] for species in (0, 1)}
        mark("source_mixing")

        rb, rs, r3, rs3 = (density.sum(axis=0), scalar.sum(axis=0), density[0] - density[1],
                            scalar[0] - scalar[1])
        if np.min(rb) < -1e-10:
            raise ValueError("Normal density is not positive semidefinite")
        gv = [par.couplings(float(value)) for value in np.maximum(rb, 0.0)]
        gd = [par.derivatives(float(value)) for value in np.maximum(rb, 0.0)]
        g = {channel: np.array([values[channel] for values in gv]) for channel in gv[0]}
        dg = {channel: np.array([values[channel] for values in gd]) for channel in gd[0]}
        if self.delta_extension.enabled:
            g["delta"] = np.array([self.delta_extension.couplings(float(value))
                                   for value in np.maximum(rb, 0.0)])
            dg["delta"] = np.array([self.delta_extension.derivative(float(value))
                                     for value in np.maximum(rb, 0.0)])
        from finite_nucleus.constants import ALPHA

        g["coulomb"] = np.full(nr, np.sqrt(4 * np.pi * ALPHA))
        factor_sources = self.factorized_sources(normal)
        sources = {"sigma": rs, "omega": rb, "rho": r3, "coulomb": density[1]}
        if self.delta_extension.enabled:
            sources["delta"] = rs3
        local, direct = {}, {}
        rearr = np.zeros(nr)
        for channel in channels:
            sign = -1 if channel in ("sigma", "delta") else 1
            local[channel] = sign * HBARC * g[channel] * (
                self.propagators[channel][0] @ (w * r * r * g[channel] * sources[channel])
            )
            direct[channel] = float(
                0.5 * 4 * np.pi * (w * r * r) @ (local[channel] * sources[channel])
            )
            if channel != "coulomb":
                rearr += dg[channel] / g[channel] * local[channel] * sources[channel]
        nonlinear_details = None
        if self.nonlinear_fields is not None:
            nonlinear_local, nonlinear_direct, nonlinear_details = self.nonlinear_fields.solve(sources)
            local.update(nonlinear_local)
            direct.update(nonlinear_direct)
        exchange = {channel: 0.0 for channel in channels}
        matrices = {
            (species, kappa): np.zeros_like(s.kinetic[kappa])
            for species in (0, 1) for kappa in s.kappas
        }
        mark("direct_fields")

        if self.use_exchange:
            records = []
            for species in (0, 1):
                for kappa, basis in s.basis.items():
                    for channel in channels:
                        if channel == "coulomb" and species == 0:
                            continue
                        if factor_sources is not None:
                            source = factor_sources.ordinary(channel, species)
                        else:
                            strong_same = strong_sources[species]
                            mixed_rho = mixed_sources[species]
                            source = (
                                mixed_rho if channel in ("rho", "delta") else radial[species]
                                if channel == "coulomb" else strong_same
                            )
                        records.append({
                            "species": species, "kappa": kappa, "channel": channel,
                            "basis": basis, "source": source,
                            "plan": self.plans[kappa, channel],
                        })
            ordered = sorted(
                enumerate(records), key=lambda item: _plan_cost(item[1]), reverse=True
            )
            results = [None] * len(records)
            futures = [
                (index, self._outer_executor.submit(
                    _run_plan, record["plan"], record["source"], g[record["channel"]], None
                ))
                for index, record in ordered
            ]
            for index, future in futures:
                results[index] = future.result()
            for record, (matrix, action) in zip(records, results, strict=True):
                species, kappa, channel = record["species"], record["kappa"], record["channel"]
                if np.max(np.abs(matrix - matrix.T)) > 1e-7:
                    raise RuntimeError("Non-Hermitian Fock matrix")
                matrices[species, kappa] += 0.5 * (matrix + matrix.T)
                degeneracy, rho = 2 * abs(kappa), normal[species, kappa]
                exchange[channel] += 0.5 * degeneracy * float(np.sum(rho * matrix.T))
                if channel != "coulomb":
                    contraction = degeneracy * np.sum(brho[species, kappa] * action, axis=(0, 2))
                    rearr += dg[channel] / g[channel] * contraction / (4 * np.pi * r * r)
        mark("ordinary_fock")

        derivative_details = nonlinear_details
        if self.derivative_channels is not None:
            extra, rearr_extra, direct_extra, exchange_extra, derivative_details = (
                _parallel_derivative_evaluate(
                    self, normal, radial, brho, r3, g, dg, self._outer_executor, mixed_sources,
                    factor_sources, radial_diagonal=radial_diagonal,
                    mixed_diagonal=mixed_diagonal,
                )
            )
            for key in matrices:
                matrices[key] += extra[key]
            rearr += rearr_extra
            direct.update(direct_extra)
            exchange.update(exchange_extra)
        mark("derivative_channels")

        if self.omega_tensor_channels is not None:
            extension = self.omega_tensor_extension
            g["omega_tensor"] = np.array([
                extension.couplings(float(value)) for value in np.maximum(rb, 0.0)
            ])
            dg["omega_tensor"] = np.array([
                extension.derivative(float(value)) for value in np.maximum(rb, 0.0)
            ])
            extra, rearr_extra, direct_extra, exchange_extra, details = (
                self.omega_tensor_channels.evaluate(
                    normal, radial, brho, rb, g, dg, factor_sources=factor_sources,
                    radial_diagonal=radial_diagonal, mixed_diagonal=mixed_diagonal,
                )
            )
            for key in matrices:
                matrices[key] += extra[key]
            rearr += rearr_extra
            direct.update(direct_extra)
            exchange.update(exchange_extra)
            derivative_details = dict(derivative_details or {})
            derivative_details["omega_extension"] = details

        potentials = {}
        for species in (0, 1):
            vector = local["omega"] + (1 if species == 0 else -1) * local["rho"] + rearr
            scalar_field = local["sigma"] + ((1 if species == 0 else -1) * local["delta"]
                                               if self.delta_extension.enabled else 0.0)
            if species == 1:
                vector = vector + local["coulomb"]
            for kappa in s.kappas:
                potentials[species, kappa] = s.project_local(
                    kappa, np.array([vector + scalar_field, vector - scalar_field])
                ) + matrices[species, kappa]
        energy = kinetic + sum(direct.values()) + sum(exchange.values()) - s.mass_number * par.M
        mark("final_projection")
        return FieldResult(
            potentials, density, scalar, direct, exchange, kinetic, energy, rearr,
            self.backend, derivative_details,
        )


def make_spherical_functional(space, *, fock_outer_workers=1, threads=1, **kwargs):
    """Construct the serial default or a bounded outer-task variant.

    ``threads`` retains the legacy total budget and divisibility checks.
    Only ``fock_outer_workers`` creates Python workers. Each plan executes
    its recurrence scans on one thread; increasing ``threads`` alone creates
    no additional workers. NumPy and SciPy manage BLAS threads separately.
    """
    if isinstance(fock_outer_workers, bool) or not isinstance(fock_outer_workers, (int, np.integer)):
        raise ValueError("fock_outer_workers must be an integer")
    if fock_outer_workers < 1:
        raise ValueError("fock_outer_workers must be a positive integer")
    if fock_outer_workers == 1:
        return SphericalFunctional(space, threads=threads, **kwargs)
    if fock_outer_workers > _MAX_FOCK_TASK_THREADS:
        raise ValueError(f"fock_outer_workers must not exceed {_MAX_FOCK_TASK_THREADS}")
    if (isinstance(threads, bool) or not isinstance(threads, (int, np.integer))
            or threads < 1 or threads > _MAX_FOCK_TASK_THREADS or threads % fock_outer_workers):
        raise ValueError(
            "outer Fock requires a positive total thread budget divisible by fock_outer_workers"
        )
    return OuterParallelSphericalFunctional(
        space, outer_workers=int(fock_outer_workers), inner_threads=int(threads // fock_outer_workers),
        **kwargs,
    )
