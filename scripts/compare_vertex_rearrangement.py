#!/usr/bin/env python3
"""Compare explicit rearrangement with differentiation through PKA1 vertices.

The alternate field is the float64 PyTorch gradient of the complete discrete
energy with respect to normal density matrices. It never calls the production
field evaluator or parameter.derivatives. Only static basis, angular, radial
and contact geometry is shared. PyTorch is an optional diagnostic dependency.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import importlib
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
import torch


def tensor(value):
    return torch.as_tensor(np.asarray(value).copy(), dtype=torch.float64)


def number(value):
    return float(value.detach())


class VertexAutogradFunctional:
    """Differentiate the full energy, including both ends of every vertex pair."""

    def __init__(self, geometry, *, detach_vertices=False):
        self.geometry = geometry
        self.detach_vertices = detach_vertices
        s = geometry.space
        if (s.parameters.name != "PKA1" or geometry.delta_extension.enabled
                or geometry.omega_tensor_channels is not None
                or geometry.lowrank_exchange or geometry.isovector_fock_scale != 1.):
            raise ValueError("This diagnostic implements unextended, dense PKA1 only")
        self.r, self.w = tensor(s.r), tensor(s.w)
        self.basis = {k: tensor(b) for k, b in s.basis.items()}
        self.kinetic = {k: tensor(v) for k, v in s.kinetic.items()}
        self.propagators = {c: tensor(v) for c, v in geometry.propagators.items()}
        self.angular = {}
        self.plan_geometry = {}
        plans = list(geometry.plans.values())
        d = geometry.derivative_channels
        if d is not None:
            plans += [p for part in d.parts for p in part["plans"].values()]
        for plan in plans:
            # [ell, target_a, target_b, source_group, source_c, source_d]
            angular = np.zeros((len(plan.propagators), 2, 2, len(s.kappas), 2, 2))
            for (group, ell, a, c, b, dd), coefficient in zip(plan.indices, plan.coefficients):
                angular[ell, a, b, group, c, dd] += coefficient
            self.plan_geometry[id(plan)] = (tensor(angular), tensor(plan.propagators), plan.scale)
        self.contacts = ({(output, k): tensor(coeff) for output, tables in d.contacts.items()
                          for k, coeff in tables.items()} if d is not None else {})
        self.hartree_kernels = ({name: tensor(value) for name, value in d.hartree_kernels.items()}
                               if d is not None and d.hartree_kernels is not None else {})
        self.last_normal = None
        self.last_fields = None

    def __getattr__(self, name):
        return getattr(self.geometry, name)

    def vertices(self, density):
        """Keep density dependence inside the differentiable vertex graph."""
        p = self.space.parameters
        x = density / p.rho0
        g = {}
        for channel in ("sigma", "omega"):
            y = x + getattr(p, "d_" + channel)
            g[channel] = (getattr(p, "g_" + channel) * getattr(p, "a_" + channel)
                          * (1 + getattr(p, "b_" + channel) * y.square())
                          / (1 + getattr(p, "c_" + channel) * y.square()))
        g["rho"] = p.g_rho * torch.exp(-p.a_rho * x)
        g["pi"] = p.f_pi * torch.exp(-p.a_pi * x)
        g["rho_tensor"] = p.f_rho * torch.exp(-p.a_rho_tensor * x)
        from finite_nucleus.constants import ALPHA
        g["coulomb"] = torch.full_like(x, np.sqrt(4 * np.pi * ALPHA))
        return g

    def exchange_energy(self, plan, source, target, left, right, degeneracy):
        angular, propagator, scale = self.plan_geometry[id(plan)]
        contracted = torch.einsum("labgcd,gcdrs->labrs", angular, source)
        kernel = torch.sum(contracted * propagator[:, None, None], dim=0)
        kernel = scale * kernel * left[None, None, :, None] * right[None, None, None, :]
        # target[b,a,s,r] gives Tr(rho h), including unconstrained matrix derivatives.
        return .5 * degeneracy * torch.einsum(
            "abrs,basr,r,s->", kernel, target, self.w, self.w)

    def graph(self, normal):
        from finite_nucleus.constants import HBARC
        s, p = self.space, self.space.parameters
        r, w = self.r, self.w
        leaf = {key: tensor(value).requires_grad_(True) for key, value in normal.items()}
        radial, diagonals, density, scalar = {}, {}, [], []
        kinetic = torch.zeros((), dtype=torch.float64)
        for t in (0, 1):
            blocks, diag_blocks = [], []
            dt, st = torch.zeros_like(r), torch.zeros_like(r)
            for k in s.kappas:
                b, rho = self.basis[k], leaf[t, k]
                rb = torch.einsum("ari,ij,bsj->abrs", b, rho, b)
                diag = torch.diagonal(rb, dim1=-2, dim2=-1)
                blocks.append(rb)
                diag_blocks.append(diag)
                factor = 2 * abs(k) / (4 * np.pi * r.square())
                dt = dt + factor * (diag[0, 0] + diag[1, 1])
                st = st + factor * (diag[0, 0] - diag[1, 1])
                kinetic = kinetic + 2 * abs(k) * torch.sum(self.kinetic[k] * rho.T)
            radial[t], diagonals[t] = torch.stack(blocks), torch.stack(diag_blocks)
            density.append(dt)
            scalar.append(st)
        density, scalar = torch.stack(density), torch.stack(scalar)
        rb, rs, r3 = density.sum(0), scalar.sum(0), density[0] - density[1]
        if number(rb.min()) < -1e-10:
            raise ValueError("Negative baryon density")
        vertex_density = rb.clone()
        if self.detach_vertices:
            vertex_density = vertex_density.detach().requires_grad_(True)
        g = self.vertices(vertex_density)
        source = {"sigma": rs, "omega": rb, "rho": r3, "coulomb": density[1]}
        direct, exchange, bare, contact = {}, {}, {}, {}
        wr2 = w * r.square()
        for c in self.channels:
            coupled = g[c] * source[c]
            sign = -1 if c == "sigma" else 1
            direct[c] = .5 * 4 * np.pi * sign * HBARC * (
                (wr2 * coupled) @ (self.propagators[c][0] @ (wr2 * coupled)))
            exchange[c] = torch.zeros((), dtype=torch.float64)
        if self.use_exchange:
            for t in (0, 1):
                for group, k in enumerate(s.kappas):
                    for c in self.channels:
                        if c == "coulomb" and t == 0:
                            continue
                        src = radial[t] + 2 * radial[1 - t] if c == "rho" else radial[t]
                        exchange[c] = exchange[c] + self.exchange_energy(
                            self.plans[k, c], src, radial[t][group], g[c], g[c], 2 * abs(k))
        d = self.derivative_channels
        if d is not None:
            cp = d.pi_scale * HBARC / p.m_pi * g["pi"]
            ct = d.tensor_scale * HBARC / (2 * p.M) * g["rho_tensor"]
            coupling = {"pi": cp, "rho_tensor": ct, "rho": g["rho"]}
            for c in d.channels:
                direct[c] = torch.zeros((), dtype=torch.float64)
                exchange[c] = torch.zeros((), dtype=torch.float64)
                bare[c] = torch.zeros((), dtype=torch.float64)
                contact[c] = torch.zeros((), dtype=torch.float64)
            if d.has_tensor and d.tensor_scale:
                tensor3 = torch.zeros_like(r)
                for group, k in enumerate(s.kappas):
                    cross = (diagonals[0][group, 0, 1] + diagonals[0][group, 1, 0]
                             - diagonals[1][group, 0, 1] - diagonals[1][group, 1, 0])
                    tensor3 = tensor3 + 2 * abs(k) / (4 * np.pi * r.square()) * cross
                vs, ts = g["rho"] * r3, ct * tensor3
                kernels = self.hartree_kernels
                ut = -kernels["right"] @ (wr2 * ts)
                duv = kernels["left"] @ (wr2 * vs)
                dut = -kernels["mixed"] @ (wr2 * ts)
                direct["rho_tensor"] = (-.5 * 4 * np.pi * HBARC * (wr2 @ (ts * dut))
                                         - 4 * np.pi * HBARC / 6 * (wr2 @ ts.square()))
                direct["rho_vt"] = .5 * 4 * np.pi * HBARC * (wr2 @ (vs * ut - ts * duv))
            if self.use_exchange:
                for t in (0, 1):
                    src = radial[t] + 2 * radial[1 - t]
                    diag_source = diagonals[t] + 2 * diagonals[1 - t]
                    for part in d.parts:
                        c, left, right = part["output"], part["left"], part["right"]
                        for group, k in enumerate(s.kappas):
                            value = self.exchange_energy(part["plans"][k], src, radial[t][group],
                                                         coupling[left], coupling[right], 2 * abs(k))
                            bare[c] = bare[c] + value
                            exchange[c] = exchange[c] + value
                    for c, tables in d.contacts.items():
                        for group, k in enumerate(s.kappas):
                            local = torch.einsum("gacbd,gcdr->abr", self.contacts[c, k], diag_source)
                            local = local * (-self.fock_scale * HBARC * coupling[c].square() / r.square())
                            value = .5 * 2 * abs(k) * torch.einsum(
                                "abr,bar,r->", local, diagonals[t][group], w)
                            contact[c] = contact[c] + value
                            exchange[c] = exchange[c] + value
        energy = kinetic + sum(direct.values()) + sum(exchange.values()) - s.mass_number * p.M
        return leaf, vertex_density, energy, density, scalar, kinetic, direct, exchange

    def evaluate(self, normal):
        from finite_nucleus.functionals.functional import FieldResult
        leaf, vertex_density, energy, density, scalar, kinetic, direct, exchange = self.graph(normal)
        keys = list(leaf)
        gradients = torch.autograd.grad(energy, [*(leaf[key] for key in keys), vertex_density])
        potentials = {}
        for key, grad in zip(keys, gradients[:-1]):
            k = key[1]
            h = (grad + grad.T) / (2 * 2 * abs(k))
            potentials[key] = h.detach().numpy() - self.space.kinetic[k]
        # This is a diagnostic extraction, never added to the AD Hamiltonian.
        rearr = gradients[-1].detach().numpy() / (4 * np.pi * self.space.w * self.space.r**2)
        result = FieldResult(potentials, density.detach().numpy(), scalar.detach().numpy(),
                             {k: number(v) for k, v in direct.items()},
                             {k: number(v) for k, v in exchange.items()}, number(kinetic),
                             number(energy), rearr, "pytorch-autograd-float64",
                             {"field_derivation": "full density-matrix gradient through vertex graph",
                              "detach_vertices": self.detach_vertices})
        self.last_normal = {key: value.copy() for key, value in normal.items()}
        self.last_fields = result
        return result


def compare_fields(first, second):
    return {
        "energy_difference_mev": second.energy_no_cm - first.energy_no_cm,
        "maximum_potential_difference_mev": max(float(np.max(np.abs(second.potentials[k] - value)))
                                                 for k, value in first.potentials.items()),
        "maximum_rearrangement_difference_mev": float(np.max(np.abs(second.rearrangement - first.rearrangement))),
        "direct_differences_mev": {c: second.direct_energies[c] - v for c, v in first.direct_energies.items()},
        "exchange_differences_mev": {c: second.exchange_energies[c] - v for c, v in first.exchange_energies.items()},
    }


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def fixed_density_checks(space, original, alternate):
    initial = space.initial_potentials()
    occupied = space.fill_hartree_fock(initial, 8, 8)
    normal = space.normal_from_orbits(occupied)
    initial_check = compare_fields(original.evaluate(normal), alternate.evaluate(normal))
    # An asymmetric proton rotation activates the tiny isovector direct terms.
    target = next(o for o in occupied if o["species"] == 1 and o["kappa"] == -1)
    key, v = (1, -1), target["vector"]
    tangent = np.cos(np.arange(len(v)) + .37)
    tangent -= (tangent @ v) * v
    tangent /= np.linalg.norm(tangent)

    def rotated(angle):
        vector = np.cos(angle) * v + np.sin(angle) * tangent
        state = dict(normal)
        state[key] = normal[key] + np.outer(vector, vector) - np.outer(v, v)
        return vector, state

    angle = .037
    vector, state = rotated(angle)
    a, b = original.evaluate(state), alternate.evaluate(state)
    rotated_check = compare_fields(a, b)
    derivative_vector = -np.sin(angle) * v + np.cos(angle) * tangent
    analytic = 2 * 2 * abs(key[1]) * float(derivative_vector @ (space.kinetic[key[1]] + b.potentials[key]) @ vector)
    differences = []
    for step in (3e-4, 1e-4, 3e-5, 1e-5):
        with torch.no_grad():
            plus = number(alternate.graph(rotated(angle + step)[1])[2])
            minus = number(alternate.graph(rotated(angle - step)[1])[2])
        numerical = (plus - minus) / (2 * step)
        differences.append({"step": step, "analytic_mev": analytic, "numerical_mev": numerical,
                            "error_mev": analytic - numerical})
    frozen = VertexAutogradFunctional(original, detach_vertices=True).evaluate(state)
    frozen_derivative = 4 * float(derivative_vector @ (space.kinetic[-1] + frozen.potentials[key]) @ vector)
    negative_control = {"maximum_missing_field_mev": max(float(np.max(np.abs(b.potentials[k] - frozen.potentials[k])))
                                                          for k in normal),
                        "derivative_error_vs_connected_mev": frozen_derivative - analytic}
    checks = {"initial_density": initial_check, "asymmetric_rotated_density": rotated_check,
              "finite_difference": differences, "detached_vertex_negative_control": negative_control}
    if any(c["maximum_potential_difference_mev"] > 2e-8 or abs(c["energy_difference_mev"]) > 2e-8
           or c["maximum_rearrangement_difference_mev"] > 2e-8 for c in (initial_check, rotated_check)):
        raise AssertionError(json.dumps(checks))
    if abs(differences[-1]["error_mev"]) > 2e-5 or negative_control["maximum_missing_field_mev"] < .1:
        raise AssertionError(json.dumps(checks))
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True, help="Clean source snapshot, not the dirty checkout")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--original-result", type=Path)
    parser.add_argument("--checks-only", action="store_true")
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Output must be empty")
    args.output.mkdir(parents=True, exist_ok=True)
    source = args.source_root.resolve()
    sys.path.insert(0, str(source / "src"))
    torch.set_num_threads(1)
    from threadpoolctl import threadpool_limits
    from finite_nucleus.basis.spherical_basis import DiracOscillatorBasis
    from finite_nucleus.functionals.functional import SphericalFunctional
    settings = json.loads((source / "examples/PKA1_O16.json").read_text(encoding="utf-8"))["solver"]
    settings = dict(settings, check_variation=True)
    source_hashes = {str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in sorted((source / "src").rglob("*.py"))}
    write_json(args.output / "provenance.json", {"source_root": str(source), "source_sha256": source_hashes,
        "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "settings": settings, "torch": torch.__version__, "numpy": np.__version__,
        "independence": "Only static geometry shared; alternate uses no production evaluate or coupling derivatives"})
    with threadpool_limits(limits=1):
        space = DiracOscillatorBasis(16, parameter_set="PKA1", shells=settings["shells"],
            kappa_max=settings["kappa_max"], spacing=settings["spacing"], radius=settings["radius"])
        original = SphericalFunctional(space, mode="rhf", backend="python")
        alternate = VertexAutogradFunctional(original)
        checks = fixed_density_checks(space, original, alternate)
        write_json(args.output / "fixed_density_checks.json", checks)
        print(json.dumps({"fixed_density_checks": checks}), flush=True)
        if args.checks_only:
            return
        module = importlib.import_module("finite_nucleus.solvers.spherical")
        factory = module.make_spherical_functional
        endpoints = {}
        results = {}
        for name in ("explicit", "vertex_autograd"):
            created = []

            def make(*values, **kwargs):
                geometry = factory(*values, **kwargs)
                functional = geometry if name == "explicit" else VertexAutogradFunctional(geometry)
                created.append(functional)
                return functional

            def progress(row):
                if row["iteration"] == 1 or row["iteration"] % 10 == 0 or row["residual_mev"] < 1e-5:
                    print(json.dumps({"method": name, **row}), flush=True)

            started = time.perf_counter()
            with patch.object(module, "make_spherical_functional", make):
                result, profiles, history = module.solve_spherical(**settings, progress=progress,
                    checkpoint=args.output / name / "state.npz")
            data = asdict(result)
            data["diagnostic_method"] = name
            data["wall_seconds"] = time.perf_counter() - started
            write_json(args.output / name / "result.json", data)
            write_json(args.output / name / "history.json", history)
            np.savez_compressed(args.output / name / "profiles.npz", **profiles)
            with np.load(args.output / name / "state.npz", allow_pickle=False) as saved:
                potentials = {(t, k): saved[f"restart_potential_{t}_{k}"].copy()
                              for t in (0, 1) for k in space.kappas}
            endpoint_space = created[0].space
            normal = endpoint_space.normal_from_orbits(endpoint_space.fill_hartree_fock(potentials, 8, 8))
            endpoints[name] = normal
            np.savez_compressed(args.output / name / "normal.npz", **{f"rho_{t}_{k}": value
                               for (t, k), value in normal.items()})
            results[name] = data
        cross_checks = {}
        for name, normal in endpoints.items():
            first, second = original.evaluate(normal), alternate.evaluate(normal)
            cross_checks[name] = compare_fields(first, second)
            np.savez_compressed(args.output / name / "rearrangement.npz", r=space.r,
                                explicit=first.rearrangement, vertex_autograd=second.rearrangement)
        keys = ("energy_no_cm", "energy_cm_microscopic", "energy_with_microscopic_cm",
                "charge_rms_radius", "neutron_rms_radius", "proton_rms_radius", "iterations", "field_residual_mev")
        comparison = {"observable_differences_vertex_minus_explicit": {
            key: results["vertex_autograd"][key] - results["explicit"][key] for key in keys},
            "same_density_endpoint_checks": cross_checks,
            "maximum_density_profile_difference_fm3": float(np.max(np.abs(
                alternate.evaluate(endpoints["vertex_autograd"]).density
                - original.evaluate(endpoints["explicit"]).density))),
            "maximum_normal_matrix_difference": max(float(np.max(np.abs(endpoints["vertex_autograd"][k] - value)))
                                                      for k, value in endpoints["explicit"].items())}
        if args.original_result:
            old = json.loads(args.original_result.read_text(encoding="utf-8"))
            comparison["fresh_explicit_minus_previous_run"] = {key: results["explicit"][key] - old[key] for key in keys}
        checks_passed = all(v["maximum_potential_difference_mev"] < 2e-8 for v in cross_checks.values())
        checks_passed &= abs(comparison["observable_differences_vertex_minus_explicit"]["energy_no_cm"]) < 1e-7
        checks_passed &= all(results[name]["variational_check"]["passed"] for name in results)
        comparison["passed"] = bool(checks_passed)
        write_json(args.output / "comparison.json", comparison)
        print(json.dumps(comparison, indent=2), flush=True)
        if not checks_passed:
            raise AssertionError("Comparison failed; inspect saved artifacts")


if __name__ == "__main__":
    main()
