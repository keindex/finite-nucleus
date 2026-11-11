#!/usr/bin/env python3
"""Reconstruct RHFB rearrangement fields and run explicit omission diagnostics.

The original functional energy is retained. The omission branch subtracts
only the local rearrangement matrix from h, at every SCF iteration. It is
therefore a deliberately nonvariational diagnostic, not a new functional.
No production solver or existing campaign artifacts are modified.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
BASE = ROOT / "output/li2026_delta_comparison_20261101/runs"
DEFAULT_OUT = ROOT / "output/rhfb_rearrangement_20261102"
MODELS = ("RHF-NK1-DELTA", "RHF-NK2-DELTA", "PKA1", "PKO1", "PKO2", "PKO3", "RHF-NK1", "RHF-NK2")
NUCLEI = ("O16", "Ca48", "Sn120", "Pb208")
OMISSION_MODEL = "RHF-NK1-DELTA"
LABEL = "nonvariational_rearrangement_omission_diagnostic"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_hashes():
    paths = [Path(__file__), *sorted((ROOT / "src/finite_nucleus").rglob("*.py"))]
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}


def rearrangement_matrices(space, fields):
    import numpy as np
    diagonal = np.stack([fields.rearrangement, fields.rearrangement])
    by_kappa = {k: space.project_local(k, diagonal) for k in space.kappas}
    return {(t, k): by_kappa[k] for t in (0, 1) for k in space.kappas}


class OmitRearrangement:
    """Process-local field adapter; leaves all energy terms unchanged."""

    def __init__(self, functional):
        self.functional = functional

    def __getattr__(self, name):
        return getattr(self.functional, name)

    def evaluate(self, normal):
        fields = self.functional.evaluate(normal)
        removed = rearrangement_matrices(self.space, fields)
        return replace(fields, potentials={key: value - removed[key] for key, value in fields.potentials.items()})

    def close(self):
        # The campaign owns the shared plans, including endpoint verification.
        pass


def load_normal(path, space):
    import numpy as np
    with np.load(path, allow_pickle=False) as state:
        np.testing.assert_array_equal(state["r"], space.r)
        np.testing.assert_array_equal(state["w"], space.w)
        return {(t, k): state[f"rho_{t}_{k}"].copy() for t in (0, 1) for k in space.kappas}


def stationarity(path, space, potentials):
    """Full Dirac-Nambu commutator at a stored generalized density."""
    import numpy as np
    values = {}
    data = read(Path(path).with_name("result.json"))
    with np.load(path, allow_pickle=False) as state:
        for t, species in ((0, "n"), (1, "p")):
            residual = 0.
            for k in space.kappas:
                rho, kappa, delta = (state[f"{name}_{t}_{k}"] for name in ("rho", "kappa", "delta"))
                identity = np.eye(len(rho))
                h = space.kinetic[k] + potentials[t, k] - (space.parameters.M + data["chemical_potentials_mev"][species]) * identity
                hfb = np.block([[h, delta], [delta, -h]])
                density = np.block([[rho, -kappa], [-kappa, identity-rho]])
                residual = max(residual, float(np.max(np.abs(hfb @ density-density @ hfb))))
            values[species] = residual
    return values


def observables(data):
    return {
        "binding_mev": -data["energy_with_microscopic_cm"],
        "binding_per_nucleon_mev": -data["energy_with_microscopic_cm"] / data["nucleus"]["A"],
        "charge_radius_fm": data["charge_rms_radius"],
        "neutron_radius_fm": data["neutron_rms_radius"],
        "proton_radius_fm": data["proton_rms_radius"],
        "neutron_skin_fm": data["neutron_rms_radius"] - data["proton_rms_radius"],
        "neutron_pairing_gap_mev": data["average_pairing_gaps_mev"]["n"],
        "proton_pairing_gap_mev": data["average_pairing_gaps_mev"]["p"],
        "neutron_pairing_energy_mev": data["pairing_energies"]["n"],
        "proton_pairing_energy_mev": data["pairing_energies"]["p"],
    }


def fixed_density(model, nucleus, output, threads=2, finite_difference=True, omission=True):
    import numpy as np
    from finite_nucleus.basis.spherical_basis import DiracOscillatorBasis
    from finite_nucleus.config.resolution import resolve
    from finite_nucleus.config.runtime import _solver_parameters
    from finite_nucleus.functionals.parallel_functional import make_spherical_functional

    started = time.monotonic()
    case = model + "_" + nucleus
    baseline = BASE / case
    target = Path(output) / "cases" / case
    target.mkdir(parents=True, exist_ok=True)
    resolved_original = read(baseline / "resolved_config.json")
    _, call, resolved = resolve(resolved_original)
    raw = read(baseline / "result.json")
    assert raw["mode"] == "rhfb" and raw["converged"]
    assert call["no_sea"] == "full" and call["pairing_strength"] == 1. and call["fock_scale"] == 1.
    baseline_hashes = {name: digest(baseline / name) for name in ("state.npz", "result.json", "resolved_config.json")}
    with _solver_parameters(call["parameter_set"], resolved["resolved_parameters"]):
        space = DiracOscillatorBasis(call["z"] + call["n"], **{k: call[k] for k in (
            "shells", "kappa_max", "spacing", "radius", "oscillator_length", "parameter_set")})
        functional = make_spherical_functional(space, mode="rhf", threads=threads, fock_outer_workers=threads,
            **{k: call[k] for k in ("backend", "fock_scale", "isovector_fock_scale", "pion_vertex_scale",
                "rho_tensor_vertex_scale", "derivative_cusp_correction", "delta_extension", "fock_acceleration")})
        try:
            normal = load_normal(baseline / "state.npz", space)
            fields = functional.evaluate(normal)
            energy_error = fields.energy_no_cm - raw["energy_particle_hole"]
            assert abs(energy_error) < 3e-7, (case, energy_error)
            volume = 4*np.pi*space.w*space.r**2
            numbers = fields.density @ volume
            np.testing.assert_allclose(numbers, [call["n"], call["z"]], rtol=0, atol=2e-8)
            rearr = rearrangement_matrices(space, fields)
            trace = sum(2*abs(k)*float(np.sum(normal[t, k]*rearr[t, k].T)) for t, k in normal)
            integral = float(volume @ (fields.density.sum(axis=0)*fields.rearrangement))
            assert abs(trace-integral) < 2e-8
            assert np.all(np.isfinite(fields.rearrangement))
            total_density = fields.density.sum(axis=0)
            bulk = total_density > 1e-4
            index_peak = int(np.argmax(np.abs(fields.rearrangement)))
            row = {
                "model": model, "nucleus": nucleus, "method": "RHFB", "Z": call["z"], "N": call["n"],
                "A": space.mass_number, "basis": space.settings(), "source_run": baseline.relative_to(ROOT).as_posix(),
                "baseline_sha256": baseline_hashes, "reconstructed_ph_energy_error_mev": energy_error,
                "density_particle_numbers": {"n": float(numbers[0]), "p": float(numbers[1])},
                "sigma_r_density_weighted_mean_mev": integral / space.mass_number,
                "sigma_r_species_weighted_mean_mev": {sp: float(volume @ (fields.density[t]*fields.rearrangement) / numbers[t])
                    for t, sp in ((0, "n"), (1, "p"))},
                "sigma_r_min_mev": float(fields.rearrangement.min()),
                "sigma_r_max_mev": float(fields.rearrangement.max()),
                "sigma_r_peak_radius_fm": float(space.r[index_peak]),
                "sigma_r_bulk_min_mev": float(fields.rearrangement[bulk].min()),
                "sigma_r_bulk_max_mev": float(fields.rearrangement[bulk].max()),
                "trace_rho_sigma_r_mev_not_energy_correction": trace,
                "trace_integral_error_mev": trace-integral,
                "full_baseline_observables": observables(raw),
                "original_fresh_hfb_commutator_mev": stationarity(baseline / "state.npz", space, fields.potentials),
                "omitted_field_hfb_commutator_at_full_density_mev": stationarity(baseline / "state.npz", space,
                    {key: value-rearr[key] for key, value in fields.potentials.items()}),
                "scope": "Fixed-density field diagnostic; the trace is not an additive binding-energy term.",
            }
            extension = functional.delta_extension
            row["delta_vertex_density_derivative_max"] = float(max(abs(extension.derivative(float(x))) for x in total_density))
            np.savez_compressed(target / "fixed_density_fields.npz", r_fm=space.r, w_fm=space.w,
                rho_n_fm3=fields.density[0], rho_p_fm3=fields.density[1], sigma_r_mev=fields.rearrangement)
            np.savetxt(target / "fixed_density_fields.csv", np.column_stack([space.r, fields.density.T, fields.rearrangement]),
                delimiter=",", header="r_fm,rho_n_fm3,rho_p_fm3,sigma_r_mev", comments="")
            if finite_difference and model == OMISSION_MODEL:
                # The direction adds one nucleon per unit eta. This is a
                # derivative check, not a new nucleus or separation energy.
                analytic = sum(2*abs(k)*float(np.sum(normal[t, k]*(space.kinetic[k]+fields.potentials[t, k]).T))
                    for t, k in normal) / space.mass_number
                derivatives = []
                for step in (1e-3, 5e-4):
                    plus = {key: value*(1+step/space.mass_number) for key, value in normal.items()}
                    minus = {key: value*(1-step/space.mass_number) for key, value in normal.items()}
                    numeric = (functional.evaluate(plus).energy_no_cm-functional.evaluate(minus).energy_no_cm) / (2*step)
                    derivatives.append({"step": step, "numeric_mev": numeric, "full_field_mev": analytic,
                        "full_error_mev": numeric-analytic,
                        "without_rearrangement_field_mev": analytic-integral/space.mass_number,
                        "omitted_error_mev": numeric-analytic+integral/space.mass_number})
                    assert abs(numeric-analytic) < 3e-5, (case, numeric, analytic)
                row["energy_directional_derivative_check"] = {
                    "direction": "delta_rho = rho/A; A in the rest-mass subtraction is held fixed",
                    "steps": derivatives, "passed": True}
            row["fixed_elapsed_seconds"] = time.monotonic()-started
            write(target / "fixed_summary.json", row)
            print("FIXED " + case + " mean=" + str(round(row["sigma_r_density_weighted_mean_mev"], 6)), flush=True)
            if omission and model == OMISSION_MODEL:
                omission_run(space, functional, call, resolved, baseline, target)
            assert all(digest(baseline / name) == checksum for name, checksum in baseline_hashes.items())
            return row
        finally:
            if hasattr(functional, "close"):
                functional.close()


def omission_run(space, functional, call, resolved, baseline, target):
    import numpy as np
    from finite_nucleus.config.runtime import run

    out = target / "without_rearrangement"
    if (out / "diagnostic.json").exists():
        raise ValueError("Refusing to replace an existing omission endpoint")
    settings = dict(call, restart_file=str(baseline / "state.npz"), threads=functional.outer_workers,
        fock_outer_workers=functional.outer_workers, energy_tolerance=1e-8, max_iterations=250, checkpoint_interval=5)
    saved = dict(resolved, solver={**resolved["solver"], **{k: v for k, v in settings.items() if k != "delta_extension"}},
        output={**resolved["output"], "directory": str(out)})
    write(target / "diagnostic_input.json", {
        "diagnostic": LABEL, "energy_functional_changed": False,
        "change": "h_without = h_full - project_local(Sigma_R * identity_Dirac), at every iteration",
        "model": OMISSION_MODEL, "baseline": str(baseline), "configuration": saved,
        "restart_limit": "Diagnostic states must never seed a production calculation without provenance review."})
    module = importlib.import_module("finite_nucleus.solvers.rhfb")

    def factory(new_space, **options):
        np.testing.assert_array_equal(new_space.r, space.r)
        assert asdict(new_space.parameters) == asdict(space.parameters)
        for k in space.kappas:
            np.testing.assert_array_equal(new_space.basis[k], space.basis[k])
        return OmitRearrangement(functional)

    with patch.object(module, "make_spherical_functional", side_effect=factory):
        run(module.solve_rhfb, settings, saved, configuration_path=target / "diagnostic_input.json")
    raw = read(out / "result.json")
    raw["diagnostic"] = LABEL
    raw["validation_status"] = "Converged RHFB-form field iteration after deliberately omitting rearrangement; nonvariational for the original functional. Not a physical prediction of that functional."
    raw["settings"]["rearrangement_in_single_particle_field"] = False
    write(out / "result.json", raw)
    normal = load_normal(out / "state.npz", space)
    fields = functional.evaluate(normal)
    removed = rearrangement_matrices(space, fields)
    fresh_omitted = {key: value-removed[key] for key, value in fields.potentials.items()}
    checks = {
        "mode_is_rhfb": raw["mode"] == "rhfb", "converged": raw["converged"],
        "ph_residual": raw["field_residual_mev"] < settings["tolerance"],
        "pp_residual": raw["pairing_residual_mev"] < (settings["pairing_tolerance"] or settings["tolerance"]),
        "particle_number": all(abs(raw["particle_numbers"][sp]-count) < settings["number_tolerance"]
            for sp, count in (("n", settings["n"]), ("p", settings["z"]))),
        "same_energy_functional": abs(fields.energy_no_cm-raw["energy_particle_hole"]) < 3e-7,
        "energy_decomposition": abs(raw["energy_no_cm"]-raw["energy_particle_hole"]-sum(raw["pairing_energies"].values())) < 1e-8,
        "energy_cm_decomposition": abs(raw["energy_with_microscopic_cm"]-raw["energy_no_cm"]-raw["energy_cm_microscopic"]) < 1e-8,
        "fresh_omitted_stationarity": all(x < settings["tolerance"] for x in stationarity(out / "state.npz", space, fresh_omitted).values()),
        "hfb_density_normalization": all(raw["diagnostics"][sp]["canonical_normalization_error"] < 1e-8 for sp in ("n", "p")),
        "hfb_idempotency": raw["center_of_mass"]["is_ensemble"] or all(raw["diagnostics"][sp]["idempotency_error"] < 1e-8 for sp in ("n", "p")),
    }
    full = observables(read(baseline / "result.json"))
    omitted = observables(raw)
    report = {"model": OMISSION_MODEL, "nucleus": target.name.split("_")[-1], "diagnostic": LABEL,
        "full": full, "without_rearrangement": omitted,
        "difference_without_minus_full": {key: omitted[key]-value for key, value in full.items()},
        "checks": checks, "all_checks_passed": all(checks.values()),
        "original_functional_hfb_commutator_at_omitted_endpoint_mev": stationarity(out / "state.npz", space, fields.potentials),
        "omitted_functional_hfb_commutator_at_omitted_endpoint_mev": stationarity(out / "state.npz", space, fresh_omitted),
        "state_sha256": digest(out / "state.npz"), "result_sha256": digest(out / "result.json"),
        "interpretation": "Difference of two converged field iterations evaluated with the same original energy. The omission endpoint is not stationary for the original functional."}
    write(out / "diagnostic.json", report)
    assert report["all_checks_passed"], checks
    print("OMISSION ACCEPTED " + target.name, flush=True)


def launch(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    identity = output / "study.json"
    study = {"schema": "rhfb-rearrangement-diagnostic-v1", "started_utc": datetime.now(timezone.utc).isoformat(),
        "baseline_directory": BASE.relative_to(ROOT).as_posix(), "models": list(MODELS), "nuclei": list(NUCLEI),
        "omission_model": OMISSION_MODEL, "omission_scope": LABEL, "finite_difference_steps": [1e-3, 5e-4],
        "source_sha256": source_hashes(), "workers": args.workers, "fock_workers_per_case": args.threads,
        "binding_convention": "B=-energy_with_microscopic_cm", "experimental_references": "references/finite_nucleus_experiment.json"}
    if identity.exists():
        existing = read(identity)
        assert existing["source_sha256"] == study["source_sha256"], "Campaign source changed; use a new output directory"
    else:
        write(identity, study)
    (output / "logs").mkdir(exist_ok=True)
    environment = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
        BLIS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", PYTHONIOENCODING="utf-8")

    def job(model, nucleus):
        case = model + "_" + nucleus
        directory = output / "cases" / case
        finished = (directory / "fixed_summary.json").exists()
        if model == OMISSION_MODEL:
            finished = finished and (directory / "without_rearrangement/diagnostic.json").exists()
        if finished:
            print("PRESERVED " + case, flush=True)
            return
        with (output / "logs" / (case + ".log")).open("w", encoding="utf-8") as log:
            result = subprocess.run([sys.executable, "-u", str(Path(__file__).resolve()), "--case", model, nucleus,
                "--output", str(output), "--threads", str(args.threads)], cwd=ROOT, env=environment,
                stdout=log, stderr=subprocess.STDOUT, check=False)
        write(output / "case_status" / (case + ".json"), {"case": case, "exit_code": result.returncode})
        print("DONE " + case + " exit=" + str(result.returncode), flush=True)
        if result.returncode:
            raise RuntimeError("Case failed: " + case)

    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(job, model, nucleus): (model, nucleus) for model in MODELS for nucleus in NUCLEI}
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as error:
                failures.append(str(error))
    write(output / "campaign_status.json", {"complete": not failures, "failures": failures,
        "finished_utc": datetime.now(timezone.utc).isoformat()})
    if failures:
        raise RuntimeError("; ".join(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--case", nargs=2, metavar=("MODEL", "NUCLEUS"))
    args = parser.parse_args()
    if args.case:
        fixed_density(*args.case, args.output, threads=args.threads)
    else:
        launch(args)


if __name__ == "__main__":
    main()
