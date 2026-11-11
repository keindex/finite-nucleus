#!/usr/bin/env python3
"""Check Li-2026 Table II before interpreting finite-nucleus extrapolations."""

import argparse
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from finite_nucleus.interactions.li2026_delta import MODEL_NAMES, PAPER_SOURCE, build_model
from finite_nucleus.interactions.parameters import PARAMETER_SETS, get_parameters
from finite_nucleus.solvers.matter import solve_matter


@contextmanager
def registered(parameters):
    """Expose one immutable model to the existing name-based matter API."""
    previous = PARAMETER_SETS.get(parameters.name)
    PARAMETER_SETS[parameters.name] = parameters
    try:
        yield
    finally:
        if previous is None:
            del PARAMETER_SETS[parameters.name]
        else:
            PARAMETER_SETS[parameters.name] = previous


def bulk_properties(parameters, delta, points, step_fraction):
    cache = {}

    def matter(rho, alpha=0.):
        key = (float(rho), float(alpha))
        if key not in cache:
            cache[key] = solve_matter(
                rho, alpha, parameters.name, points=points,
                tolerance=1e-10, delta_extension=delta, tensor_contact="subtract")
        return cache[key]

    def energy(rho):
        return matter(rho).energy_per_particle

    def symmetry(rho):
        e0 = energy(rho)
        coarse = (matter(rho, .08).energy_per_particle - e0) / .08**2
        fine = (matter(rho, .04).energy_per_particle - e0) / .04**2
        return (4 * fine - coarse) / 3

    minimum = minimize_scalar(energy, bounds=(.12, .19), method="bounded",
                              options={"xatol": 1e-10})
    if not minimum.success or min(minimum.x - .12, .19 - minimum.x) < 1e-4:
        raise RuntimeError("No interior saturation minimum in the declared density interval")
    rho = float(minimum.x)
    h = step_fraction * rho
    e = {i: energy(rho + i*h) for i in (-2, -1, 0, 1, 2)}
    s = {i: symmetry(rho + i*h) for i in (-2, -1, 0, 1, 2)}
    second = lambda f: (-f[2] + 16*f[1] - 30*f[0] + 16*f[-1] - f[-2]) / (12*h*h)
    center = matter(rho)
    return {
        "rho0_fm3": rho,
        "energy_per_particle_mev": e[0],
        "K_mev": 9*rho*rho*second(e),
        "Q_sat_mev": 27*rho**3*(e[2] - 2*e[1] + 2*e[-1] - e[-2]) / (2*h**3),
        "Mstar_over_M": center.dirac_mass_ratios["n"],
        "E_sym_mev": s[0],
        "L_mev": 3*rho*(s[-2] - 8*s[-1] + 8*s[1] - s[2]) / (12*h),
        "K_sym_mev": 9*rho*rho*second(s),
        "pressure_mev_fm3": center.pressure,
        "saturation_state": asdict(center),
        "density_step_fraction": step_fraction,
        "quadrature_points": points,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--points", type=int, default=48)
    args = parser.parse_args(argv)
    if args.points < 16:
        parser.error("Use at least 16 quadrature points")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        parser.error("Use an empty output directory")

    scan = []
    for amplitude in ("rho0", "zero"):
        for contact in ("subtract", "retain"):
            for name in MODEL_NAMES:
                model = build_model(name, amplitude_reference=amplitude)
                with registered(model.parameters):
                    state = solve_matter(model.parameters.rho0, 0., name,
                                         points=args.points, tolerance=1e-10,
                                         delta_extension=model.delta, tensor_contact=contact)
                target = model.metadata["paper_saturation"]["energy_per_particle_mev"]
                scan.append(dict(model=name, amplitude_reference=amplitude,
                                 tensor_contact=contact, energy_per_particle_mev=state.energy_per_particle,
                                 paper_energy_per_particle_mev=target,
                                 difference_mev=state.energy_per_particle-target))

    results, models = {}, {}
    for name in MODEL_NAMES + ("PKO1", "PKO2", "PKO3", "PKA1"):
        if name in MODEL_NAMES:
            model = build_model(name, amplitude_reference="rho0")
            parameters, delta = model.parameters, model.delta
            models[name] = model.metadata
        else:
            parameters, delta = get_parameters(name), None
            models[name] = {"parameters": asdict(parameters), "scope": "Unmodified published comparator"}
        with registered(parameters):
            standard = bulk_properties(parameters, delta, args.points, .01)
            refined = bulk_properties(parameters, delta, args.points + 8, .005)
        result = {"computed": refined,
                  "numerical_changes": {key: refined[key]-standard[key] for key in
                                        ("rho0_fm3", "energy_per_particle_mev", "K_mev", "E_sym_mev", "L_mev", "K_sym_mev", "Q_sat_mev")}}
        if name in MODEL_NAMES:
            target = model.metadata["paper_saturation"]
            result["paper"] = target
            result["paper_differences"] = {key: refined[key]-target[key] for key in target}
            # Declared reproduction tolerances reflect printed four-digit parameters.
            tolerances = {"rho0_fm3": .001, "energy_per_particle_mev": .02,
                          "K_mev": 1., "Mstar_over_M": .002, "E_sym_mev": .15, "L_mev": 1.}
            result["checks"] = {key: bool(abs(result["paper_differences"][key]) < tolerance)
                                for key, tolerance in tolerances.items()}
            result["tolerances"] = tolerances
        results[name] = result
        print(json.dumps({"model": name, **{key: refined[key] for key in
                         ("rho0_fm3", "energy_per_particle_mev", "E_sym_mev", "L_mev", "K_mev", "Q_sat_mev")},
                         "checks": result.get("checks")}), flush=True)

    document = {"created_utc": datetime.now(timezone.utc).isoformat(),
                "paper_source": PAPER_SOURCE,
                "paper_sha256": hashlib.sha256((ROOT/PAPER_SOURCE).read_bytes()).hexdigest(),
                "selected_amplitude_reference": "rho0", "tensor_contact": "subtract",
                "models": models, "convention_scan": scan, "results": results,
                "scope": "Conditional reconstruction using the stated external mass assumptions; finite-nucleus predictions are not paper benchmarks",
                "derivative_method": "Five-point central first/second density derivatives; central third derivative; alpha=.08/.04 Richardson extrapolation"}
    (output/"checks.json").write_text(json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    lines = ["# Li-2026 nuclear-matter check", "",
             "Table-I printed amplitudes are interpreted at rho0 as in Eq. (2).",
             "The alternative zero-density reading and retained rho-T contact are saved as explicit diagnostics.",
             "Masses absent from the paper remain external assumptions, listed in checks.json.", "",
             "| Model | rho0 (fm^-3) | E/A (MeV) | E_sym (MeV) | L (MeV) | K (MeV) |", "|---|---:|---:|---:|---:|---:|"]
    for name, result in results.items():
        value = result["computed"]
        lines.append(f"| {name} | {value['rho0_fm3']:.6f} | {value['energy_per_particle_mev']:.6f} | {value['E_sym_mev']:.6f} | {value['L_mev']:.6f} | {value['K_mev']:.6f} |")
    lines += ["", "Full differences, higher density derivatives, convergence changes and channel decompositions are in checks.json.",
              "The predefined Table-II checks cover rho0, energy, K, effective mass, symmetry energy and L. Q_sat and K_sym are reported separately.", ""]
    (output/"REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    failed = any(not all(result.get("checks", {"baseline": True}).values()) for result in results.values())
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
