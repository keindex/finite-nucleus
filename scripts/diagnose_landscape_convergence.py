"""Replay a pinned RHFB fixed-point map without changing survey physics."""

import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import time

for _variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_variable] = "1"

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--mixing", type=float, default=.3)
    parser.add_argument("--pairing-mixing", type=float, default=.45)
    parser.add_argument("--scf", choices=("linear", "anderson"), default="anderson")
    parser.add_argument("--number-mode", choices=("trace", "canonical"), default="trace")
    parser.add_argument("--sea-band-selection", choices=("auto", "threshold", "free-dirac"), default="auto")
    parser.add_argument("--overrides", type=Path)
    args = parser.parse_args()
    study = json.loads((args.study / "study.json").read_text(encoding="utf-8"))
    source = Path(study["source_root"])
    for relative, digest in study["source_sha256"].items():
        assert hashlib.sha256((source / relative).read_bytes()).hexdigest() == digest
    case = next(c for c in study["cases"] if c["case"] == args.case)
    config = json.loads(Path(case["input"]).read_text(encoding="utf-8"))["solver"]
    sys.path.insert(0, str(source / "src"))
    from finite_nucleus.basis.spherical_basis import DiracOscillatorBasis
    from finite_nucleus.functionals.parallel_functional import make_spherical_functional
    from finite_nucleus.pairing.dirac_bogoliubov import solve_dirac_bogoliubov
    from finite_nucleus.pairing.pairing import GognyD1SPairing
    from finite_nucleus.solvers.solver_controls import make_accelerator
    from nuclear_landscape_geometry_cache import install

    install(source, Path(".scratch/landscape-angular-cache").resolve())
    space = DiracOscillatorBasis(case["A"], parameter_set="PKA1", shells=config["shells"],
        kappa_max=config["kappa_max"], spacing=config["spacing"], radius=config["radius"])
    supports_fixed_bands = "sea_band_counts" in inspect.signature(solve_dirac_bogoliubov).parameters
    fixed_bands = args.sea_band_selection == "free-dirac" or (
        args.sea_band_selection == "auto" and supports_fixed_bands)
    if fixed_bands and not supports_fixed_bands:
        raise ValueError("This pinned source does not support explicit sea band dimensions")
    band_options = dict(sea_band_counts={k: int(np.count_nonzero(np.linalg.eigvalsh(h) < 0))
                                        for k, h in space.kinetic.items()}) if fixed_bands else {}
    checkpoint = Path(case["directory"]) / "state.npz"
    with np.load(checkpoint, allow_pickle=False) as data:
        fields = {(kind, t, k): data[f"restart_{prefix}_{t}_{k}"].copy()
                  for kind, prefix in (("ph", "potential"), ("pp", "pair_field"))
                  for t in (0, 1) for k in space.kappas}
    functional = make_spherical_functional(space, mode="rhf", backend="python", threads=1,
                                          fock_outer_workers=1, fock_acceleration="auto")
    pairing = GognyD1SPairing(space.r, space.w, {k: b[0] for k, b in space.basis.items()},
        basis_lower={k: b[1] for k, b in space.basis.items()}, component_mode="long2010_radial",
        strength=1., spin_channel="full")
    options = json.loads(args.overrides.read_text(encoding="utf-8")) if args.overrides else None
    accelerator = make_accelerator(args.scf, args.mixing, options, args.pairing_mixing)
    history = []
    previous_normal = None
    initial = {key: value.copy() for key, value in fields.items()}
    start = time.monotonic()
    for step in range(args.steps):
        normal, anomalous, state_summary, band_summary = {}, {}, {}, []
        for t, number in ((0, case["N"]), (1, case["Z"])):
            blocks = {k: (space.kinetic[k]+fields["ph", t, k]-space.parameters.M*np.eye(space.kinetic[k].shape[0]),
                          fields["pp", t, k]) for k in space.kappas}
            result = solve_dirac_bogoliubov(blocks, number, space.parameters.M,
                number_tolerance=config["number_tolerance"], number_residual_mode=args.number_mode,
                **band_options)
            for k, block in result["blocks"].items():
                normal[t, k], anomalous[t, k] = block["rho"], block["kappa"]
            state_summary[str(t)] = dict(chemical_potential=result["chemical_potential"],
                number_error=result["number_error"], evaluations=result["chemical_potential_evaluations"])
            for k, (h, _) in blocks.items():
                expected = int(np.count_nonzero(np.linalg.eigvalsh(space.kinetic[k]) < 0))
                spectrum = np.linalg.eigvalsh(h) + space.parameters.M
                band_summary.append(dict(species=t, kappa=k,
                    free_sea_count=expected, threshold_sea_count=int(np.count_nonzero(spectrum < 0)),
                    tracked_sea_edge_mev=float(spectrum[expected-1]),
                    tracked_nucleon_edge_mev=float(spectrum[expected])))
        evaluated = functional.evaluate(normal)
        target = {("ph", *key): value for key, value in evaluated.potentials.items()}
        pair_energies = {}
        for t in (0, 1):
            kappas = {k: anomalous[t, k] for k in space.kappas}
            pp = pairing.apply(kappas)
            pair_energies[str(t)] = pairing.energy(kappas, pp)
            target.update({("pp", t, k): value for k, value in pp.items()})
        residuals = {kind: max(float(np.max(np.abs(target[key]-fields[key])))
                              for key in fields if key[0] == kind) for kind in ("ph", "pp")}
        maximum = max(fields, key=lambda key: np.max(np.abs(target[key]-fields[key])))
        row = dict(step=step, energy=evaluated.energy_no_cm+sum(pair_energies.values()),
            residuals=residuals, worst_block=list(maximum), particle_solutions=state_summary,
            pairing_energies=pair_energies,
            nearest_sea_edge=max(band_summary, key=lambda x: x["tracked_sea_edge_mev"]),
            band_count_changes=[r for r in band_summary if r["free_sea_count"] != r["threshold_sea_count"]],
            density_change=max(float(np.max(np.abs(normal[key]-previous_normal[key]))) for key in normal)
                if previous_normal is not None else None)
        if accelerator is None:
            fields = {key: value+(args.mixing if key[0] == "ph" else args.pairing_mixing)*(target[key]-value)
                      for key, value in fields.items()}
        else:
            fields = accelerator.update(fields, target, step+1)
            row["mixer"] = accelerator.diagnostics.copy()
        previous_normal = normal
        history.append(row)
        print(json.dumps(row), flush=True)
    summary = dict(case=args.case, source_sha256=study["source_sha256"], checkpoint=str(checkpoint),
        sea_band_selection="free_dirac_dimensions" if fixed_bands else "normal_energy_threshold",
        checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        options=vars(args) | dict(study=str(args.study), output=str(args.output),
                                  overrides=str(args.overrides) if args.overrides else None),
        elapsed_seconds=time.monotonic()-start, history=history)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    if hasattr(functional, "close"):
        functional.close()
    return 0 if history[-1]["residuals"]["ph"] < config["tolerance"] and history[-1]["residuals"]["pp"] < config["pairing_tolerance"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
