#!/usr/bin/env python3
"""Python regression against delivered v0.1 results and SCF restart."""
import argparse
import copy
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "validation" / "python_configuration_upgrade"
RESUME = False


def execute(label, config, *, expect_success=True):
    config = copy.deepcopy(config)
    target = OUT / label
    config["output"] = config.get("output", {}) | {"directory": str(target)}
    path = OUT / (label+".json")
    if RESUME and target.exists():
        sys.path.insert(0, str(ROOT / "src"))
        from finite_nucleus.configuration import resolve
        expected = resolve(config)[2]
        saved = json.loads((target / "resolved_config.json").read_text(encoding="utf-8"))
        if saved != expected:
            raise ValueError(f"Cannot reuse a different configuration: {target}")
        status_path = target / "status.json"
        if not status_path.exists():
            raise ValueError(f"Unfinished output must be moved before resuming: {target}")
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if expect_success and status["success"]:
            result = json.loads((target / "result.json").read_text(encoding="utf-8"))
            assert result["converged"]
            print(f"Reusing verified output: {label}", flush=True)
            return result
        if not expect_success and not status["success"]:
            assert "did not converge" in status["error"], status
            assert (target / "state.npz").exists()
            print(f"Reusing expected interruption: {label}", flush=True)
            return None
        raise ValueError(f"Output status differs from the requested check: {target}")
    path.write_text(json.dumps(config, indent=2)+"\n")
    with (OUT/(label+".log")).open("w") as log:
        process = subprocess.run([sys.executable, str(ROOT/"run.py"), str(path)], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    assert (process.returncode == 0) == expect_success, (label, process.returncode)
    if expect_success:
        result = json.loads((target/"result.json").read_text())
        assert result["converged"]
        return result
    status = json.loads((target/"status.json").read_text())
    assert "did not converge" in status["error"], status
    assert (target/"state.npz").exists()


def main():
    global OUT, RESUME
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--resume", action="store_true", help="reuse completed outputs only when resolved configurations match")
    args = parser.parse_args()
    OUT, RESUME = args.output.resolve(), args.resume
    OUT.mkdir(exist_ok=RESUME)
    report = {"default_regression": [], "restart": []}
    for label in ("FSUGOLD_O16", "PKO1_O16", "PKO1_O18_rhfb"):
        config = json.loads((ROOT/"examples"/(label+".json")).read_text())
        fresh = execute(label, config)
        old = json.loads((ROOT/"validation"/"results"/label/"result.json").read_text())
        differences = {key: fresh[key]-old[key] for key in
                       ("energy_no_cm", "energy_with_microscopic_cm", "charge_rms_radius")}
        assert max(abs(x) for x in differences.values()) < 1e-6, differences
        selected = fresh["selected_observables"]
        assert abs(selected["energy_mev"]-fresh["energy_with_microscopic_cm"]) < 1e-10
        assert abs(selected["charge_rms_radius_fm"]-fresh["charge_rms_radius"]) < 1e-12
        report["default_regression"].append(dict(case=label, differences=differences, iterations=fresh["iterations"]))
        restart = copy.deepcopy(config)
        restart["solver"]["restart_file"] = str(OUT/label/"state.npz")
        final = execute(label+"_restart", restart)
        assert final["iterations"] == 1
        # Nonlinear meson fields rebuild their inner root solver warm start;
        # require agreement far below the 1e-5 MeV outer field tolerance.
        assert abs(final["energy_no_cm"]-fresh["energy_no_cm"]) < 1e-7
        report["restart"].append(dict(case=label, kind="converged", iterations=final["iterations"],
                                      energy_difference_mev=final["energy_no_cm"]-fresh["energy_no_cm"]))
        if label == "PKO1_O18_rhfb":
            interrupted = copy.deepcopy(config)
            interrupted["solver"].update(max_iterations=3, checkpoint_interval=2)
            execute(label+"_interrupted", interrupted, expect_success=False)
            restart["solver"]["restart_file"] = str(OUT/(label+"_interrupted")/"state.npz")
            resumed = execute(label+"_continued", restart)
            difference = resumed["energy_no_cm"]-fresh["energy_no_cm"]
            assert abs(difference) < 2e-5, difference
            assert abs(resumed["average_pairing_gaps_mev"]["n"]-fresh["average_pairing_gaps_mev"]["n"]) < 2e-5
            report["restart"].append(dict(case=label, kind="interrupted", iterations=resumed["iterations"],
                                          energy_difference_mev=difference))
            report["pairing_gap_n_mev"] = resumed["average_pairing_gaps_mev"]["n"]
    report["passed"] = True
    (OUT/"checks.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
