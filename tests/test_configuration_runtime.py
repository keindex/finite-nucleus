"""Exercise run persistence through the same runner used by the command line."""
from dataclasses import dataclass
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest

from finite_nucleus.config.runtime import run
from finite_nucleus.configuration import resolve
from finite_nucleus.interactions.parameters import PARAMETER_SETS, get_parameters


@dataclass
class ExampleResult:
    mode: str
    nucleus: dict
    center_of_mass: dict
    energy_no_cm: float
    proton_rms_radius: float


@pytest.fixture
def run_directory():
    with TemporaryDirectory(prefix="rhf-config-") as directory:
        yield Path(directory)


@pytest.fixture
def resolved_run(run_directory, monkeypatch):
    monkeypatch.setitem(PARAMETER_SETS, "PKO2", PARAMETER_SETS["PKO2"])
    _, call, resolved = resolve({"output": {"directory": str(run_directory / "result")}})
    return call, resolved


def test_run_persists_solver_outputs_and_progress(run_directory, resolved_run):
    call, resolved = resolved_run

    def solve(**options):
        options["progress"]({"iteration": 1, "energy_no_cm": -100.})
        np.savez(options["checkpoint"], state=np.eye(2))
        result = ExampleResult("rhf", {"A": 16, "N": 8, "Z": 8},
                               {"energy_cm_mev": -1., "proton_r2_correction": -.1},
                               -100., 2.5)
        return result, {"r_fm": np.array([.1, .2]), "rho_n_fm3": np.array([.15, .14])}, [{"iteration": 1}]

    assert run(solve, call, resolved, configuration_path=run_directory / "input.json") == 0
    out = run_directory / "result"
    assert json.loads((out / "status.json").read_text())["success"] is True
    assert json.loads((out / "result.json").read_text())["selected_observables"]["energy_mev"] == -101.
    assert json.loads((out / "iterations.jsonl").read_text())["iteration"] == 1
    assert json.loads((out / "run_metadata.json").read_text())["configuration"] == str(run_directory / "input.json")
    assert (out / "profiles.csv").read_text().startswith("r_fm,rho_n_fm3\n")
    assert (out / "profiles.npz").is_file()
    assert (out / "state.npz").is_file()
    assert "progress" not in call
    assert "checkpoint" not in call


def test_run_records_failure_before_reraising(run_directory, resolved_run):
    call, resolved = resolved_run

    def fail(**options):
        options["progress"]({"iteration": 1})
        raise RuntimeError("deliberate solver failure")

    with pytest.raises(RuntimeError, match="deliberate solver failure"):
        run(fail, call, resolved, configuration_path=run_directory / "input.json")
    out = run_directory / "result"
    status = json.loads((out / "status.json").read_text())
    assert status["success"] is False
    assert status["error"] == "deliberate solver failure"
    assert "RuntimeError: deliberate solver failure" in (out / "traceback.txt").read_text()
    assert not (out / "result.json").exists()


def test_run_preserves_existing_output_before_calling_solver(run_directory, resolved_run):
    call, resolved = resolved_run
    out = run_directory / "result"
    out.mkdir()
    previous = out / "result.json"
    previous.write_text('{"previous": true}', encoding="utf-8")

    def unexpected(**options):
        pytest.fail("solver must not execute for a nonempty output directory")

    with pytest.raises(ValueError, match="Output directory must be empty"):
        run(unexpected, call, resolved, configuration_path=run_directory / "input.json")
    assert previous.read_text() == '{"previous": true}'
    assert list(out.iterdir()) == [previous]


@pytest.mark.parametrize("fails", [False, True])
def test_parameter_override_is_scoped_to_solver_and_restored(run_directory, fails):
    original = get_parameters("PKO2")
    changed_coupling = original.g_sigma + .125
    _, call, resolved = resolve({
        "parameter_overrides": {"g_sigma": changed_coupling},
        "output": {"directory": str(run_directory / "result"), "profiles": False, "checkpoint": False},
    })
    assert get_parameters("PKO2") is original

    def solve(**options):
        assert get_parameters(options["parameter_set"]) is not original
        assert get_parameters(options["parameter_set"]).g_sigma == changed_coupling
        if fails:
            raise RuntimeError("override solver failure")
        result = ExampleResult("rhf", {"A": 16, "N": 8, "Z": 8},
                               {"energy_cm_mev": -1., "proton_r2_correction": -.1},
                               -100., 2.5)
        return result, {}, []

    if fails:
        with pytest.raises(RuntimeError, match="override solver failure"):
            run(solve, call, resolved, configuration_path=run_directory / "input.json")
    else:
        assert run(solve, call, resolved, configuration_path=run_directory / "input.json") == 0
    assert get_parameters("PKO2") is original


def test_parameter_override_does_not_leak_when_output_is_nonempty(run_directory):
    original = get_parameters("PKO2")
    out = run_directory / "result"
    out.mkdir()
    previous = out / "result.json"
    previous.write_text('{"previous": true}', encoding="utf-8")
    _, call, resolved = resolve({
        "parameter_overrides": {"g_sigma": original.g_sigma + .125},
        "output": {"directory": str(out)},
    })

    def unexpected(**options):
        pytest.fail("solver must not execute for a nonempty output directory")

    with pytest.raises(ValueError, match="Output directory must be empty"):
        run(unexpected, call, resolved, configuration_path=run_directory / "input.json")
    assert get_parameters("PKO2") is original
    assert previous.read_text() == '{"previous": true}'
