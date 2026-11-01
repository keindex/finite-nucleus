"""Checks for reusable batch and optional plotting workflows."""
import builtins
import json
from pathlib import Path
import runpy
import subprocess

import pytest

from finite_nucleus.workflows import batch, plots


ROOT = Path(__file__).resolve().parents[1]


def test_batch_uses_examples_and_skips_saved_results(tmp_path, monkeypatch):
    for name in batch.CASES.values():
        example = tmp_path / name
        example.parent.mkdir(parents=True, exist_ok=True)
        example.write_text(json.dumps({
            "solver": {"backend": "auto", "shells": 12},
            "output": {"directory": "output/original"},
        }), encoding="utf-8")
    saved = tmp_path / "output/all_nuclei/O18/result.json"
    saved.parent.mkdir(parents=True)
    saved.write_text("{}", encoding="utf-8")
    commands = []
    monkeypatch.setattr(batch.subprocess, "run", lambda args, **kwargs: commands.append((args, kwargs)))

    assert batch.main(tmp_path) == 0
    assert len(commands) == 3
    assert all(options == {"check": True} for _, options in commands)
    assert all(Path(args[1]) == tmp_path / "run.py" for args, _ in commands)
    for nucleus in batch.CASES:
        config = json.loads((tmp_path / f"output/all_nuclei_configs/{nucleus}.json").read_text(encoding="utf-8"))
        assert config["solver"] == {"backend": "python", "shells": 12}
        assert config["output"]["directory"] == str(tmp_path / "output/all_nuclei" / nucleus)


def test_root_workflows_import_without_execution_or_plot_dependency(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("Import must not run calculations or create output")

    real_import = builtins.__import__

    def without_plotting(name, *args, **kwargs):
        if name == "matplotlib" or name.startswith("matplotlib."):
            raise AssertionError("Import must not require the plotting extra")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", unexpected)
    monkeypatch.setattr(Path, "mkdir", unexpected)
    monkeypatch.setattr(builtins, "__import__", without_plotting)
    runpy.run_path(str(ROOT / "run_all_nuclei.py"))
    runpy.run_path(str(ROOT / "plot_all_nuclei.py"))


def test_result_discovery_keeps_existing_precedence_and_requires_profiles(tmp_path):
    for parent, name, profiles in (
        ("output/all_nuclei", "O16", True),
        ("validation/results", "O16", True),
        ("output/all_nuclei", "Ca48", True),
        ("output/all_nuclei", "incomplete", False),
    ):
        result = tmp_path / parent / name
        result.mkdir(parents=True)
        (result / "result.json").write_text("{}", encoding="utf-8")
        if profiles:
            (result / "profiles.csv").write_text("r_fm", encoding="utf-8")

    assert plots.result_dirs(tmp_path) == [
        tmp_path / "output/all_nuclei/Ca48",
        tmp_path / "validation/results/O16",
    ]


def test_empty_plot_workflow_does_not_load_plotting(tmp_path, monkeypatch):
    def unexpected():
        raise AssertionError("No plotting dependencies are needed without results")

    monkeypatch.setattr(plots, "_plotting", unexpected)
    assert plots.main(tmp_path) == 0
    assert (tmp_path / "img").is_dir()
    assert not list((tmp_path / "img").iterdir())


def test_plot_workflow_keeps_png_names(tmp_path):
    pytest.importorskip("matplotlib")
    result = tmp_path / "output/all_nuclei/O18"
    result.mkdir(parents=True)
    (result / "result.json").write_text(json.dumps({
        "nucleus": {"Z": 8, "N": 10, "A": 18},
        "mode": "rhfb",
        "energy_with_microscopic_cm": -140,
        "neutron_rms_radius": 2.8,
        "proton_rms_radius": 2.6,
        "charge_rms_radius": 2.7,
        "direct_energies": {"sigma": -200},
        "exchange_energies": {"sigma": 30},
        "particle_numbers": {"n": 10, "p": 8},
        "pairing_energies": {"n": -3, "p": 0},
        "average_pairing_gaps_mev": {"n": 2, "p": 0},
        "chemical_potentials_mev": {"n": -5, "p": -10},
        "occupied_levels": [{"species": "n", "energy_minus_mass": -5}],
    }), encoding="utf-8")
    (result / "profiles.csv").write_text(
        "r_fm,rho_n_fm3,rho_p_fm3\n0.1,0.08,0.07\n0.2,0.07,0.06\n",
        encoding="utf-8",
    )
    assert plots.main(tmp_path) == 0
    assert {path.name for path in (tmp_path / "img").iterdir()} == {
        "density_O18.png",
        "summary_energy_radius.png",
        "summary_radii.png",
        "summary_energy_components.png",
        "summary_center_of_mass.png",
        "summary_particle_numbers.png",
        "summary_single_particle_levels.png",
        "summary_pairing.png",
        "summary_nuclear_observables.png",
    }
