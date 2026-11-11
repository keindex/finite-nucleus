#!/usr/bin/env python3
"""Run a matched spherical RHFB comparison of Li-2026 and PKO/PKA models.

The paper models are finite-nucleus extrapolations with documented mass
assumptions and an explicitly chosen reading of the ambiguous amplitudes.
Every calculation is a separate process with its own complete input/output.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from finite_nucleus.interactions.li2026_delta import MODEL_NAMES, PAPER_SOURCE, build_model
from finite_nucleus.interactions.parameters import get_parameters


BASELINES = ("PKO1", "PKO2", "PKO3", "PKA1")
MODELS = MODEL_NAMES + BASELINES
NUCLEI = {
    "O16": dict(z=8, n=8, shells=12, kappa_max=4, radius=16.),
    "Ca48": dict(z=20, n=28, shells=14, kappa_max=5, radius=18.),
    "Sn120": dict(z=50, n=70, shells=14, kappa_max=7, radius=20.),
    "Pb208": dict(z=82, n=126, shells=16, kappa_max=8, radius=22.),
}
COMMON = dict(spacing=.1, tolerance=1e-5, max_iterations=400,
              pairing_force="gogny_d1s", pairing_strength=1., pairing_seed=2.,
              no_sea="full", backend="python", threads=1, fock_outer_workers=1)
SCHEMA = "li2026-finite-nucleus-comparison-v1"


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def case_configuration(model_name, nucleus, amplitude_reference, output):
    """Construct exactly the fixed numerical experiment for one case."""
    nuclear = dict(NUCLEI[nucleus])
    z, n = nuclear.pop("z"), nuclear.pop("n")
    solver = dict(COMMON, **nuclear)
    if model_name in MODEL_NAMES:
        return build_model(model_name, amplitude_reference=amplitude_reference).to_configuration(
            z, n, output_directory=output, solver_options=solver)
    return {"schema_version": 1, "calculation": "rhfb",
            "solver": dict(parameter_set=model_name, z=z, n=n, **solver),
            "output": {"directory": str(output)}}


def prepare_study(output, nuclei, models, amplitude_reference):
    """Persist all actual input files and identities before running anything."""
    output = Path(output).resolve()
    if amplitude_reference not in ("zero", "rho0"):
        raise ValueError("Choose an explicit amplitude reference: zero or rho0")
    if not nuclei or set(nuclei) - NUCLEI.keys():
        raise ValueError("Unknown or empty nucleus selection")
    if not models or set(models) - set(MODELS):
        raise ValueError("Unknown or empty model selection")
    if len(set(nuclei)) != len(nuclei) or len(set(models)) != len(models):
        raise ValueError("Nucleus and model selections must not contain duplicates")
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Use a new empty output directory; previous runs are preserved")
    for name in ("inputs", "runs", "logs", "case_status"):
        (output / name).mkdir()
    identities, cases = {}, []
    for model_name in models:
        if model_name in MODEL_NAMES:
            model = build_model(model_name, amplitude_reference=amplitude_reference)
            identities[model_name] = model.metadata
        else:
            model = None
            identities[model_name] = {
                "model": model_name, "parameters": asdict(get_parameters(model_name)),
                "scope": "Unmodified published PKO/PKA comparator",
                "delta_extension": {"enabled": False},
            }
        for nucleus in nuclei:
            case_name = model_name + "_" + nucleus
            z, n = NUCLEI[nucleus]["z"], NUCLEI[nucleus]["n"]
            run_output = output / "runs" / case_name
            config = case_configuration(model_name, nucleus, amplitude_reference, run_output)
            config_path = output / "inputs" / (case_name + ".json")
            write_json(config_path, config)
            cases.append({"case": case_name, "model": model_name,
                          "nucleus": nucleus, "Z": z, "N": n,
                          "input": str(config_path), "run_directory": str(run_output),
                          "log": str(output / "logs" / (case_name + ".log"))})
    source = ROOT / PAPER_SOURCE
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest() if source.is_file() else None
    try:
        revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                  capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    study = {"schema": SCHEMA, "created_utc": datetime.now(timezone.utc).isoformat(),
             "source_revision": revision, "source_paper": PAPER_SOURCE,
             "source_paper_sha256": source_hash,
             "amplitude_reference": amplitude_reference,
             "models": list(models), "nuclei": list(nuclei), "cases": cases,
             "common_solver_controls": COMMON,
             "nucleus_settings": {key: NUCLEI[key] for key in nuclei},
             "scope": "Finite-nucleus extrapolation of a nuclear-matter fit, not a published finite-nucleus reproduction",
             "assumptions": [
                 "The paper omits M, omega/rho/pi/delta masses; see models.json for explicit external assumptions.",
                 "Table I labels sigma/omega g(0), whereas Eq. (2) uses g(rho0); the selected interpretation is not silently certified.",
                 "All models use the same spherical RHFB and Gogny D1S pairing prescription for a given nucleus.",
                 "With-delta minus without-delta compares refitted interactions, not the isolated delta channel.",
                 "No deformation or basis extrapolation is certified by SCF convergence.",
             ]}
    write_json(output / "models.json", identities)
    write_json(output / "study.json", study)
    return study


def resume_study(output, nuclei=None, models=None, amplitude_reference=None):
    """Validate a saved experiment and resume only absent or empty runs.

    Successful cases are skipped only after checking their actual artifacts.
    Failed or partial nonempty outputs are preserved and remain failures.
    """
    output = Path(output).resolve()
    study = read_json(output / "study.json")
    if study.get("schema") != SCHEMA:
        raise ValueError("Unsupported study schema")
    requested = {"nuclei": nuclei, "models": models,
                 "amplitude_reference": amplitude_reference}
    for key, value in requested.items():
        if value is not None and value != study[key]:
            raise ValueError("Resume request differs from saved study: " + key)
    if study["common_solver_controls"] != COMMON:
        raise ValueError("Current numerical controls differ from the saved study")
    if study["nucleus_settings"] != {name: NUCLEI[name] for name in study["nuclei"]}:
        raise ValueError("Current basis settings differ from the saved study")
    expected_names = [model + "_" + nucleus for model in study["models"] for nucleus in study["nuclei"]]
    if [case["case"] for case in study["cases"]] != expected_names:
        raise ValueError("Saved case list does not match saved model/nucleus selection")
    pending, statuses = [], []
    identities = read_json(output / "models.json")
    for model in study["models"]:
        actual = (build_model(model, amplitude_reference=study["amplitude_reference"]).metadata
                  if model in MODEL_NAMES else {
                      "model": model, "parameters": asdict(get_parameters(model)),
                      "scope": "Unmodified published PKO/PKA comparator",
                      "delta_extension": {"enabled": False}})
        if identities.get(model) != actual:
            raise ValueError("Current model identity differs from saved study: " + model)
    for case in study["cases"]:
        run_directory = output / "runs" / case["case"]
        input_path = output / "inputs" / (case["case"] + ".json")
        if (Path(case["run_directory"]).resolve() != run_directory
                or Path(case["input"]).resolve() != input_path):
            raise ValueError("Saved case paths do not belong to the requested study")
        expected = case_configuration(case["model"], case["nucleus"],
                                      study["amplitude_reference"], run_directory)
        if read_json(input_path) != expected:
            raise ValueError("Saved numerical input or parameter identity was changed: " + case["case"])
        if not run_directory.exists() or not any(run_directory.iterdir()):
            pending.append(case)
            continue
        row, _ = summarize_case(case)
        if row["success"]:
            print("SKIP verified " + case["case"], flush=True)
            statuses.append({"case": case["case"], "exit_code": 0,
                             "skipped_verified_success": True})
        else:
            print("PRESERVE failed/incomplete " + case["case"], flush=True)
            statuses.append({"case": case["case"], "exit_code": None,
                             "error": "Existing nonempty failed or incomplete output is preserved: " + str(row["error"]),
                             "preserved_nonempty_output": True})
    return study, pending, statuses


def _run_case(case, output):
    started = time.monotonic()
    print("START " + case["case"], flush=True)
    environment = dict(os.environ)
    environment.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                       MKL_NUM_THREADS="1", BLIS_NUM_THREADS="1",
                       NUMEXPR_NUM_THREADS="1", PYTHONIOENCODING="utf-8")
    try:
        with Path(case["log"]).open("w", encoding="utf-8") as log:
            process = subprocess.run([sys.executable, "-u", str(ROOT / "run.py"), case["input"]],
                                     cwd=ROOT, env=environment, stdout=log,
                                     stderr=subprocess.STDOUT, check=False)
        status = {"case": case["case"], "exit_code": process.returncode,
                  "elapsed_seconds": time.monotonic() - started}
        if process.returncode:
            solver_status = Path(case["run_directory"]) / "status.json"
            status["error"] = (read_json(solver_status).get("error", "Solver failed")
                               if solver_status.is_file() else "Process failed; inspect the console log")
    except Exception as error:
        status = {"case": case["case"], "exit_code": None, "error": str(error),
                  "elapsed_seconds": time.monotonic() - started}
    write_json(Path(output) / "case_status" / (case["case"] + ".json"), status)
    print("DONE " + case["case"] + " exit=" + str(status["exit_code"]), flush=True)
    return status


def _all_finite(value):
    if isinstance(value, dict):
        return all(_all_finite(v) for v in value.values())
    if isinstance(value, list):
        return all(_all_finite(v) for v in value)
    return not isinstance(value, (float, int)) or isinstance(value, bool) or math.isfinite(value)


def summarize_case(case):
    """Return a result row and auditable checks, retaining failures as failures."""
    import numpy as np
    from scipy.integrate import trapezoid

    row = {"case": case["case"], "model": case["model"], "nucleus": case["nucleus"],
           "Z": case["Z"], "N": case["N"], "success": False, "error": None}
    directory = Path(case["run_directory"])
    try:
        status = read_json(directory / "status.json")
        if status.get("success") is not True:
            raise ValueError(status.get("error", "Solver did not report success"))
        data = read_json(directory / "result.json")
        if not _all_finite(data):
            raise ValueError("Solver result contains nonfinite numeric values")
        config = read_json(directory / "resolved_config.json")
        expected = read_json(case["input"])
        for key in expected["solver"]:
            if config["solver"][key] != expected["solver"][key]:
                raise ValueError("Saved solver input does not match case: " + key)
        if config.get("parameter_overrides", {}) != expected.get("parameter_overrides", {}):
            raise ValueError("Saved parameter overrides do not match model identity")
        settings = data["settings"]
        numbers = data["particle_numbers"]
        targets = {"n": case["N"], "p": case["Z"]}
        is_ensemble = data["center_of_mass"]["is_ensemble"]
        if type(is_ensemble) is not bool:
            raise ValueError("center_of_mass.is_ensemble must explicitly be boolean")
        diagnostic_fields = ("canonical_normalization_error", "idempotency_error",
                             "full_fresh_hfb_commutator_mev")
        diagnostic_values = {species: {key: data["diagnostics"][species][key]
                                       for key in diagnostic_fields} for species in targets}
        diagnostic_thresholds = {
            "canonical_normalization_error": 1e-8,
            "idempotency_error": 1e-8,
            "full_fresh_hfb_commutator_mev": settings["tolerance"],
        }
        density = np.loadtxt(directory / "profiles.csv", delimiter=",", skiprows=1, ndmin=2)
        r = np.concatenate(([0.], density[:, 0]))
        integrals = {s: float(4 * np.pi * trapezoid(
            np.concatenate(([0.], density[:, 0]**2 * density[:, column])), x=r))
                     for s, column in (("n", 1), ("p", 2))}
        canonical = {s: sum(x["degeneracy"] * x["occupation"] for x in data["canonical_levels"]
                            if x["species"] == s) for s in targets}
        energy_error = (data["energy_no_cm"] - data["energy_particle_hole"]
                        - sum(data["pairing_energies"].values()))
        cm_error = (data["energy_with_microscopic_cm"] - data["energy_no_cm"]
                    - data["energy_cm_microscopic"])
        checks = {
            "finite_result_values": True,
            "scf_converged": data["converged"] is True,
            "ph_residual": data["field_residual_mev"] < settings["tolerance"],
            "pp_residual": data["pairing_residual_mev"] < settings.get("pairing_tolerance", settings["tolerance"]),
            "particle_numbers": all(abs(numbers[s] - targets[s]) < settings.get("number_tolerance", 2e-9) for s in targets),
            "canonical_particle_numbers": all(abs(canonical[s] - targets[s]) < 2e-8 for s in targets),
            "density_particle_numbers": all(abs(integrals[s] - targets[s]) < 1e-6 for s in targets),
            "energy_decomposition": abs(energy_error) < 1e-8,
            "cm_energy_decomposition": abs(cm_error) < 1e-8,
            "nucleus_identity": data["nucleus"] == {"Z": case["Z"], "N": case["N"], "A": case["Z"] + case["N"]},
            "rhfb_mode": data["mode"] == "rhfb",
            "canonical_normalization": all(
                0 <= diagnostic_values[s]["canonical_normalization_error"]
                < diagnostic_thresholds["canonical_normalization_error"] for s in targets),
            "hfb_idempotency": is_ensemble or all(
                0 <= diagnostic_values[s]["idempotency_error"]
                < diagnostic_thresholds["idempotency_error"] for s in targets),
            "fresh_hfb_stationarity": all(
                0 <= diagnostic_values[s]["full_fresh_hfb_commutator_mev"]
                < diagnostic_thresholds["full_fresh_hfb_commutator_mev"] for s in targets),
        }
        if case["model"].endswith("-DELTA"):
            checks["delta_channels_present"] = ("delta" in data["direct_energies"]
                                                 and "delta" in data["exchange_energies"])
        checks_result = {"checks": checks, "all_passed": all(checks.values()),
                         "particle_number_errors": {s: numbers[s] - targets[s] for s in targets},
                         "canonical_particle_numbers": canonical,
                         "density_particle_numbers": integrals,
                         "density_quadrature": "Trapezoid includes origin with r^2*rho=0",
                         "energy_decomposition_error_mev": energy_error,
                         "cm_energy_decomposition_error_mev": cm_error,
                         "is_ensemble": is_ensemble,
                         "diagnostic_values": diagnostic_values,
                         "diagnostic_thresholds": diagnostic_thresholds,
                         "idempotency_check_applied": not is_ensemble,
                         "idempotency_scope": "Required for a pure HFB state; not required for an explicitly declared ensemble"}
        row.update(iterations=data["iterations"],
                   energy_no_cm_mev=data["energy_no_cm"],
                   energy_cm_microscopic_mev=data["energy_cm_microscopic"],
                   energy_with_microscopic_cm_mev=data["energy_with_microscopic_cm"],
                   binding_energy_mev=-data["energy_with_microscopic_cm"],
                   binding_per_nucleon_mev=-data["energy_with_microscopic_cm"] / (case["Z"] + case["N"]),
                   charge_radius_fm=data["charge_rms_radius"],
                   neutron_radius_fm=data["neutron_rms_radius"],
                   proton_radius_fm=data["proton_rms_radius"],
                   neutron_skin_fm=data["neutron_rms_radius"] - data["proton_rms_radius"],
                   neutron_pairing_gap_mev=data["average_pairing_gaps_mev"]["n"],
                   proton_pairing_gap_mev=data["average_pairing_gaps_mev"]["p"],
                   neutron_pairing_energy_mev=data["pairing_energies"]["n"],
                   proton_pairing_energy_mev=data["pairing_energies"]["p"],
                   neutron_chemical_potential_mev=data["chemical_potentials_mev"]["n"],
                   proton_chemical_potential_mev=data["chemical_potentials_mev"]["p"],
                   is_ensemble=is_ensemble,
                   delta_direct_energy_mev=data["direct_energies"].get("delta", 0.),
                   delta_exchange_energy_mev=data["exchange_energies"].get("delta", 0.),
                   ph_residual_mev=data["field_residual_mev"],
                   pp_residual_mev=data["pairing_residual_mev"],
                   neutron_number_error=numbers["n"] - case["N"],
                   proton_number_error=numbers["p"] - case["Z"],
                   elapsed_seconds=status.get("elapsed_seconds"))
        row["success"] = checks_result["all_passed"]
        if not row["success"]:
            row["error"] = "Failed checks: " + ", ".join(k for k, v in checks.items() if not v)
        return row, checks_result
    except (OSError, ValueError, KeyError, TypeError) as error:
        row["error"] = str(error)
        return row, {"all_passed": False, "error": str(error), "checks": {}}


def comparisons(rows):
    """Keep refit differences distinct from comparisons to independent fits."""
    fields = ("binding_per_nucleon_mev", "charge_radius_fm", "neutron_skin_fm",
              "neutron_pairing_gap_mev")
    index = {(row["model"], row["nucleus"]): row for row in rows if row["success"]}
    pairs, relative = [], []
    for (model, nucleus), row in index.items():
        if model.endswith("-DELTA"):
            baseline = index.get((model.removesuffix("-DELTA"), nucleus))
            if baseline:
                pairs.append({"model": model, "nucleus": nucleus,
                              "definition": "Refitted with-delta interaction minus no-delta baseline",
                              **{key: row[key] - baseline[key] for key in fields}})
        if model in MODEL_NAMES:
            for comparator in BASELINES:
                baseline = index.get((comparator, nucleus))
                if baseline:
                    relative.append({"model": model, "comparator": comparator, "nucleus": nucleus,
                                     "definition": "Paper interaction minus published comparator",
                                     **{key: row[key] - baseline[key] for key in fields}})
    return {"refit_differences": pairs, "relative_to_pko_pka": relative}


EXPERIMENT_FIELDS = {"binding_per_nucleon_mev": ("MeV", 7),
                     "charge_radius_fm": ("fm", 4), "neutron_skin_fm": ("fm", 3)}


def load_experimental_references(path=None):
    """Read the fixed reference selection without inferring missing measurements."""
    reference = read_json(path or ROOT / "references/finite_nucleus_experiment.json")
    if reference["schema"] != "finite-nucleus-experimental-references-v1":
        raise ValueError("Unsupported experimental reference schema")
    for nucleus, entry in reference["nuclei"].items():
        expected = NUCLEI[nucleus]
        if (entry["Z"], entry["N"]) != (expected["z"], expected["n"]):
            raise ValueError("Experimental nucleus identity mismatch: " + nucleus)
        for field, (unit, _) in EXPERIMENT_FIELDS.items():
            measurement = entry[field]
            if measurement is None and field == "neutron_skin_fm":
                continue
            if measurement["unit"] != unit:
                raise ValueError("Experimental reference unit mismatch: " + field)
            for key in ("value", "uncertainty", "additional_model_uncertainty"):
                value = measurement.get(key, 0.)
                if not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise ValueError("Nonfinite experimental reference: " + field)
                if key != "value" and value < 0:
                    raise ValueError("Negative experimental uncertainty: " + field)
            if measurement["source"] not in reference["sources"]:
                raise ValueError("Unknown experimental source: " + field)
    return reference


def experiment_comparisons(rows, reference):
    """Keep signed theory-minus-reference residuals and quoted errors separate."""
    result = []
    for row in rows:
        if not row["success"]:
            continue
        entry = reference["nuclei"][row["nucleus"]]
        if (row["Z"], row["N"]) != (entry["Z"], entry["N"]):
            raise ValueError("Theory and experimental nucleus identities differ")
        comparison = {key: row[key] for key in ("case", "model", "nucleus", "Z", "N")}
        for field in EXPERIMENT_FIELDS:
            measured = entry[field]
            comparison.update({"theory_" + field: row[field],
                               "experiment_" + field: measured["value"] if measured else None,
                               "quoted_uncertainty_" + field: measured["uncertainty"] if measured else None,
                               "additional_model_uncertainty_" + field:
                                   measured.get("additional_model_uncertainty") if measured else None,
                               "residual_" + field: row[field] - measured["value"] if measured else None,
                               "source_" + field: measured["source"] if measured else None})
        result.append(comparison)
    return result


def experimental_value(entry, field, *, chinese=False):
    measurement = entry[field]
    if measurement is None:
        return "未选取" if chinese else "Not selected"
    precision = EXPERIMENT_FIELDS[field][1]
    value = f"{measurement['value']:.{precision}f} ± {measurement['uncertainty']:.{precision}f}"
    if "additional_model_uncertainty" in measurement:
        value += f" (exp) ± {measurement['additional_model_uncertainty']:.{precision}f} (model)"
    return value


def experimental_report_lines(reference, nuclei, *, chinese=False):
    """Render the same traceable references in both report languages."""
    if chinese:
        lines = ["## 实验与评估基准", "",
                 "固定选取下列公开基准，不声称覆盖所有测量或均为最新结果。每核子结合能来自 AME2020 质量评估，电荷半径来自 Angeli-Marinova 2013 评估。误差按原文引用，不补设分布、自由度、覆盖概率或协方差。", "",
                 "| 核素 | B/A (MeV), AME2020 | 电荷半径 (fm), AM2013 | 中子皮 (fm) | 中子皮来源 |",
                 "|---|---:|---:|---:|---|"]
    else:
        lines = ["## Experimental and evaluated references", "",
                 "This is a fixed, cited selection, not a claim that all entries are the latest measurements. Binding energies are mass-derived AME2020 evaluations; charge radii are the Angeli-Marinova 2013 evaluation. Uncertainties are quoted as published without assigning distributions, degrees of freedom, coverage probabilities or covariances.", "",
                 "| Nucleus | B/A (MeV), AME2020 | Charge radius (fm), AM2013 | Neutron skin (fm) | Skin source |",
                 "|---|---:|---:|---:|---|"]
    for nucleus in nuclei:
        entry = reference["nuclei"][nucleus]
        values = [experimental_value(entry, field, chinese=chinese) for field in EXPERIMENT_FIELDS]
        source = entry["neutron_skin_fm"]["source"] if entry["neutron_skin_fm"] else ("未选取" if chinese else "Not selected")
        lines.append(f"| {nucleus} | {' | '.join(values)} | {source} |")
    if chinese:
        lines += ["", "- Ca48：CREX 的实验误差与模型误差分列，不自行合并。中子皮图误差棒仅画 ±0.026 fm 实验部分，另有 ±0.024 fm 模型误差。",
                  "- Sn120：Hashimoto 等从电偶极极化率及 EDF 相关性提取，属于模型依赖结果。",
                  "- Pb208：使用 PREX-I 与 PREX-II 联合提取值，不是 PREX-II 单次结果。O16 的未选取不代表测得零或不存在测量。",
                  "- 理论电荷半径含微观位置质心修正和 0.64 fm² 质子有限尺寸项，未含中子电荷、Darwin-Foldy 及自旋轨道电荷修正，偏差可能含这些口径差异。",
                  "- RHFB 带符号 uv 加权平均配对隙不是直接实验观测量；本表不赋予实验配对隙，也不把质量奇偶差未经定义就替代它。",
                  "- experiment_comparisons.csv/json 的偏差统一为理论值减实验基准。JSON 中 null 与 CSV 空字段表示未选取；没有填零。未量化理论、基空间及约定误差，不据此计算显著性、χ² 或模型排名。",
                  "- 三张图的实验点均不连线；结合能误差在当前比例尺下小于标记。数据与来源快照见 experimental_references.json。", "", "### 数据来源", ""]
    else:
        lines += ["", "- Ca48: CREX experimental and model uncertainties remain separate. The skin plot shows only +/-0.026 fm experimental uncertainty; an additional +/-0.024 fm model uncertainty is not plotted or combined.",
                  "- Sn120: Hashimoto et al. infer the skin from measured dipole polarizability and EDF correlations; this is a model-dependent extraction.",
                  "- Pb208: the reference combines PREX-I and PREX-II, rather than PREX-II alone. O16 has no selected skin reference; this means neither a measured zero nor absence of any measurement.",
                  "- Theory charge radii include microscopic position-CM and 0.64 fm^2 proton finite size, but omit neutron-charge, Darwin-Foldy and spin-orbit charge corrections. Residuals can include these convention differences.",
                  "- The signed-uv RHFB mean pairing gap is not a directly measured observable. No experimental mean gap is assigned, and mass odd-even staggering is not substituted without a separate definition.",
                  "- experiment_comparisons.csv/json give theory minus experiment, with quoted errors and source tags. JSON null and empty CSV fields mean no selected reference, never zero. Unquantified theoretical, basis and convention errors preclude a significance or chi-square ranking here.",
                  "- Experimental points are not joined. Binding-energy error bars are smaller than the markers. experimental_references.json retains the full reference snapshot.", "", "### Data sources", ""]
    for key, source in reference["sources"].items():
        doi = f" DOI: {source['doi']}." if "doi" in source else ""
        lines.append(f"- [{key}]({source['url']}): {source['citation']}{doi}")
    workflow = reference["workflow_reference"]
    role = "单位及误差报告的流程参考，不是核实验数据来源" if chinese else "Units and uncertainty-reporting procedure only, not a nuclear-data source"
    lines += ["", f"{role}: {workflow['citation']} DOI: {workflow['doi']}.", ""]
    return lines


def _report(output, study, rows, differences, reference, residuals):
    successes = sum(row["success"] for row in rows)
    lines = ["# Delta-meson finite-nucleus comparison", "",
             f"Completed and checked: {successes}/{len(rows)} cases.", "",
             "These are spherical RHFB predictions extending the Li-2026 nuclear-matter fits.",
             "They are not finite-nucleus results reproduced from that paper.",
             "Amplitude interpretation: `" + study["amplitude_reference"] + "`.", "",
             "External mass assumptions and the Table-I/Eq.-(2) ambiguity are recorded in models.json.",
             "The numerical convergence checks do not resolve those physical ambiguities.", "",
             "| Model | Nucleus | B/A (MeV) | Charge radius (fm) | Neutron skin (fm) | Neutron gap (MeV) | Iterations |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for row in rows:
        if row["success"]:
            lines.append(f"| {row['model']} | {row['nucleus']} | {row['binding_per_nucleon_mev']:.6f} | {row['charge_radius_fm']:.6f} | {row['neutron_skin_fm']:.6f} | {row['neutron_pairing_gap_mev']:.6f} | {row['iterations']} |")
        else:
            lines.append(f"| {row['model']} | {row['nucleus']} | FAILED | | | | |")
    lines += [""] + experimental_report_lines(reference, study["nuclei"])
    lines += ["## Theory minus experiment", "",
              "| Model | Nucleus | B/A residual (MeV) | Charge-radius residual (fm) | Skin residual (fm) |",
              "|---|---|---:|---:|---:|"]
    for row in residuals:
        values = [f"{row['residual_' + field]:+.6f}" if row['residual_' + field] is not None else "Not selected"
                  for field in EXPERIMENT_FIELDS]
        lines.append(f"| {row['model']} | {row['nucleus']} | {' | '.join(values)} |")
    lines += ["", "## Refit differences", "",
              "The following entries are with-delta minus without-delta.",
              "The refit changes omega, rho, rho tensor and pion vertices as well as delta.",
              "These differences must not be attributed to delta exchange alone.", "",
              "| Model | Nucleus | Change in B/A (MeV) | Change in charge radius (fm) | Change in neutron skin (fm) |",
              "|---|---|---:|---:|---:|"]
    for row in differences["refit_differences"]:
        lines.append(f"| {row['model']} | {row['nucleus']} | {row['binding_per_nucleon_mev']:+.6f} | {row['charge_radius_fm']:+.6f} | {row['neutron_skin_fm']:+.6f} |")
    lines += ["", "## Definitions and limitations", "",
              "- Binding energy is minus the total energy including microscopic CM correction; B/A divides by N+Z.",
              "- Charge radii include the existing microscopic position-CM and proton finite-size conventions.",
              "- Neutron skin is the difference of the point-neutron and point-proton rms radii reported by the solver.",
              "- Average gaps use the solver's signed-uv weighting. Closed-shell pairing can collapse naturally.",
              "- All models use identical basis and pairing settings for a given nucleus. See study.json and inputs/.",
              "- A converged spherical solution is not a deformation search, basis extrapolation or global-ground-state certificate.",
              "- summary.csv/json contain results; checks.json records particle numbers, density integrals and energy checks.",
              "- checks.json requires canonical normalization and fresh HFB stationarity diagnostics for both species; generalized-density idempotency is required for pure HFB states only.",
              "- Summary chemical potentials retain their signs in MeV. A positive chemical potential is reported without being used as a numerical-convergence veto.",
              "- comparisons.json records both paired refit differences and differences relative to every available PKO/PKA comparator.",
              "- logs/, case_status/ and runs/ retain failures and all raw solver artifacts."]
    failed = [row for row in rows if not row["success"]]
    if failed:
        lines += ["", "## Failed cases", ""]
        lines += ["- " + row["case"] + ": " + str(row["error"]) for row in failed]
    (Path(output) / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _plot(output, study, rows, reference):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("Plotting skipped: install the plot extra for matplotlib", flush=True)
        return
    index = {(row["model"], row["nucleus"]): row for row in rows if row["success"]}
    styles = {
        "RHF-NK1": ("#332288", "--", "o", False),
        "RHF-NK1-DELTA": ("#332288", "-", "o", True),
        "RHF-NK2": ("#882255", "--", "s", False),
        "RHF-NK2-DELTA": ("#882255", "-", "s", True),
        "PKO1": ("#117733", ":", "^", True),
        "PKO2": ("#AA4499", ":", "D", True),
        "PKO3": ("#999933", ":", "v", True),
        "PKA1": ("#222222", "-.", "X", True),
    }
    options = (("binding_per_nucleon_mev", "Binding energy per nucleon (MeV)", "binding_per_nucleon"),
               ("charge_radius_fm", "Charge radius (fm)", "charge_radius"),
               ("neutron_skin_fm", "Point-neutron skin (fm)", "neutron_skin"))
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10}):
        for field, label, filename in options:
            fig, axis = plt.subplots(figsize=(10, 5.5), facecolor="white")
            for model in study["models"]:
                values = [index.get((model, nucleus), {}).get(field, float("nan")) for nucleus in study["nuclei"]]
                color, linestyle, marker, filled = styles[model]
                axis.plot(range(len(values)), values, color=color, linestyle=linestyle,
                          marker=marker, markersize=6.5, linewidth=1.7,
                          markerfacecolor=color if filled else "white",
                          markeredgecolor=color, markeredgewidth=1.2, label=model,
                          zorder=3)
            selected = [(i, reference["nuclei"][nucleus][field])
                        for i, nucleus in enumerate(study["nuclei"])
                        if reference["nuclei"][nucleus][field] is not None]
            if field == "neutron_skin_fm":
                for i, measured in selected:
                    axis.errorbar(i, measured["value"], yerr=measured["uncertainty"],
                                  fmt="*", linestyle="none", color="black", markersize=11,
                                  capsize=4, linewidth=1.5, label=measured["source"], zorder=6)
                note = "CREX: exp. error only; additional model +/-0.024 fm. Sn120: EDF extraction. Pb208: PREX-I+II."
            else:
                axis.errorbar([i for i, _ in selected], [m["value"] for _, m in selected],
                              yerr=[m["uncertainty"] for _, m in selected], fmt="*", linestyle="none",
                              color="black", markersize=11, capsize=4, linewidth=1.5,
                              label="AME2020" if field == "binding_per_nucleon_mev" else "AM2013 charge radii",
                              zorder=6)
                note = "Errors as published; B/A errors are smaller than markers. No theoretical error bars are assigned."
            axis.set_xticks(range(len(study["nuclei"])), study["nuclei"])
            axis.set_ylabel(label)
            axis.set_xlabel("Nucleus")
            axis.set_title("Spherical RHFB comparison\nPaper-model finite-nucleus extrapolations", fontsize=12)
            axis.set_axisbelow(True)
            axis.grid(axis="y", color="#D5D5D5", linewidth=.7)
            axis.spines[["top", "right"]].set_visible(False)
            axis.legend(title="Interaction / reference", fontsize=8, title_fontsize=9,
                        loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
            fig.text(.08, .015,
                     f"Accepted: {len(index)}/{len(rows)}. Theory lines guide the eye; experimental points are not joined.\n" + note,
                     fontsize=8, color="#444444")
            fig.tight_layout(rect=(0, .08, 1, 1))
            fig.savefig(Path(output) / (filename + ".png"), dpi=180,
                        facecolor="white", transparent=False)
            plt.close(fig)


def summarize_study(output, *, plot=False):
    output = Path(output).resolve()
    study = read_json(output / "study.json")
    if study.get("schema") != SCHEMA:
        raise ValueError("Unsupported study schema")
    rows, checks = [], {}
    for case in study["cases"]:
        row, checked = summarize_case(case)
        rows.append(row)
        checks[case["case"]] = checked
    write_json(output / "summary.json", rows)
    write_json(output / "checks.json", checks)
    differences = comparisons(rows)
    write_json(output / "comparisons.json", differences)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with (output / "summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    reference = load_experimental_references()
    residuals = experiment_comparisons(rows, reference)
    write_json(output / "experimental_references.json", reference)
    write_json(output / "experiment_comparisons.json", residuals)
    with (output / "experiment_comparisons.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        columns = list(residuals[0]) if residuals else ["case", "model", "nucleus", "Z", "N"]
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(residuals)
    _report(output, study, rows, differences, reference, residuals)
    if plot:
        _plot(output, study, rows, reference)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--nuclei", nargs="+", choices=NUCLEI)
    parser.add_argument("--models", nargs="+", choices=MODELS)
    parser.add_argument("--amplitude-reference", choices=("zero", "rho0"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.summarize_only:
        if args.dry_run or args.resume:
            parser.error("--summarize-only cannot be combined with --dry-run or --resume")
        rows = summarize_study(args.output, plot=args.plot)
        return 0 if rows and all(row["success"] for row in rows) else 1
    if args.resume:
        if args.dry_run:
            parser.error("--resume and --dry-run cannot be combined")
        try:
            study, pending, statuses = resume_study(args.output, args.nuclei, args.models,
                                                   args.amplitude_reference)
        except (ValueError, KeyError, OSError) as error:
            parser.error(str(error))
        print(f"Resume: {len(pending)} pending, {len(statuses)} preserved in {args.output.resolve()}", flush=True)
    else:
        if args.amplitude_reference is None:
            parser.error("--amplitude-reference is required for a new study")
        try:
            study = prepare_study(args.output, args.nuclei or list(NUCLEI),
                                  args.models or list(MODELS), args.amplitude_reference)
        except ValueError as error:
            parser.error(str(error))
        pending, statuses = study["cases"], []
        print(f"Prepared {len(study['cases'])} cases in {args.output.resolve()}", flush=True)
    if args.dry_run:
        return 0
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(_run_case, case, args.output) for case in pending]
        for future in as_completed(futures):
            statuses.append(future.result())
            write_json(args.output / "batch_status.json", statuses)
    write_json(args.output / "batch_status.json", statuses)
    rows = summarize_study(args.output, plot=args.plot)
    success = all(row["success"] for row in rows) and all(status["exit_code"] == 0 for status in statuses)
    print(f"Checked {sum(row['success'] for row in rows)}/{len(rows)} cases", flush=True)
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
