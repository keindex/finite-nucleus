#!/usr/bin/env python3
"""Calculate Fermi-surface self-energies for the two Li-2026 delta refits."""

import argparse
from contextlib import contextmanager
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from finite_nucleus.constants import HBARC
from finite_nucleus.interactions.li2026_delta import PAPER_SOURCE, build_model
from finite_nucleus.interactions.parameters import PARAMETER_SETS
from finite_nucleus.solvers.matter import solve_matter

MODELS = ("RHF-NK1-DELTA", "RHF-NK2-DELTA")
COMPONENTS = ("S", "0", "V")


@contextmanager
def registered(parameters):
    """Temporarily expose a resolved refit to the name-based matter solver."""
    previous = PARAMETER_SETS.get(parameters.name)
    PARAMETER_SETS[parameters.name] = parameters
    try:
        yield
    finally:
        if previous is None:
            PARAMETER_SETS.pop(parameters.name, None)
        else:
            PARAMETER_SETS[parameters.name] = previous


def rows_for(state):
    rows = []
    for species, fields in state.fermi_self_energies.items():
        fraction = (1 + state.asymmetry) / 2 if species == "n" else (1 - state.asymmetry) / 2
        species_density = state.density * fraction
        kf = float(np.cbrt(3 * np.pi**2 * species_density))
        rows.append({
            "model": state.parameter_set,
            "density_fm3": state.density,
            "asymmetry": state.asymmetry,
            "species": species,
            "species_density_fm3": species_density,
            "kF_fm_inv": kf,
            "kF_mev": kf * HBARC,
            "Sigma_S_mev": fields["S"],
            "Sigma_0_mev": fields["0"],
            "Sigma_V_mev": fields["V"],
            "Sigma_R_mev": state.rearrangement,
            "Sigma_0_without_R_mev": fields["0"] - state.rearrangement,
            "Mstar_over_M": state.dirac_mass_ratios[species],
            "chemical_potential_mev": state.chemical_potentials[species],
            "scalar_density_fm3": state.scalar_density,
            "energy_per_particle_mev": state.energy_per_particle,
            "pressure_mev_fm3": state.pressure,
            "iterations": state.iterations,
            "residual_mev": state.residual_mev,
        })
    return rows


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def max_field_change(first, second):
    return max(abs(first.fermi_self_energies[species][component]
                   - second.fermi_self_energies[species][component])
               for species in first.fermi_self_energies for component in COMPONENTS)


def plot_results(rows, asymmetries, models, output, reference_density):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    labels = (r"$\Sigma_S(k_F)$ [MeV]", r"$\Sigma_0(k_F)$ [MeV]",
              r"$\Sigma_V(k_F)$ [MeV]")
    columns = ("Sigma_S_mev", "Sigma_0_mev", "Sigma_V_mev")
    colors = ("#0072B2", "#D55E00")
    with plt.rc_context({"font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "svg.fonttype": "none"}):
        figure, axes = plt.subplots(len(asymmetries), 3, figsize=(12.4, 3.05 * len(asymmetries)),
                                    squeeze=False, sharex=True, layout="constrained")
        for index, alpha in enumerate(asymmetries):
            for column, (field, label) in enumerate(zip(columns, labels)):
                axis = axes[index, column]
                for model, color in zip(models, colors):
                    for species, style in (("n", "-"), ("p", "--")):
                        if species == "p" and alpha in (0., 1.):
                            continue
                        selected = [row for row in rows if row["model"] == model
                                    and row["asymmetry"] == alpha and row["species"] == species]
                        if selected:
                            axis.plot([row["density_fm3"] for row in selected],
                                      [row[field] for row in selected], color=color,
                                      linestyle=style, linewidth=2)
                axis.axvline(reference_density, color="0.65", linewidth=.8, linestyle=":")
                axis.set_ylabel(label)
                axis.set_title(rf"$\alpha={alpha:g}$", fontsize=11)
                axis.grid(alpha=.18)
                if index == len(asymmetries) - 1:
                    axis.set_xlabel(r"$\rho_B$ [fm$^{-3}$]")
        handles = [Line2D([], [], color=color, lw=2, label=model)
                   for model, color in zip(models, colors)]
        handles += [Line2D([], [], color="0.25", lw=2, label="n (n = p at alpha = 0)"),
                    Line2D([], [], color="0.25", lw=2, ls="--", label="p (if occupied)")]
        figure.legend(handles=handles, loc="outside upper center", ncol=2, frameon=False)
        for extension in ("png", "pdf", "svg"):
            figure.savefig(output / f"self_energies.{extension}", dpi=200, facecolor="white")
        plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--density", type=float, default=.16)
    parser.add_argument("--asymmetries", nargs="+", type=float, default=[0., .5, 1.])
    parser.add_argument("--rho-min", type=float, default=.04)
    parser.add_argument("--rho-max", type=float, default=.32)
    parser.add_argument("--rho-count", type=int, default=29)
    parser.add_argument("--points", type=int, default=48)
    parser.add_argument("--refined-points", type=int, default=64)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args(argv)
    if (not all(np.isfinite(value) for value in (args.density, args.rho_min, args.rho_max))
            or not 0 < args.rho_min <= args.density <= args.rho_max or args.rho_min == args.rho_max):
        parser.error("Require finite 0 < rho-min <= density <= rho-max and rho-min < rho-max")
    if args.rho_count < 2 or args.points < 16 or args.refined_points <= args.points:
        parser.error("Require rho-count >= 2, points >= 16, and refined-points > points")
    if any(not np.isfinite(alpha) or not 0 <= alpha <= 1 for alpha in args.asymmetries):
        parser.error("Asymmetries must be finite and in [0, 1]")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        parser.error("Use an empty output directory")
    models = list(dict.fromkeys(args.models))
    alphas = sorted(set(args.asymmetries))
    densities = sorted(set(np.linspace(args.rho_min, args.rho_max, args.rho_count).tolist()
                           + [args.density]))
    model_metadata, states, rows, summary_rows, checks = {}, [], [], [], []
    reference_states = []
    for name in models:
        model = build_model(name, amplitude_reference="rho0")
        model_metadata[name] = model.metadata
        with registered(model.parameters):
            def solve(rho, alpha, points=args.points):
                return solve_matter(rho, alpha, name, points=points, tolerance=1e-10,
                                    delta_extension=model.delta, tensor_contact="subtract")

            for alpha in alphas:
                for rho in densities:
                    state = solve(rho, alpha)
                    states.append(asdict(state))
                    rows.extend(rows_for(state))
                    if rho == args.density:
                        summary_rows.extend(rows_for(state))
                        reference_states.append(asdict(state))
                    if rho in (densities[0], args.density, densities[-1]):
                        difference = max_field_change(state, solve(rho, alpha, args.refined_points))
                        checks.append({"model": name, "asymmetry": alpha, "density_fm3": rho,
                                       "check": "quadrature", "max_change_mev": difference,
                                       "tolerance_mev": 1e-5, "passed": difference < 1e-5})
                center = solve(args.density, alpha)
                step = 1e-5
                energies = [solve(args.density + k * step, alpha).energy_per_particle
                            for k in (-2, -1, 1, 2)]
                derivative = (energies[0] - 8 * energies[1] + 8 * energies[2] - energies[3]) / (12 * step)
                pressure_error = abs(args.density**2 * derivative - center.pressure)
                checks.append({"model": name, "asymmetry": alpha, "check": "thermodynamic_pressure",
                               "error_mev_fm3": pressure_error, "tolerance_mev_fm3": 1e-5,
                               "passed": pressure_error < 1e-5})
                if alpha < 1.:
                    mirror = solve(args.density, -alpha)
                    mirror_error = max(abs(center.fermi_self_energies["n"][component]
                                           - mirror.fermi_self_energies["p"][component])
                                       for component in COMPONENTS)
                    checks.append({"model": name, "asymmetry": alpha, "check": "isospin_mirror",
                                   "max_change_mev": mirror_error, "tolerance_mev": 1e-7,
                                   "passed": mirror_error < 1e-7})
                print(json.dumps({"model": name, "asymmetry": alpha, "density_fm3": args.density,
                                  "self_energies_mev": center.fermi_self_energies}), flush=True)
    max_residual = max(state["residual_mev"] for state in states)
    checks.append({"check": "all_states_converged", "max_residual_mev": max_residual,
                   "tolerance_mev": 1e-10,
                   "passed": all(state["converged"] for state in states) and max_residual < 1e-10})
    passed = all(check["passed"] for check in checks)
    source_paths = [Path(__file__).resolve(), ROOT / "src/finite_nucleus/solvers/matter.py",
                    ROOT / "src/finite_nucleus/numerics/kernels.py",
                    ROOT / "src/finite_nucleus/interactions/li2026_delta.py", ROOT / PAPER_SOURCE]
    document = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Zero-temperature, spin-saturated, no-sea uniform nucleonic DDRHF matter; k=kF for each occupied species",
        "reference_density_fm3": args.density,
        "asymmetry_definition": "alpha=(rho_n-rho_p)/rho_B",
        "hamiltonian_convention": "h=alpha_D.dot(khat)*(k+Sigma_V)+beta*(M+Sigma_S)+Sigma_0",
        "dispersion_mev": "mu_tau=sqrt((hbar*c*kF_tau+Sigma_V_tau)^2+(M+Sigma_S_tau)^2)+Sigma_0_tau",
        "components": {"S": "scalar self-energy in MeV", "0": "time-like vector self-energy including rearrangement, MeV",
                       "V": "spatial vector self-energy coefficient along khat in MeV, not dimensionless Sigma_V/k"},
        "numerics": {"points": args.points, "refined_points": args.refined_points,
                     "tolerance_mev": 1e-10, "tensor_contact": "subtract", "amplitude_reference": "rho0"},
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
        "sources_sha256": {str(path.relative_to(ROOT)).replace("\\", "/"):
                           hashlib.sha256(path.read_bytes()).hexdigest() for path in source_paths},
        "models": model_metadata, "reference_states": reference_states,
        "density_grid_fm3": densities, "states": states, "checks": checks, "passed": passed,
    }
    (output / "results.json").write_text(json.dumps(document, ensure_ascii=False, indent=2,
                                                   allow_nan=False) + "\n", encoding="utf-8")
    write_csv(output / "self_energies.csv", rows)
    write_csv(output / "reference_density.csv", summary_rows)
    if args.plot:
        plot_results(rows, alphas, models, output, args.density)
    lines = ["# 含 δ 介子的核物质自能", "",
             f"参考密度：{args.density:g} fm^-3。零温、自旋饱和、no-sea DDRHF；每个组分在其自身费米动量 kF 取值。", "",
             "定义 alpha=(rho_n-rho_p)/rho_B；Sigma_0 包含重排项 Sigma_R。Sigma_V 是沿动量方向的空间矢量自能，单位 MeV。", "",
             "单粒子色散：mu = sqrt[(hbar*c*kF+Sigma_V)^2+(M+Sigma_S)^2]+Sigma_0。", "",
             "## 参考密度结果", "",
             "| 模型 | alpha | 组分 | Sigma_S (MeV) | Sigma_0 (MeV) | Sigma_V (MeV) | Sigma_R (MeV) | M*/M |",
             "|---|---:|---|---:|---:|---:|---:|---:|"]
    for row in summary_rows:
        if row["asymmetry"] == 0. and row["species"] == "p":
            continue
        species = "n=p" if row["asymmetry"] == 0. else row["species"]
        lines.append(f"| {row['model']} | {row['asymmetry']:g} | {species} | {row['Sigma_S_mev']:.6f} | "
                     f"{row['Sigma_0_mev']:.6f} | {row['Sigma_V_mev']:.6f} | {row['Sigma_R_mev']:.6f} | "
                     f"{row['Mstar_over_M']:.8f} |")
    lines += ["", "## 输入约定与适用范围", "",
              "采用仓库 Li-2026 两套完整含 δ 重拟合参数，sigma/omega 幅度按原文 Eq. (2) 在 rho0 解释。",
              "原表 I 的零密度表头存在歧义；当前解释与仓库已有表 II 基准一致，但不是作者确认。",
              "保留 sigma、omega、rho、pi、delta 的 Hartree/Fock 项，以及 rho-T、rho-VT 和全部密度重排。",
              "rho-T 接触项采用 subtract 约定。",
              "原文未列出的质量沿用仓库补充假设：M=938.9、m_omega=783、m_rho=769、m_pi=138、m_delta=980 MeV。",
              "这些质量不标为原文发表输入，完整模型身份、参数与源文件 SHA256 均记录在 results.json。",
              "纯中子物质仅报告占据的中子组分，不将空质子费米海当作质子费米面。",
              "对称物质的 delta Hartree 项为零；delta Fock 项仍保留。", "",
              "## 数值检验", "",
              f"扫描 {len(densities)} 个密度点，范围 {densities[0]:g} 至 {densities[-1]:g} fm^-3，共 {len(states)} 个自洽态。",
              f"每种模型和不对称度在扫描端点及参考密度进行 {args.points}/{args.refined_points} 点求积比较，阈值 1e-5 MeV。",
              "参考密度用五点密度导数核对 P=rho_B^2*d(E/A)/d(rho_B)，阈值 1e-5 MeV fm^-3。",
              "同时检验 n/p 同位旋镜像和所有自洽态残差。",
              f"全部检查通过：{passed}；最大迭代残差 {max_residual:.3e} MeV。", "",
              "## 文件", "", "- results.json：完整自洽态、参数身份、数值检查及可追溯输入。",
              "- self_energies.csv：全部密度点和占据组分的自能。",
              "- reference_density.csv：参考密度的自能。"]
    if args.plot:
        lines += ["- self_energies.png / .pdf / .svg：三个洛伦兹分量的密度曲线。"]
    lines += ["", "## 复现命令", "", "```powershell",
              "python scripts/calculate_matter_self_energies.py "
              + " ".join(sys.argv[1:] if argv is None else argv), "```", ""]
    (output / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"output": str(output), "states": len(states), "checks": len(checks),
                      "passed": passed, "max_residual_mev": max_residual}), flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
