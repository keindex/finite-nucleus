#!/usr/bin/env python3
"""Calculate E(k), S/0/V and tensor-channel contributions at saturation."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys

import numpy as np
import scipy
from scipy.optimize import brentq, minimize_scalar

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from calculate_matter_self_energies import MODELS, registered, write_csv
from finite_nucleus.constants import HBARC
from finite_nucleus.interactions.li2026_delta import PAPER_SOURCE, build_model
from finite_nucleus.solvers.matter import solve_matter, solve_matter_spectrum

COMPONENTS = ("S", "0", "V")
TENSOR_CHANNELS = ("rho_tensor", "rho_vt")


def find_saturation(model, points):
    cache = {}

    def state(rho):
        if rho not in cache:
            cache[rho] = solve_matter(rho, 0., model.parameters.name, points=points,
                                      tolerance=1e-10, delta_extension=model.delta)
        return cache[rho]

    rho = float(brentq(lambda x: state(x).pressure, .12, .19, xtol=1e-12))
    minimum = minimize_scalar(lambda x: state(x).energy_per_particle, bounds=(.12, .19),
                              method="bounded", options={"xatol": 1e-10})
    if not minimum.success:
        raise RuntimeError("Independent energy minimization did not converge")
    step = rho * .001
    energies = {i: state(rho + i*step).energy_per_particle for i in (-2, -1, 0, 1, 2)}
    curvature = (-energies[2] + 16*energies[1] - 30*energies[0]
                 + 16*energies[-1] - energies[-2]) / (12*step**2)
    return {"density_fm3": rho, "minimum_density_fm3": float(minimum.x),
            "incompressibility_mev": float(9*rho*rho*curvature), "state": asdict(state(rho))}


def spectrum_rows(spectrum, mass):
    """Resolve channel energy expectations using the FULL on-shell spinors."""
    rows, channel_rows = [], []
    for species, fields in spectrum.self_energies.items():
        energy = spectrum.single_particle_energies[species]
        effective_energy = energy - fields["0"]
        mhat = (mass + fields["S"]) / effective_energy
        phat = (HBARC*spectrum.momenta + fields["V"]) / effective_energy
        resolved = spectrum.channel_self_energies[species]
        channels = sorted({channel for parts in resolved.values() for channel in parts})
        contributions = {}
        for channel in channels:
            contributions[channel] = {component: sum(
                (parts[channel][component] for parts in resolved.values() if channel in parts),
                np.zeros_like(spectrum.momenta)) for component in COMPONENTS}
            item = contributions[channel]
            item["energy"] = mhat*item["S"] + item["0"] + phat*item["V"]
        kinetic = HBARC*spectrum.momenta*phat + mass*mhat - mass
        for i, k in enumerate(spectrum.momenta):
            key = {"model": spectrum.matter.parameter_set, "asymmetry": spectrum.matter.asymmetry,
                   "density_fm3": spectrum.matter.density, "species": species,
                   "k_fm_inv": float(k), "k_mev": float(k*HBARC)}
            row = key | {"kF_fm_inv": spectrum.fermi_momenta[species],
                         "E_mev": float(energy[i]), "E_minus_M_mev": float(energy[i]-mass),
                         "E_minus_mu_mev": float(energy[i]-spectrum.matter.chemical_potentials[species]),
                         **{f"Sigma_{c}_mev": float(fields[c][i]) for c in COMPONENTS},
                         "Sigma_T_independent_mev": float(spectrum.tensor_self_energies[species][i]),
                         "Sigma_R_mev": spectrum.matter.rearrangement,
                         "kinetic_expectation_minus_M_mev": float(kinetic[i])}
            for channel in TENSOR_CHANNELS:
                for component in (*COMPONENTS, "energy"):
                    row[f"{channel}_{component}_mev"] = float(contributions[channel][component][i])
            for component in (*COMPONENTS, "energy"):
                row[f"tensor_sum_{component}_mev"] = sum(row[f"{c}_{component}_mev"] for c in TENSOR_CHANNELS)
            row["energy_decomposition_error_mev"] = float(
                kinetic[i] + sum(values["energy"][i] for values in contributions.values()) - (energy[i]-mass))
            rows.append(row)
            for channel in channels:
                item = key | {"channel": channel}
                for group, parts in resolved.items():
                    for component in COMPONENTS:
                        item[f"{group}_Sigma_{component}_mev"] = float(parts[channel][component][i]) if channel in parts else 0.
                item["energy_expectation_mev"] = float(contributions[channel]["energy"][i])
                channel_rows.append(item)
    return rows, channel_rows


def plot_spectra(rows, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fields = ("E_minus_M_mev", "Sigma_S_mev", "Sigma_0_mev", "Sigma_V_mev",
              "tensor_sum_energy_mev", "Sigma_T_independent_mev")
    labels = (r"$E(k)-M$ [MeV]", r"$\Sigma_S(k)$ [MeV]", r"$\Sigma_0(k)$ [MeV]",
              r"$\Sigma_V(k)$ [MeV]", r"$e_{\rho T+\rho VT}(k)$ [MeV]", r"Independent $\Sigma_T(k)$ [MeV]")
    colors = ("#0072B2", "#D55E00")
    alphas = sorted({r["asymmetry"] for r in rows})
    with plt.rc_context({"font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "svg.fonttype": "none"}):
        for alpha in alphas:
            selected = [r for r in rows if r["asymmetry"] == alpha]
            fig, axes = plt.subplots(2, 3, figsize=(12.8, 7.2), layout="constrained")
            for axis, field, label in zip(axes.flat, fields, labels):
                for model, color in zip(MODELS, colors):
                    for species, style in (("n", "-"), ("p", "--")):
                        if species == "p" and alpha in (0., 1.):
                            continue
                        data = [r for r in selected if r["model"] == model and r["species"] == species]
                        axis.plot([r["k_fm_inv"] for r in data], [r[field] for r in data],
                                  color=color, ls=style, lw=2)
                        if data:
                            axis.axvline(data[0]["kF_fm_inv"], color=color, ls=":", lw=.8, alpha=.6)
                axis.set_xlabel(r"$k$ [fm$^{-1}$]")
                axis.set_ylabel(label)
                axis.grid(alpha=.18)
            handles = [Line2D([], [], color=c, lw=2, label=m) for m, c in zip(MODELS, colors)]
            handles += [Line2D([], [], color=".3", lw=2, label="n (n=p at alpha=0)"),
                        Line2D([], [], color=".3", lw=2, ls="--", label="p if occupied")]
            fig.legend(handles=handles, loc="outside upper center", ncol=2, frameon=False,
                       title=rf"$\alpha={alpha:g}$; each model at its symmetric-matter saturation density",
                       title_fontsize=11)
            stem = f"spectrum_alpha_{alpha:g}".replace(".", "p")
            for extension in ("png", "pdf", "svg"):
                fig.savefig(output / f"{stem}.{extension}", dpi=200, facecolor="white")
            plt.close(fig)
            fig, axes = plt.subplots(2, 4, figsize=(15, 6.8), layout="constrained")
            for mi, (model, color) in enumerate(zip(MODELS, colors)):
                for axis, component in zip(axes[mi], (*COMPONENTS, "energy")):
                    for channel, line in zip(TENSOR_CHANNELS, ("-", "--")):
                        for species in ("n", "p"):
                            if species == "p" and alpha in (0., 1.):
                                continue
                            data = [r for r in selected if r["model"] == model and r["species"] == species]
                            axis.plot([r["k_fm_inv"] for r in data],
                                      [r[f"{channel}_{component}_mev"] for r in data],
                                      color=color if species == "n" else "#009E73", ls=line, lw=2,
                                      label=f"{channel}, {species}")
                    axis.set_title(f"{model}: {component}", fontsize=10)
                    axis.set_xlabel(r"$k$ [fm$^{-1}$]")
                    axis.set_ylabel("MeV")
                    axis.grid(alpha=.18)
                axes[mi, 0].legend(fontsize=8, frameon=False)
            fig.suptitle(rf"$\rho$-T and $\rho$-VT contributions including their rearrangement; $\alpha={alpha:g}$", fontsize=12)
            for extension in ("png", "pdf", "svg"):
                fig.savefig(output / f"tensor_{stem}.{extension}", dpi=200, facecolor="white")
            plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--asymmetries", nargs="+", type=float, default=[0., .5, 1.])
    parser.add_argument("--k-max", type=float, default=4.)
    parser.add_argument("--k-count", type=int, default=161)
    parser.add_argument("--points", type=int, default=48)
    parser.add_argument("--refined-points", type=int, default=64)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args(argv)
    if not np.isfinite(args.k_max) or args.k_max <= 0 or args.k_count < 2:
        parser.error("Require finite k-max > 0 and k-count >= 2")
    if args.points < 16 or args.refined_points <= args.points:
        parser.error("Require points >= 16 and refined-points > points")
    if any(not np.isfinite(a) or not 0 <= a <= 1 for a in args.asymmetries):
        parser.error("Require finite asymmetries in [0,1]")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        parser.error("Use an empty output directory")
    rows, channel_rows, spectra, checks, models, saturation = [], [], [], [], {}, {}

    def check(name, error, limit, **context):
        checks.append({"check": name, "error": float(error), "limit": limit,
                       "passed": bool(abs(error) < limit), **context})

    for name in MODELS:
        model = build_model(name)
        models[name] = model.metadata
        with registered(model.parameters):
            sat = find_saturation(model, args.points)
            refined_sat = find_saturation(model, args.refined_points)
            saturation[name] = sat | {"refined_density_fm3": refined_sat["density_fm3"]}
            rho = sat["density_fm3"]
            context = {"model": name}
            check("saturation_pressure_mev_fm3", sat["state"]["pressure"], 1e-8, **context)
            check("pressure_root_vs_energy_minimum_fm3", rho-sat["minimum_density_fm3"], 1e-6, **context)
            check("saturation_quadrature_density_fm3", rho-refined_sat["density_fm3"], 1e-7, **context)
            check("positive_incompressibility", 0 if sat["incompressibility_mev"] > 0 else 1, .5, **context)
            for alpha in sorted(set(args.asymmetries)):
                kf = [float(np.cbrt(3*np.pi**2*rho*f)) for f in ((1+alpha)/2, (1-alpha)/2) if f > 0]
                k = np.unique(np.r_[np.linspace(0., args.k_max, args.k_count), kf])
                options = {"density": rho, "asymmetry": alpha, "parameter_set": name,
                           "delta_extension": model.delta, "tolerance": 1e-10}
                spectrum = solve_matter_spectrum(k, points=args.points, **options)
                refined = solve_matter_spectrum(k, points=args.refined_points, **options)
                zero_limit = solve_matter_spectrum([0., 1e-6], points=args.points, **options)
                model_rows, model_channels = spectrum_rows(spectrum, model.parameters.M)
                rows.extend(model_rows)
                channel_rows.extend(model_channels)
                spectra.append(asdict(spectrum))
                context = {"model": name, "asymmetry": alpha}
                check("scf_residual_mev", spectrum.matter.residual_mev, 1e-10, **context)
                for species, fields in spectrum.self_energies.items():
                    sp_context = context | {"species": species}
                    error = max(float(np.max(np.abs(fields[c]-refined.self_energies[species][c]))) for c in COMPONENTS)
                    check("full_grid_quadrature_self_energy_mev", error, 1e-5, **sp_context)
                    check("full_grid_quadrature_E_mev", np.max(np.abs(spectrum.single_particle_energies[species]
                          - refined.single_particle_energies[species])), 1e-5, **sp_context)
                    fi = int(np.argmin(np.abs(k-spectrum.fermi_momenta[species])))
                    if abs(k[fi]-spectrum.fermi_momenta[species]) > 1e-12:
                        raise RuntimeError("Requested grid is missing a Fermi momentum")
                    check("E_kF_equals_mu_mev", spectrum.single_particle_energies[species][fi]
                          - spectrum.matter.chemical_potentials[species], 1e-8, **sp_context)
                    if alpha == 0.:
                        check("hugenholtz_van_hove_mev", spectrum.single_particle_energies[species][fi]
                              - model.parameters.M-spectrum.matter.energy_per_particle, 1e-7, **sp_context)
                    check("spatial_self_energy_at_zero_mev", fields["V"][0], 1e-12, **sp_context)
                    zero_fields = zero_limit.self_energies[species]
                    check("scalar_and_time_vector_zero_limit_mev", max(abs(zero_fields[c][0]-zero_fields[c][1])
                          for c in ("S", "0")), 1e-7, **sp_context)
                check("additive_energy_expectation_mev", max(abs(r["energy_decomposition_error_mev"])
                      for r in model_rows), 1e-8, **context)
                print(json.dumps({"model": name, "rho_sat_fm3": rho, "asymmetry": alpha,
                                  "E_A_minus_M_mev": spectrum.matter.energy_per_particle,
                                  "kF_fm_inv": spectrum.fermi_momenta,
                                  "E_k0_minus_M_mev": {s: float(e[0]-model.parameters.M)
                                                        for s, e in spectrum.single_particle_energies.items()}}), flush=True)
    passed = all(c["passed"] for c in checks)
    paths = [Path(__file__).resolve(), ROOT / "scripts/calculate_matter_self_energies.py",
             ROOT / "src/finite_nucleus/solvers/matter.py", ROOT / "src/finite_nucleus/numerics/kernels.py",
             ROOT / "src/finite_nucleus/interactions/li2026_delta.py", ROOT / PAPER_SOURCE]
    document = {"created_utc": datetime.now(timezone.utc).isoformat(),
                "scope": "Static, zero-temperature, no-sea, unpolarized uniform DDRHF matter",
                "density_definition": "Each model's symmetric-matter pressure zero, verified as an E/A minimum; alpha!=0 is evaluated at that same reference density",
                "dispersion": "E(k)=Sigma_0(k)+sqrt((hbar*c*k+Sigma_V(k))^2+(M+Sigma_S(k))^2)",
                "tensor_definition": "Independent Lorentz tensor self-energy vanishes by uniform-matter symmetries; rho-T and rho-VT contributions to S/0/V and rearrangement are nonzero",
                "channel_energy_definition": "e_c(k)=Mhat(k)*Sigma_S,c(k)+Sigma_0,c(k)+Phat(k)*Sigma_V,c(k), evaluated on the FULL self-consistent spinors; includes that channel's rearrangement",
                "numerics": {"points": args.points, "refined_points": args.refined_points,
                             "tolerance_mev": 1e-10, "tensor_contact": "subtract", "amplitude_reference": "rho0"},
                "versions": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
                "source_sha256": {str(p.relative_to(ROOT)).replace("\\", "/"): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
                "models": models, "saturation": saturation, "spectra": spectra, "checks": checks, "passed": passed}
    (output / "results.json").write_text(json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False,
                                                   default=lambda obj: obj.tolist() if isinstance(obj, np.ndarray) else obj.item())+"\n", encoding="utf-8")
    write_csv(output / "spectrum.csv", rows)
    write_csv(output / "channels.csv", channel_rows)
    summary = [r for r in rows if r["k_fm_inv"] in (0., 2., 4.)
               or abs(r["k_fm_inv"]-r["kF_fm_inv"]) < 1e-12]
    write_csv(output / "selected_momenta.csv", summary)
    if args.plot:
        plot_spectra(rows, output)
    lines = ["# 饱和密度下的能量与动量关系", "",
             "分别求两套含 δ 参数的对称核物质饱和点，再在固定密度下直接积分计算动量相关自能。",
             "alpha=0 为对称核物质；alpha=0.5、1 的补充结果使用同一对称物质饱和密度，不将其称为不对称物质的饱和点。", "",
             "| 模型 | rho_sat (fm^-3) | E/A-M (MeV) | K (MeV) |",
             "|---|---:|---:|---:|"]
    for name, sat in saturation.items():
        lines.append(f"| {name} | {sat['density_fm3']:.9f} | {sat['state']['energy_per_particle']:.6f} | {sat['incompressibility_mev']:.4f} |")
    lines += ["", "E(k) 是单粒子能量，包括静质量 M；另输出 E(k)-M 与 E(k)-mu。E/A-M 为每粒子总能量，与 E(k)-M 不同。",
              "色散关系：E(k)=Sigma_0(k)+sqrt[(hbar*c*k+Sigma_V(k))^2+(M+Sigma_S(k))^2]。",
              "Sigma_0 包括全部密度重排；Sigma_V 的单位为 MeV，表示沿动量方向的空间矢量自能。", "",
              "## 张量定义", "",
              "均匀、各向同性、无自旋极化且保持宇称和时间反演的物质，独立洛伦兹张量自能 Sigma_T(k)=0。",
              "rho-T 与 rho-VT 顶角仍对标量和矢量自能产生非零贡献，因此逐项保存这两条通道及其密度重排。",
              "张量通道能量贡献定义为 e_c=Mhat*Sigma_S,c+Sigma_0,c+Phat*Sigma_V,c，在完整自洽解的旋量上取期望值。",
              "该分解与动力学期望值相加严格恢复 E(k)-M；它不是关闭通道后重解的能量差。", "",
              "## 对称核物质选定动量", "",
              "| 模型 | k (fm^-1) | E(k)-M | Sigma_S | Sigma_0 | Sigma_V | rhoT+rhoVT 能量贡献 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for row in summary:
        if row["asymmetry"] != 0. or row["species"] != "n":
            continue
        lines.append(f"| {row['model']} | {row['k_fm_inv']:.6f} | {row['E_minus_M_mev']:.5f} | "
                     f"{row['Sigma_S_mev']:.5f} | {row['Sigma_0_mev']:.5f} | {row['Sigma_V_mev']:.5f} | "
                     f"{row['tensor_sum_energy_mev']:.5f} |")
    lines += ["", "表内能量与自能单位均为 MeV。", "", "## 输入及验证", "",
              "参数与质量假设沿用仓库已核对的 Li-2026 模型：幅度参考 rho0，rho-T 接触项 subtract。",
              "原文未列出的质量采用 M=938.9、m_omega=783、m_rho=769、m_pi=138、m_delta=980 MeV；这些为补充假设。",
              "详细模型身份、原文幅度标签歧义及源文件校验值记录在 results.json。",
              "零动量使用解析极限；全部外部动量直接对收敛费米海积分，没有从费米面插值或外推。",
              f"共 {len(checks)} 项检查，全部通过：{passed}。检验包括饱和点压强、独立能量最小化、正不可压缩系数、",
              f"{args.points}/{args.refined_points} 点全动量求积比较、E(kF)=mu、饱和点 Hugenholtz-Van Hove 关系及零动量连续性。", "",
              "## 文件与复现", "",
              "- spectrum.csv：总自能、独立张量系数、rho-T/rho-VT 分解和单粒子能量。",
              "- channels.csv：每条相互作用的 Hartree/Fock/重排自能及能量期望值。",
              "- selected_momenta.csv：零动量、费米动量及 k=2、4 fm^-1 的取样。",
              "- results.json：完整计算与校验。",
              "- spectrum_alpha_* 与 tensor_spectrum_alpha_*：PNG/PDF/SVG 图件。", "", "```powershell",
              "python scripts/calculate_saturation_spectrum.py " + " ".join(sys.argv[1:] if argv is None else argv), "```", ""]
    (output / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"output": str(output), "passed": passed, "checks": len(checks),
                      "spectrum_rows": len(rows), "channel_rows": len(channel_rows)}), flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
