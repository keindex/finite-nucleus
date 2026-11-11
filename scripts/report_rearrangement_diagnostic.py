#!/usr/bin/env python3
"""Validate and plot the four-nucleus RHFB rearrangement experiment."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_rearrangement_diagnostic import MODELS, NUCLEI, OMISSION_MODEL, digest, read, write

TITLES = {"O16": r"$^{16}$O", "Ca48": r"$^{48}$Ca", "Sn120": r"$^{120}$Sn", "Pb208": r"$^{208}$Pb"}
SHORT = {name: name.replace("RHF-", "").replace("-DELTA", r"-$\delta$") for name in MODELS}
COLORS = ["#0072B2", "#D55E00", "#009E73", "#000000"]
STYLES = ["-", "--", "-.", ":"]


def save_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def export(fig, destination, name):
    paths = []
    for suffix in ("png", "pdf", "svg"):
        path = destination / f"{name}.{suffix}"
        fig.savefig(path, dpi=300, facecolor="white", transparent=False)
        paths.append(path)
    return paths


def load(study_root):
    study = read(study_root / "study.json")
    assert read(study_root / "campaign_status.json")["complete"]
    for name, checksum in study["source_sha256"].items():
        assert digest(ROOT / name) == checksum, name
    rows, omissions, sources = [], [], {}
    for model in MODELS:
        for nucleus in NUCLEI:
            directory = study_root / "cases" / (model + "_" + nucleus)
            row = read(directory / "fixed_summary.json")
            for name, checksum in row["baseline_sha256"].items():
                assert digest(ROOT / row["source_run"] / name) == checksum
            assert abs(row["reconstructed_ph_energy_error_mev"]) < 3e-7
            assert abs(row["trace_integral_error_mev"]) < 2e-8
            assert all(x < 1e-5 for x in row["original_fresh_hfb_commutator_mev"].values())
            rows.append(row)
            sources[(directory / "fixed_summary.json").relative_to(ROOT).as_posix()] = digest(directory / "fixed_summary.json")
            sources[(directory / "fixed_density_fields.npz").relative_to(ROOT).as_posix()] = digest(directory / "fixed_density_fields.npz")
            if model == OMISSION_MODEL:
                omission = read(directory / "without_rearrangement/diagnostic.json")
                assert omission["all_checks_passed"]
                assert digest(directory / "without_rearrangement/state.npz") == omission["state_sha256"]
                assert digest(directory / "without_rearrangement/result.json") == omission["result_sha256"]
                assert row["energy_directional_derivative_check"]["passed"]
                assert row["delta_vertex_density_derivative_max"] == 0.
                omissions.append(omission)
                sources[(directory / "without_rearrangement/diagnostic.json").relative_to(ROOT).as_posix()] = digest(directory / "without_rearrangement/diagnostic.json")
    assert len(rows) == 32 and len(omissions) == 4
    return study, rows, omissions, sources


def plot(study_root, destination, rows, omissions, experiment):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    paths = []
    style = {"font.family": "DejaVu Sans", "font.size": 12, "axes.titlesize": 15,
        "axes.labelsize": 13, "legend.fontsize": 11, "figure.titlesize": 17,
        "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
        "svg.fonttype": "none", "savefig.facecolor": "white"}
    with plt.rc_context(style):
        fig, axes = plt.subplots(2, 2, figsize=(12, 7.6), layout="constrained", sharex=True, sharey=True)
        shown = ("RHF-NK1-DELTA", "RHF-NK2-DELTA", "PKA1", "PKO1")
        for ax, nucleus in zip(axes.flat, NUCLEI):
            for i, model in enumerate(shown):
                path = study_root / "cases" / f"{model}_{nucleus}" / "fixed_density_fields.npz"
                with np.load(path) as data:
                    ax.plot(data["r_fm"], data["sigma_r_mev"], color=COLORS[i], linestyle=STYLES[i],
                        linewidth=2.1, label=SHORT[model])
            ax.axhline(0, color="#777777", linewidth=.7)
            ax.set(title=TITLES[nucleus], xlim=(0, 12), xlabel="Radius r (fm)", ylabel=r"Rearrangement field $\Sigma_R$ (MeV)")
            ax.grid(axis="y", alpha=.15)
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=4)
        fig.suptitle("Rearrangement fields reconstructed from converged spherical RHFB states")
        paths.extend(export(fig, destination, "rearrangement_radial_fields"))
        plt.close(fig)

        values = np.array([[next(r for r in rows if r["model"] == model and r["nucleus"] == nucleus)
            ["sigma_r_density_weighted_mean_mev"] for nucleus in NUCLEI] for model in MODELS])
        fig, ax = plt.subplots(figsize=(10.8, 7), layout="constrained")
        if values.min() < 0:
            norm = TwoSlopeNorm(vmin=float(min(values.min(), -1e-6)), vcenter=0, vmax=float(values.max()))
            image = ax.imshow(values, cmap="RdBu_r", norm=norm, aspect="auto")
        else:
            image = ax.imshow(values, cmap="cividis", vmin=0, vmax=float(values.max()), aspect="auto")
        ax.set(xticks=np.arange(4), xticklabels=[TITLES[n] for n in NUCLEI],
            yticks=np.arange(8), yticklabels=[SHORT[m] for m in MODELS])
        for j in range(8):
            for k in range(4):
                color = "white" if image.norm(values[j, k]) < .48 else "black"
                ax.text(k, j, f"{values[j, k]:.3f}", ha="center", va="center", color=color, fontsize=13)
        fig.colorbar(image, ax=ax, label=r"$\langle\Sigma_R\rangle = A^{-1}\int \rho_B\Sigma_R\,d^3r$ (MeV)")
        fig.suptitle("Density-weighted mean rearrangement field: eight interactions, four nuclei")
        paths.extend(export(fig, destination, "rearrangement_mean_fields"))
        plt.close(fig)

        fig, axes = plt.subplots(2, 2, figsize=(12, 7.4), layout="constrained")
        panels = [("binding_mev", "Total binding B", "MeV"), ("binding_per_nucleon_mev", "Binding per nucleon B/A", "MeV"),
            ("charge_radius_fm", "Charge radius", "fm"), ("neutron_skin_fm", "Neutron skin", "fm")]
        for ax, (key, title, unit) in zip(axes.flat, panels):
            delta = np.array([d["difference_without_minus_full"][key] for d in omissions])
            y = np.arange(4)
            ax.barh(y, delta, color="#0072B2", height=.58)
            ax.axvline(0, color="black", linewidth=.8)
            span = max(float(np.ptp(np.r_[0., delta])), 1e-8)
            ax.set_xlim(min(0., delta.min())-.25*span, max(0., delta.max())+.32*span)
            for yi, value in zip(y, delta):
                ax.text(value+(.025*span if value >= 0 else -.025*span), yi, f"{value:+.4g}",
                    va="center", ha="left" if value >= 0 else "right", fontsize=12)
            ax.set(yticks=y, yticklabels=[TITLES[n] for n in NUCLEI], xlabel=f"Without rearrangement minus full ({unit})", title=title)
            ax.invert_yaxis()
            ax.grid(axis="x", alpha=.15)
        fig.suptitle(r"RHF-NK1-$\delta$: self-consistent omission diagnostic (not a new functional)")
        paths.extend(export(fig, destination, "rearrangement_selfconsistent_changes"))
        plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=(12.6, 6), layout="constrained")
        x = np.arange(4)
        for ax, key, label in zip(axes, ("binding_per_nucleon_mev", "charge_radius_fm"), ("Binding per nucleon B/A (MeV)", "Charge rms radius (fm)")):
            ax.plot(x-.12, [d["full"][key] for d in omissions], "o", color=COLORS[0], ms=8, label="Full RHFB")
            ax.plot(x+.12, [d["without_rearrangement"][key] for d in omissions], "^", color=COLORS[1], ms=8, label="Omission diagnostic")
            refs = [experiment["nuclei"][n][key] for n in NUCLEI]
            ax.errorbar(x, [r["value"] for r in refs], yerr=[r["uncertainty"] for r in refs], fmt="D", color="black", ms=5,
                capsize=3, label="Evaluated experiment")
            ax.set(xticks=x, xticklabels=[TITLES[n] for n in NUCLEI], ylabel=label)
            ax.grid(axis="y", alpha=.15)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=3)
        fig.suptitle(r"RHF-NK1-$\delta$: full and omission results versus evaluated experiment")
        paths.extend(export(fig, destination, "rearrangement_experiment_comparison"))
        plt.close(fig)

        fig, axes = plt.subplots(2, 2, figsize=(12, 7.4), layout="constrained", sharex=True, sharey=True)
        density_rows = []
        for ax, nucleus in zip(axes.flat, NUCLEI):
            directory = study_root / "cases" / f"{OMISSION_MODEL}_{nucleus}"
            with np.load(directory / "fixed_density_fields.npz") as full, np.load(directory / "without_rearrangement/profiles.npz") as omitted:
                np.testing.assert_array_equal(full["r_fm"], omitted["r_fm"])
                radius = full["r_fm"]
                rho_full = full["rho_n_fm3"] + full["rho_p_fm3"]
                rho_omit = omitted["rho_n_fm3"] + omitted["rho_p_fm3"]
                ax.plot(radius, rho_full, color=COLORS[0], linewidth=2.2, label="Full RHFB")
                ax.plot(radius, rho_omit, color=COLORS[1], linestyle="--", linewidth=2.2, label="Omission diagnostic")
                ax.set(title=TITLES[nucleus], xlim=(0, 12), xlabel="Radius r (fm)", ylabel=r"Baryon density $\rho_B$ (fm$^{-3}$)")
                ax.set_ylim(bottom=0)
                ax.grid(axis="y", alpha=.15)
                density_rows.append({"model": OMISSION_MODEL, "nucleus": nucleus, "first_grid_radius_fm": float(radius[0]),
                    "full_density_at_first_grid_point_fm_minus3": float(rho_full[0]),
                    "omitted_density_at_first_grid_point_fm_minus3": float(rho_omit[0]),
                    "full_maximum_density_fm_minus3": float(rho_full.max()),
                    "omitted_maximum_density_fm_minus3": float(rho_omit.max())})
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=2)
        fig.suptitle(r"RHF-NK1-$\delta$: self-consistent density response to rearrangement omission")
        paths.extend(export(fig, destination, "rearrangement_density_response"))
        save_csv(destination.parent / "density_response.csv", density_rows)
        plt.close(fig)
    return paths


def report(destination, rows, omissions, experiment):
    selected = [r for r in rows if r["model"] == OMISSION_MODEL]
    header = "| 核 | 平均 ΣR (MeV) | 最大 ΣR (MeV) | ΔB (MeV) | Δ(B/A) (MeV) | Δrch (fm) | Δ皮厚 (fm) |"
    table = [header, "|---|---:|---:|---:|---:|---:|---:|"]
    for row, omission in zip(selected, omissions):
        d = omission["difference_without_minus_full"]
        table.append(f"| {row['nucleus']} | {row['sigma_r_density_weighted_mean_mev']:.4f} | {row['sigma_r_max_mev']:.4f} | {d['binding_mev']:+.4f} | {d['binding_per_nucleon_mev']:+.5f} | {d['charge_radius_fm']:+.5f} | {d['neutron_skin_fm']:+.5f} |")
    experimental_rows = []
    for d in omissions:
        name = d["nucleus"]
        for key in ("binding_per_nucleon_mev", "charge_radius_fm"):
            ref = experiment["nuclei"][name][key]
            experimental_rows.append({"model": OMISSION_MODEL, "nucleus": name, "observable": key,
                "full": d["full"][key], "omitted_diagnostic": d["without_rearrangement"][key],
                "experiment": ref["value"], "experiment_quoted_uncertainty": ref["uncertainty"],
                "unit": ref["unit"], "source": ref["source"],
                "full_minus_experiment": d["full"][key]-ref["value"],
                "omission_minus_experiment": d["without_rearrangement"][key]-ref["value"]})
    save_csv(destination / "experimental_comparisons.csv", experimental_rows)
    exp_table = ["| 核 | 可观测量 | 完整 RHFB | 省略诊断 | 实验评估值 |", "|---|---|---:|---:|---:|"]
    for row in experimental_rows:
        label = "B/A (MeV)" if row["observable"] == "binding_per_nucleon_mev" else "rch (fm)"
        reference_value = f"{row['experiment']:.7f}" if row["observable"] == "binding_per_nucleon_mev" else f"{row['experiment']:.4f}"
        exp_table.append(f"| {row['nucleus']} | {label} | {row['full']:.5f} | {row['omitted_diagnostic']:.5f} | {reference_value} ± {row['experiment_quoted_uncertainty']:.2g} |")
    maximum_error = max(abs(step["full_error_mev"]) for row in selected
        for step in row["energy_directional_derivative_check"]["steps"])
    means = [r["sigma_r_density_weighted_mean_mev"] for r in selected]
    differences = [d["difference_without_minus_full"]["binding_mev"] for d in omissions]
    radii = [d["difference_without_minus_full"]["charge_radius_fm"] for d in omissions]
    text = "\n".join([
        "# 四个球形核的 RHFB 重排项定量诊断", "", "计算日期：2026-11-02。分支：research/delta-meson-rhf-comparison。", "",
        "## 回答", "",
        f"重排项必须保留。RHF-NK1-δ 在四个核中的密度加权平均重排场为 {min(means):.3f} 至 {max(means):.3f} MeV。省略它并重新进行自洽迭代后，正值总结合能 B 改变 {min(differences):+.3f} 至 {max(differences):+.3f} MeV，电荷半径改变 {min(radii):+.4f} 至 {max(radii):+.4f} fm。数值大小属于本相互作用和本基空间，不能直接推广成所有参数组的固定修正。", "",
        "这里的“重要”有两个依据：它是密度依赖能量泛函的一阶导数中必需的项；省略它后，四个核的可观测量也确实发生了明显变化。", "",
        "## 它是什么，为什么不能单独加到结合能里", "",
        "正规场 h = δEph/δρ 包含动能、Hartree、非局域 Fock 和密度依赖重排场。耦合 gφ(ρB) 的密度导数通过链式法则产生 ΣR。交换能中两个顶角的密度依赖都要处理，PKA1 等模型还要处理 π、ρ 张量及混合顶角的导数。ΣR 是局域的时间分量矢量场，同时进入中子和质子正规场；本报告的物理解仍由 RHFB 与自洽 Gogny D1S 配对得到。", "",
        "定义 <ΣR> = (1/A)∫ρB(r)ΣR(r)d³r，只用于表征单粒子场尺度。Tr(ρΣR) 已写入原始数据用于交叉核对，但它不是一个额外的总能量分项，不能从 B 中直接相减，也不能再加到总能量里。", "",
        "论文的两个低 L 含 δ 参数组采用常数 gδ，因而 ∂gδ/∂ρB=0。δ 顶角自身不产生显式重排项，其他密度依赖顶角的总重排场仍然非零。δ 使密度和整套重拟合参数发生变化，也会间接改变总重排场。δ 指标量同位旋矢量介子，不是 Δ(1232) 重子。", "",
        "## 对照设计与数据", "",
        "复用已经验收的 32 个球形 RHFB 解，重构八套相互作用在 O16、Ca48、Sn120、Pb208 中的总重排场。八套相互作用为 RHF-NK1、RHF-NK1-DELTA、RHF-NK2、RHF-NK2-DELTA、PKO1、PKO2、PKO3、PKA1。数值重构必须读取 resolved_config 中完整的参数覆盖，不能把传输用的 PKA1 标签误当作真实 NK 相互作用。", "",
        "八套参数之间的差异同时包含完整参数重拟合及自洽密度的差异，不能解释为只打开某个 δ 顶角的单独效应。", "",
        "另对 RHF-NK1-DELTA 的四个核做匹配的自洽省略诊断：每次 RHFB 迭代都从 h 中去掉投影后的 ΣR，原能量泛函、Hartree/Fock、配对力、基空间、径向网格、粒子数约束和质心能公式保持相同。B=-E_with_microscopic_cm，所有 Δ 均为“省略组减完整组”。", "",
        "数值设置沿用原生产解：Fock 比例 1，Gogny D1S 配对强度 1，完整 Dirac-Nambu 结构的无海分支（no_sea=full）。正规场和配对场残差阈值为 1e-5 MeV，粒子数容差为 2e-9。省略组额外要求相邻两步能量变化小于 1e-8 MeV。", "",
        "| 核 | Z | N | 壳数 | 最大 κ 绝对值 | 盒半径 (fm) | 网格 (fm) |",
        "|---|---:|---:|---:|---:|---:|---:|",
        "| O16 | 8 | 8 | 12 | 4 | 16 | 0.1 |",
        "| Ca48 | 20 | 28 | 14 | 5 | 18 | 0.1 |",
        "| Sn120 | 50 | 70 | 14 | 7 | 20 | 0.1 |",
        "| Pb208 | 82 | 126 | 16 | 8 | 22 | 0.1 |", "",
        "变分导数及 HFB 驻定性检查针对求解器中的粒子空穴与配对泛函。微观质心能沿用原程序，在求解后计算其修正；没有把该质心修正的泛函导数加入正规场。表中的结合能差包含两组各自的质心修正。", "",
        "省略组收敛到的是删项方程的驻定解，不是原能量泛函的自洽物理预测。输出目录、状态文件和诊断元数据与生产解隔离。未将它们用于原有的双核子分离能报告。", "",
        *table, "",
        "完整精度数据见 `fixed_density_summary.csv`、`selfconsistent_changes.csv` 和 `summary.json`。平均场和局域最大值不是结合能差。", "",
        "## 图", "",
        "![重排场径向分布](figures/rearrangement_radial_fields.png)", "",
        "图 1：四个核中 NK1-δ、NK2-δ、PKA1、PKO1 的总重排场，r 单位 fm，场单位 MeV。图中截取 0 至 12 fm，完整盒子内的数据全部保存在原始 CSV/NPZ，不作平滑。", "",
        "![八套相互作用的平均重排场](figures/rearrangement_mean_fields.png)", "",
        "图 2：八套相互作用的密度加权平均重排场。数字是确定性计算值，不是实验量，不附加虚构的理论误差。", "",
        "![自洽省略造成的可观测量变化](figures/rearrangement_selfconsistent_changes.png)", "",
        "图 3：RHF-NK1-δ 省略重排场并重新迭代后，结合能、每核子结合能、电荷半径和中子皮的变化。横轴包含零。中子皮定义为点中子半径减点质子半径。", "",
        "![与实验评估值比较](figures/rearrangement_experiment_comparison.png)", "",
        "图 4：完整解与省略诊断的 B/A 和电荷半径，与 AME2020 和 Angeli-Marinova 2013 评估值比较。实验误差条按原值绘制，一些小于点的大小。不同核之间没有插值线。", "",
        "![省略重排场后的密度响应](figures/rearrangement_density_response.png)", "",
        "图 5：同一能量泛函下两组自洽密度的重分布。密度响应有助于理解为什么不能用重排场的符号直接判断总结合能的变化。未平滑或外推 r=0，网格首点为 0.1 fm，数值摘要见 density_response.csv。", "",
        "## 实验值", "", *exp_table, "",
        "实验值沿用本项目固定且有来源的参考集，不声称它们全部是当前最新评估。B/A 来自质量评估，不是直接量热测量；电荷半径沿用当前程序的微观位置质心修正及质子有限尺寸约定。某个删项结果偶然更接近某一实验量，不能使其成为原泛函的变分解。", "",
        "## 数值检验与解释边界", "",
        f"四个 NK1-δ 基线均作能量方向导数检验：令 δρ=ρ/A，步长分别为 0.001 和 0.0005，能量静质量减项中的 A 固定。完整场给出的导数与中心差分最大相差 {maximum_error:.3g} MeV；省略场给出的导数则相差 <ΣR>。该检查是数学导数测试，不是向核中实际添加一个核子的物理计算。", "",
        "全部 32 个重构点均与原始粒子空穴能量、径向粒子数和矩阵迹核对。四个删项解均检查正规场及配对场残差、精确平均 N/Z、密度归一化、纯 HFB 态幂等性、相同能量泛函和质心能分解，以及删项方程的新鲜 HFB 对易子。原泛函的 HFB 对易子在删项终点通常不为零，数值存于 JSON，不能把删项收敛误称为原泛函的变分自洽。", "",
        "闭壳层配对自然塌缩不改变 RHFB 方法名称；极小配对隙的符号或化学势在壳隙中的选取不是这里的束缚性判据。Sn120 保留自洽配对，原始结果存有两种核子的配对隙和配对能。没有做形变搜索、连续谱认证、基空间外推或全局基态认证。", "",
        "## 复现", "", "```powershell", "python scripts/run_rearrangement_diagnostic.py --workers 4 --threads 2",
        "python scripts/report_rearrangement_diagnostic.py", "```", "",
        "已有完成的计算会保留；源文件哈希变化会阻止混合不同版本。`verification.json`、`provenance.json` 记录源代码、基线、实验和输出的哈希。图同时提供 PNG、PDF、SVG。图的 SVG 保留文字，字体显示取决于本机安装。", "",
        "## 参考", "",
        "1. W. H. Long, P. Ring, N. Van Giai, J. Meng, Relativistic Hartree-Fock-Bogoliubov theory with density dependent meson-nucleon couplings, Phys. Rev. C 81, 024308 (2010), DOI: 10.1103/PhysRevC.81.024308。",
        "2. Q. Li et al., Role of the δ Meson in Softening the Symmetry Energy within the DDRHF Model, arXiv:2608.13902v1。用户提供的本地原文，自能中重排项和常数 δ 耦合见理论及参数部分。原论文没有给出本报告的有限核结果。",
        "3. M. Wang et al., AME2020, Chinese Physics C 45, 030003 (2021)。",
        "4. I. Angeli, K. P. Marinova, Atomic Data and Nuclear Data Tables 99, 69-95 (2013), DOI: 10.1016/j.adt.2011.12.006。",
        "5. T. Kassis, V. Agarwal, Y. He, D. Patel, A. M. Brueckner, Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents, arXiv:2609.00065。用于绘图与结果展示流程，不作为核物理依据。", "",
    ])
    assert "\u2014" not in text
    (destination / "README.md").write_text(text, encoding="utf-8")
    return maximum_error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "output/rhfb_rearrangement_20261102")
    parser.add_argument("--output", type=Path, default=ROOT / "validation/rhfb_rearrangement")
    args = parser.parse_args()
    destination = args.output.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    figure_dir = destination / "figures"
    figure_dir.mkdir(exist_ok=True)
    study, rows, omissions, sources = load(args.input)
    experimental_path = ROOT / "references/finite_nucleus_experiment.json"
    experiment = read(experimental_path)
    write(destination / "summary.json", {"fixed_density": rows, "selfconsistent_omissions": omissions})
    flat = [{"model": r["model"], "nucleus": r["nucleus"], "A": r["A"],
        **{key: r[key] for key in ("sigma_r_density_weighted_mean_mev", "sigma_r_min_mev", "sigma_r_max_mev", "sigma_r_peak_radius_fm")},
        **{"full_"+key: value for key, value in r["full_baseline_observables"].items()}} for r in rows]
    save_csv(destination / "fixed_density_summary.csv", flat)
    flat_omission = [{"model": d["model"], "nucleus": d["nucleus"],
        **{branch+"_"+key: value for branch in ("full", "without_rearrangement", "difference_without_minus_full")
            for key, value in d[branch].items()}} for d in omissions]
    save_csv(destination / "selfconsistent_changes.csv", flat_omission)
    paths = plot(args.input, figure_dir, rows, omissions, experiment)
    max_error = report(destination, rows, omissions, experiment)
    from PIL import Image
    from pypdf import PdfReader
    metadata = []
    for path in paths:
        item = {"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path), "bytes": path.stat().st_size}
        if path.suffix == ".png":
            with Image.open(path) as image:
                item.update(pixels=list(image.size), dpi=list(image.info.get("dpi", [])))
                assert min(image.size) >= 1700
        elif path.suffix == ".pdf":
            pdf = PdfReader(path)
            assert len(pdf.pages) == 1
            item["page_points"] = [float(pdf.pages[0].mediabox.width), float(pdf.pages[0].mediabox.height)]
        metadata.append(item)
    write(destination / "figure_metadata.json", metadata)
    write(destination / "figure_descriptions.json", {
        "rearrangement_radial_fields": "Four panels show the radial rearrangement potential in MeV versus radius in fm for four spherical nuclei; four interactions are distinguished by color and line style.",
        "rearrangement_mean_fields": "An annotated eight by four matrix gives density-weighted mean rearrangement fields for eight interactions and four nuclei. Full precision is in the CSV.",
        "rearrangement_selfconsistent_changes": "Four horizontal bar panels show omission-minus-full changes in total binding, binding per nucleon, charge radius and neutron skin for RHF-NK1-delta. The omitted solutions are nonvariational diagnostics.",
        "rearrangement_experiment_comparison": "Two marker plots compare full RHFB and rearrangement-omitted diagnostics with evaluated binding per nucleon and charge radii; experimental uncertainties are retained without inflation.",
        "rearrangement_density_response": "Four radial-density panels compare the full and omission endpoints for the same interaction and nuclei; the radius grid starts at 0.1 fm, without extrapolation to the origin."})
    verification = {"verified_utc": datetime.now(timezone.utc).isoformat(), "fixed_density_cases": len(rows),
        "accepted_omission_cases": len(omissions), "actual_method": "RHFB + self-consistent Gogny D1S",
        "original_baseline_files_unchanged": True, "source_hashes_unchanged": True,
        "maximum_finite_difference_full_field_error_mev": max_error,
        "maximum_baseline_energy_reconstruction_error_mev": max(abs(r["reconstructed_ph_energy_error_mev"]) for r in rows),
        "all_omission_checks_passed": all(d["all_checks_passed"] for d in omissions),
        "figure_files": len(paths), "visual_review": "pending manual inspection of exported images",
        "no_theoretical_uncertainties_invented": True}
    write(destination / "verification.json", verification)
    sources.update({str(Path(__file__).relative_to(ROOT)).replace("\\", "/"): digest(__file__),
        experimental_path.relative_to(ROOT).as_posix(): digest(experimental_path),
        (args.input / "study.json").relative_to(ROOT).as_posix(): digest(args.input / "study.json")})
    paper = ROOT / "references/2608.13902v1.pdf-1f149e91-2c7c-41d1-8115-202109f1a6b4/full.md"
    sources[paper.relative_to(ROOT).as_posix()] = digest(paper)
    import platform
    import matplotlib
    import scipy
    write(destination / "provenance.json", {"sources_sha256": sources, "solver_sources_sha256": study["source_sha256"],
        "software": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__, "matplotlib": matplotlib.__version__},
        "transformations": ["reconstruct fields from saved normal density", "radial quadrature with original weights", "omission-minus-full differences"],
        "figure_audience": "general scientific report and presentation; no journal specification asserted",
        "smoothing": "none", "theory_uncertainty": "not estimated", "field_plot_radius_window_fm": [0, 12]})
    print(json.dumps(verification, indent=2))


if __name__ == "__main__":
    main()
