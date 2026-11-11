#!/usr/bin/env python3
"""Write the accepted PV-scattering table, comparison plot and calculation notes."""

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("RHF-NK1", "RHF-NK1-DELTA", "RHF-NK2", "RHF-NK2-DELTA", "PKO1", "PKO2", "PKO3", "PKA1")


def report(source):
    rows = json.loads((source/"summary.json").read_text(encoding="utf-8"))
    indexed = {(r["model"], r["nucleus"]): r for r in rows}
    models = [m for m in MODELS if any(r["model"] == m for r in rows)]
    nuclei = [n for n in ("Ca48", "Pb208") if any(r["nucleus"] == n for r in rows)]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 12,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "svg.fonttype": "none"}):
        fig, axes = plt.subplots(1, len(nuclei), figsize=(12, 5.7), layout="constrained",
                                 squeeze=False, sharey=True)
        colors = ["#0072B2", "#0072B2", "#D55E00", "#D55E00", "#333333", "#555555", "#777777", "#009E73"]
        markers = ["o", "^", "s", "D", "o", "s", "^", "P"]
        for ax, nucleus in zip(axes[0], nuclei):
            ref = next(r for r in rows if r["nucleus"] == nucleus)
            center, stat, syst = (ref[key] for key in ("experiment_ppb", "experiment_stat_ppb", "experiment_syst_ppb"))
            ax.axvspan(center-stat, center+stat, color="#E4E7EC", zorder=0)
            ax.axvspan(center-syst, center+syst, color="#AFB8C6", zorder=1)
            ax.axvline(center, color="#5B6575", linestyle="--", linewidth=1.2, zorder=2)
            for j, model in enumerate(models):
                if (model, nucleus) not in indexed:
                    continue
                row = indexed[model, nucleus]
                k = MODELS.index(model)
                ax.scatter(row["apv_dwba_ppb"], j, c=colors[k], marker=markers[k], s=72, zorder=3)
            ax.set(yticks=np.arange(len(models)),
                   yticklabels=[m.replace("-DELTA", r"-$\delta$") for m in models],
                   ylim=(len(models)-.5, -.5), xlabel=r"$\langle A_{\rm PV}\rangle$ (ppb)")
            ax.grid(axis="x", alpha=.15)
            ax.set_title((r"$^{48}$Ca / CREX" if nucleus == "Ca48" else r"$^{208}$Pb / PREX-II")
                + f"\n{center:g} $\\pm$ {stat:g} (stat) $\\pm$ {syst:g} (syst) ppb", fontsize=13)
        fig.legend(handles=[Line2D([], [], color="#0072B2", marker="o", linestyle="none", label="RHFB + Coulomb distorted waves"),
                            Patch(facecolor="#E4E7EC", label="Experimental statistical interval"),
                            Patch(facecolor="#AFB8C6", label="Experimental systematic interval")],
                   loc="outside lower center", ncol=3, fontsize=10)
        fig.suptitle("PV asymmetry with official angular acceptance", fontsize=16)
        for extension in ("png", "pdf", "svg"):
            fig.savefig(source/f"apv_comparison.{extension}", dpi=240, facecolor="white")
        plt.close(fig)

    lines = ["# Ca48 与 Pb208 的 A_PV", "",
        "采用已有八套相互作用的球形 RHFB 正常密度，包含完整核结构重排项。电子散射包含库仑畸变、相对论单体张量/自旋轨道电流，以及 CREX 与 PREX-II 官方角接受度的截面加权平均。", "",
        "![A_PV 比较](apv_comparison.png)", "",
        "单位为 ppb，即 1e-9。实验原文：Ca48 为 2668 ±106(stat) ±40(syst)，Pb208 为 PREX-II 的 550 ±16(stat) ±8(syst)。图中两种误差分别显示，未合并。", "",
        "| 相互作用 | Ca48 DWBA (ppb) | Pb208 DWBA (ppb) | Ca48 PWBA 平均 (ppb) | Pb208 PWBA 平均 (ppb) |",
        "|---|---:|---:|---:|---:|"]
    for model in models:
        values = [indexed.get((model, n), {}).get(key) for key in ("apv_dwba_ppb", "apv_pwba_acceptance_ppb") for n in ("Ca48", "Pb208")]
        lines.append("| "+model+" | "+" | ".join("" if v is None else f"{v:.3f}" for v in values)+" |")
    lines += ["", "DWBA 是库仑畸变波且对弱势保留一阶，PWBA 是平面波 Born 近似；后者只作诊断。两个平均量各自使用其截面作为接受度权重。", "",
        "本次尚未从核电流密度中去除整体质心运动，未估计理论或核子形状因子误差；没有核两体电弱电流和核激发色散修正。gamma-Z 运动学修正以实验总弱电荷约束整体归一化近似。各项定义与参数详见 [方法说明](../../docs/PARITY_VIOLATING.md)。不能据这些数值作完整统计排除，也不能将含 delta 的成对重拟合差异归为 delta 单独贡献。", ""]
    check_path = source/"numerical_checks.json"
    if check_path.exists():
        checks = json.loads(check_path.read_text(encoding="utf-8"))
        lines += ["数值稳定性检查同时将核电流网格、傅里叶步长、电子积分步长减半，增加 20 个分波、将匹配半径从 24 改为 22 fm，并将长程库仑分波上限从 4000 增至 6000。PKO1 检查：", ""]
        lines += [f"- {c['nucleus']}：{c['baseline_ppb']:.9f} -> {c['fine_ppb']:.9f} ppb，变化 {c['difference_ppb']:.6g} ppb。" for c in checks]
        lines += ["", "上述变化为散射后处理数值检查，不是核结构或理论误差估计。", ""]
    lines += ["7 项独立散射测试覆盖解析库仑解、Mott 与高斯 Born 极限、弱势有限差分、傅里叶变换、弹性运动学及接受度权重。", "",
        "原始精度见 summary.csv/json；逐角结果见 *_angular.npz；输入和计算源码的 SHA256 见 provenance.json。", "",
        "实验文献：D. Adhikari et al., PRL 129, 042501 (2022), DOI: 10.1103/PhysRevLett.129.042501；D. Adhikari et al., PRL 126, 172502 (2021), DOI: 10.1103/PhysRevLett.126.172502。", ""]
    (source/"REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    svg = (source/"apv_comparison.svg").read_text(encoding="utf-8")
    svg = svg[svg.index("<svg"):].replace("<svg ", '<svg role="img" aria-label="Ca48 与 Pb208 的 A_PV 比较" ', 1)
    html = ('<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<style>html,body{margin:0}svg{display:block;width:100%;height:auto;border-radius:var(--radius,8px)}'
        'p{color:var(--muted-foreground,#68717d);font-size:12px;line-height:1.6;margin:8px 0 0}</style></head><body>'
        + svg +
        '<p>包含库仑畸变、自旋轨道电流及官方接受度折叠。实验统计与系统误差分开显示。核密度尚未去除整体质心运动，未估计理论误差。</p></body></html>')
    (source/"comparison.html").write_text(html, encoding="utf-8")
    print(source/"REPORT.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT/"validation/apv_crex_prex_20261103")
    report(parser.parse_args().source)
