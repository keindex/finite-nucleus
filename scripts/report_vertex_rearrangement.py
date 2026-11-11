#!/usr/bin/env python3
"""Write a compact, traceable report for the PKA1 vertex-gradient comparison."""

import argparse
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def line_chart(series, xlabel, ylabel, *, logarithmic=False, zero=False):
    width, height = 680, 235
    left, right, top, bottom = 68, 18, 20, 42
    pw, ph = width - left - right, height - top - bottom
    points = [p for _, values in series for p in values]
    xmin, xmax = min(p[0] for p in points), max(p[0] for p in points)
    if zero:
        xmin = 0.
    transform = np.log10 if logarithmic else float
    ymin, ymax = min(transform(p[1]) for p in points), max(transform(p[1]) for p in points)
    if zero:
        ymin, ymax = min(0, ymin), max(0, ymax)
    padding = max((ymax - ymin) * .08, 1e-9)
    ymin, ymax = ymin - padding, ymax + padding
    if zero:
        ymin = min(0., min(p[1] for p in points))

    def x(v):
        return left + (v - xmin) / (xmax - xmin) * pw

    def y(v):
        return top + (ymax - transform(v)) / (ymax - ymin) * ph

    out = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{ylabel}">']
    for fraction in np.linspace(0, 1, 5):
        yy = top + fraction * ph
        value = ymax - fraction * (ymax - ymin)
        label = f"{10**value:.1e}" if logarithmic else f"{value:.2f}"
        out += [f'<line x1="{left}" y1="{yy}" x2="{width-right}" y2="{yy}" class="grid"/>',
                f'<text x="{left-9}" y="{yy+4}" text-anchor="end">{label}</text>']
    for value in np.linspace(xmin, xmax, 5 if zero else 6):
        xx = x(value)
        out += [f'<text x="{xx}" y="{height-bottom+22}" text-anchor="middle">{value:.0f}</text>']
    out += [f'<text x="{left}" y="12">{ylabel}</text>',
            f'<text x="{left+pw/2}" y="{height-3}" text-anchor="middle">{xlabel}</text>']
    for index, (name, values) in enumerate(series):
        path = " ".join(f'{"M" if i == 0 else "L"}{x(xx):.3f},{y(yy):.3f}' for i, (xx, yy) in enumerate(values))
        dash = 'stroke-dasharray="6 5"' if index else ""
        out += [f'<path d="{path}" class="series s{index}" {dash}><title>{name}</title></path>']
    out += ['</svg>']
    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    directory = args.directory
    comparison = read(directory / "comparison.json")
    if not comparison["passed"]:
        raise ValueError("Do not generate a success report for a failed comparison")
    explicit = read(directory / "explicit/result.json")
    vertex = read(directory / "vertex_autograd/result.json")
    checks = read(directory / "fixed_density_checks.json")
    identity_path = directory / "source_identity.json"
    commit = read(identity_path)["git_archive_commit"] if identity_path.exists() else "见 provenance.json 的源文件校验值"
    labels = {"energy_no_cm": "未作质心修正的能量 / MeV",
              "energy_cm_microscopic": "微观质心修正 / MeV",
              "energy_with_microscopic_cm": "修正后总能量 / MeV",
              "charge_rms_radius": "电荷均方根半径 / fm",
              "iterations": "迭代次数", "field_residual_mev": "最终场残差 / MeV"}
    rows = ["| 量 | 显式重排公式 | 顶点自动微分 | 新减旧 |", "|---|---:|---:|---:|"]
    for key, label in labels.items():
        fmt = ".0f" if key == "iterations" else ".12g"
        rows.append(f"| {label} | {explicit[key]:{fmt}} | {vertex[key]:{fmt}} | {vertex[key]-explicit[key]:.4e} |")
    potential_error = max(c["maximum_potential_difference_mev"] for c in comparison["same_density_endpoint_checks"].values())
    rearr_error = max(c["maximum_rearrangement_difference_mev"] for c in comparison["same_density_endpoint_checks"].values())
    negative = checks["detached_vertex_negative_control"]
    report = f"""# PKA1 / ¹⁶O: 顶点自动微分与显式重排公式的对照

两条路径使用同一源码快照，提交身份：{commit}。
两次完整自洽计算均从同一 Woods-Saxon 初场开始，未使用重启或复用另一方法的解。
原有工作区改动与生产求解器均未修改。

设置：球形 RHF，无配对，12 壳层，κ 最大值 3，网格间距 0.1 fm，半径 16 fm，
Anderson 混合，混合系数 0.25，场收敛阈值 1e-5 MeV，float64。

## 方法

原方法显式计算密度依赖耦合的导数及直接、交换、接触项的重排场。
新方法在 PyTorch 中重建相同的离散能量泛函，使密度与顶点保持相连，
由对密度矩阵的自动微分直接生成完整单粒子哈密顿量。
新方法不调用原 evaluate，也不调用参数类的 derivatives。
每个 κ 块的导数除以磁简并度 2|κ|，取对称部分，并减去自由动力学矩阵得到势矩阵。

共享部分仅为基底、角动量系数、传播子、接触反项系数和 SCF 迭代器。
因此该对照检验变分与重排实现的一致性，不能独立验证共享的核力几何或物理模型。

包含 σ、ω、ρ 矢量、库仑、π 赝矢量、ρ 张量、ρ 矢量与张量混合及其接触反项。
库仑耦合恒定，其顶点密度导数为零。
总能量始终由同一个能量泛函计算，不再重复添加重排能。

## 完整自洽结果

{chr(10).join(rows)}

密度剖面最大差：{comparison['maximum_density_profile_difference_fm3']:.6e} fm^-3。
密度矩阵最大差：{comparison['maximum_normal_matrix_difference']:.6e}。
在各自最终密度上交叉评估：势矩阵最大差 {potential_error:.6e} MeV，
重排场最大差 {rearr_error:.6e} MeV。

## 独立检验

加入质子轨道旋转，使直接同位旋与张量项不依赖近似 N=Z 对称性。
该状态的全能量有限差分与自动微分的最后一步误差为
{checks['finite_difference'][-1]['error_mev']:.6e} MeV。
完整自洽解的原方法变分检验误差为 {explicit['variational_check']['error_mev']:.6e} MeV，
新方法为 {vertex['variational_check']['error_mev']:.6e} MeV。

反向检验仅在固定的非自洽扰动密度上切断顶点对密度的自动微分连接，保留相同顶点数值。
由此导致的势矩阵最大偏差为 {negative['maximum_missing_field_mev']:.6f} MeV，
能量方向导数偏差为 {negative['derivative_error_vs_connected_mev']:.6f} MeV。
该数值不是省略重排项后重新自洽的结合能差。

## 结论与范围

在本算例、网格与收敛精度下，显式重排公式和直接对顶点微分数值等价。
该结论支持两种算法的一致性，不表示已经完成基空间外推或独立的核力正确性认证。

## 复现

可选诊断依赖：torch 与 threadpoolctl。生产求解器不新增依赖。

```powershell
python scripts/compare_vertex_rearrangement.py --source-root .scratch/main_pka1_clean --output output/pka1_vertex_comparison_new --original-result output/main_PKA1_O16_20261107/result.json
python -m pytest tests/test_vertex_autograd_rearrangement.py -q
python scripts/report_vertex_rearrangement.py output/pka1_vertex_comparison_new
```

机器可读数据见 comparison.json、fixed_density_checks.json、provenance.json，
两条路径分别保存 result.json、history.json、state.npz、normal.npz 与 rearrangement.npz。
provenance.json 保存所用全部 Python 源文件与比较脚本的 SHA256。
本次额外保存 source_snapshot.zip 与 source_identity.json，记录主分支提交及快照校验值。
"""
    (directory / "REPORT.md").write_text(report, encoding="utf-8")
    with np.load(directory / "explicit/rearrangement.npz") as data:
        selected = data["r"] <= 8
        radial = [("显式重排公式", list(zip(data["r"][selected], data["explicit"][selected]))),
                  ("顶点自动微分", list(zip(data["r"][selected], data["vertex_autograd"][selected])))]
    histories = [(name, [(v["iteration"], v["residual_mev"]) for v in read(directory / folder / "history.json")])
                 for name, folder in (("显式重排公式", "explicit"), ("顶点自动微分", "vertex_autograd"))]
    html = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><style>
body{{margin:0;color:var(--foreground);font-family:var(--font-sans);font-size:13px}}
.legend{{display:flex;gap:20px;flex-wrap:wrap;margin:0 0 10px}}.old{{color:var(--chart-1)}}.new{{color:var(--chart-2)}}
svg{{width:100%;height:auto;display:block}}svg text{{fill:var(--muted-foreground);font-size:11px}}
.grid{{stroke:var(--border);stroke-width:.7}}.series{{fill:none;stroke-width:2.3}}.s0{{stroke:var(--chart-1)}}.s1{{stroke:var(--chart-2);stroke-width:1.8}}
.note{{color:var(--muted-foreground);margin:4px 0 14px}}.label{{font-weight:600;margin:10px 0 0}}
</style></head><body><div class="legend"><span class="old">━ 显式重排公式</span><span class="new">┄ 顶点自动微分</span></div>
<div class="label">PKA1 / ¹⁶O：同一最终密度上的重排场</div>
{line_chart(radial, 'r / fm', 'ΣR / MeV', zero=True)}
<p class="note">全网格最大差：{comparison['same_density_endpoint_checks']['explicit']['maximum_rearrangement_difference_mev']:.2e} MeV。两条曲线在图中重合。</p>
<div class="label">从相同初态重新迭代：场残差</div>
{line_chart(histories, '迭代次数', '最大场残差 / MeV（对数刻度）', logarithmic=True)}
<p class="note">两种方法分别迭代，均于第 {vertex['iterations']} 次达到 1e-5 MeV 阈值。</p>
</body></html>"""
    (directory / "comparison.html").write_text(html, encoding="utf-8")
    print(directory / "REPORT.md")


if __name__ == "__main__":
    main()
