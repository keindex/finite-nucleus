#!/usr/bin/env python3
"""Verify RHFB pairing traces and write a compact report from a saved run."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    out = args.directory
    data = json.loads((out / "result.json").read_text(encoding="utf-8"))
    status = json.loads((out / "status.json").read_text(encoding="utf-8"))
    if not status["success"] or not data["converged"]:
        raise AssertionError("The RHFB calculation did not converge")
    settings = data["settings"]
    resolved = json.loads((out / "resolved_config.json").read_text(encoding="utf-8"))
    mass_mev = resolved["resolved_parameters"]["M"]
    if data["field_residual_mev"] >= settings["tolerance"]:
        raise AssertionError("Particle-hole residual exceeds tolerance")
    if data["pairing_residual_mev"] >= settings["pairing_tolerance"]:
        raise AssertionError("Pairing residual exceeds tolerance")
    numbers, pairing, decompositions, gap_checks = {}, {}, [], {}
    with np.load(out / "state.npz", allow_pickle=False) as state:
        kappas = sorted(int(key.split("_")[-1]) for key in state.files if key.startswith("kappa_0_"))
        for t, label, target in ((0, "n", data["nucleus"]["N"]), (1, "p", data["nucleus"]["Z"])):
            numbers[label] = 0.
            pairing[label] = 0.
            for k in kappas:
                degeneracy = 2 * abs(k)
                numbers[label] += degeneracy * float(np.trace(state[f"rho_{t}_{k}"]))
                value = -.5 * degeneracy * float(np.trace(state[f"delta_{t}_{k}"] @ state[f"kappa_{t}_{k}"]))
                pairing[label] += value
                decompositions.append({"species": label, "kappa": k, "degeneracy": degeneracy,
                                       "pairing_energy_mev": value})
            if abs(numbers[label] - target) > settings["number_tolerance"] + 5e-11:
                raise AssertionError(f"Incorrect {label} particle number")
            if abs(numbers[label] - data["particle_numbers"][label]) > 1e-9:
                raise AssertionError(f"Stored {label} density integral disagrees with the matrix trace")
            if abs(pairing[label] - data["pairing_energies"][label]) > 1e-9:
                raise AssertionError(f"Stored {label} pairing energy does not equal the trace")
            numerator = denominator = 0.
            for level in data["canonical_levels"]:
                if level["species"] == label and level["energy_minus_mass_mev"] > -mass_mev:
                    weight = level["degeneracy"] * level["pair_amplitude"]
                    numerator += weight * level["gap_mev"]
                    denominator += weight
            gap = numerator / denominator if abs(denominator) > 1e-10 else 0.
            gap_checks[label] = gap - data["average_pairing_gaps_mev"][label]
            if abs(gap_checks[label]) > 1e-10:
                raise AssertionError(f"Stored {label} gap does not equal the canonical sum")
    total = sum(pairing.values())
    energy_error = data["energy_no_cm"] - (data["energy_particle_hole"] + total)
    if abs(energy_error) > 1e-9:
        raise AssertionError("Total energy is inconsistent with the pairing decomposition")
    verification = {"passed": True, "trace_pairing_energies_mev": pairing,
                    "trace_pairing_total_mev": total,
                    "trace_particle_numbers": numbers,
                    "energy_decomposition_error_mev": energy_error,
                    "gap_reconstruction_errors_mev": gap_checks,
                    "state_sha256": hashlib.sha256((out / "state.npz").read_bytes()).hexdigest(),
                    "report_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    write_json(out / "pairing_verification.json", verification)
    with (out / "pairing_by_kappa.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(decompositions[0]))
        writer.writeheader()
        writer.writerows(decompositions)
    levels = [v for v in data["canonical_levels"] if 1e-4 < v["occupation"] < 1 - 1e-4]
    if levels:
        with (out / "partially_occupied_levels.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(levels[0]))
            writer.writeheader()
            writer.writerows(levels)
    report = f"""# {data['parameter_set']} / ¹²⁰Sn 开壳层配对计算

本次从初场重新求解球形 RHFB，使用干净主分支源码快照。
Z={data['nucleus']['Z']}，N={data['nucleus']['N']}，{settings['shells']} 壳层，
κ 最大值 {settings['kappa_max']}，盒半径 {settings['radius']} fm，径向步长 {settings['spacing']} fm。
配对力：Gogny D1S，强度乘数 {settings['pairing_strength']}，
分量约定 {settings['pairing_components']}，自旋通道 {settings['pairing_spin']}，
no_sea={settings['no_sea']}。中子和质子配对均开启。

## 结果

| 物种 | 配对能 / MeV | 平均配对能隙 / MeV |
|---|---:|---:|
| 中子 | {pairing['n']:.12g} | {data['average_pairing_gaps_mev']['n']:.12g} |
| 质子 | {pairing['p']:.12g} | {data['average_pairing_gaps_mev']['p']:.12g} |
| 合计 | {total:.12g} | 不适用 |

未作质心修正的总能量：{data['energy_no_cm']:.12f} MeV。
微观质心修正：{data['energy_cm_microscopic']:.12f} MeV。
修正后总能量：{data['energy_with_microscopic_cm']:.12f} MeV。

## 定义与核验

采用程序的异常密度符号约定，E_pair(q) = -1/2 Σκ 2|κ| Tr[Δ(q,κ) K(q,κ)]。
这里 K 为异常密度矩阵。已独立读取保存的 Δ 与 K，按此迹公式重建配对能。
还核验了粒子数、平均能隙及 E_total = E_particle_hole + E_pair(n) + E_pair(p)。
配对能是能量泛函中的配对贡献，不等同于分别做有配对和无配对自洽计算得到的总能量差。

迭代 {data['iterations']} 次收敛。
粒子空穴场残差：{data['field_residual_mev']:.6e} MeV；
配对场残差：{data['pairing_residual_mev']:.6e} MeV。
中子数 {numbers['n']:.12f}，质子数 {numbers['p']:.12f}。
迹公式重建及能量分解核验通过，详见 pairing_verification.json。

本次结果适用于记录的球形基空间，尚未做基空间外推。
"""
    (out / "PAIRING_REPORT.md").write_text(report, encoding="utf-8")
    # Signed horizontal bars include zero; tiny proton residuals are labelled explicitly.
    minimum = 1.15 * min(pairing.values())
    left, right = 75., 535.
    scale = (right - left) / -minimum
    bars = []
    for index, (label, key) in enumerate((("中子", "n"), ("质子", "p"))):
        y, value = 28 + index * 50, pairing[key]
        x = right + value * scale
        label_value = f"{value:.6f} MeV" if abs(value) > 1e-6 else f"≈ 0（{value:.2e} MeV）"
        bars.append(f'<text x="12" y="{y+17}">{label}</text><rect x="{x}" y="{y}" width="{right-x}" height="25" fill="var(--chart-{index+1})"/><text x="{right-8}" y="{y-5}" text-anchor="end">{label_value}</text>')
    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><style>
body{{margin:0;color:var(--foreground);font-family:var(--font-sans);font-size:13px}}
svg{{display:block;width:100%;height:auto}}text{{fill:var(--foreground);font-size:12px}}
.note{{color:var(--muted-foreground);margin:5px 0}}.axis{{stroke:var(--border)}}
</style><body><div>PKA1 / ¹²⁰Sn：Gogny D1S 自洽配对能</div><svg viewBox="0 0 640 155" role="img" aria-label="中子和质子配对能">
<line x1="{right}" x2="{right}" y1="15" y2="117" class="axis"/>{''.join(bars)}
<line x1="{left}" x2="{right}" y1="117" y2="117" class="axis"/>
<text x="{left}" y="137">{minimum:.1f}</text><text x="{right}" y="137" text-anchor="middle">0</text><text x="570" y="137">MeV</text></svg>
<p class="note">配对能合计 {total:.6f} MeV；平均中子能隙 {data['average_pairing_gaps_mev']['n']:.6f} MeV。</p></body></html>"""
    (out / "pairing.html").write_text(html, encoding="utf-8")
    print(json.dumps({"pairing_energies": pairing, "total_pairing_mev": total,
                      "average_pairing_gaps_mev": data["average_pairing_gaps_mev"],
                      "iterations": data["iterations"], "verification": verification}, indent=2))


if __name__ == "__main__":
    main()
