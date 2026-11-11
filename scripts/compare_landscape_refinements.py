#!/usr/bin/env python3
"""Compare matched-basis separation energies and density tails across reports."""

import argparse
import json
from pathlib import Path

from report_nuclear_landscape import table_csv
from run_nuclear_landscape import read, write


def compare(reports, labels, output):
    if len(reports) != len(labels):
        raise ValueError("Each report requires a label")
    output.mkdir(parents=True, exist_ok=True)
    datasets = [read(p / "nuclei.json") for p in reports]
    reference = {r["case"]: r for r in datasets[0] if r["accepted"]}
    keys = ("energy_mev", "S2n_mev", "S2p_mev", "lambda_n_mev", "rn_fm",
            "neutrons_beyond_core_plus_2fm", "low_l_fraction_of_neutron_tail", "pairing_n_mev")
    rows = []
    for report, label, dataset in zip(reports, labels, datasets):
        for raw in dataset:
            if not raw["accepted"]:
                continue
            row = dict(case=raw["case"], Z=raw["Z"], N=raw["N"], label=label, report=str(report))
            old = reference.get(raw["case"], {})
            for key in keys:
                row[key] = raw.get(key)
                row["change_" + key] = (raw[key]-old[key]
                    if raw.get(key) is not None and old.get(key) is not None else None)
            rows.append(row)
    write(output / "basis_comparison.json", rows)
    table_csv(output / "basis_comparison.csv", rows)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    selected = ("He6", "He8", "Be14", "C22", "Ne34", "Mg40", "Mg44", "Ca70")
    fig, axes = plt.subplots(2, 4, figsize=(12, 5.6), layout="constrained")
    for ax, case in zip(axes.flat, selected):
        any_curve = False
        for dataset, label in zip(datasets, labels):
            raw = next((r for r in dataset if r["case"] == case and r["accepted"]), None)
            if raw is None:
                continue
            with np.load(Path(raw["directory"]) / "profiles.npz", allow_pickle=False) as profile:
                ax.semilogy(profile["r_fm"], profile["rho_n_fm3"], label=label)
            any_curve = True
        ax.set(title=case, xlabel="r (fm)", ylabel="Neutron density (fm^-3)",
               xlim=(0, 14), ylim=(1e-9, .3))
        ax.grid(alpha=.15)
        if any_curve:
            ax.legend(fontsize=7)
    fig.savefig(output / "neutron_density_basis.png", dpi=180)
    fig.savefig(output / "neutron_density_basis.svg")
    plt.close(fig)
    lines = ["# 基空间复算比较", "",
        "所有分离能均由同一报告内、相同截断设置的母核和子核能量相减。跨基空间单个核的能量不能混合相减。", "",
        "change 列是相对首份报告的差值，仅表征本次有限基空间敏感性，不是外推误差或统计置信区间。", "",
        "半径为未作位置质心修正的点中子密度均方根半径，与所画密度一致。", "",
        "| 核素 | 设置 | S2n / MeV | rn / fm | 外围中子数 |", "|---|---|---:|---:|---:|"]
    for case in selected:
        for row in rows:
            if row["case"] == case:
                s2n = f"{row['S2n_mev']:.6f}" if row["S2n_mev"] is not None else "缺少同设置子核"
                lines.append(f"| {case} | {row['label']} | {s2n} | {row['rn_fm']:.6f} | {row['neutrons_beyond_core_plus_2fm']:.6f} |")
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(dict(accepted_observations=len(rows), reports=len(reports), output=str(output))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, nargs="+", required=True)
    parser.add_argument("--labels", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    compare(args.reports, args.labels, args.output)
