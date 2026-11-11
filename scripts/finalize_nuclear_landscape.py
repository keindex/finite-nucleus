#!/usr/bin/env python3
"""Build the reproducible Chinese overview after landscape computations finish."""

import argparse
import json
from pathlib import Path

from compare_landscape_refinements import compare
from report_nuclear_landscape import TARGET_Z, summarize, table_csv
from run_nuclear_landscape import SYMBOLS, read, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screen", type=Path, required=True)
    parser.add_argument("--supplement", type=Path, action="append", default=[])
    parser.add_argument("--refinement", type=Path, required=True)
    parser.add_argument("--refinement-supplement", type=Path, action="append", default=[])
    parser.add_argument("--extra-report", type=Path, action="append", default=[])
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    screen_report, refinement_report = output / "screen", output / "shell12"
    rows = summarize(args.screen.resolve(), screen_report, allow_partial=args.allow_partial,
        make_plots=True, supplements=args.supplement, reference_path=args.reference)
    refined = summarize(args.refinement.resolve(), refinement_report, allow_partial=args.allow_partial,
        make_plots=False, supplements=args.refinement_supplement, reference_path=args.reference)
    reports = [screen_report, refinement_report, *args.extra_report]
    labels = ["shell10-k5", "shell12-k5"]
    for report in args.extra_report:
        verification = read(report / "verification.json")
        if not args.allow_partial and verification["pending"]:
            raise ValueError("An extra basis report is still incomplete: " + str(report))
        basis = verification["basis"]
        labels.append(f"N{basis['shells']} k{basis['kappa_max']} b{basis['b_scale']} dr{basis['spacing']}")
    compare(reports, labels, output / "basis_sensitivity")
    screen = read(screen_report / "verification.json")
    finer = read(refinement_report / "verification.json")
    source = read(args.screen / "study.json")
    cross = read(screen_report / "neutron_crossings.json")
    chemical = read(screen_report / "chemical_potential_crossings.json")
    refined_cross = read(refinement_report / "neutron_crossings.json")
    refined_chemical = read(refinement_report / "chemical_potential_crossings.json")
    comparison = read(output / "basis_sensitivity/basis_comparison.json")
    basis_reports = [(label, read(report / "verification.json"))
                     for report, label in zip(reports, labels)]
    extra_boundary_reports = [(label, read(report / "nuclei.json"),
                               read(report / "neutron_crossings.json"),
                               read(report / "chemical_potential_crossings.json"))
                              for report, label in zip(reports[2:], labels[2:])]
    coverage = []
    for z in sorted({r["Z"] for r in rows}):
        chain = [r for r in rows if r["Z"] == z]
        coverage.append(dict(element=SYMBOLS[z], Z=z, role="target" if z in TARGET_Z else "support",
            A_min=min(r["A"] for r in chain), A_max=max(r["A"] for r in chain),
            total=len(chain), accepted=sum(r["accepted"] for r in chain),
            failed=[r["case"] for r in chain if not r["accepted"]]))
    table_csv(output / "coverage.csv", coverage)
    write(output / "coverage.json", coverage)
    drips = []
    for z in TARGET_Z:
        transitions = [r for r in cross if r["fixed_value"] == z]
        localization = [r for r in chemical if r["species"] == "n" and r["fixed_value"] == z]
        chain = sorted([r for r in rows if r["Z"] == z], key=lambda r: r["N"])
        extra_checks = [dict(label=label,
            crossings=[r for r in transitions if r["fixed_value"] == z],
            localization_crossings=[r for r in loc if r["species"] == "n" and r["fixed_value"] == z])
            for label, dataset, transitions, loc in extra_boundary_reports if any(r["Z"] == z for r in dataset)]
        drips.append(dict(element=SYMBOLS[z], crossings=transitions, localization_crossings=localization,
            refinement_crossings=[r for r in refined_cross if r["fixed_value"] == z],
            refinement_localization_crossings=[r for r in refined_chemical if r["species"] == "n" and r["fixed_value"] == z],
            refinement_computed=any(r["Z"] == z for r in refined),
            extra_basis_checks=extra_checks,
            last_scanned=chain[-1]["case"], failed_or_pending=[r["case"] for r in chain if not r["accepted"]],
            scope="spherical finite-basis sign brackets, not a continuum-converged physical drip line"))
    write(output / "boundary_summary.json", drips)
    def f(value, digits=3):
        return f"{value:.{digits}f}" if value is not None else "未知"
    pending = sum(verification["pending"] for _, verification in basis_reports)
    report_state = ("interim" if pending else "completed_scan_with_explicit_failures"
                    if screen["failures"] else "completed_scan")
    lines = ["# PKA1 轻核同位素链扫描", "",
        ("状态：中间结果，仍有计算未完成。" if pending else "状态：本轮扫描与核验已结束；未接受点保留为未知。"), "",
        "本次目标为 He、Be、C、O、Ne、Mg 和 Ca 的常规核素图、双核子滴线及晕核筛查。", "",
        f"主扫描接受 {screen['accepted']}/{screen['total']} 个数值解，未完成 {screen['pending']} 个；12 壳复算接受 {finer['accepted']}/{finer['total']} 个，未完成 {finer['pending']} 个。", "",
        "Si、S、Ar 为质子分离能和质量比较支撑链，Ti 仅用于 Ca 邻近偶偶同量异位素质量比较。", "",
        "| 链 | 用途 | A 范围（步长2） | 接受/扫描 | 未接受 |", "|---|---|---:|---:|---|"]
    for row in coverage:
        lines.append(f"| {row['element']} | {'目标' if row['role'] == 'target' else '支撑'} | {row['A_min']} 至 {row['A_max']} | {row['accepted']}/{row['total']} | {'、'.join(row['failed']) or '无'} |")
    lines += ["", "| 独立设置 | 接受/计算 | 未完成 |", "|---|---:|---:|"]
    for label, verification in basis_reports:
        lines.append(f"| {label} | {verification['accepted']}/{verification['total']} | {verification['pending']} |")
    lines += ["", "终止的可选诊断与未收敛尝试均保留日志，不进入接受的质量表。", "",
        "## 方法与可作出的结论", "",
        "采用主分支归档源码的 PKA1 + 球形 RHFB + Gogny D1S。源文件哈希保存在各 study.json，运行不使用工作区中未提交的物理修改。", "",
        ("本轮主表使用从主分支归档派生的固定海态维数修正源码，全部主表点均由该版本重新计算；PATCH_PROVENANCE.json 记录相对归档的两处源码修改。不同基空间的历史复算单独保留其原始源码哈希，不能跨截断替换主表。"
         if (Path(source["source_root"]) / "PATCH_PROVENANCE.json").exists()
         else "本轮未对归档求解器作源码修正。"), "",
        "粒子空穴场保留密度依赖顶点的导数和重排自能；总能量仍为原泛函，不重复加入 rho*Sigma_R。配对力与强度在数值收敛重试中不变。", "",
        "no_sea=full 为本程序与空 Dirac 海连续相连的完整 Dirac-Nambu 驻定分支。源码明确注明：尚未证明该准粒子求和规则等同于原始 Long RHFB 实现，因此本报告是当前程序的预测，不能直接当作文献 PKA1 结果的复现。", "",
        "E 含微观质心能修正。S2n=E(Z,N-2)-E(Z,N)，S2p=E(Z-2,N)-E(Z,N)。母核与子核须来自同一截断设置。", "",
        "主扫描为10壳、|kappa|<=5、径向网格0.16 fm、积分半径24 fm；复算改变壳数等设置，不能将单次差值当作已知统计误差。", "",
        "本程序没有奇核阻塞、连续谱或形变搜索。以下是有限谐振子基的球形结果，不能确证晕结构，也不是单核子滴线或核素寿命表。", "",
        "## 双中子阈值与局域化诊断", "",
        "| 元素 | 设置 | S2n 正到非正的相邻点 | S2n 前/后 (MeV) | 中子化学势由负到非负 |", "|---|---|---|---:|---|"]
    for row in drips:
        brackets = row["crossings"]
        pair = "; ".join(r["last_positive"] + " / " + r["first_nonpositive"] for r in brackets) or "未包围变号"
        values = "; ".join(f(r["last_positive_separation_mev"]) + " / " + f(r["first_nonpositive_separation_mev"]) for r in brackets) or "未知"
        local = "; ".join(r["last_negative"] + " / " + r["first_nonnegative"] for r in row["localization_crossings"]) or "未包围变号"
        lines.append(f"| {row['element']} | 10壳 | {pair} | {values} | {local} |")
        if row["refinement_computed"]:
            brackets = row["refinement_crossings"]
            pair = "; ".join(r["last_positive"] + " / " + r["first_nonpositive"] for r in brackets) or "本次复算范围内未包围变号"
            values = "; ".join(f(r["last_positive_separation_mev"]) + " / " + f(r["first_nonpositive_separation_mev"]) for r in brackets) or "未知"
            local = "; ".join(r["last_negative"] + " / " + r["first_nonnegative"] for r in row["refinement_localization_crossings"]) or "未包围变号"
            lines.append(f"| {row['element']} | 12壳 | {pair} | {values} | {local} |")
        for check in row["extra_basis_checks"]:
            brackets = check["crossings"]
            pair = "; ".join(r["last_positive"] + " / " + r["first_nonpositive"] for r in brackets) or "本次复算范围内未包围变号"
            values = "; ".join(f(r["last_positive_separation_mev"]) + " / " + f(r["first_nonpositive_separation_mev"]) for r in brackets) or "未知"
            local = "; ".join(r["last_negative"] + " / " + r["first_nonnegative"] for r in check["localization_crossings"]) or "未包围变号"
            lines.append(f"| {row['element']} | {check['label']} | {pair} | {values} | {local} |")
    lines += ["", "化学势非负的解可能是谐振子基离散化的非局域态，即使 S2n 仍为正也不能据此判为束缚核。未收敛点、缺失子核与扫描边界都保留为未知。", "",
        "化学势变号也不是独立、充分的滴线判据。配对接近坍缩时，闭壳隙中的化学势并不唯一；例如10壳 Mg46 的中子配对能约为 -9.2e-6 MeV，最高占据中子正则能级约为 -1.330 MeV，而 lambda_n 为 +0.434 MeV。对此保留束缚性未定的结论，需要结合单粒子阈值、密度渐近与连续谱再检查，不能仅用正化学势宣判物理不束缚。", "",
        "lambda 是未加入变分质心项的自洽约束乘子；S2n 使用后处理的微观质心能。有限粒子数差分、壳效应及质心修正均使 S2n=-2*lambda 不能作为精确替代公式。", "",
        "质子阈值沿固定 N 的同中子素链用 S2p 变号定位；以下只给采样相邻偶偶点间的有限基阈值。", "",
        "| 固定 N | 最后一个 S2p>0 点 | 下一个 S2p≤0 点 | S2p 前/后 (MeV) |", "|---:|---|---|---:|"]
    for row in read(screen_report / "proton_crossings.json"):
        lines.append(f"| {row['fixed_value']} | {row['last_positive']} | {row['first_nonpositive']} | {f(row['last_positive_separation_mev'])} / {f(row['first_nonpositive_separation_mev'])} |")
    lines += ["", "缺少端点的固定 N 链保留为未知，不能据此划出完整质子滴线。", "",
        "## 晕核及边界点", "",
        "| 核素 | 设置 | S2n / MeV | lambda_n / MeV | rn / fm | 外围中子数 |", "|---|---|---:|---:|---:|---:|"]
    selected = ("He6", "He8", "He10", "Be14", "C22", "O24", "O26", "O28", "Ne32", "Ne34", "Ne36", "Ne38", "Ne40", "Mg40", "Mg44", "Mg46", "Mg48", "Ca48", "Ca60", "Ca70", "Ca72", "Ca74", "Ca76", "Ca78", "Ca80")
    for case in selected:
        for row in comparison:
            if row["case"] == case:
                lines.append(f"| {case} | {row['label']} | {f(row['S2n_mev'])} | {f(row['lambda_n_mev'])} | {f(row['rn_fm'])} | {f(row['neutrons_beyond_core_plus_2fm'])} |")
    candidates = [r["case"] for r in rows if r["halo_candidate_screen"]]
    proton_candidates = [r["case"] for r in rows if r["proton_halo_candidate_screen"]]
    lines += ["", "中子晕筛查候选：" + ("、".join(candidates) or "本组阈值下没有") + "。",
        "质子晕筛查候选：" + ("、".join(proton_candidates) or "本组阈值下没有") + "。", "",
        "筛查要求 0<S2n<2 MeV、lambda_n<0、外围中子数>0.1、低l尾部比例>0.5；外围半径为 max(5 fm, 质子 R90+2 fm)。质子采用交换 n/p 后的相应规则。阈值是本次操作性筛查规则，不是晕核的普遍定义。未通过规则不能排除晕核；通过规则也不构成认证。", "",
        "He8 的 S2n 随10壳、12壳及14壳伸展基空间增加而越过人为的2 MeV筛选阈值，其尾部也继续增大。因此候选标签的改变不代表晕结构被物理排除。", "",
        "密度尾部比较见 basis_sensitivity/neutron_density_basis.png。半径为与密度一致的未作位置质心修正的点中子均方根半径。", "",
        "## AME2020 对照", "",
        "使用本地存档的 AME2020 完整表，SHA256 与项目2026-11-01保存的来源记录相符。保留原表不确定度和 # 外推标记，不把外推数值当作测量，也不宣称这是最新数据。", "",
        "| 核素 | S2n 10壳 / MeV | AME2020 / MeV | 评估值不确定度 / MeV |", "|---|---:|---:|---:|"]
    evaluation = read(screen_report / "ame2020_comparison.json")
    for row in evaluation:
        if row["case"] in selected and row["kind"] == "S2n":
            suffix = " (#外推)" if row["extrapolated"] else ""
            lines.append(f"| {row['case']} | {f(row['calculated_mev'])} | {f(row['evaluated_mev'],6)}{suffix} | {f(row['quoted_uncertainty_mev'],6)} |")
    lines += ["", "## 常规稳定带指标", "",
        "同一 A 中，以 E-0.782347 Z MeV 比较原子质量，忽略电子结合能；省略的 A*m_n 项相同。只比较已扫描的偶偶核。", "",
        "图中的星号要求两侧相邻 Z+-2 的偶偶同量异位素均已算出，同时化学势和已知双核子通道没有显示不束缚。完整质量谷数据见 screen/even_isobar_minima.csv。", "",
        "这种偶偶质量最低点不是实验稳定核素表。单beta通道经过的奇奇核尚未计算，alpha衰变及寿命也未计算；不能据此将 C14 等质量谷候选称为稳定核素。", "",
        "| A | 采样偶偶质量谷 | 向较小 Z 的质量增量/MeV | 向较大 Z 的质量增量/MeV |", "|---:|---|---:|---:|"]
    valley = [r for r in read(screen_report / "even_isobar_minima.json")
              if r["both_neighbouring_even_isobars_computed"] and r["localization_and_known_channels_compatible"]]
    for row in valley:
        lines.append(f"| {row['A']} | {row['case']} | {f(row['mass_rise_towards_smaller_Z_mev'])} | {f(row['mass_rise_towards_larger_Z_mev'])} |")
    lines += ["", "## 核验与复现", "",
        "每个接受点检查身份、两类场残差、粒子数、配对能迹、能量分解、正规化、最终 HFB 对易子及密度尾部积分。失败和重试均保留原始记录。", "",
        "角动量缓存只保存密度无关的几何张量；抽样32个普通及导数顶点张量与原实现逐比特一致，缓存不保存耦合、密度、场或收敛结果。", "",
        "入口脚本：scripts/run_nuclear_landscape.py、scripts/run_landscape_followup.py、scripts/finalize_nuclear_landscape.py。", "",
        "主数据：screen/nuclei.csv；基空间比较：basis_sensitivity/basis_comparison.csv；详细核验：screen/verification.json。", "",
        "AME2020: M. Wang et al., Chinese Physics C 45, 030003 (2021)。PKA1: W. H. Long et al., Physical Review C 76, 034314 (2007), arXiv:0706.3497。RHFB: W. H. Long et al., Physical Review C 81, 024308 (2010), arXiv:0812.1103。", "",
        "2026-11-09尝试从 IAEA AMDC 直接获取 rct1.mas20 时返回 HTTP 403，未完成新的在线核对。本轮对照依据项目先前保存并核对哈希的本地存档；来源与访问记录见主扫描目录下 public_source_verification.json。"]
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write(output / "summary.json", dict(report_state=report_state, screen=screen, refinement=finer, boundaries=drips,
        neutron_halo_screen_candidates=candidates, proton_halo_screen_candidates=proton_candidates,
        source_hashes=source["source_sha256"], coverage=coverage,
        basis_reports=[dict(label=label, **verification) for label, verification in basis_reports],
        even_isobar_valley=valley))
    print(json.dumps(dict(report=str(output / "REPORT.md"), total=screen["total"], accepted=screen["accepted"],
                         pending=screen["pending"]), ensure_ascii=False))


if __name__ == "__main__":
    main()
