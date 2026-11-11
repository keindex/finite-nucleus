#!/usr/bin/env python3
"""Archive RHFB separation energies, experimental references and honest status."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil

import run_two_nucleon_separation as separation

ROOT = Path(__file__).resolve().parents[1]
read_json, write_json = separation.read_json, separation.write_json
SECTION = "## RHFB 双核子分离能"


def load_references(path=None):
    reference = read_json(path or ROOT / "references/two_nucleon_experiment.json")
    if reference["schema"] != "finite-nucleus-two-nucleon-experiment-v1":
        raise ValueError("Unsupported separation reference schema")
    for nucleus, entry in reference["nuclei"].items():
        parent = separation.campaign.NUCLEI[nucleus]
        record = entry["source_record"]
        if ((entry["Z"], entry["N"]) != (parent["z"], parent["n"])
                or entry["A"] != entry["Z"] + entry["N"]
                or (int(record[1:4]), int(record[8:11])) != (entry["A"], entry["Z"])):
            raise ValueError("Experimental separation nucleus identity mismatch")
        for kind in ("S2n", "S2p"):
            measured = entry[kind]
            if measured["unit"] != "MeV" or measured["extrapolated"]:
                raise ValueError("Wrong unit or extrapolated experimental separation energy")
            if not math.isfinite(measured["value"]) or not math.isfinite(measured["uncertainty"]) or measured["uncertainty"] < 0:
                raise ValueError("Nonfinite value or invalid separation uncertainty")
            start = 12 if kind == "S2n" else 34
            if (record[start:start+12].strip(), record[start+12:start+22].strip()) != (
                    measured["reported_value_kev"], measured["reported_uncertainty_kev"]):
                raise ValueError("Separation reference differs from quoted AME source record")
            if abs(measured["value"] - float(measured["reported_value_kev"]) / 1000) > 1e-12:
                raise ValueError("Separation energy keV/MeV conversion mismatch")
            if abs(measured["uncertainty"] - float(measured["reported_uncertainty_kev"]) / 1000) > 1e-12:
                raise ValueError("Separation uncertainty keV/MeV conversion mismatch")
    return reference


def with_experiment(rows, reference):
    comparisons = []
    for row in rows:
        entry = reference["nuclei"][row["nucleus"]]
        if (entry["Z"], entry["N"]) != (row["Z"], row["N"]):
            raise ValueError("Theory/experiment separation identity mismatch")
        measured = entry[row["observable"]]
        comparisons.append(dict(row, experiment_mev=measured["value"],
                                quoted_experimental_uncertainty_mev=measured["uncertainty"],
                                experiment_source=measured["source"],
                                theory_minus_experiment_mev=(row["separation_mev"] - measured["value"]
                                                             if row["success"] else None)))
    return comparisons


def endpoint_notes(study, checks):
    """Expose positive chemical potentials without inferring particle thresholds."""
    notes = []
    cases = [record["case"] for record in study["parents"]] + study["cases"]
    for case in cases:
        if not checks.get(case["case"], {}).get("all_passed", False):
            continue
        path = Path(case["run_directory"]) / "result.json"
        data = read_json(path)
        for species, value in data["chemical_potentials_mev"].items():
            if value > 0:
                notes.append(dict(case=case["case"], species=species,
                    chemical_potential_mev=value, pairing_energy_mev=data["pairing_energies"][species],
                    signed_average_pairing_gap_mev=data["average_pairing_gaps_mev"][species],
                    raw_mode=data["mode"], raw_result_sha256=separation.digest(path),
                    interpretation="A positive chemical potential is retained as a diagnostic, not a separation-energy or drip-line inference. In a pairing-collapsed closed shell, the number constraint may leave the chemical potential nonunique."))
    return notes


def report_lines(study, rows, reference, *, chinese):
    accepted = sum(row["success"] for row in rows)
    parents = study["parent_nuclei"]
    models = study["models"]
    if chinese:
        lines = ["# 球形 RHFB 双核子分离能", "",
                 f"已验收 {accepted}/{len(rows)} 个分离能；每个量都要求对应母核与邻核的 RHFB 解通过检查。", "",
                 "全部相互作用均使用球形相对论 Hartree-Fock-Bogoliubov（RHFB）求解和自洽 Gogny D1S 配对。RHF-NK1 等是相互作用名称，不表示本次采用无配对的 RHF；这里也不是 RHB 或 HF+BCS 计算。配对在闭壳层自然塌缩时仍保留 RHFB 方法标识。", "",
                 "## 定义及数值口径", "",
                 "以正值总结合能 B = -E_with_microscopic_cm 定义，所有能量单位均为 MeV：", "",
                 "- S2n(Z,N) = B(Z,N) - B(Z,N-2)。",
                 "- S2p(Z,N) = B(Z,N) - B(Z-2,N)。",
                 "- 使用含微观质心修正的总结合能，不使用 B/A 的差、-2λ 或平均配对隙近似。",
                 "- 邻核继承对应母核的壳层数、kappa_max、径向网格、盒半径、收敛容限及配对参数；沿用原程序质量数依赖的振子基处方。",
                 "- 原始输出 mode 必须为 rhfb，并检查 ph/pp 收敛、粒子数、密度积分、能量分解、正规基归一性和适用的 HFB 诊断。",
                 f"- 复用 {len(study['parents'])} 个母核解并核对输入和结果哈希，新增 {len(study['cases'])} 个邻核算例。每个分离能只在两端都验收后公布；缺失或失败值不填零。",
                 "- 这是球形自洽解之间的能量差，尚无形变搜索、基空间外推或全局基态认证。含 δ 与无 δ 的差异仍是整套参数重拟合差异。", "",
                 "## 邻核对应关系", "", "| 母核 | S2n 所需邻核 | S2p 所需邻核 |", "|---|---|---|"]
    else:
        lines = ["# Spherical RHFB two-nucleon separation energies", "",
                 f"Accepted: {accepted}/{len(rows)} separation energies. Each requires accepted parent and daughter RHFB solutions.", "",
                 "Every interaction is solved in spherical relativistic Hartree-Fock-Bogoliubov (RHFB) with self-consistent Gogny D1S pairing. RHF-NK1 and similar labels name interactions, not an unpaired RHF solver. These results are not RHB or HF+BCS. Natural pairing collapse does not change the RHFB method label.", "",
                 "## Definitions and numerical conventions", "",
                 "Use positive total binding B = -E_with_microscopic_cm, in MeV:", "",
                 "- S2n(Z,N) = B(Z,N) - B(Z,N-2).",
                 "- S2p(Z,N) = B(Z,N) - B(Z-2,N).",
                 "- Use total binding including microscopic CM correction, not differences of B/A, -2 lambda or average pairing gaps.",
                 "- Each daughter inherits its parent's shells, kappa_max, radial mesh, box radius, convergence and pairing settings; the original mass-dependent oscillator prescription is retained.",
                 "- Actual output mode must be rhfb. Acceptance checks include ph/pp stationarity, particle numbers, density integrals, energy decomposition, canonical normalization and applicable HFB diagnostics.",
                 f"- Reuse and hash-check {len(study['parents'])} original parent solutions; independently calculate {len(study['cases'])} daughters. Publish a separation only when both endpoints pass, never substituting zero for missing or failed results.",
                 "- These are differences between spherical self-consistent solutions, without deformation search, basis extrapolation or global-ground-state certification. Delta/no-delta differences still compare complete refits.", "",
                 "## Daughter identities", "", "| Parent | Daughter for S2n | Daughter for S2p |", "|---|---|---|"]
    for nucleus in parents:
        links = separation.DAUGHTERS[nucleus]
        lines.append(f"| {nucleus} | {links['S2n'][0]} | {links['S2p'][0]} |")
    retries = study.get("numerical_retries", [])
    if retries:
        lines += ["", "## 数值重启记录" if chinese else "## Numerical restart record", ""]
        for retry in retries:
            if not retry["unchanged_physics_basis_pairing_and_tolerances"]:
                raise ValueError("A numerical retry must preserve physics and acceptance thresholds")
            selected = retry.get("selected_for_publication", False)
            if selected and not retry.get("acceptance_checks_all_passed", False):
                raise ValueError("A selected retry requires independent RHFB acceptance")
            case = retry["original_case"]["case"]
            if retry.get("run_directory"):
                case += "/" + Path(retry["run_directory"]).parent.name
            options = retry["numerical_differences"]["anderson"]["after"]
            settings = json.dumps(options, ensure_ascii=False, sort_keys=True)
            if chinese:
                lines += [f"- `{case}`：从第 {retry['checkpoint_iteration']} 步检查点重启，Anderson 数值设置为 `{settings}`。本表{'采用该重启的验收解' if selected else '未采用该次重启结果'}。"]
            else:
                lines += [f"- `{case}`: restart from checkpoint iteration {retry['checkpoint_iteration']}, with Anderson settings `{settings}`. This retry {'is' if selected else 'is not'} selected for the published table."]
            if retry.get("checkpoint_source_attempt"):
                lines += [(f"  检查点来源：`{retry['checkpoint_source_attempt']}`；步数属于该次尝试的局部计数。" if chinese else
                           f"  Checkpoint source: `{retry['checkpoint_source_attempt']}`; its iteration count is local to that attempt.")]
            if retry.get("status", "").startswith("interrupted"):
                lines += [("  该次数值核验已停止，原始过程完整保留。" if chinese else
                           "  This numerical check was stopped and its complete original history is retained.")]
        if chinese:
            lines += ["", "重启只改变迭代路径，不改变相互作用、基空间、配对强度或收敛阈值。原始输入、原始尝试、检查点哈希和逐项设置差异均保留在 [重启记录](numerical_retries.json)；采用的解仍须通过与其他算例相同的独立 RHFB 检查。"]
        else:
            lines += ["", "Restarts change the iteration path only, preserving the interaction, basis, pairing strength and acceptance thresholds. Original inputs and attempts, checkpoint hashes and setting differences are retained in numerical_retries.json. A selected solution must pass the same independent RHFB checks as every other endpoint."]
    if study.get("chemical_potential_notes"):
        lines += ["", "## 化学势的解释边界" if chinese else "## Chemical-potential interpretation", "",
                  "| Case | Species | Chemical potential (MeV) | Pairing energy (MeV) |", "|---|---|---:|---:|"]
        for note in study["chemical_potential_notes"]:
            lines.append(f"| {note['case']} | {note['species']} | {note['chemical_potential_mev']:+.6f} | {note['pairing_energy_mev']:.6e} |")
        if chinese:
            lines += ["", "这些解通过的是数值 RHFB 验收。配对塌缩时，固定粒子数可能允许化学势在占据不变的区间内非唯一；正化学势本身不等于负分离能，也不能单独据此判定滴线或束缚性。此处仍只报告球形自洽解的总能量差，未做单粒子发射阈值、连续谱边界及基空间外推检验。[原始诊断及结果哈希](endpoint_notes.json)。"]
        else:
            lines += ["", "These solutions pass numerical RHFB acceptance. With collapsed pairing, fixed particle number may leave the chemical potential nonunique over an interval with unchanged occupations. A positive chemical potential alone is neither a negative separation energy nor a drip-line/bound-state determination. Only spherical self-consistent total-energy differences are reported; particle-emission thresholds, continuum boundaries and basis extrapolation have not been established. Raw diagnostics and result hashes are in endpoint_notes.json."]
    title = "## 实验评估基准" if chinese else "## Evaluated experimental references"
    lines += ["", title, "", "| Nucleus | S2n (MeV) | S2p (MeV) |", "|---|---:|---:|"]
    for nucleus in parents:
        entry = reference["nuclei"][nucleus]
        cells = [f"{entry[kind]['value']:.7f} ± {entry[kind]['uncertainty']:.7f}" for kind in ("S2n", "S2p")]
        lines.append(f"| {nucleus} | {' | '.join(cells)} |")
    source = reference["source"]
    if chinese:
        lines += ["", "实验基准直接采用 AME2020 的 rct1.mas20 中 S(2n)、S(2p) 及其评估误差，由 keV 精确换算为 MeV。它们是质量评估导出的量，不是直接量热测量。未将两端质量或结合能误差假定独立后重新传播，未自行指定覆盖概率或理论误差。", "",
                  f"来源：[{source['citation']}]({source['url']})。原始下载 SHA256：`{source['download_sha256']}`。所有选定值均无外推标记 #。", "",
                  "## RHFB 结果与实验偏差", "", "偏差统一为理论值减实验基准。未完成/未验收的量以状态标识，不是零。", "",
                  "| 相互作用 | 母核 | S2n | S2n 偏差 | S2p | S2p 偏差 |", "|---|---|---:|---:|---:|---:|"]
    else:
        lines += ["", "Use the directly tabulated AME2020 rct1.mas20 S(2n)/S(2p) and their evaluated uncertainties, converted from keV by exactly 1000. These are mass-evaluation-derived quantities, not direct calorimetric measurements. No independent-endpoint error propagation, new coverage probabilities or theoretical uncertainties are assigned.", "",
                  f"Source: [{source['citation']}]({source['url']}). Download SHA256: `{source['download_sha256']}`. No selected value carries extrapolation marker #.", "",
                  "## RHFB predictions and experimental residuals", "", "Residual = theory minus experiment. Missing or unaccepted values are status labels, never zero.", "",
                  "| Interaction | Parent | S2n | S2n residual | S2p | S2p residual |", "|---|---|---:|---:|---:|---:|"]
    index = {(r["model"], r["nucleus"], r["observable"]): r for r in rows}
    missing = "未完成/未验收" if chinese else "Pending/unaccepted"
    for nucleus in parents:
        for model in models:
            cells = []
            for kind in ("S2n", "S2p"):
                row = index[(model, nucleus, kind)]
                cells.extend([f"{row['separation_mev']:.6f}", f"{row['theory_minus_experiment_mev']:+.6f}"] if row["success"] else [missing, missing])
            lines.append(f"| {model} | {nucleus} | {' | '.join(cells)} |")
    if chinese:
        lines += ["", "## 数据与复算", "",
                  "- [完整分离能与偏差 CSV](separation_energies.csv) / [JSON](separation_energies.json)，含两端总结合能。",
                  "- [逐例验收](checks.json)、[邻核汇总](daughter_summary.json)、[完整输入及来源](study.json)。",
                  "- [实验值与误差来源快照](experimental_references.json)。",
                  "- [S2n 图](s2n.png) / [S2p 图](s2p.png)。图中理论连线仅引导视线，实验点不连线；误差棒为 AME 原文误差。", "",
                  "本报告不把分离能当作单粒子能级、配对隙或双核子壳隙。由这些分离能继续构造壳隙，需要额外计算 N+2 或 Z+2 邻核。未量化理论误差，不给出显著性或 χ² 排名。单位、误差处理的流程参考沿用主报告列出的 Scientific Agent Skills，核实验数据仅来源于 AME2020。", ""]
    else:
        lines += ["", "## Artifacts", "",
                  "- separation_energies.csv/json include both endpoint total bindings and signed experimental residuals.",
                  "- checks.json, daughter_summary.json, study.json, inputs/ and experimental_references.json preserve acceptance, inputs and provenance.",
                  "- s2n.png and s2p.png show the RHFB predictions and AME uncertainties; theory lines only guide the eye, experimental points are not joined.", "",
                  "Separation energies are not single-particle levels, pairing gaps or two-nucleon shell gaps. Constructing shell gaps requires additional N+2 or Z+2 calculations. No significance or chi-square ranking is assigned without quantified theory errors.", ""]
    return lines


def plot(output, study, rows, reference):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    styles = {
        "RHF-NK1": ("#332288", "--", "o", False),
        "RHF-NK1-DELTA": ("#332288", "-", "o", True),
        "RHF-NK2": ("#882255", "--", "s", False),
        "RHF-NK2-DELTA": ("#882255", "-", "s", True),
        "PKO1": ("#117733", ":", "^", True), "PKO2": ("#AA4499", ":", "D", True),
        "PKO3": ("#999933", ":", "v", True), "PKA1": ("#222222", "-.", "X", True),
    }
    index = {(r["model"], r["nucleus"], r["observable"]): r for r in rows}
    nuclei = study["parent_nuclei"]
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10}):
        for kind, particle in (("S2n", "neutron"), ("S2p", "proton")):
            fig, axis = plt.subplots(figsize=(10, 5.5), facecolor="white")
            for model in study["models"]:
                values = [index[(model, name, kind)]["separation_mev"]
                          if index[(model, name, kind)]["success"] else float("nan") for name in nuclei]
                color, linestyle, marker, filled = styles[model]
                axis.plot(range(len(nuclei)), values, color=color, linestyle=linestyle, marker=marker,
                          markersize=6.5, linewidth=1.7, markerfacecolor=color if filled else "white",
                          markeredgecolor=color, markeredgewidth=1.2, label=model, zorder=3)
            measured = [reference["nuclei"][name][kind] for name in nuclei]
            axis.errorbar(range(len(nuclei)), [v["value"] for v in measured],
                          yerr=[v["uncertainty"] for v in measured], fmt="*", linestyle="none",
                          color="black", markersize=11, capsize=4, linewidth=1.5,
                          label="AME2020", zorder=6)
            axis.set_xticks(range(len(nuclei)), nuclei)
            axis.set_xlabel("Parent nucleus")
            axis.set_ylabel(f"Two-{particle} separation energy {kind} (MeV)")
            axis.set_title("Spherical RHFB total-binding-energy differences\nSelf-consistent Gogny D1S pairing", fontsize=12)
            axis.set_axisbelow(True)
            axis.grid(axis="y", color="#D5D5D5", linewidth=.7)
            axis.spines[["top", "right"]].set_visible(False)
            axis.legend(title="Interaction / reference", fontsize=8, title_fontsize=9,
                        loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
            accepted = sum(r["success"] and r["observable"] == kind for r in rows)
            fig.text(.08, .015, f"Accepted {kind}: {accepted}/{len(study['models']) * len(nuclei)}. Theory lines guide the eye; unavailable values leave gaps.\n"
                     "AME error bars as published, often smaller than markers. No deformation search or basis extrapolation.",
                     fontsize=8, color="#444444")
            fig.tight_layout(rect=(0, .08, 1, 1))
            fig.savefig(output / (kind.lower() + ".png"), dpi=180, facecolor="white")
            plt.close(fig)


def update_main_reports(study, rows, reference):
    """Replace only this generated appendix, preserving the original reports."""
    begin, end = "<!-- RHFB_TWO_NUCLEON_BEGIN -->", "<!-- RHFB_TWO_NUCLEON_END -->"
    directory = ROOT / "validation/li2026_finite"
    accepted = sum(row["success"] for row in rows)
    for filename, chinese in (("README.md", True), ("REPORT.md", False)):
        path = directory / filename
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        if begin in text:
            if end not in text:
                raise ValueError("Incomplete generated separation appendix in " + filename)
            prefix, tail = text.split(begin, 1)
            _, suffix = tail.split(end, 1)
        else:
            prefix, suffix = text.rstrip() + "\n\n", "\n"
        if chinese:
            lines = [begin, SECTION, "",
                     f"当前验收 {accepted}/{len(rows)} 个分离能。所有母核和邻核均采用球形 RHFB 与自洽 Gogny D1S 配对；RHF-NK 等仅为相互作用名称。", "",
                     "S2n(Z,N)=B(Z,N)-B(Z,N-2)，S2p(Z,N)=B(Z,N)-B(Z-2,N)，其中 B=-E_with_microscopic_cm 为总结合能。每个分离能要求两端均通过 RHFB 检查，不使用 B/A 差值或化学势近似。", "",
                     "实验值及误差直接取自 AME2020 的 rct1.mas20 分离能表，不假设相邻质量误差独立。当前仍是球形解的差值，未做形变搜索、基空间外推或全局基态认证。", "",
                     "[完整 RHFB 分离能报告](../li2026_separation/README.md)、[CSV](../li2026_separation/separation_energies.csv)、[逐例验收](../li2026_separation/checks.json)。", ""]
        else:
            lines = [begin, "## RHFB two-nucleon separation energies", "",
                     f"Accepted: {accepted}/{len(rows)} separation energies. All parents and daughters use spherical RHFB and self-consistent Gogny D1S pairing; RHF-NK labels are interaction names.", "",
                     "S2n(Z,N)=B(Z,N)-B(Z,N-2); S2p(Z,N)=B(Z,N)-B(Z-2,N), with total binding B=-E_with_microscopic_cm. Both endpoints must pass RHFB checks. Neither B/A differences nor chemical-potential approximations are used.", "",
                     "Experimental values and errors are directly tabulated AME2020 rct1.mas20 linear combinations, without independent-endpoint error propagation. These are spherical solution differences, without deformation search, basis extrapolation or global-ground-state certification.", "",
                     "[Full RHFB separation report](../li2026_separation/REPORT.md), [CSV](../li2026_separation/separation_energies.csv), [case checks](../li2026_separation/checks.json).", ""]
        if study.get("numerical_retries"):
            lines += [("个别算例的检查点重启、数值加速器变化及验收记录见完整报告；物理参数和收敛阈值保持不变。" if chinese else
                       "Checkpoint restarts, numerical accelerator changes and acceptance are documented in the full report; physical parameters and convergence thresholds are unchanged."), ""]
        if study.get("chemical_potential_notes"):
            lines += [("个别邻核出现正化学势并伴随配对塌缩，诊断值和解释边界列于完整报告；未以化学势符号作滴线或束缚性结论。" if chinese else
                       "Positive chemical potentials with pairing collapse occur for an endpoint; the full report retains diagnostics and interpretation limits, without inferring a drip line or binding solely from their sign."), ""]
        generated = report_lines(study, rows, reference, chinese=chinese)
        start = generated.index("## RHFB 结果与实验偏差" if chinese else "## RHFB predictions and experimental residuals")
        stop = next(i for i in range(start + 1, len(generated)) if generated[i].startswith("## "))
        lines += generated[start + 1:stop] + [end]
        path.write_text(prefix + "\n".join(lines) + suffix, encoding="utf-8")


def archive(source, output, *, make_plots=True):
    source, output = Path(source).resolve(), Path(output).resolve()
    rows = separation.summarize_study(source)
    study = read_json(source / "study.json")
    study["chemical_potential_notes"] = endpoint_notes(study, read_json(source / "checks.json"))
    reference = load_references()
    rows = with_experiment(rows, reference)
    output.mkdir(parents=True, exist_ok=True)
    for name in ("study.json", "models.json", "checks.json", "daughter_summary.json", "batch_status.json"):
        shutil.copy2(source / name, output / name)
    (output / "inputs").mkdir(exist_ok=True)
    for path in (source / "inputs").glob("*.json"):
        shutil.copy2(path, output / "inputs" / path.name)
    write_json(output / "separation_energies.json", rows)
    write_json(output / "experimental_references.json", reference)
    write_json(output / "endpoint_notes.json", study["chemical_potential_notes"])
    if study.get("numerical_retries"):
        write_json(output / "numerical_retries.json", study["numerical_retries"])
    with (output / "separation_energies.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for name, chinese in (("README.md", True), ("REPORT.md", False)):
        (output / name).write_text("\n".join(report_lines(study, rows, reference, chinese=chinese)), encoding="utf-8")
    if make_plots:
        plot(output, study, rows, reference)
    update_main_reports(study, rows, reference)
    hashes = {p.relative_to(output).as_posix(): separation.digest(p) for p in sorted(output.rglob("*"))
              if p.is_file() and p.name != "artifact_hashes.json"}
    write_json(output / "artifact_hashes.json", hashes)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "output/li2026_two_nucleon_20261101")
    parser.add_argument("--output", type=Path, default=ROOT / "validation/li2026_separation")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args(argv)
    rows = archive(args.source, args.output, make_plots=not args.no_plot)
    print(json.dumps(dict(accepted=sum(r["success"] for r in rows), total=len(rows)), indent=2))


if __name__ == "__main__":
    main()
