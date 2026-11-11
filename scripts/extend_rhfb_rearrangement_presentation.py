#!/usr/bin/env python3
"""Append verified rearrangement results to a copy of the existing RHFB deck."""

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.enum.shapes import PP_PLACEHOLDER
from pptx.util import Inches, Pt

from run_rearrangement_diagnostic import MODELS, NUCLEI, OMISSION_MODEL, digest, read, write
from report_rearrangement_diagnostic import COLORS, SHORT, STYLES, TITLES

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "validation/rhfb_rearrangement"
STUDY = ROOT / "output/rhfb_rearrangement_20261102"
OUT = ROOT / "presentations/rhfb_rearrangement"
SOURCE = ROOT / "presentations/rhfb_delta/RHFB_delta_finite_nuclei_20261102.pptx"
FONT = "Microsoft YaHei"
DARK = "18263D"
MUTED = "526177"
ACCENT = "6541A4"


def assets(data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder = OUT / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    style = {"font.family": "DejaVu Sans", "font.size": 15, "axes.titlesize": 18,
        "axes.labelsize": 16, "legend.fontsize": 13, "axes.spines.top": False,
        "axes.spines.right": False, "pdf.fonttype": 42, "svg.fonttype": "none"}

    def save(fig, name):
        for suffix in ("png", "pdf", "svg"):
            fig.savefig(folder / f"{name}.{suffix}", dpi=300, facecolor="white")
        plt.close(fig)

    with plt.rc_context(style):
        for name, nuclei in (("fields_light", NUCLEI[:2]), ("fields_heavy", NUCLEI[2:])):
            fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), layout="constrained", sharey=True)
            for ax, nucleus in zip(axes, nuclei):
                for i, model in enumerate(("RHF-NK1-DELTA", "RHF-NK2-DELTA", "PKA1", "PKO1")):
                    with np.load(STUDY / "cases" / f"{model}_{nucleus}" / "fixed_density_fields.npz") as row:
                        ax.plot(row["r_fm"], row["sigma_r_mev"], color=COLORS[i], linestyle=STYLES[i], linewidth=2.6, label=SHORT[model])
                ax.axhline(0, color="#777777", linewidth=.7)
                ax.set(title=TITLES[nucleus], xlim=(0, 12), xlabel="Radius r (fm)", ylabel=r"$\Sigma_R$ (MeV)")
                ax.grid(axis="y", alpha=.15)
            handles, labels = axes[0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="outside lower center", ncol=4)
            save(fig, name)

        omissions = data["selfconsistent_omissions"]
        fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7), layout="constrained")
        for ax, key, label in zip(axes, ("binding_mev", "charge_radius_fm"), ("Change in total binding (MeV)", "Change in charge radius (fm)")):
            values = np.array([r["difference_without_minus_full"][key] for r in omissions])
            span = max(np.ptp(np.r_[0, values]), 1e-8)
            ax.barh(np.arange(4), values, color=COLORS[0], height=.6)
            ax.axvline(0, color="black", linewidth=.7)
            ax.set(yticks=np.arange(4), yticklabels=[TITLES[n] for n in NUCLEI], xlabel=label)
            ax.invert_yaxis()
            ax.set_xlim(min(0, values.min())-.3*span, max(0, values.max())+.08*span)
            for i, v in enumerate(values):
                ax.text(v-.02*span if v < 0 else v+.02*span, i, f"{v:+.4g}", ha="right" if v < 0 else "left", va="center", fontsize=15)
        save(fig, "omission_changes")

        experiment = read(ROOT / "references/finite_nucleus_experiment.json")
        fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), layout="constrained")
        x = np.arange(4)
        for ax, key, label in zip(axes, ("binding_per_nucleon_mev", "charge_radius_fm"), ("B/A (MeV)", "Charge rms radius (fm)")):
            ax.plot(x-.12, [d["full"][key] for d in omissions], "o", color=COLORS[0], ms=9, label="Full RHFB")
            ax.plot(x+.12, [d["without_rearrangement"][key] for d in omissions], "^", color=COLORS[1], ms=9, label="Omission diagnostic")
            refs = [experiment["nuclei"][n][key] for n in NUCLEI]
            ax.errorbar(x, [r["value"] for r in refs], yerr=[r["uncertainty"] for r in refs], fmt="D", color="black", ms=6, capsize=3, label="Evaluated experiment")
            ax.set(xticks=x, xticklabels=[TITLES[n] for n in NUCLEI], ylabel=label)
            ax.grid(axis="y", alpha=.15)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncol=3)
        save(fig, "experiment_comparison")


def text(slide, value, x, y, w, h, size=20, color=DARK, bold=False):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.margin_left = frame.margin_right = Inches(.02)
    frame.margin_top = frame.margin_bottom = 0
    for i, line in enumerate(value.split("\n")):
        paragraph = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        paragraph.space_after = Pt(9)
        run = paragraph.add_run()
        run.text = line
        run.font.name = FONT
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = RGBColor.from_string(color)
    return box


def new_slide(deck, title, source, note):
    layout = min(deck.slide_layouts, key=lambda item: len(item.placeholders))
    slide = deck.slides.add_slide(layout)
    for placeholder in list(slide.placeholders):
        element = placeholder._element
        element.getparent().remove(element)
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = RGBColor(255, 255, 255)
    text(slide, "补充研究：密度依赖重排项", .55, .30, 11, .25, 12, ACCENT)
    text(slide, title, .55, .77, 12.2, .62, 30, bold=True)
    text(slide, source, .58, 7.10, 11.9, .2, 10, MUTED)
    text(slide, f"{len(deck.slides):02d}", 12.5, 7.08, .35, .23, 10, MUTED)
    notes = slide.notes_slide
    if notes.notes_text_frame is None:
        body = next(p for p in deck.slides[0].notes_slide.placeholders
            if p.placeholder_format.type == PP_PLACEHOLDER.BODY)
        notes.shapes.clone_placeholder(body)
    notes.notes_text_frame.text = note
    return slide


def table(slide, values, widths, y, height, size=18):
    shape = slide.shapes.add_table(len(values), len(values[0]), Inches(.7), Inches(y), Inches(sum(widths)), Inches(height))
    native = shape.table
    for col, width in zip(native.columns, widths):
        col.width = Inches(width)
    for i, row in enumerate(values):
        for j, value in enumerate(row):
            cell = native.cell(i, j)
            cell.text = str(value)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = cell.margin_right = Inches(.12)
            cell.fill.solid()
            cell.fill.fore_color.rgb = RGBColor.from_string(DARK if i == 0 else ("F0F3F8" if i % 2 else "FFFFFF"))
            for paragraph in cell.text_frame.paragraphs:
                paragraph.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.RIGHT
                for run in paragraph.runs:
                    run.font.name = FONT
                    run.font.size = Pt(size)
                    run.font.bold = i == 0
                    run.font.color.rgb = RGBColor.from_string("FFFFFF" if i == 0 else DARK)
    return shape


def figure(slide, name):
    path = OUT / "figures" / f"{name}.png"
    with Image.open(path) as img:
        w, h = img.size
    scale = min(12.2/w, 4.8/h)
    picture = slide.shapes.add_picture(str(path), Inches(.55+(12.2-w*scale)/2), Inches(1.65+(4.8-h*scale)/2),
        width=Inches(w*scale), height=Inches(h*scale))
    description = f"Verified RHFB rearrangement results, {name}; full data and explanations in validation/rhfb_rearrangement."
    picture._element.nvPicPr.cNvPr.set("descr", description)


def snapshot(deck):
    return [{"shapes": [(int(s.shape_type), s.text if s.has_text_frame else "",
        [[c.text for c in r.cells] for r in s.table.rows] if s.has_table else None,
        hashlib.sha256(s.image.blob).hexdigest() if s.shape_type == 13 else None) for s in slide.shapes],
        "notes": slide.notes_slide.notes_text_frame.text.strip()} for slide in deck.slides]


def main():
    assert read(REPORT / "verification.json")["all_omission_checks_passed"]
    data = read(REPORT / "summary.json")
    OUT.mkdir(parents=True, exist_ok=True)
    source_hash = digest(SOURCE)
    deck = Presentation(SOURCE)
    before = snapshot(deck)
    assets(data)
    rows = [r for r in data["fixed_density"] if r["model"] == OMISSION_MODEL]
    omissions = data["selfconsistent_omissions"]
    footer = "本项目球形 RHFB + Gogny D1S；RHF-NK1-DELTA 删项组是非变分敏感性诊断，2026-11-02"
    slide = new_slide(deck, "重排项重要：场与自洽可观测量都有响应", footer,
        "主表来自 fixed_density_summary.csv 与 selfconsistent_changes.csv。平均重排场定义为 rho_B 加权的空间平均。所有差值均为省略减完整，不能把平均场或矩阵迹当作结合能修正。四个原核仍使用球形 RHFB；RHF 是相互作用名称的一部分。")
    values = [["原子核", "〈ΣR〉/ MeV", "ΔB / MeV", "Δrch / fm"]]
    for r, d in zip(rows, omissions):
        change = d["difference_without_minus_full"]
        values.append([r["nucleus"], f"{r['sigma_r_density_weighted_mean_mev']:.3f}", f"{change['binding_mev']:+.3f}", f"{change['charge_radius_fm']:+.4f}"])
    table(slide, values, [2.0, 3.2, 3.2, 3.2], 1.85, 3.3, 21)
    text(slide, "Δ = 省略重排场后重新自洽的结果 − 完整结果", .75, 5.5, 11.8, .45, 23, ACCENT, True)
    text(slide, "〈ΣR〉是单粒子场尺度，不能直接加到或减去总结合能。", .75, 6.15, 11.8, .45, 21)

    slide = new_slide(deck, "重排场来自耦合的密度导数", "Long et al., PRC 81, 024308 (2010)；Li et al., arXiv:2608.13902v1；本项目实现与数值导数检验",
        "正规场是粒子空穴能量对正规密度的泛函导数。密度依赖顶角的链式法则产生局域时间分量矢量重排场，Fock 中两个顶角均需处理。论文的常数 delta 顶角导数为零，但 sigma、omega、rho、pi 和张量通道仍产生总重排场。这里没有新增独立能量分项。")
    text(slide, "h完整 = δEph / δρ = T + ΣHartree + ΣFock + ΣR", .8, 1.9, 11.8, .7, 27, bold=True)
    text(slide, "gφ = gφ(ρB)   →   δEph 中必须包含 ∂gφ/∂ρB", .8, 2.9, 11.8, .6, 25, ACCENT)
    text(slide, "省略诊断：h删项 = h完整 − ΣR，每次迭代都这样处理。\n原能量、配对力、基空间和 N/Z 约束保持相同。\n论文采用常数 gδ，自身导数为零；总重排场仍需保留。\n微观质心能沿用求解后的修正处理。", .8, 4.0, 11.7, 2.4, 23)

    for title, name, caption in (("¹⁶O 与 ⁴⁸Ca：重排场的径向分布", "fields_light", "同一收敛密度上重构的总重排场；四种相互作用以颜色与线型区分。"),
        ("¹²⁰Sn 与 ²⁰⁸Pb：重排场的径向分布", "fields_heavy", "RHFB 保留自洽配对；图中显示 0 至 12 fm，完整盒子数据保存在 CSV/NPZ。")):
        slide = new_slide(deck, title, "本项目 32 个验收 RHFB 解重构；数据：output/rhfb_rearrangement_20261102", caption)
        figure(slide, name)
        text(slide, caption, .7, 6.5, 12.0, .4, 17, MUTED)

    slide = new_slide(deck, "八套相互作用的平均重排场 / MeV", "〈ΣR〉 = (1/A)∫ρB(r)ΣR(r)d³r；本项目 RHFB；不是额外能量分项",
        "四列原子核和八行相互作用，共 32 个确定性场诊断点。数值以原始积分计算，不加理论误差。完整参数来自各 resolved_config；NK 模型不等于用于导入的 PKA1 传输标签。")
    values = [["相互作用", "¹⁶O", "⁴⁸Ca", "¹²⁰Sn", "²⁰⁸Pb"]]
    for model in MODELS:
        values.append([model.replace("RHF-", "").replace("-DELTA", "-δ"), *[f"{next(r for r in data['fixed_density'] if r['model'] == model and r['nucleus'] == n)['sigma_r_density_weighted_mean_mev']:.3f}" for n in NUCLEI]])
    table(slide, values, [3.1, 2.1, 2.1, 2.1, 2.1], 1.7, 4.6, 18)
    text(slide, "常数 δ 顶角的显式重排为零，不代表整套相互作用的重排为零。", .75, 6.55, 11.8, .35, 18, ACCENT)

    slide = new_slide(deck, "重新自洽后，结合能与电荷半径发生变化", footer,
        "两图差值均为省略重排场后的诊断解减完整 RHFB。两组使用相同原能量泛函进行评价，但删项解不满足该泛函的变分驻定条件。每个端点均已检查粒子数、正规场和配对场残差以及新鲜 HFB 对易子。不能将这些差值解释为一项单独的重排能。")
    figure(slide, "omission_changes")
    text(slide, "同一原能量泛函评价两组密度；删项解不再是该泛函的变分自洽解。", .7, 6.5, 12.0, .4, 18, ACCENT)

    slide = new_slide(deck, "与实验比较：偶然接近不意味着删项合理", "B/A：AME2020；电荷半径：Angeli-Marinova 2013；本项目 RHF-NK1-δ；实验误差按原值保留",
        "图中实验基准沿用固定参考集，不声称均为最新评估。质量与电荷半径分别比较。部分实验误差小于点符号。某一删项结果偶然更接近实验，不能使其成为原密度依赖泛函的变分解。完整误差和来源见 experimental_comparisons.csv。")
    figure(slide, "experiment_comparison")
    text(slide, "检验一个理论，必须同时满足自洽一致性与多个实验可观测量。", .7, 6.5, 12.0, .4, 20, ACCENT)

    maximum = read(REPORT / "verification.json")["maximum_finite_difference_full_field_error_mev"]
    slide = new_slide(deck, "结论与数值证据", "数据、验收与复现：validation/rhfb_rearrangement；核物理来源与实验文献见正文及原报告参考页",
        f"完成 32 个场重构和 4 个自洽删项诊断。完整场方向导数与能量中心差分最大误差 {maximum:.6g} MeV。省略场的方向导数偏差为密度加权平均重排场。所有原生产解文件哈希保持不变。省略终点仅满足删项方程，对原泛函的新鲜 HFB 对易子不再消失。未做形变、连续谱边界或基空间外推。绘图采用 Scientific Agent Skills 流程，其引用已在原报告参考页列出，不作为核物理证据。")
    text(slide, "32 个重排场重构点     4 个自洽省略诊断", .8, 1.9, 11.9, .6, 28, ACCENT, True)
    text(slide, f"完整场的能量导数检验最大误差：{maximum:.2g} MeV", .8, 2.8, 11.9, .6, 23)
    text(slide, "重排项是密度依赖 RHFB 正规场中必需的组成。\nδ 耦合为常数，仍不能省略其他通道的总重排场。\n结合能变化来自重新自洽的密度响应，不能用一个场期望值替代。", .8, 3.75, 11.8, 1.9, 23)
    text(slide, "本结论限于指定相互作用和球形基空间；未做形变或连续谱认证。", .8, 6.15, 11.8, .5, 18, MUTED)

    destination = OUT / "RHFB_delta_with_rearrangement_20261102.pptx"
    deck.save(destination)
    verified = Presentation(destination)
    assert snapshot(verified)[:len(before)] == before
    assert digest(SOURCE) == source_hash
    notes = [f"## 第 {i+1} 页\n\n{slide.notes_slide.notes_text_frame.text}\n" for i, slide in enumerate(verified.slides) if i >= len(before)]
    (OUT / "supplement_speaker_notes.md").write_text("# 重排项补充讲稿\n\n" + "\n".join(notes), encoding="utf-8")
    write(OUT / "provenance.json", {"source_pptx": SOURCE.relative_to(ROOT).as_posix(), "source_sha256": source_hash,
        "original_slide_count": len(before), "final_slide_count": len(verified.slides), "original_slides_semantically_preserved": True,
        "report_summary_sha256": digest(REPORT / "summary.json"), "builder_sha256": digest(__file__),
        "appended_figures_sha256": {p.relative_to(ROOT).as_posix(): digest(p) for p in sorted((OUT / "figures").glob("*"))},
        "presentation_sha256": digest(destination)})
    print(json.dumps({"path": str(destination), "slides": len(verified.slides), "original_slides_preserved": len(before)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
