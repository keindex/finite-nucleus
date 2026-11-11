#!/usr/bin/env python3
"""Redraw full-RHFB neutron skins against CREX and combined PREX only."""

import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "validation/li2026_finite/crex_prex"
MODELS = ("RHF-NK1", "RHF-NK1-DELTA", "RHF-NK2", "RHF-NK2-DELTA", "PKO1", "PKO2", "PKO3", "PKA1")
NUCLEI = ("Ca48", "Pb208")
STEM = "neutron_skin_crex_prex"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def draw():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    summary_path = ROOT / "validation/li2026_finite/summary.json"
    references_path = ROOT / "references/finite_nucleus_experiment.json"
    source = read(summary_path)
    reference = read(references_path)
    indexed = {(r["model"], r["nucleus"]): r for r in source}
    refs = {n: reference["nuclei"][n]["neutron_skin_fm"] for n in NUCLEI}
    assert refs["Ca48"]["source"] == "CREX2022" and refs["Pb208"]["source"] == "PREX2021"
    assert (refs["Ca48"]["value"], refs["Ca48"]["uncertainty"], refs["Ca48"]["additional_model_uncertainty"]) == (.121, .026, .024)
    assert (refs["Pb208"]["value"], refs["Pb208"]["uncertainty"]) == (.283, .071)
    rows = []
    raw_hashes = {}
    for model in MODELS:
        for nucleus in NUCLEI:
            row = indexed[model, nucleus]
            raw_path = ROOT / "output/li2026_delta_comparison_20261101/runs" / f"{model}_{nucleus}" / "result.json"
            raw = read(raw_path)
            assert row["success"] and raw["mode"] == "rhfb" and raw["converged"]
            skin = raw["neutron_rms_radius"] - raw["proton_rms_radius"]
            assert abs(skin-row["neutron_skin_fm"]) < 1e-12
            ref = refs[nucleus]
            rows.append({"model": model, "nucleus": nucleus, "method": "RHFB", "neutron_skin_fm": skin,
                "experiment_fm": ref["value"], "quoted_uncertainty_fm": ref["uncertainty"],
                "additional_model_uncertainty_fm": ref.get("additional_model_uncertainty"),
                "experiment_source": ref["source"], "theory_minus_experiment_fm": skin-ref["value"]})
            raw_hashes[raw_path.relative_to(ROOT).as_posix()] = sha(raw_path)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write(OUT / "comparison.json", rows)
    style = {"font.family": "DejaVu Sans", "font.size": 15, "axes.labelsize": 16,
        "axes.titlesize": 16, "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "svg.fonttype": "none", "figure.facecolor": "white"}
    y = np.arange(len(MODELS))
    colors = ("#0072B2", "#0072B2", "#D55E00", "#D55E00", "#222222", "#222222", "#222222", "#008060")
    markers = ("o", "^", "s", "D", "o", "s", "^", "P")
    with plt.rc_context(style):
        fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.8), layout="constrained", sharex=True, sharey=True)
        for ax, nucleus in zip(axes, NUCLEI):
            ref = refs[nucleus]
            center, error = ref["value"], ref["uncertainty"]
            ax.axvspan(center-error, center+error, facecolor="#E1E5EA", edgecolor="#A8B0BA", hatch="///", linewidth=.7, zorder=0)
            ax.axvline(center, color="#606A78", linestyle="--", linewidth=1.4, zorder=1)
            for i, model in enumerate(MODELS):
                value = indexed[model, nucleus]["neutron_skin_fm"]
                ax.scatter(value, y[i], color=colors[i], marker=markers[i], s=92, zorder=3)
            ax.set(xlim=(0., .4), xticks=np.arange(0., .401, .1),
                yticks=y, yticklabels=[m.replace("-DELTA", r"-$\delta$") for m in MODELS],
                xlabel=r"Neutron skin $r_n-r_p$ (fm)")
            ax.set_ylim(len(MODELS)-.5, -.5)
            ax.grid(axis="x", alpha=.18)
        axes[0].set_title(r"$^{48}$Ca / CREX" + "\n" + r"$0.121\pm0.026$ (exp) $\pm0.024$ (model) fm", pad=12, fontsize=14)
        axes[1].set_title(r"$^{208}$Pb / PREX-I + PREX-II" + "\n" + r"$0.283\pm0.071$ fm", pad=12, fontsize=14)
        fig.suptitle("Neutron skins: spherical RHFB compared with CREX and PREX", fontsize=18)
        fig.supxlabel("Bands: CREX experimental component; PREX quoted combined uncertainty. CREX model error is separate.", fontsize=10)
        for extension in ("png", "pdf", "svg"):
            fig.savefig(OUT / f"{STEM}.{extension}", dpi=300, facecolor="white")
        plt.close(fig)
    write(OUT / "provenance.json", {"generated_utc": datetime.now(timezone.utc).isoformat(),
        "sources_sha256": {summary_path.relative_to(ROOT).as_posix(): sha(summary_path),
            references_path.relative_to(ROOT).as_posix(): sha(references_path),
            Path(__file__).relative_to(ROOT).as_posix(): sha(Path(__file__)), **raw_hashes},
        "selected_nuclei": list(NUCLEI), "selected_experiments": ["CREX2022", "PREX2021"],
        "method": "Full spherical RHFB with self-consistent Gogny D1S pairing; rearrangement included",
        "neutron_skin_definition": "point-neutron rms radius minus point-proton rms radius",
        "uncertainty_policy": "CREX experimental and model uncertainties kept separate; shaded interval uses only experimental component. PREX is the published PREX-I plus PREX-II combined extraction. No theoretical error bars estimated.",
        "excluded_from_this_figure": ["O16", "Sn120", "Hashimoto2015", "nonvariational rearrangement-omission diagnostics"],
        "software": {"matplotlib": matplotlib.__version__, "numpy": np.__version__},
        "outputs_sha256": {p.name: sha(p) for p in OUT.iterdir() if p.is_file() and p.suffix in (".png", ".pdf", ".svg", ".csv")}})
    lines = ["# 中子皮：仅与 CREX 和 PREX 比较", "",
        "图中只保留 ⁴⁸Ca 与 ²⁰⁸Pb，理论点沿用八套相互作用的完整球形 RHFB + 自洽 Gogny D1S 结果，包含重排项。未重新计算或改变理论数据。", "",
        f"![CREX/PREX 中子皮对比]({STEM}.png)", "",
        "CREX：0.121 ± 0.026（实验）± 0.024（模型）fm，两种误差分列，不自行合并；阴影仅表示 ±0.026 fm。PREX：采用 PREX-I 与 PREX-II 联合提取 0.283 ± 0.071 fm，不标成 PREX-II 单次结果。", "",
        "| 相互作用 | ⁴⁸Ca 中子皮 (fm) | ²⁰⁸Pb 中子皮 (fm) |", "|---|---:|---:|"]
    for model in MODELS:
        lines.append(f"| {model} | {indexed[model, 'Ca48']['neutron_skin_fm']:.6f} | {indexed[model, 'Pb208']['neutron_skin_fm']:.6f} |")
    lines += ["", "原始精度见 comparison.csv 和 comparison.json。阴影不包含没有估计的理论误差，不能据此进行完整的统计排除。含 δ 与无 δ 的差异是完整参数重拟合的差异。", "",
        "实验来源：D. Adhikari et al., Phys. Rev. Lett. 129, 042501 (2022), DOI: 10.1103/PhysRevLett.129.042501；D. Adhikari et al., Phys. Rev. Lett. 126, 172502 (2021), DOI: 10.1103/PhysRevLett.126.172502。", "",
        "绘图流程参考：Kassis et al., Scientific Agent Skills, arXiv:2609.00065，仅作为绘图流程引用。", ""]
    (OUT / "README.md").write_text("\n".join(lines), encoding="utf-8")
    return rows


def update_presentation():
    from pptx import Presentation
    from pptx.util import Inches
    from PIL import Image
    source = ROOT / "presentations/rhfb_rearrangement/RHFB_delta_with_rearrangement_20261102.pptx"
    old_figure = ROOT / "validation/li2026_finite/neutron_skin.png"
    source_hash = sha(source)
    deck = Presentation(source)
    old_hash = sha(old_figure)
    matches = [(i, slide) for i, slide in enumerate(deck.slides) if any(
        s.shape_type == 13 and hashlib.sha256(s.image.blob).hexdigest() == old_hash for s in slide.shapes)]
    assert len(matches) == 1
    index, slide = matches[0]

    def set_text(shape, value):
        paragraph = shape.text_frame.paragraphs[0]
        paragraph.runs[0].text = value
        for run in list(paragraph.runs)[1:]:
            paragraph._p.remove(run._r)
        for extra in list(shape.text_frame.paragraphs)[1:]:
            extra._p.getparent().remove(extra._p)

    for shape in list(slide.shapes):
        if shape.has_text_frame and shape.text.startswith("中子皮："):
            set_text(shape, "中子皮：仅比较 CREX 与 PREX")
        elif shape.has_text_frame and shape.text.startswith("CREX 2022；Hashimoto"):
            set_text(shape, "CREX 2022（实验/模型误差分列）；PREX 2021（PREX-I+II）；本项目完整 RHFB")
        elif shape.top >= Inches(1.5) and shape.top + shape.height <= Inches(6.8):
            element = shape._element
            element.getparent().remove(element)
    path = OUT / f"{STEM}.png"
    with Image.open(path) as image:
        width, height = image.size
    scale = min(12.2/width, 5.25/height)
    picture = slide.shapes.add_picture(str(path), Inches(.55+(12.2-width*scale)/2), Inches(1.55+(5.25-height*scale)/2),
        width=Inches(width*scale), height=Inches(height*scale))
    picture._element.nvPicPr.cNvPr.set("descr", "Two-panel comparison of eight full-RHFB predictions with CREX Ca48 and combined PREX Pb208 neutron skins. CREX experimental and model errors are separate.")
    slide.notes_slide.notes_text_frame.text = "本页按要求仅比较 CREX 的 Ca48 与 PREX 的 Pb208。理论点为包含完整重排项、自洽 Gogny D1S 配对的球形 RHFB。中子皮定义为点中子减点质子 rms 半径。CREX 的 0.026 fm 实验误差与 0.024 fm 模型误差分列，阴影仅表示实验分量；未合并。Pb208 采用 PREX-I 与 PREX-II 联合的 0.283 ±0.071 fm。移除该图中的 O16 和 Sn120，其他理论数据保留在原报告中。"
    destination = source.with_name("RHFB_delta_CREX_PREX_20261102.pptx")
    deck.save(destination)
    assert sha(source) == source_hash
    write(OUT / "presentation_update.json", {"source": source.relative_to(ROOT).as_posix(), "source_sha256": source_hash,
        "output": destination.relative_to(ROOT).as_posix(), "output_sha256": sha(destination), "updated_slide": index+1,
        "slide_count": len(deck.slides), "updated_plot_sha256": sha(path)})
    return destination


if __name__ == "__main__":
    rows = draw()
    path = update_presentation()
    print(json.dumps({"theory_rows": len(rows), "nuclei": list(NUCLEI), "figure": str(OUT / f"{STEM}.png"),
        "presentation": str(path)}, ensure_ascii=False, indent=2))
