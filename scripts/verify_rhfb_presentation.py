#!/usr/bin/env python3
"""Cross-check presentation numbers, original figures, sources and RHFB acceptance."""

import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from pptx import Presentation


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "presentations/rhfb_delta"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    metadata = read(OUTPUT / "sources_and_metrics.json")
    separations = read(ROOT / "validation/li2026_separation/separation_energies.json")
    verification = read(ROOT / "validation/li2026_separation/verification.json")
    references = read(ROOT / "references/two_nucleon_experiment.json")
    assert not metadata["draft"]
    assert metadata["accepted_separations"] == len(separations) == 64
    assert verification["production_complete"]
    assert verification["actual_raw_modes"] == {"rhfb": 96}
    assert verification["parent_daughter_controls_and_interactions_matched"]
    assert all(row["success"] and row["method"] == "RHFB" for row in separations)
    for row in separations:
        assert abs(row["separation_mev"] - row["parent_binding_mev"] + row["daughter_binding_mev"]) < 1e-10
        assert abs(row["theory_minus_experiment_mev"] - row["separation_mev"] + row["experiment_mev"]) < 1e-10
    for name, checksum in metadata["source_sha256"].items():
        assert digest(ROOT / name) == checksum, name
    assert digest(ROOT / "scripts/build_delta_rhfb_presentation.cjs") == metadata["builder_sha256"]
    file = OUTPUT / "RHFB_delta_finite_nuclei_20261102.pptx"
    deck = Presentation(file)
    assert len(deck.slides) == metadata["slide_count"]
    models = read(ROOT / "validation/li2026_separation/study.json")["models"]
    nuclei = ["O16", "Ca48", "Sn120", "Pb208"]
    checked_tables = []
    for observable, title in [("S2n", "双中子分离能数值表 / MeV"), ("S2p", "双质子分离能数值表 / MeV")]:
        slide = next(slide for slide in deck.slides if any(shape.has_text_frame and shape.text == title for shape in slide.shapes))
        table = next(shape.table for shape in slide.shapes if shape.has_table)
        assert len(table.rows) == 10 and len(table.columns) == 5
        for i, model in enumerate(models, 1):
            assert table.cell(i, 0).text == model.replace("-DELTA", " + δ")
            for j, nucleus in enumerate(nuclei, 1):
                row = next(row for row in separations if (row["model"], row["nucleus"], row["observable"]) == (model, nucleus, observable))
                assert table.cell(i, j).text == f"{row['separation_mev']:.4f}"
        for j, nucleus in enumerate(nuclei, 1):
            assert table.cell(9, j).text == f"{references['nuclei'][nucleus][observable]['value']:.4f}"
        checked_tables.append(observable)
    for model, metrics in metadata["metrics"].items():
        for key in ["S2n", "S2p"]:
            residuals = [row["theory_minus_experiment_mev"] for row in separations if row["model"] == model and row["observable"] == key]
            assert metrics[key]["n"] == 4
            assert abs(metrics[key]["rms"] - (sum(value * value for value in residuals) / 4) ** .5) < 1e-12
    with ZipFile(file) as archive:
        embedded = {hashlib.sha256(archive.read(name)).hexdigest() for name in archive.namelist() if name.startswith("ppt/media/")}
    figures = [name for name in metadata["source_sha256"] if name.endswith(".png")]
    assert all(metadata["source_sha256"][name] in embedded for name in figures)
    rendered = read(OUTPUT / "rendered/render_audit.json")
    assert rendered["source_sha256"] == digest(file)
    assert not rendered["geometric_issues"]
    assert rendered["rendered_png_count"] == len(deck.slides)
    assert len(list((OUTPUT / "rendered").glob("slide_*.png"))) == len(deck.slides)
    assert all("待验收" not in record["text"] and "计算验收中" not in record["text"] for record in rendered["transcript"])
    result = dict(status="passed",method="spherical RHFB with self-consistent Gogny D1S pairing",
                  accepted_endpoints=96,accepted_separations=64,slide_count=len(deck.slides),
                  original_figures_verified=len(figures),numeric_tables_checked=checked_tables,
                  source_sha256_verified=len(metadata["source_sha256"]),pptx_sha256=digest(file))
    (OUTPUT / "content_verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
