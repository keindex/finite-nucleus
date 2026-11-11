#!/usr/bin/env python3
"""Render and audit an RHFB presentation with installed Microsoft PowerPoint."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil


def render(source, output, normalize=False):
    from pptx import Presentation
    from PIL import Image, ImageDraw, ImageOps
    import pythoncom
    import win32com.client

    source, output = Path(source).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    original_sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
    deck = Presentation(source)
    issues = []
    transcript = []
    for index, slide in enumerate(deck.slides, 1):
        texts = []
        for shape in slide.shapes:
            if shape.left < -10 or shape.top < -10 or shape.left + shape.width > deck.slide_width + 100 or shape.top + shape.height > deck.slide_height + 100:
                issues.append(dict(slide=index, shape=shape.name, issue="outside_slide"))
            if shape.has_text_frame:
                texts.append(shape.text)
            if shape.has_table:
                texts.extend(" | ".join(cell.text for cell in row.cells) for row in shape.table.rows)
        transcript.append(dict(slide=index, text="\n".join(texts)))
    pythoncom.CoInitialize()
    app, presentation = None, None
    try:
        app = win32com.client.DispatchEx("PowerPoint.Application")
        if normalize:
            shutil.copy2(source, output / "generated_source.pptx")
            presentation = app.Presentations.Open2007(str(source), -1, 0, 0, -1)
            normalized = output / "native_normalized.pptx"
            presentation.SaveCopyAs(str(normalized), 24)
            presentation.Close()
            presentation = None

            def semantic_snapshot(path):
                return [dict(shapes=[(int(shape.shape_type), shape.text if shape.has_text_frame else "",
                                      [[cell.text for cell in row.cells] for row in shape.table.rows] if shape.has_table else None)
                                     for shape in slide.shapes],
                             notes=slide.notes_slide.notes_text_frame.text.strip())
                        for slide in Presentation(path).slides]

            if semantic_snapshot(source) != semantic_snapshot(normalized):
                raise ValueError("Native normalization changed slide content")
            shutil.copy2(normalized, source)
        presentation = app.Presentations.Open(str(source), -1, 0, 0)
        for index in range(1, presentation.Slides.Count + 1):
            presentation.Slides(index).Export(str(output / f"slide_{index:02d}.png"), "PNG", 1600, 900)
        presentation.SaveCopyAs(str(output / "presentation.pdf"), 32)
        version = str(app.Version)
    finally:
        if presentation is not None:
            presentation.Close()
        if app is not None:
            app.Quit()
        pythoncom.CoUninitialize()
    panels = []
    for path in sorted(output.glob("slide_*.png")):
        with Image.open(path) as original:
            panel = Image.new("RGB", (480, 296), "white")
            thumb = ImageOps.contain(original.convert("RGB"), (480, 270))
            panel.paste(thumb, ((480 - thumb.width) // 2, 0))
            ImageDraw.Draw(panel).text((10, 277), path.stem, fill="#223047")
            panels.append(panel)
    for start in range(0, len(panels), 12):
        batch = panels[start:start + 12]
        sheet = Image.new("RGB", (480 * 3, 296 * ((len(batch) + 2) // 3)), "#DCE3ED")
        for i, panel in enumerate(batch):
            sheet.paste(panel, (480 * (i % 3), 296 * (i // 3)))
        sheet.save(output / f"contact_sheet_{start // 12 + 1:02d}.png")
    audit = dict(source=str(source), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                 generated_source_sha256=original_sha256,
                 native_normalization_applied=normalize,
                 rendering_engine="Microsoft PowerPoint", rendering_version=version,
                 slide_count=len(deck.slides), rendered_png_count=len(panels),
                 geometric_issues=issues, transcript=transcript)
    (output / "render_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if issues or len(panels) != len(deck.slides):
        raise ValueError("Presentation audit failed; inspect render_audit.json")
    return {k: v for k, v in audit.items() if k != "transcript"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--normalize", action="store_true", help="Normalize through PowerPoint after verifying semantic equality")
    args = parser.parse_args()
    print(json.dumps(render(args.source, args.output, args.normalize), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
