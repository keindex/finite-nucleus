"""Render the DD-ME2, PKA1, NL3 and RHFB workflow diagrams.

Install the project's ``plot`` extra and run this script from any directory.
The JSON specifications keep node labels and graph topology editable. SVG
exports embed Chinese and mathematical glyphs, requiring no browser plugins.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon
from matplotlib.path import Path as MplPath

from render_architecture import GRAPH_NS, ROOT, SVG_NS, chinese_font


WIDTH = 16.0
INK, LINE = "#17324d", "#526b82"
FILLS = {"input": "#e8f1fc", "process": "#ffffff", "physics": "#e7f4ef",
         "decision": "#fff4d9", "output": "#e8f1fc", "mix": "#edf0ff"}


@dataclass(frozen=True)
class Card:
    data: dict
    row: int
    x: float
    y: float
    width: float
    height: float

    @property
    def cx(self):
        return self.x + self.width / 2

    @property
    def cy(self):
        return self.y + self.height / 2

    @property
    def top(self):
        return self.y + self.height


def validate(spec: dict) -> None:
    """Reject invalid references before writing an exported figure."""
    nodes = [node for row in spec["rows"] for node in row]
    keys = [node["id"] for node in nodes]
    if len(set(keys)) != len(keys):
        raise ValueError(f"Duplicate node ID: {spec['id']}")
    if any(not 1 <= len(row) <= 3 for row in spec["rows"]):
        raise ValueError("Each diagram row must contain one to three nodes")
    for node in nodes:
        if not node.get("sources"):
            raise ValueError(f"Missing source files: {node['id']}")
        for source_file in node["sources"]:
            path = (ROOT / source_file).resolve()
            if not path.is_relative_to(ROOT) or not path.is_file():
                raise ValueError(f"Invalid source file: {source_file}")
    pairs = [(edge["source"], edge["target"]) for edge in spec["edges"]]
    if len(set(pairs)) != len(pairs):
        raise ValueError("Duplicate edge")
    for source, target in pairs:
        if source not in keys or target not in keys or source == target:
            raise ValueError(f"Invalid edge: {source} -> {target}")
    document = (ROOT / "docs" / f"{spec['id']}.md").read_text(encoding="utf-8")
    mermaid = re.search(r"```mermaid\s*\n([\s\S]*?)\n```", document)
    if mermaid is None:
        raise ValueError(f"Missing editable Mermaid: {spec['id']}")
    source = mermaid[1]
    md_nodes = set(re.findall(r'^\s*([A-Za-z][\w]*)\s*(?:\[|\{)', source, re.M))
    md_edges = set(re.findall(
        r'^\s*([A-Za-z][\w]*)\s+(?:-->|-\.->)(?:\|[^|]+\|)?\s*([A-Za-z][\w]*)\s*$',
        source, re.M))
    if md_nodes != set(keys) or md_edges != set(pairs):
        raise ValueError(f"Mermaid differs from drawing specification: {spec['id']}; "
                         f"nodes {md_nodes ^ set(keys)}, edges {md_edges ^ set(pairs)}")
    node_labels = dict(re.findall(r'^\s*([A-Za-z][\w]*)\s*((?:\[|\{).*)$', source, re.M))
    for node in nodes:
        for source_file in node["sources"]:
            if Path(source_file).name not in node_labels[node["id"]].replace(r"\_", "_"):
                raise ValueError(f"Mermaid node lacks source label: {node['id']}: {source_file}")
            if f"](../{source_file})" not in document:
                raise ValueError(f"Missing documented code link: {source_file}")


def render(spec: dict, output_dir: Path, png_dir: Path | None) -> Path:
    validate(spec)
    matplotlib.rcParams.update({"svg.fonttype": "path", "svg.hashsalt": spec["id"],
                                "mathtext.fontset": "stix", "font.size": 12})
    heights = [max(1.55, .78 + .36 * max(len(n["lines"]) for n in row),
                   2.05 if any(n["kind"] == "decision" for n in row) else 0)
               + .26 + .20 * max(len(n["sources"]) for n in row)
               for row in spec["rows"]]
    gap = .65
    height = sum(heights) + gap * (len(heights) - 1) + 2.25
    font = chinese_font()
    fig = plt.figure(figsize=(WIDTH, height), dpi=120, facecolor="#f8fafc")
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, WIDTH), ylim=(0, height))
    ax.set_axis_off()
    labels = []

    def label(x, y, content, size=12, bounds=None, bold=False, background=False,
              color=INK):
        artist = ax.text(x, y, content, fontproperties=font, fontsize=size,
                         color=color, weight="bold" if bold else "normal", ha="center",
                         va="center", zorder=4,
                         bbox={"facecolor": "#f8fafc", "edgecolor": "none", "pad": 1.5}
                         if background else None)
        labels.append((artist, bounds))
        return artist

    label(8, height - .48, spec["title"], 22, bold=True)
    label(8, height - .98, spec["subtitle"] + "；节点底部标注对应代码文件", 11)
    cards = {}
    top = height - 1.55
    for row_index, (row, row_height) in enumerate(zip(spec["rows"], heights)):
        count = len(row)
        width = {1: 9.8, 2: 6.35, 3: 4.15}[count]
        centers = {1: [8.0], 2: [4.3, 11.7], 3: [3.25, 8.0, 12.75]}[count]
        for node, cx in zip(row, centers):
            card_width = 7.4 if node["kind"] == "decision" else width
            card = Card(node, row_index, cx - card_width / 2,
                        top - row_height, card_width, row_height)
            cards[node["id"]] = card
            fill = FILLS.get(node["kind"], FILLS["process"])
            if node["kind"] == "decision":
                shape = Polygon([(card.cx, card.top), (card.x + card.width, card.cy),
                                 (card.cx, card.y), (card.x, card.cy)],
                                facecolor=fill, edgecolor="#ad944d", linewidth=1.3, zorder=3)
            else:
                shape = FancyBboxPatch((card.x, card.y), card.width, card.height,
                                      boxstyle="round,pad=.015,rounding_size=.10",
                                      facecolor=fill, edgecolor="#849bb0", linewidth=1.15,
                                      zorder=3)
            shape.set_gid(f"node-{node['id']}")
            ax.add_patch(shape)
            entries = [(node["title"], True)] + [(line, False) for line in node["lines"]]
            if node["kind"] == "decision":
                spacing = .30
                start = card.cy + .30 + spacing * (len(entries) - 1) / 2
                for index, (content, bold) in enumerate(entries):
                    y = start - index * spacing
                    available = card.width * (1 - abs(y-card.cy)/(card.height/2)) / 2 - .15
                    label(card.cx, y, content, 12 if bold else 11,
                          (card.cx-available, y-.14, card.cx+available, y+.14), bold)
            else:
                label(card.cx, card.top - .28, node["title"], 13,
                      (card.x+.15, card.top-.49, card.x+card.width-.15, card.top-.08), True)
                footer_height = .26 + .20*len(node["sources"])
                line_top, line_bottom = card.top - .77, card.y + .27 + footer_height
                for index, content in enumerate(node["lines"]):
                    y = ((line_top + line_bottom)/2 if len(node["lines"]) == 1 else
                         line_top-index*(line_top-line_bottom)/(len(node["lines"])-1))
                    label(card.cx, y, content, 12,
                          (card.x+.15, y-.23, card.x+card.width-.15, y+.23))
                ax.plot([card.x+.18, card.x+card.width-.18],
                        [card.y+footer_height]*2, color="#d4dee7", linewidth=.6, zorder=3)
            for index, source_file in enumerate(node["sources"]):
                if node["kind"] == "decision":
                    y = card.cy - .38 - index*.19
                    available = card.width*(1-abs(y-card.cy)/(card.height/2))/2-.15
                    bounds = (card.cx-available, y-.10, card.cx+available, y+.10)
                else:
                    y = card.y + .14 + (len(node["sources"])-1-index)*.20
                    bounds = (card.x+.15, y-.10, card.x+card.width-.15, y+.10)
                artist = label(card.cx, y, Path(source_file).name, 8.75, bounds,
                               color="#526b82")
                artist.set_url("../"+source_file)
                artist.set_gid(f"source-{node['id']}-{index}")
        top -= row_height + gap

    outgoing, incoming = {}, {}
    for edge in spec["edges"]:
        outgoing.setdefault(edge["source"], []).append(edge)
        incoming.setdefault(edge["target"], []).append(edge)
    gutter_count = 0
    for edge_index, edge in enumerate(spec["edges"]):
        source, target = cards[edge["source"]], cards[edge["target"]]
        condition = edge.get("condition", "")
        label_at = None
        if target.row <= source.row:
            if target.row == source.row and source.x + source.width < target.x:
                points = [(source.x+source.width, source.cy), (target.x, target.cy)]
                label_at = ((points[0][0]+points[1][0])/2, source.cy+.18)
            else:
                gutter = .28 + .10 * (gutter_count % 3)
                gutter_count += 1
                points = [(source.x, source.cy), (gutter, source.cy),
                          (gutter, target.cy), (target.x, target.cy)]
                label_at = (gutter+.18, (source.cy+target.cy)/2)
        elif target.row == source.row + 1:
            def port(card, group):
                index = next(i for i, e in enumerate(group) if e is edge)
                return card.cx + (index-(len(group)-1)/2)*.34
            sx = port(source, outgoing[edge["source"]])
            tx = port(target, incoming[edge["target"]])
            sy = (source.y + source.height/2*abs(sx-source.cx)/(source.width/2)
                  if source.data["kind"] == "decision" else source.y)
            ty = (target.top - target.height/2*abs(tx-target.cx)/(target.width/2)
                  if target.data["kind"] == "decision" else target.top)
            mid = (source.y + target.top)/2 + .07*(edge_index % 3-1)
            points = [(sx, sy), (sx, mid), (tx, mid), (tx, ty)]
            label_at = ((sx+tx)/2+.32, mid+.14)
        else:
            gutter = 15.55 + .1*(gutter_count % 3)
            gutter_count += 1
            before = target.top + gap/2
            if source.data["kind"] == "decision":
                points = [(source.x+source.width, source.cy), (gutter, source.cy),
                          (gutter, before), (target.cx, before), (target.cx, target.top)]
            else:
                after = source.y-gap/2
                points = [(source.cx, source.y), (source.cx, after), (gutter, after),
                          (gutter, before), (target.cx, before), (target.cx, target.top)]
            label_at = (target.cx+.55, before+.14)
        arrow = FancyArrowPatch(path=MplPath(points, [MplPath.MOVETO]+
                                            [MplPath.LINETO]*(len(points)-1)),
                                arrowstyle="-|>", mutation_scale=12, linewidth=1.25,
                                color=LINE, zorder=2)
        arrow.set_gid(f"edge-{edge['source']}-{edge['target']}")
        ax.add_patch(arrow)
        if condition:
            label(*label_at, condition, 10, background=True)

    label(8, .35, "流程依据当前 Python 源码；图示不代表一次新计算的数值结果。", 10)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for artist, bounds in labels:
        if bounds is None:
            bounds = (.08, .05, WIDTH-.08, height-.05)
        left, bottom, right, upper = bounds
        while artist.get_fontsize() > 8.5:
            box = artist.get_window_extent(renderer).transformed(ax.transData.inverted())
            if box.x0 >= left and box.x1 <= right and box.y0 >= bottom and box.y1 <= upper:
                break
            artist.set_fontsize(artist.get_fontsize()-.25)
        box = artist.get_window_extent(renderer).transformed(ax.transData.inverted())
        if box.x0 < left or box.x1 > right or box.y0 < bottom or box.y1 > upper:
            raise ValueError(f"Text outside bounds in {spec['id']}: {artist.get_text()}")
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f"{spec['id']}.svg"
    fig.savefig(output, format="svg", metadata={"Date": None, "Creator": Path(__file__).name})
    if png_dir is not None:
        png_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(png_dir / f"{spec['id']}.png", dpi=120)
    plt.close(fig)

    ET.register_namespace("", SVG_NS)
    ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")
    ET.register_namespace("rhf", GRAPH_NS)
    tree = ET.parse(output)
    root = tree.getroot()
    root.set("role", "img")
    root.set("aria-labelledby", "architecture-title architecture-description")
    title = ET.Element(f"{{{SVG_NS}}}title", {"id": "architecture-title"})
    title.text = spec["title"]
    desc = ET.Element(f"{{{SVG_NS}}}desc", {"id": "architecture-description"})
    desc.text = spec["description"]
    graph = ET.Element(f"{{{GRAPH_NS}}}graph")
    graph.text = json.dumps({"nodes": list(cards), "edges": spec["edges"],
                            "sources": {key: card.data["sources"] for key, card in cards.items()}},
                            ensure_ascii=False,
                            sort_keys=True)
    metadata = ET.Element(f"{{{SVG_NS}}}metadata")
    metadata.append(graph)
    for index, element in enumerate((title, desc, metadata)):
        root.insert(index, element)
    tree.write(output, encoding="utf-8", xml_declaration=True)
    output.write_text("\n".join(line.rstrip() for line in output.read_text(encoding="utf-8").splitlines())
                      + "\n", encoding="utf-8", newline="\n")
    print(f"Rendered {output.name}: {len(cards)} nodes, {len(spec['edges'])} edges; bounds checked")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--specs", type=Path, default=ROOT / "scripts/model_architectures.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "docs")
    parser.add_argument("--png-dir", type=Path, help="Optional local PNG previews")
    parser.add_argument("--only", help="Render a single diagram ID")
    args = parser.parse_args()
    specs = json.loads(args.specs.read_text(encoding="utf-8"))
    selected = [s for s in specs if args.only is None or s["id"] == args.only]
    if not selected:
        parser.error("No matching diagram")
    for spec in selected:
        render(spec, args.output_dir, args.png_dir)


if __name__ == "__main__":
    main()
