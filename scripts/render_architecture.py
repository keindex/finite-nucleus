"""Render the DD-LZ1 workflow with embedded mathematical and Chinese glyphs.

Install the project's ``plot`` extra, then run::

    python scripts/render_architecture.py
    python scripts/render_architecture.py --png .scratch/architecture.png

Math is typeset by Matplotlib mathtext, so neither TeX nor browser-side
JavaScript is needed. The exported SVG contains paths rather than font links.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon
from matplotlib.path import Path as MplPath


ROOT = Path(__file__).resolve().parents[1]
SVG_NS = "http://www.w3.org/2000/svg"
GRAPH_NS = "https://finite-nucleus.local/diagram"
WIDTH, HEIGHT = 16.0, 18.0
INK, LINE = "#17324d", "#526b82"


@dataclass(frozen=True)
class Node:
    key: str
    title: str
    x: float
    y: float
    width: float
    height: float
    lines: tuple[str, ...]
    fill: str = "#ffffff"
    dashed: bool = False


NODES = (
    Node("A", "1  输入配置", .65, 15.35, 4.1, 1.35,
         (r"$Z=20,\quad N=28,\quad A=48$", "DD-LZ1   |   mode=rh"), "#e8f1fc"),
    Node("B", "2  解析与校验", 5.3, 15.35, 7.4, 1.35,
         ("run.py → config/cli.py → resolution.py", "校验输入，保存 resolved_config.json"), "#e8f1fc"),
    Node("C", "3  网格与 Dirac HO 基", .65, 13.35, 4.05, 1.8,
         (r"$r_i=i\Delta r,\quad w_{n_r}=\Delta r/2$",
          r"$b=\sqrt{\frac{(\hbar c)^2}{M\,41A^{-1/3}}}$",
          r"$G_{n\kappa},\ F_{n\kappa},\ T_\kappa$"), "#e7f4ef"),
    Node("D", "密度依赖顶角", 9.75, 13.35, 2.95, 1.8,
         (r"$x=\rho_B/\rho_0$",
          r"$g_c=g_c^0a_c\frac{1+b_c(x+d_c)^2}{1+c_c(x+d_c)^2}$",
          r"$g_\rho=g_\rho^0e^{-a_\rho x},\quad g_\pi=0$"), "#fff4d9"),
    Node("E", "4  初始局域势", 5.2, 13.35, 4.05, 1.8,
         (r"$W(r)=\frac{1}{1+\exp[(r-1.2A^{1/3})/0.65]}$",
          r"$V_u=-60W,\quad V_l=700W\quad[\mathrm{MeV}]$",
          r"投影到各 $\kappa$ 块"), "#f6eafa"),
    Node("G", "Dirac 对角化", .8, 10.35, 3.5, 1.6,
         (r"$H_{t\kappa}v_{t\kappa a}=\epsilon_{t\kappa a}v_{t\kappa a}$",
          r"$H_{t\kappa}=T_\kappa+V_{t\kappa}$",
          r"仅保留 $\epsilon>0$ 的轨道")),
    Node("H", "填充正能级", 4.85, 10.35, 3.35, 1.6,
         (r"$d_\kappa=2|\kappa|$", "按单粒子能量从低到高填充",
          r"$N=28,\quad Z=20$")),
    Node("I", "正规密度矩阵", 8.85, 10.35, 3.45, 1.6,
         (r"$\rho_{t\kappa}=\sum_{a\in\mathrm{occ}}n_a"
          r"v_{t\kappa a}v_{t\kappa a}^{\mathsf{T}}$",
          r"闭壳层占据数 $n_a=1$", r"$t=n,p$")),
    Node("J", "径向粒子与标量密度", 8.85, 7.95, 3.45, 1.8,
         (r"$\rho_t=\sum_\kappa\frac{d_\kappa(G^2+F^2)}{4\pi r^2}$",
          r"$\rho_t^s=\sum_\kappa\frac{d_\kappa(G^2-F^2)}{4\pi r^2}$",
          r"$\rho_B,\quad\rho_s,\quad\rho_3$")),
    Node("K", "Hartree 场与重排项", 4.85, 7.95, 3.35, 1.8,
         (r"$\sigma,\ \omega,\ \rho,\ \mathrm{Coulomb}$",
          r"$\phi_c=s_c\hbar c\,K_0[wr^2g_cS_c]$",
          r"$U_c=g_c\phi_c,\quad R=\sum_c\frac{dg_c}{d\rho_B}\phi_cS_c$")),
    Node("L", "组装并投影新势", .8, 7.95, 3.5, 1.8,
         (r"$V_n=U_\omega+U_\rho+R$",
          r"$V_p=U_\omega-U_\rho+U_C+R$", r"$S=U_\sigma$")),
    Node("M", "能量", .8, 5.65, 3.5, 1.55,
         (r"$E_{\mathrm{no\,CM}}=K+\sum_cE_c^{\mathrm{dir}}-AM$",
          r"$K=\sum_{t,\kappa}d_\kappa\,\mathrm{Tr}(T_\kappa\rho_{t\kappa})$")),
    Node("N", "场残差", 4.85, 5.65, 3.35, 1.55,
         (r"$\mathcal{R}=\max|V^{\mathrm{new}}-V^{\mathrm{old}}|$",
          r"$\mathrm{tol}=10^{-5}\,\mathrm{MeV}$")),
    Node("P", "Anderson 混合或线性回退", .8, 3.95, 7.4, 1.1,
         (r"$x=V/s,\quad f=(V^{\mathrm{new}}-V)/s,\quad\alpha=0.25$",),
         "#edf0ff"),
    Node("Q", "6  半径与质心修正", .65, 1.75, 4.1, 1.35,
         (r"$r_t^{\mathrm{rms}}=\sqrt{\frac{4\pi\sum_iw_ir_i^4\rho_t(r_i)}{N_t}}$",
          r"$E_{\mathrm{CM}}=-\frac{(\hbar c)^2P^2}{2MA}$"), "#e7f4ef"),
    Node("R", "7  变分检查", 5.3, 1.75, 3.35, 1.35,
         (r"$v(\theta)=\cos\theta\,v+\sin\theta\,d$",
          r"$dE/d\theta$：解析值与中心差分"), "#fff4d9"),
    Node("S", "8  输出文件", 9.2, 1.75, 3.5, 1.35,
         ("result.json, history.json, status.json",
          "profiles.csv/.npz, state.npz"), "#e8f1fc"),
    Node("X", "Fock 支路", 13.25, 7.8, 2.2, 2.6,
         ("非局域交换核", "角动量核与交换能", "本例禁用", r"$f_{\mathrm{Fock}}=0$",
          "fock_scale=0", "DD-LZ1 / rh"), "#f9eeee", True),
)

# IDs and topology match the editable Mermaid source in the architecture document.
EDGES = (
    ("A", "B", ""), ("B", "C", ""), ("B", "D", ""),
    ("C", "E", ""), ("C", "F", ""), ("D", "F", ""),
    ("E", "F", ""), ("F", "G", ""), ("G", "H", ""),
    ("H", "I", ""), ("I", "J", ""), ("D", "J", ""),
    ("J", "K", ""), ("J", "X", "disabled"), ("K", "L", ""),
    ("L", "M", ""), ("L", "N", ""), ("M", "O", ""),
    ("N", "O", ""), ("O", "P", "no"), ("P", "F", ""),
    ("O", "Q", "yes"), ("Q", "R", "check_variation=true"),
    ("Q", "S", "check_variation=false"), ("R", "S", ""),
)

SOURCES = {
    'A': ('run.py', 'src/finite_nucleus/config/cli.py'),
    'B': ('src/finite_nucleus/config/resolution.py', 'src/finite_nucleus/interactions/parameters.py'),
    'C': ('src/finite_nucleus/basis/spherical_basis.py', 'src/finite_nucleus/basis/radial.py'),
    'D': ('src/finite_nucleus/interactions/parameters.py',),
    'E': ('src/finite_nucleus/solvers/solver_controls.py',),
    'F': ('src/finite_nucleus/solvers/spherical.py',),
    'G': ('src/finite_nucleus/basis/spherical_basis.py',),
    'H': ('src/finite_nucleus/basis/spherical_basis.py',),
    'I': ('src/finite_nucleus/basis/spherical_basis.py',),
    'J': ('src/finite_nucleus/functionals/functional.py',),
    'K': ('src/finite_nucleus/functionals/functional.py', 'src/finite_nucleus/numerics/radial.py'),
    'L': ('src/finite_nucleus/functionals/functional.py', 'src/finite_nucleus/basis/spherical_basis.py'),
    'M': ('src/finite_nucleus/functionals/functional.py',),
    'N': ('src/finite_nucleus/solvers/spherical.py',),
    'O': ('src/finite_nucleus/solvers/spherical.py', 'src/finite_nucleus/solvers/solver_controls.py'),
    'P': ('src/finite_nucleus/solvers/scf_mixing.py', 'src/finite_nucleus/solvers/spherical.py'),
    'Q': ('src/finite_nucleus/solvers/spherical.py', 'src/finite_nucleus/observables/spherical_cm.py'),
    'R': ('src/finite_nucleus/solvers/spherical.py',),
    'S': ('src/finite_nucleus/config/runtime.py', 'src/finite_nucleus/solvers/solver_controls.py', 'src/finite_nucleus/solvers/results.py'),
    'X': ('src/finite_nucleus/functionals/functional.py', 'src/finite_nucleus/numerics/native.py'),
}


def chinese_font() -> FontProperties:
    """Prefer installed CJK fonts without introducing a remote font dependency."""
    candidates = ("Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans SC",
                  "SimHei", "WenQuanYi Zen Hei", "Arial Unicode MS")
    for name in candidates:
        try:
            filename = font_manager.findfont(name, fallback_to_default=False)
        except ValueError:
            continue
        return FontProperties(fname=filename)
    raise RuntimeError("Install a CJK font such as Noto Sans SC to render Chinese labels.")


def render(output: Path, png: Path | None) -> None:
    expected_nodes = {node.key for node in NODES} | {"F", "O"}
    if set(SOURCES) != expected_nodes:
        raise ValueError("Every diagram node must identify its source files")
    for files in SOURCES.values():
        for source_file in files:
            if not (ROOT / source_file).is_file():
                raise ValueError(f"Missing source file: {source_file}")
    matplotlib.rcParams.update({"svg.fonttype": "path", "svg.hashsalt": "rhf-dd-lz1",
                                "mathtext.fontset": "stix", "font.size": 12})
    font = chinese_font()
    fig = plt.figure(figsize=(WIDTH, 22.5), dpi=120, facecolor="#f8fafc")
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, WIDTH), ylim=(0, HEIGHT))
    ax.set_axis_off()
    bounded_text = []

    def label(x, y, value, size=12, color=INK, weight="normal", bounds=None, gid=None):
        artist = ax.text(x, y, value, fontproperties=font, fontsize=size,
                         color=color, weight=weight, ha="center", va="center",
                         zorder=4)
        if gid:
            artist.set_gid(gid)
        bounded_text.append((artist, bounds))
        return artist

    def route(source, target, points, condition="", dashed=False):
        path = MplPath(points, [MplPath.MOVETO] + [MplPath.LINETO] * (len(points) - 1))
        arrow = FancyArrowPatch(path=path, arrowstyle="-|>", mutation_scale=12,
                                linewidth=1.35, color=LINE, zorder=2,
                                linestyle=(0, (4, 3)) if dashed else "solid")
        arrow.set_gid(f"edge-{source}-{target}")
        ax.add_patch(arrow)

    label(8, 17.5, "DD-LZ1  /  ⁴⁸Ca  球形 Hartree 计算", 23, weight="bold")
    label(8, 17.06, "输入与基组 → 自洽场迭代 → 收敛后处理 → 结果输出；节点底部标注代码文件", 11, color=LINE)
    panel = FancyBboxPatch((.35, 3.55), 12.4, 9.35, boxstyle="round,pad=0.04,rounding_size=.14",
                          facecolor="#edf2f7", edgecolor="#becddc", linewidth=1.2)
    panel.set_gid("scf-loop")
    ax.add_patch(panel)
    label(6.55, 12.63, "5  自洽场 SCF 循环", 15, weight="bold")

    for node in NODES:
        box = FancyBboxPatch((node.x, node.y), node.width, node.height,
                             boxstyle="round,pad=0.015,rounding_size=.09",
                             facecolor=node.fill, edgecolor="#849bb0", linewidth=1.15,
                             linestyle=(0, (5, 4)) if node.dashed else "solid", zorder=3)
        box.set_gid(f"node-{node.key}")
        ax.add_patch(box)
        limits = (node.x + .12, node.y + .09,
                  node.x + node.width - .12, node.y + node.height - .09)
        label(node.x + node.width / 2, node.y + node.height - .25,
              node.title, 13, weight="bold", bounds=limits)
        source_files = SOURCES[node.key]
        footer_top = node.y + .17 + .14*(len(source_files)-1)
        line_top, line_bottom = node.y+node.height-.56, footer_top+.20
        for index, line in enumerate(node.lines):
            line_y = ((line_top+line_bottom)/2 if len(node.lines) == 1 else
                      line_top-index*(line_top-line_bottom)/(len(node.lines)-1))
            label(node.x + node.width / 2, line_y,
                  line, 12, bounds=limits)
        ax.plot([node.x+.12, node.x+node.width-.12], [footer_top+.06]*2,
                color="#d4dee7", linewidth=.6, zorder=3)
        for index, source_file in enumerate(source_files):
            artist = label(node.x+node.width/2,
                           node.y+.10+.14*(len(source_files)-1-index),
                           Path(source_file).name, 8.5, color=LINE,
                           bounds=(node.x+.12, node.y+.015,
                                   node.x+node.width-.12, footer_top+.05),
                           gid=f"source-{node.key}-{index}")
            artist.set_url("../"+source_file)

    diamond = Polygon([(10.575, 7.325), (12.3, 6.425), (10.575, 5.525), (8.85, 6.425)],
                      facecolor="#fff4d9", edgecolor="#ad944d", linewidth=1.3, zorder=3)
    diamond.set_gid("node-O")
    ax.add_patch(diamond)
    label(10.575, 6.85, "满足收敛条件？", 13, weight="bold")
    label(10.575, 6.55, r"$\mathcal{R}<\mathrm{tol}$", 12)
    label(10.575, 6.31, "且满足已启用的能量判据", 9)
    for index, source_file in enumerate(SOURCES["O"]):
        artist = label(10.575, 6.06-.18*index, Path(source_file).name, 8,
                       color=LINE, gid=f"source-O-{index}")
        artist.set_url("../"+source_file)
    ax.plot([2.55], [12.15], "o", color=LINE, markersize=4, zorder=5, gid="node-F")
    artist = label(4.9, 12.15, "SCF 入口：spherical.py", 9, color=LINE, gid="source-F-0")
    artist.set_url("../src/finite_nucleus/solvers/spherical.py")

    route("A", "B", [(4.75, 16.2), (5.3, 16.2)])
    route("B", "C", [(6.0, 15.35), (6.0, 15.25), (2.675, 15.25), (2.675, 15.15)])
    route("B", "D", [(11.225, 15.35), (11.225, 15.15)])
    route("C", "E", [(4.7, 14.25), (5.2, 14.25)])
    route("C", "F", [(2.55, 13.35), (2.55, 12.15)])
    route("D", "F", [(10.0, 13.35), (10.0, 13.10), (2.55, 13.10), (2.55, 12.15)])
    route("E", "F", [(7.225, 13.35), (7.225, 13.10), (2.55, 13.10), (2.55, 12.15)])
    route("F", "G", [(2.55, 12.15), (2.55, 11.95)])
    route("G", "H", [(4.3, 11.15), (4.85, 11.15)])
    route("H", "I", [(8.2, 11.15), (8.85, 11.15)])
    route("I", "J", [(10.575, 10.35), (10.575, 9.75)])
    route("D", "J", [(12.7, 14.25), (12.98, 14.25), (12.98, 8.45), (12.3, 8.45)])
    route("J", "K", [(8.85, 8.85), (8.2, 8.85)])
    route("J", "X", [(12.3, 9.25), (13.25, 9.25)], "disabled", True)
    route("K", "L", [(4.85, 8.85), (4.3, 8.85)])
    route("L", "M", [(2.55, 7.95), (2.55, 7.2)])
    route("L", "N", [(3.8, 7.95), (3.8, 7.6), (6.525, 7.6), (6.525, 7.2)])
    route("M", "O", [(3.8, 5.65), (3.8, 5.35), (9.0, 5.35), (9.0, 6.0), (9.66, 6.0)])
    route("N", "O", [(8.2, 6.425), (8.85, 6.425)])
    route("O", "P", [(10.575, 5.525), (10.575, 4.5), (8.2, 4.5)], "no")
    label(10.88, 4.89, "否", 11)
    route("P", "F", [(.8, 4.5), (.55, 4.5), (.55, 12.15), (2.55, 12.15)])
    route("O", "Q", [(12.3, 6.425), (12.5, 6.425), (12.5, 3.31),
                        (2.7, 3.31), (2.7, 3.1)], "yes")
    label(11.65, 3.46, "是：进入后处理", 11)
    route("Q", "R", [(4.75, 2.43), (5.3, 2.43)], "check_variation=true")
    label(5.03, 2.74, "启用", 9)
    route("R", "S", [(8.65, 2.43), (9.2, 2.43)])
    route("Q", "S", [(2.7, 1.75), (2.7, 1.25), (10.95, 1.25), (10.95, 1.75)],
          "check_variation=false")
    label(6.85, 1.07, "check_variation=false：跳过变分检查", 10)

    label(8, .83, r"32 次迭代：$\mathcal{R}=9.6829110134\times10^{-6}\,\mathrm{MeV}$", 12)
    label(8, .41, r"$E_{\mathrm{no\,CM}}=-407.130038633\,\mathrm{MeV},\quad"
          r"E_{\mathrm{CM}}^{\mathrm{micro}}=-8.272138197\,\mathrm{MeV},\quad"
          r"E_{\mathrm{total}}=-415.402176830\,\mathrm{MeV}$", 12)

    # Fit each label to its card and reject clipping before publishing the SVG.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for artist, limits in bounded_text:
        if limits is not None:
            left, bottom, right, top = limits
            max_width = ax.transData.transform((right, top))[0] - ax.transData.transform((left, bottom))[0]
            while artist.get_window_extent(renderer).width > max_width and artist.get_fontsize() > 9:
                artist.set_fontsize(artist.get_fontsize() - .25)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for artist, limits in bounded_text:
        bounds = artist.get_window_extent(renderer).transformed(ax.transData.inverted())
        left, bottom, right, top = limits or (0, 0, WIDTH, HEIGHT)
        if bounds.x0 < left or bounds.x1 > right or bounds.y0 < bottom or bounds.y1 > top:
            raise ValueError(f"Label exceeds its bounds: {artist.get_text()!r}")

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, format="svg", metadata={"Date": None, "Creator": "scripts/render_architecture.py"})
    if png is not None:
        png.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(png, dpi=150)
    plt.close(fig)

    # Parsing removes mathtext's source comments, leaving actual glyph paths only.
    ET.register_namespace("", SVG_NS)
    ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")
    ET.register_namespace("rhf", GRAPH_NS)
    tree = ET.parse(output)
    root = tree.getroot()
    root.set("role", "img")
    root.set("aria-labelledby", "architecture-title architecture-description")
    title = ET.Element(f"{{{SVG_NS}}}title", {"id": "architecture-title"})
    title.text = "DD-LZ1 钙48球形 Hartree 自洽计算架构"
    description = ET.Element(f"{{{SVG_NS}}}desc", {"id": "architecture-description"})
    description.text = ("输入配置经校验后构造基组、顶角及初始势。SCF循环计算轨道、密度、Hartree场、"
                        "重排项、能量和残差。未收敛时混合势并重复；只有满足场残差与已启用的能量判据才进入"
                        "半径、质心修正、可选变分检查与结果输出。Fock支路在本例禁用。所有公式均已排版。")
    graph = ET.Element(f"{{{GRAPH_NS}}}graph", {"id": "architecture-topology"})
    graph.text = json.dumps({"nodes": [n.key for n in NODES] + ["F", "O"],
                             "edges": [{"source": s, "target": t, "condition": c}
                                       for s, t, c in EDGES], "sources": SOURCES},
                            ensure_ascii=False, sort_keys=True)
    metadata = ET.Element(f"{{{SVG_NS}}}metadata")
    metadata.append(graph)
    for index, element in enumerate((title, description, metadata)):
        root.insert(index, element)
    tree.write(output, encoding="utf-8", xml_declaration=True)
    output.write_text("\n".join(line.rstrip() for line in output.read_text(encoding="utf-8").splitlines())
                      + "\n", encoding="utf-8", newline="\n")
    print(f"Rendered {output} ({len(NODES) + 2} nodes, {len(EDGES)} edges; label bounds checked)")
    if png is not None:
        print(f"Preview: {png}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "docs/DD-LZ1_Ca48_architecture.svg")
    parser.add_argument("--png", type=Path, help="Optional PNG preview, for example .scratch/architecture.png")
    args = parser.parse_args()
    render(args.output, args.png)


if __name__ == "__main__":
    main()
