#!/usr/bin/env python3
"""Compare delta-DDRHF spectra with the supplied Wang-2021 RBHF article."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from calculate_matter_self_energies import MODELS, registered, write_csv
from calculate_saturation_spectrum import find_saturation, spectrum_rows
from finite_nucleus.constants import HBARC
from finite_nucleus.interactions.li2026_delta import build_model
from finite_nucleus.solvers.matter import solve_matter, solve_matter_spectrum

FIGURES = {
    "figure2": {"file": "e00a4f2ef3ffd50078d22a11c4f07bee0e5c3e106d443a4359c516ffc00007e1.jpg",
                "x_pixels": [154., 758.], "x_values": [0., 1.],
                "y_pixels": [23., 494.], "y_values": [600., -600.],
                "rows": {"S": [370, 440], "0": [100, 175], "V": [240, 280]},
                "sample_x_pixels": [156, 757]},
    "figure3": {"file": "4cc42d1ce066c08c08508339db91b2815f33264ee29e64407fd2002da5a17dfa.jpg",
                "x_pixels": [157., 602.], "x_values": [1.1, 1.6],
                "y_pixels": [24., 570.], "y_values": [600., -600.],
                "rows": {"S": [370, 565], "0": [70, 240], "V": [280, 330]},
                "sample_x_pixels": [159, 600]},
    "figure4": {"file": "806d3aefaeff2160365e07b7456651d9d537434dea8a1deceadffc12d791c768.jpg",
                "x_pixels": [135., 678.], "x_values": [1.1, 1.6],
                "y_pixels": [24., 566.], "y_values": [-9., -17.],
                "rows": {"EA": [200, 480]}, "sample_x_pixels": [137, 677]},
}
COMPONENTS = ("S", "0", "V")


def affine(values, pixels, physical):
    return physical[0] + (np.asarray(values)-pixels[0]) / (pixels[1]-pixels[0]) * (physical[1]-physical[0])


def extract_red_curves(path, calibration, output):
    """Digitize only the red full-Dirac curves, with fixed documented axes."""
    image = Image.open(path).convert("RGB")
    array = np.asarray(image).astype(int)
    mask = ((array[:, :, 0] > 160) & (array[:, :, 0]-array[:, :, 1] > 95)
            & (array[:, :, 0]-array[:, :, 2] > 95))
    xs = np.arange(calibration["sample_x_pixels"][0], calibration["sample_x_pixels"][1]+1)
    result, audit = {}, []
    overlay = image.copy()
    draw = ImageDraw.Draw(overlay)
    for component, (first, last) in calibration["rows"].items():
        center, widths = [], []
        for x in xs:
            found = np.flatnonzero(mask[first:last+1, x]) + first
            if not len(found):
                raise RuntimeError(f"Missing red curve: {path.name}, {component}, pixel x={x}")
            center.append(float(np.median(found)))
            widths.append(float(found[-1]-found[0]+1))
        values = affine(center, calibration["y_pixels"], calibration["y_values"])
        result[component] = {"x": affine(xs, calibration["x_pixels"], calibration["x_values"]),
                             "value": values}
        for x, y, width, val in zip(xs, center, widths, values):
            audit.append({"component": component, "x_pixel": int(x), "y_center_pixel": y,
                          "red_line_width_pixels": width,
                          "x_value": float(affine(x, calibration["x_pixels"], calibration["x_values"])),
                          "self_energy_mev": float(val)})
        for x, y in list(zip(xs, center))[::24]:
            draw.ellipse((x-3, y-3, x+3, y+3), fill="#0066ff", outline="white")
    for x in calibration["x_pixels"]:
        draw.line((x, calibration["y_pixels"][0], x, calibration["y_pixels"][1]), fill="#00aa88", width=1)
    overlay.save(output / f"{path.stem}_digitization_audit.png")
    return result, audit


def sample_curves(curves, x):
    return {component: np.interp(x, curve["x"], curve["value"])
            for component, curve in curves.items()}


def dispersion(k, fields, mass=938.9):
    return fields["0"] + np.hypot(mass+fields["S"], HBARC*np.asarray(k)+fields["V"]) - mass


def table_i(text):
    """Extract printed RBHF rows from the article's HTML table."""
    output = []
    for row in re.findall(r"<tr>(.*?)</tr>", text, flags=re.S):
        cells = re.findall(r"<td>(.*?)</td>", row, flags=re.S)
        if len(cells) == 5 and cells[0].startswith("RBHF Bonn "):
            output.append({"model": cells[0], "density_fm3": float(cells[1]),
                           "energy_per_particle_mev": float(cells[2]),
                           "incompressibility_mev": float(cells[3]), "dirac_mass_ratio": float(cells[4]),
                           "source": "Wang-2021 Table I; printed values"})
    if len(output) != 3:
        raise RuntimeError("Expected the three published RBHF Bonn A/B/C rows")
    return output


def make_plots(momentum_rows, density_rows, bulk, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"RBHF Bonn A": "#CC3311", MODELS[0]: "#0072B2", MODELS[1]: "#009E73"}
    fields = ("Sigma_S_mev", "Sigma_0_mev", "Sigma_V_mev", "E_minus_M_mev")
    labels = (r"$U_S=\Sigma_S$ [MeV]", r"$U_0=\Sigma_0$ [MeV]", r"$U_V=\Sigma_V$ [MeV]", r"$E(p)-M$ [MeV]")
    with plt.rc_context({"font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "svg.fonttype": "none"}):
        for kind, rows, xkey, xlabel in (
                ("matched_density_momentum", momentum_rows, "p_over_kF", r"$p/k_F$"),
                ("fermi_surface_density", density_rows, "kF_fm_inv", r"$k_F$ [fm$^{-1}$]")):
            fig, axes = plt.subplots(2, 2, figsize=(11.5, 7), layout="constrained")
            for axis, field, label in zip(axes.flat, fields, labels):
                for model, color in colors.items():
                    selected = [r for r in rows if r["model"] == model]
                    x = np.array([r[xkey] for r in selected])
                    y = np.array([r[field] for r in selected])
                    axis.plot(x, y, color=color, lw=2, ls="--" if model == "RBHF Bonn A" else "-")
                    if model == "RBHF Bonn A":
                        error = 15. if field == "E_minus_M_mev" else 5.
                        axis.fill_between(x, y-error, y+error, color=color, alpha=.12)
                axis.set_ylabel(label)
                axis.set_xlabel(xlabel)
                axis.grid(alpha=.18)
            handles = [plt.Line2D([], [], color=color, lw=2, ls="--" if name == "RBHF Bonn A" else "-",
                                  label=name + (" (digitized)" if name == "RBHF Bonn A" else ""))
                       for name, color in colors.items()]
            title = (r"Same density: $k_F=1.35$ fm$^{-1}$, $\rho=0.166192$ fm$^{-3}$"
                     if kind == "matched_density_momentum" else "Fermi-surface fields at matched densities (Wang Fig. 3)")
            fig.legend(handles=handles, loc="outside upper center", ncol=3,
                       title=title + "\nRBHF shading: graph-reading tolerance, not a statistical/PES band."
                       + "\nFields: +/-5 MeV; reconstructed single-particle energy: +/-15 MeV.",
                       title_fontsize=10, frameon=False)
            for extension in ("png", "pdf", "svg"):
                fig.savefig(output / f"{kind}.{extension}", dpi=200, facecolor="white")
            plt.close(fig)
        fig, axis = plt.subplots(figsize=(7.8, 5), layout="constrained")
        for model, color in colors.items():
            data = [r for r in density_rows if r["model"] == model]
            x = np.array([r["kF_fm_inv"] for r in data])
            y = np.array([r["energy_per_particle_mev"] for r in data])
            axis.plot(x, y, color=color, lw=2, ls="--" if model == "RBHF Bonn A" else "-", label=model)
            if model == "RBHF Bonn A":
                axis.fill_between(x, y-.1, y+.1, color=color, alpha=.12)
        axis.set_xlabel(r"$k_F$ [fm$^{-1}$]")
        axis.set_ylabel(r"$E/A-M$ [MeV]")
        axis.grid(alpha=.18)
        axis.legend(frameon=False, title="Bonn A: digitized Wang Fig. 4; reading tolerance +/-0.1 MeV", title_fontsize=9)
        for extension in ("png", "pdf", "svg"):
            fig.savefig(output / f"equation_of_state.{extension}", dpi=200, facecolor="white")
        plt.close(fig)
        fig, axes = plt.subplots(2, 2, figsize=(11.5, 7), layout="constrained")
        quantities = ("density_fm3", "energy_per_particle_mev", "incompressibility_mev", "dirac_mass_ratio")
        titles = (r"$\rho_{sat}$ [fm$^{-3}$]", r"$E/A-M$ [MeV]", r"$K_\infty$ [MeV]", r"$M_D^*/M$")
        names = [r["model"].replace("RBHF ", "").replace("RHF-", "") for r in bulk]
        for axis, key, title in zip(axes.flat, quantities, titles):
            values = [r[key] for r in bulk]
            axis.bar(np.arange(len(bulk)), values,
                     color=["#CC3311", "#EE7733", "#EEAA33", "#0072B2", "#009E73"])
            axis.set_xticks(np.arange(len(bulk)), names, rotation=20, ha="right", fontsize=9)
            axis.set_ylabel(title)
            axis.bar_label(axis.containers[0], fmt="%.3f" if key in ("density_fm3", "dirac_mass_ratio") else "%.2f", fontsize=9, padding=3)
            axis.margins(y=.2)
        fig.suptitle("Each model at its own symmetric-matter saturation point", fontsize=12)
        for extension in ("png", "pdf", "svg"):
            fig.savefig(output / f"saturation_properties.{extension}", dpi=200, facecolor="white")
        plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--points", type=int, default=48)
    parser.add_argument("--refined-points", type=int, default=64)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args(argv)
    if args.points < 16 or args.refined_points <= args.points:
        parser.error("Require 16 <= points < refined-points")
    paper = args.paper.resolve()
    text = paper.read_text(encoding="utf-8")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        parser.error("Use an empty output directory")
    extracted, sources = {}, [paper, Path(__file__).resolve()]
    for name, calibration in FIGURES.items():
        path = paper.parent / "images" / calibration["file"]
        curves, audit = extract_red_curves(path, calibration, output)
        extracted[name] = curves
        write_csv(output / f"{name}_pixel_samples.csv", audit)
        sources.append(path)
    bulk = table_i(text)
    x = np.linspace(0., 1., 101)
    kf_fixed = 1.35
    rho_fixed = float(2*kf_fixed**3/(3*np.pi**2))
    k = kf_fixed*x
    fields = sample_curves(extracted["figure2"], x)
    paper_energy = dispersion(k, fields)
    momentum_rows = [{"model": "RBHF Bonn A", "density_fm3": rho_fixed,
                      "kF_fm_inv": kf_fixed, "p_fm_inv": float(p), "p_over_kF": float(xx),
                      **{f"Sigma_{c}_mev": float(fields[c][i]) for c in COMPONENTS},
                      "E_minus_M_mev": float(paper_energy[i]),
                      "source": "Figure 2 red curve digitization; E reconstructed with M=938.9 MeV"}
                     for i, (p, xx) in enumerate(zip(k, x))]
    kfs = np.linspace(1.1, 1.6, 51)
    rho_grid = 2*kfs**3/(3*np.pi**2)
    density_fields = sample_curves(extracted["figure3"], kfs)
    paper_ea = sample_curves(extracted["figure4"], kfs)["EA"]
    density_energy = dispersion(kfs, density_fields)
    density_rows = [{"model": "RBHF Bonn A", "density_fm3": float(rho), "kF_fm_inv": float(kf),
                     **{f"Sigma_{c}_mev": float(density_fields[c][i]) for c in COMPONENTS},
                     "E_minus_M_mev": float(density_energy[i]),
                     "energy_per_particle_mev": float(paper_ea[i]),
                     "source": "Figure 3 red curve digitization; E(kF) reconstructed, not E/A"}
                    for i, (rho, kf) in enumerate(zip(rho_grid, kfs))]
    model_details, checks, metrics, states = {}, [], [], []
    raw_momentum_spectra, channel_rows = {}, []
    bonna_kf = float(np.cbrt(3*np.pi**2*.188/2))
    bonna_fields = sample_curves(extracted["figure3"], np.array([bonna_kf]))
    same_bonna_density = [{"model": "RBHF Bonn A", "density_fm3": .188, "kF_fm_inv": bonna_kf,
                          **{f"Sigma_{c}_mev": float(bonna_fields[c][0]) for c in COMPONENTS},
                          "Mstar_over_M": .55, "source": "S/0/V digitized Figure 3; M*/M printed Table I"}]
    for name in MODELS:
        model = build_model(name)
        model_details[name] = model.metadata
        with registered(model.parameters):
            options = {"parameter_set": name, "delta_extension": model.delta, "tolerance": 1e-10}
            spectrum = solve_matter_spectrum(k, rho_fixed, 0., points=args.points, **options)
            refined = solve_matter_spectrum(k, rho_fixed, 0., points=args.refined_points, **options)
            raw_momentum_spectra[name] = asdict(spectrum)
            _, channels = spectrum_rows(spectrum, model.parameters.M)
            channel_rows.extend(channels)
            fields = spectrum.self_energies["n"]
            energy = spectrum.single_particle_energies["n"]-model.parameters.M
            momentum_rows += [{"model": name, "density_fm3": rho_fixed, "kF_fm_inv": kf_fixed,
                               "p_fm_inv": float(p), "p_over_kF": float(xx),
                               **{f"Sigma_{c}_mev": float(fields[c][i]) for c in COMPONENTS},
                               "E_minus_M_mev": float(energy[i]), "source": "Self-consistent delta-DDRHF at matched density"}
                              for i, (p, xx) in enumerate(zip(k, x))]
            for component in COMPONENTS:
                paper_values = sample_curves(extracted["figure2"], x)[component]
                metrics.append({"model": name, "component": component,
                                "difference_at_p0_mev": float(fields[component][0]-paper_values[0]),
                                "difference_at_kF_mev": float(fields[component][-1]-paper_values[-1]),
                                "model_change_0_to_kF_mev": float(fields[component][-1]-fields[component][0]),
                                "paper_change_0_to_kF_mev": float(paper_values[-1]-paper_values[0])})
            error = max(float(np.max(np.abs(fields[c]-refined.self_energies["n"][c]))) for c in COMPONENTS)
            checks.append({"model": name, "check": "48_64_point_matched_density_spectrum", "error_mev": error,
                           "passed": error < 1e-5})
            sat = find_saturation(model, args.points)
            center = sat["state"]
            bulk.append({"model": name, "density_fm3": sat["density_fm3"],
                         "energy_per_particle_mev": center["energy_per_particle"],
                         "incompressibility_mev": sat["incompressibility_mev"],
                         "dirac_mass_ratio": center["dirac_mass_ratios"]["n"],
                         "source": "Computed symmetric-matter saturation"})
            states.append({"model": name, "saturation": sat, "at_figure2_density": asdict(spectrum.matter)})
            for rho, kf in zip(rho_grid, kfs):
                state = solve_matter(float(rho), 0., points=args.points, **options)
                f = state.fermi_self_energies["n"]
                density_rows.append({"model": name, "density_fm3": float(rho), "kF_fm_inv": float(kf),
                                     **{f"Sigma_{c}_mev": f[c] for c in COMPONENTS},
                                     "E_minus_M_mev": state.chemical_potentials["n"]-model.parameters.M,
                                     "energy_per_particle_mev": state.energy_per_particle,
                                     "source": "Computed at matched kF and density; E(kF), not E/A"})
            state = solve_matter(.188, 0., points=args.points, **options)
            same_bonna_density.append({"model": name, "density_fm3": .188, "kF_fm_inv": bonna_kf,
                                      **{f"Sigma_{c}_mev": state.fermi_self_energies["n"][c] for c in COMPONENTS},
                                      "Mstar_over_M": state.dirac_mass_ratios["n"], "source": "Computed at Bonn-A saturation density"})
            print(json.dumps({"model": name, "rho_figure2": rho_fixed,
                              "self_energies_kF": spectrum.matter.fermi_self_energies["n"],
                              "E_k0_minus_M": float(energy[0]), "E_kF_minus_M": float(energy[-1])}), flush=True)
    for component in COMPONENTS:
        from2 = float(sample_curves(extracted["figure2"], np.array([1.]))[component][0])
        from3 = float(sample_curves(extracted["figure3"], np.array([1.35]))[component][0])
        checks.append({"check": "digitized_figure2_vs_figure3_at_same_kF", "component": component,
                       "difference_mev": from2-from3, "tolerance_mev": 10., "passed": abs(from2-from3) < 10.})
    graph4 = extracted["figure4"]["EA"]
    minimum_index = int(np.argmin(graph4["value"]))
    minimum_kf = float(graph4["x"][minimum_index])
    minimum_ea = float(graph4["value"][minimum_index])
    checks.append({"check": "digitized_figure4_minimum_vs_tableI_energy", "error_mev": minimum_ea+15.4,
                   "passed": abs(minimum_ea+15.4) < .1})
    checks.append({"check": "digitized_figure4_minimum_vs_tableI_density", "error_fm3": float(2*minimum_kf**3/(3*np.pi**2)-.188),
                   "passed": abs(2*minimum_kf**3/(3*np.pi**2)-.188) < .005})
    write_csv(output / "matched_density_momentum.csv", momentum_rows)
    write_csv(output / "matched_density_channels.csv", channel_rows)
    write_csv(output / "fermi_surface_density.csv", density_rows)
    write_csv(output / "saturation_properties.csv", bulk)
    write_csv(output / "at_bonna_saturation_density.csv", same_bonna_density)
    write_csv(output / "momentum_metrics.csv", metrics)
    source_files = sources + [ROOT / "src/finite_nucleus/solvers/matter.py", ROOT / "src/finite_nucleus/numerics/kernels.py",
                              ROOT / "src/finite_nucleus/interactions/li2026_delta.py"]
    document = {"created_utc": datetime.now(timezone.utc).isoformat(), "paper": str(paper),
                "paper_identity": "S. Wang, Q. Zhao, P. Ring, J. Meng; full-Dirac-space RBHF with Bonn potentials; supplied text dated 2021-03-25",
                "source_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files},
                "source_locations": {"definitions": "supplied zh.md lines 126-165, Eqs. (9)-(15)",
                                     "particle_states": "lines 251-255, Eq. (23)", "figure2": "lines 276-283",
                                     "figure3": "lines 280-292", "figure4": "lines 294-295", "table_I": "lines 301-303"},
                "figure_calibrations": FIGURES,
                "digitization": {"method": "red-pixel threshold R>160, R-G>95, R-B>95; per-column median within component-specific windows",
                                 "axis_mapping": "linear, calibrated from plot frame and printed extrema",
                                 "endpoints": "values at p/kF=0,1 and kF=1.1,1.6 use nearest extracted interior pixels",
                                 "self_energy_reading_tolerance_mev": 5., "reconstructed_energy_reading_tolerance_mev": 15.,
                                 "bulk_energy_reading_tolerance_mev": .1,
                                 "tolerance_interpretation": "conservative graph-reading resolution estimates, not statistical confidence intervals or author-supplied errors"},
                "matched_density_fm3": rho_fixed, "fixed_kF_fm_inv": kf_fixed,
                "symbol_mapping": "Wang U_S=Sigma_S, U_0=Sigma_0, U_V=Sigma_V; same signs, all in MeV",
                "energy_reconstruction": "E(p)-M=U_0+sqrt((HBARC*p+U_V)^2+(938.9+U_S)^2)-938.9; graph-derived, not a published E(p) dataset",
                "mass_assumption_for_rbhf_graph_reconstruction_mev": 938.9,
                "comparison_scope": "Different theories: Bonn bare-NN G-matrix full-Dirac RBHF versus fitted delta-DDRHF; similarity is not an RBHF reproduction",
                "particle_momentum_scope": "Wang Eq.(23) freezes U_S/U_0/U_V for p>kF; direct momentum dependence can only be compared over 0<=p<=kF",
                "tensor_scope": "Wang Eq.(10) has only S/0/V; no independent tensor self-energy or rho-T/rho-VT channel decomposition is published",
                "rearrangement_scope": "DDRHF U_0 includes density-coupling rearrangement. Wang's displayed Brueckner single-particle fields are not a density-functional derivative; their E(kF) must not be forced to equal bulk E/A at saturation",
                "models": model_details, "states": states, "saturation_properties": bulk,
                "momentum_metrics": metrics, "at_bonna_saturation_density": same_bonna_density,
                "raw_momentum_spectra": raw_momentum_spectra, "checks": checks,
                "passed": all(c["passed"] for c in checks)}
    (output / "results.json").write_text(json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False,
                                                   default=lambda obj: obj.tolist() if isinstance(obj, np.ndarray) else obj.item())+"\n", encoding="utf-8")
    if args.plot:
        make_plots(momentum_rows, density_rows, bulk, output)
    lines = ["# 与 Wang 2021 全 Dirac 空间 RBHF 的比较", "",
             "来源：" + str(paper), "",
             "## 比较条件", "",
             "原文 Eq. (10)-(14) 的 U_S、U_0、U_V 与本程序 Sigma_S、Sigma_0、Sigma_V 定义、符号一致，单位为 MeV。",
             f"图 2 固定 kF=1.35 fm^-1，对应 rho={rho_fixed:.9f} fm^-3；这不是 Bonn A 的饱和密度 0.188 fm^-3。",
             "本次在图 2 的相同密度重新求解两套含 delta 的完整 DDRHF 模型，并用图 3 逐密度核对费米面自能。",
             "RBHF 数据提取的是包含负能态的红色实线；灰色带代表省略负能态后的近似方案歧义，不能解释为红色结果的统计误差。", "",
             "## 各自饱和点", "",
             "| 模型 | rho_sat (fm^-3) | E/A-M (MeV) | K (MeV) | M_D*/M |", "|---|---:|---:|---:|---:|"]
    for r in bulk:
        lines.append(f"| {r['model']} | {r['density_fm3']:.6f} | {r['energy_per_particle_mev']:.4f} | {r['incompressibility_mev']:.2f} | {r['dirac_mass_ratio']:.4f} |")
    lines += ["", "前三行来自原文表 I 的发表精度，后两行为本项目自洽结果。原文表头 E/A 已减静质量，等于本报告 E/A-M。", "",
              "## 相同密度的动量依赖", "",
              "下表列出零动量和费米动量。所有能量单位为 MeV。RBHF 数字为图 2 读图近似值，不是作者原始数值。",
              "| 模型 | p/kF | U_S | U_0 | U_V | E(p)-M |", "|---|---:|---:|---:|---:|---:|"]
    for r in momentum_rows:
        if r["p_over_kF"] not in (0., 1.):
            continue
        lines.append(f"| {r['model']} | {r['p_over_kF']:g} | {r['Sigma_S_mev']:.1f} | {r['Sigma_0_mev']:.1f} | {r['Sigma_V_mev']:.1f} | {r['E_minus_M_mev']:.1f} |")
    lines += ["", "读图分辨率按各自能约 ±5 MeV、重构单粒子能量约 ±15 MeV 估计；这是保守读取容差，不是统计置信区间。",
              "E(p) 由图中三个自能代入原文 Eq. (11)-(14) 重构，统一采用 M=938.9 MeV。原文未单独提供 E(p) 数值表。",
              "标量吸引和时间矢量排斥部分抵消，因此不能从单独自能之差直接推断同样大小的单粒子能量之差。", "",
              "## 在 Bonn A 饱和密度匹配", "",
              "| 模型 | rho (fm^-3) | U_S(kF) | U_0(kF) | U_V(kF) | M_D*/M |", "|---|---:|---:|---:|---:|---:|"]
    for r in same_bonna_density:
        lines.append(f"| {r['model']} | {r['density_fm3']:.3f} | {r['Sigma_S_mev']:.1f} | {r['Sigma_0_mev']:.1f} | {r['Sigma_V_mev']:.1f} | {r['Mstar_over_M']:.4f} |")
    lines += ["", "RBHF 自能来自图 3，质量比来自表 I；两者精度不同，不以表 I 两位小数反推高精度自能。", "",
              "## 对比结论", "",
              "在图 2 的匹配密度，NK1+delta 和 NK2+delta 在费米面处的标量势分别比 Bonn A 少约 23 和 44 MeV 的吸引；",
              "时间矢量势分别少约 19 和 40 MeV 的排斥。两种较大的差异部分抵消，使单粒子能量差小得多。",
              "空间矢量势则符号相反：Bonn A 读图约 -8 MeV，本模型为约 +5 MeV。原文与本项目符号定义一致。",
              "占据区内三者都表现为较弱的自能动量依赖；本模型的标量变化约 7 MeV，原文约 13 MeV，精细斜率比较受到读图分辨率限制。",
              "各自饱和点处，NK1+delta/NK2+delta 的结合能比 Bonn A 分别深约 0.42/0.48 MeV；不可压缩系数均接近 Bonn A 的 258 MeV，",
              "但饱和密度更低，Dirac 质量比也更大。图 4 的同密度状态方程比较表明，本模型在 kF=1.6 fm^-1 附近比 Bonn A 更排斥。",
              "重构 E(p) 来自有限分辨率图像，其几 MeV 的差异不足以宣称谱在该精度上相符或不符。", "",
              "## 物理解释与边界", "",
              "两种理论均含大标量吸引与大时间矢量排斥，空间矢量分量较小。但 Bonn 势经 Thompson 方程求 G 矩阵包含短程梯形图关联；",
              "本项目使用拟合的密度依赖介子顶角做 Hartree-Fock。当前计算不是重解该文的全 Dirac RBHF 方程。",
              "原文 Bonn 相互作用也包含 delta，不能将两种计算的全部差异归因于是否包含 delta。",
              "原文 Eq. (10) 只允许标量、时间矢量和空间矢量自能，与本项目独立张量系数为零一致。原文没有发表 rho-T/rho-VT 的逐通道分解，无法对这两条通道作直接数值基准。",
              "原文 III 节 Eq. (23) 对 p>kF 的三个势取费米面常数；因此不能把本项目延伸至 4 fm^-1 的真实外部动量积分与原文作同定义的高动量趋势比较。",
              "DDRHF 的 U_0 包含显式密度依赖顶角的重排项。Brueckner 显示的单粒子场和密度泛函导数有不同的截断/重排处理；不能强制原文的 E(kF)-M 等于其 E/A。",
              "原文负能态用于完整矩阵元提取与起始能量方案，Thompson 中间态仍限制为正能态；这不是填充负能海。", "",
              "## 可追溯文件", "",
              "- matched_density_momentum.csv：图 2 密度下的逐动量对比。",
              "- matched_density_channels.csv：同密度下本模型全部通道及张量贡献。",
              "- fermi_surface_density.csv：图 3 的费米面自能及图 4 的每粒子总能量随密度的对比。",
              "- equation_of_state.pdf / .png / .svg：原文图 4 与本模型的状态方程。",
              "- saturation_properties.csv、at_bonna_saturation_density.csv：饱和性质及 Bonn A 密度的对照。",
              "- figure2_pixel_samples.csv、figure3_pixel_samples.csv、figure4_pixel_samples.csv：原始像素提取及坐标换算。",
              "- *_digitization_audit.png：蓝色点标记在原图红曲线上，供核对提取。",
              "- results.json：输入、来源 SHA256、坐标标定、模型身份及计算检查。", "",
              "```powershell",
              'python scripts/compare_wang2021_matter.py --paper "' + str(paper) + '" --output output/wang2021_comparison_new --plot',
              "```", ""]
    (output / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"output": str(output), "checks_passed": document["passed"], "matched_density": rho_fixed}), flush=True)
    return 0 if document["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
