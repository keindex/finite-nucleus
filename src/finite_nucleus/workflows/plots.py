#!/usr/bin/env python3
"""Plot radial densities and observables for all available nucleus results."""
from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path

@lru_cache(maxsize=1)
def _plotting():
    """Load the optional plotting dependency only when a figure is requested."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import SymLogNorm

    return plt, np, SymLogNorm


def result_dirs(root: Path) -> list[Path]:
    roots = [root / "output" / "all_nuclei", root / "validation" / "results"]
    found: dict[str, Path] = {}
    for result_root in roots:
        if not result_root.exists():
            continue
        for path in result_root.iterdir():
            if (path / "result.json").exists() and (path / "profiles.csv").exists():
                found[path.name] = path
    return sorted(found.values(), key=lambda path: path.name.lower())


def density_plot(path: Path, data: dict, output: Path) -> None:
    plt, np, _ = _plotting()
    profile = np.genfromtxt(path / "profiles.csv", delimiter=",", names=True)
    fig, ax = plt.subplots(figsize=(7.2, 4.8), constrained_layout=True)
    ax.plot(profile["r_fm"], profile["rho_n_fm3"], label="neutron", lw=2)
    ax.plot(profile["r_fm"], profile["rho_p_fm3"], label="proton", lw=2)
    nucleus = data["nucleus"]
    ax.set_title(f"{path.name}: Z={nucleus['Z']}, N={nucleus['N']} ({data['mode']})")
    ax.set_xlabel("r (fm)")
    ax.set_ylabel(r"density (fm$^{-3}$)")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.savefig(output / f"density_{path.name}.png", dpi=160)
    plt.close(fig)


def summary_plot(rows: list[tuple[str, dict]], output: Path) -> None:
    plt, np, _ = _plotting()
    rows.sort(key=lambda item: (item[1]["nucleus"]["A"], item[0]))
    labels = [name for name, _ in rows]
    energy = [row.get("energy_with_microscopic_cm", np.nan) for _, row in rows]
    radius = [row.get("charge_rms_radius", np.nan) for _, row in rows]
    fig, axes = plt.subplots(2, 1, figsize=(max(10, 0.34 * len(rows)), 8), sharex=True,
                             constrained_layout=True)
    x = np.arange(len(rows))
    axes[0].plot(x, energy, "o", ms=4, color="#b34d3e")
    axes[0].set_ylabel("energy with microscopic CM (MeV)")
    axes[0].grid(axis="y", alpha=0.25)
    axes[1].plot(x, radius, "o", ms=4, color="#2d6f9f")
    axes[1].set_ylabel("charge rms radius (fm)")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].set_xticks(x, labels, rotation=75, ha="right", fontsize=8)
    axes[1].set_xlabel("calculation")
    fig.savefig(output / "summary_energy_radius.png", dpi=160)
    plt.close(fig)


def summary_radii(rows: list[tuple[str, dict]], output: Path) -> None:
    plt, np, _ = _plotting()
    labels = [name for name, _ in rows]
    fields = [
        ("neutron_rms_radius", "neutron rms"),
        ("proton_rms_radius", "proton rms"),
        ("charge_rms_radius", "charge rms"),
        ("neutron_rms_radius_intrinsic", "neutron intrinsic"),
        ("proton_rms_radius_intrinsic", "proton intrinsic"),
    ]
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(max(10, 0.34 * len(rows)), 5.8), constrained_layout=True)
    for field, label in fields:
        values = [row.get(field, np.nan) for _, row in rows]
        ax.plot(x, values, "o-", ms=3, lw=1.2, label=label)
    ax.set_ylabel("radius (fm)")
    ax.set_xlabel("calculation")
    ax.set_xticks(x, labels, rotation=75, ha="right", fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, ncol=2)
    fig.savefig(output / "summary_radii.png", dpi=160)
    plt.close(fig)


def summary_energy_components(rows: list[tuple[str, dict]], output: Path) -> None:
    plt, np, SymLogNorm = _plotting()
    labels = [name for name, _ in rows]
    keys = sorted({key for _, row in rows for source in ("direct_energies", "exchange_energies")
                   for key in row.get(source, {})})
    x = np.arange(len(rows))
    fig, axes = plt.subplots(2, 1, figsize=(max(11, 0.35 * len(rows)), 9), sharex=True,
                             constrained_layout=True)
    finite_values = []
    matrices = []
    for source in ("direct_energies", "exchange_energies"):
        matrix = np.array([[row.get(source, {}).get(key, np.nan) for key in keys]
                           for _, row in rows], dtype=float).T
        matrices.append(matrix)
        finite_values.extend(matrix[np.isfinite(matrix)])
    scale = max(1.0, float(np.max(np.abs(finite_values)))) if finite_values else 1.0
    for ax, matrix, source in zip(axes, matrices, ("direct", "exchange")):
        image = ax.imshow(matrix, aspect="auto", cmap="coolwarm",
                          norm=SymLogNorm(linthresh=10.0, vmin=-scale, vmax=scale))
        ax.set_yticks(np.arange(len(keys)), keys)
        ax.set_ylabel(f"{source} component")
        ax.grid(False)
        fig.colorbar(image, ax=ax, label="energy (MeV)", pad=0.01)
    axes[-1].set_xticks(x, labels, rotation=75, ha="right", fontsize=8)
    axes[-1].set_xlabel("calculation")
    fig.savefig(output / "summary_energy_components.png", dpi=160)
    plt.close(fig)


def summary_center_of_mass(rows: list[tuple[str, dict]], output: Path) -> None:
    plt, np, _ = _plotting()
    labels = [name for name, _ in rows]
    fields = [
        ("energy_cm_mev", "CM energy (MeV)"),
        ("total_momentum_squared_inv_fm2", "total momentum squared (fm^-2)"),
        ("total_position_squared_fm2", "total position squared (fm^2)"),
        ("center_position_squared_fm2", "center position squared (fm^2)"),
    ]
    x = np.arange(len(rows))
    fig, axes = plt.subplots(len(fields), 1, figsize=(max(10, 0.34 * len(rows)), 10),
                             sharex=True, constrained_layout=True)
    for ax, (field, label) in zip(axes, fields):
        values = [row.get("center_of_mass", {}).get(field, np.nan) for _, row in rows]
        ax.plot(x, values, "o", ms=3, color="#6a4c93")
        ax.set_ylabel(label)
        ax.grid(axis="y", alpha=0.25)
    axes[-1].set_xticks(x, labels, rotation=75, ha="right", fontsize=8)
    axes[-1].set_xlabel("calculation")
    fig.savefig(output / "summary_center_of_mass.png", dpi=160)
    plt.close(fig)


def summary_particle_numbers(rows: list[tuple[str, dict]], output: Path) -> None:
    plt, np, _ = _plotting()
    labels = [name for name, _ in rows]
    x = np.arange(len(rows))
    fig, axes = plt.subplots(2, 1, figsize=(max(10, 0.34 * len(rows)), 7), sharex=True,
                             constrained_layout=True)
    for ax, species, target_key, color in (
        (axes[0], "n", "N", "#2d6f9f"),
        (axes[1], "p", "Z", "#b34d3e"),
    ):
        values = [row.get("particle_numbers", {}).get(species, np.nan) for _, row in rows]
        targets = [row["nucleus"][target_key] for _, row in rows]
        ax.plot(x, values, "o", ms=3, color=color, label=f"calculated {species}")
        ax.plot(x, targets, "--", lw=1, color="black", label=f"target {target_key}")
        ax.set_ylabel(f"{species} number")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False, loc="best")
    axes[-1].set_xticks(x, labels, rotation=75, ha="right", fontsize=8)
    axes[-1].set_xlabel("calculation")
    fig.savefig(output / "summary_particle_numbers.png", dpi=160)
    plt.close(fig)


def summary_single_particle_levels(rows: list[tuple[str, dict]], output: Path) -> None:
    plt, np, _ = _plotting()
    labels = [name for name, _ in rows]
    fig, ax = plt.subplots(figsize=(max(10, 0.34 * len(rows)), 6), constrained_layout=True)
    colors = {"n": "#2d6f9f", "p": "#b34d3e"}
    seen = set()
    for index, (name, row) in enumerate(rows):
        for level in row.get("occupied_levels", []):
            species = level.get("species", "?")
            label = {"n": "neutron level", "p": "proton level"}.get(species, species)
            ax.scatter(index, level.get("energy_minus_mass", np.nan), s=12,
                       color=colors.get(species, "#555555"), label=label if label not in seen else None)
            seen.add(label)
    ax.set_ylabel("occupied level energy - mass (MeV)")
    ax.set_xlabel("calculation")
    ax.set_xticks(np.arange(len(rows)), labels, rotation=75, ha="right", fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    if seen:
        ax.legend(frameon=False)
    fig.savefig(output / "summary_single_particle_levels.png", dpi=160)
    plt.close(fig)


def summary_pairing(rows: list[tuple[str, dict]], output: Path) -> None:
    plt, np, _ = _plotting()
    paired = [(name, row) for name, row in rows if "pairing_energies" in row]
    if not paired:
        return
    labels = [name for name, _ in paired]
    x = np.arange(len(paired))
    groups = [
        ("pairing_energies", "pairing energy (MeV)"),
        ("average_pairing_gaps_mev", "average pairing gap (MeV)"),
        ("chemical_potentials_mev", "chemical potential (MeV)"),
    ]
    fig, axes = plt.subplots(len(groups), 1, figsize=(max(9, 0.5 * len(paired)), 9),
                             sharex=True, constrained_layout=True)
    for ax, (field, ylabel) in zip(axes, groups):
        for species, color in (("n", "#2d6f9f"), ("p", "#b34d3e")):
            values = [row.get(field, {}).get(species, np.nan) for _, row in paired]
            ax.plot(x, values, "o-", ms=4, lw=1.2, color=color, label=species)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False, title="species")
    axes[-1].set_xticks(x, labels, rotation=65, ha="right", fontsize=8)
    axes[-1].set_xlabel("paired calculation")
    fig.savefig(output / "summary_pairing.png", dpi=160)
    plt.close(fig)


def summary_nuclear_observables(rows: list[tuple[str, dict]], output: Path) -> None:
    plt, np, _ = _plotting()
    labels = [name for name, _ in rows]
    x = np.arange(len(rows))
    skin = [row.get("neutron_rms_radius", np.nan) - row.get("proton_rms_radius", np.nan)
            for _, row in rows]
    binding = [-row.get("energy_with_microscopic_cm", np.nan) / row["nucleus"]["A"]
               for _, row in rows]
    fig, axes = plt.subplots(2, 1, figsize=(max(10, 0.34 * len(rows)), 7), sharex=True,
                             constrained_layout=True)
    axes[0].plot(x, skin, "o", ms=4, color="#6a4c93")
    axes[0].axhline(0.0, color="black", lw=0.8)
    axes[0].set_ylabel("neutron skin (fm)")
    axes[0].grid(axis="y", alpha=0.25)
    axes[1].plot(x, binding, "o", ms=4, color="#2d6f9f")
    axes[1].set_ylabel("binding per nucleon (MeV)")
    axes[1].set_xlabel("calculation")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].set_xticks(x, labels, rotation=75, ha="right", fontsize=8)
    fig.savefig(output / "summary_nuclear_observables.png", dpi=160)
    plt.close(fig)


def main(root: str | Path | None = None, output: str | Path | None = None) -> int:
    """Render saved results beneath ``root`` using the established PNG names."""
    root = Path.cwd() if root is None else Path(root).resolve()
    output = root / "img" if output is None else Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rows: list[tuple[str, dict]] = []
    for path in result_dirs(root):
        data = json.loads((path / "result.json").read_text(encoding="utf-8"))
        density_plot(path, data, output)
        rows.append((path.name, data))
    if rows:
        summary_plot(rows, output)
        summary_radii(rows, output)
        summary_energy_components(rows, output)
        summary_center_of_mass(rows, output)
        summary_particle_numbers(rows, output)
        summary_single_particle_levels(rows, output)
        summary_pairing(rows, output)
        summary_nuclear_observables(rows, output)
    print(f"Wrote {len(rows)} density plots and summary plots to {output}")
    return 0

