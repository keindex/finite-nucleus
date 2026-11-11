#!/usr/bin/env python3
"""Typeset verified RHFB equations deterministically for the presentation."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "presentations/rhfb_delta/assets"


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    equations = {
        "delta_lagrangian": (r"$\mathcal{L}_{\delta,\mathrm{int}}=-g_\delta\bar\psi\,\vec\tau\!\cdot\!\vec\delta\,\psi$", "#6541A4"),
        "energy_total": (r"$E=E_{\mathrm{ph}}+E_{\mathrm{pair},n}+E_{\mathrm{pair},p}+E_{\mathrm{CM}}$", "#18263D"),
        "binding_total": (r"$B(Z,N)=-E_{\mathrm{with\ microscopic\ CM}}(Z,N)$", "#6541A4"),
        "s2n_definition": (r"$S_{2n}(Z,N)=B(Z,N)-B(Z,N-2)$", "#6541A4"),
        "s2p_definition": (r"$S_{2p}(Z,N)=B(Z,N)-B(Z-2,N)$", "#23776C"),
    }
    for name, (equation, color) in equations.items():
        fig = plt.figure(figsize=(11, 1.1), facecolor="none")
        fig.text(.5, .5, equation, ha="center", va="center", fontsize=31, color=color)
        fig.savefig(OUTPUT / f"{name}.png", dpi=220, transparent=True)
        plt.close(fig)
    print(f"Created {len(equations)} equation assets in {OUTPUT}")


if __name__ == "__main__":
    main()
