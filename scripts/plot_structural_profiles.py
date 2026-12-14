#!/usr/bin/env python3
"""Plot the appendix structural profiles from saved measurements.

The 20 positions of all five structural profiles are retained. No smoothing, new inference, or uncertainty estimates are
introduced. Outputs are sized for a single manuscript column.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "results/figure_data/biological"
BLUE = "#77A4CB"
CORAL = "#E59679"
PROFILE_STYLES = (
    ("human_high_mrl_anchor", "High-MRL anchor", "#88ABA1", (0, (4, 2))),
    ("human_low_mrl_anchor", "Low-MRL anchor", "#BA98A4", (0, (4, 2))),
    ("natural_reference", "Natural reference", "#989FA8", (0, (1.5, 1.7))),
    ("utrmar_unguided", "UTRMAR unguided", BLUE, "-"),
    ("utrmar_guided", "UTRMAR guided", CORAL, "-"),
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def style_axis(axis: plt.Axes, grid_axis: str) -> None:
    axis.set_facecolor("white")
    axis.set_axisbelow(True)
    axis.grid(axis=grid_axis, color="#EAE8E5", linewidth=0.55)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color("#AAA6A0")
        axis.spines[side].set_linewidth(0.65)
    axis.tick_params(colors="black", length=2.5, width=0.6, pad=3)


def save_figure(fig: plt.Figure, directory: Path, name: str, dpi: int) -> dict:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    # Check labels, ticks, and legends against the actual export canvas.
    artists = list(fig.legends) + list(fig.texts)
    for axis in fig.axes:
        artists.extend([axis.xaxis.label, axis.yaxis.label])
        artists.extend(axis.get_xticklabels() + axis.get_yticklabels())
    outside = []
    for artist in artists:
        if not artist.get_visible():
            continue
        box = artist.get_window_extent(renderer)
        if box.width == 0 or box.height == 0:
            continue
        if (box.x0 < -1 or box.y0 < -1 or box.x1 > fig.bbox.x1 + 1
                or box.y1 > fig.bbox.y1 + 1):
            outside.append(str(getattr(artist, "get_text", lambda: "legend")()))
    if outside:
        raise ValueError(f"Text outside {name} canvas: {outside}")
    for extension in ("pdf", "png"):
        fig.savefig(directory / f"{name}.{extension}", dpi=dpi, facecolor="white")
    fig.savefig(directory / f"{name}_preview.png", dpi=200, facecolor="white")
    dimensions = fig.get_size_inches().tolist()
    plt.close(fig)
    return {"size_inches": dimensions, "text_inside_canvas": True}


def plot_profiles(rows: list[dict[str, str]], output: Path, dpi: int) -> dict:
    expected_groups = {item[0] for item in PROFILE_STYLES}
    if {row["group"] for row in rows} != expected_groups or len(rows) != 100:
        raise ValueError("Expected five complete profiles with twenty positions each.")
    fig, axis = plt.subplots(figsize=(3.75, 2.95))
    fig.subplots_adjust(left=0.155, right=0.98, bottom=0.18, top=0.815)
    style_axis(axis, "y")
    handles = []
    audit = {}
    for group, label, color, linestyle in PROFILE_STYLES:
        selected = sorted((r for r in rows if r["group"] == group),
                          key=lambda r: int(r["position"]))
        x = np.array([int(row["position"]) for row in selected])
        y = np.array([float(row["mean_unpaired_probability"]) for row in selected])
        np.testing.assert_array_equal(x, np.arange(-20, 0))
        if not np.isfinite(y).all() or not ((y >= 0) & (y <= 1)).all():
            raise ValueError(f"Invalid probability values for {group}")
        is_generated = group.startswith("utrmar")
        line, = axis.plot(
            x, y, color=color, linestyle=linestyle,
            linewidth=1.65 if is_generated else 1.15,
            marker="o" if is_generated else None,
            markersize=2.65, markeredgewidth=0,
            markevery=[0, 3, 6, 9, 12, 15, 19],
            solid_capstyle="round", dash_capstyle="round",
            zorder=4 if is_generated else 3,
        )
        np.testing.assert_array_equal(line.get_xdata(), x)
        np.testing.assert_array_equal(line.get_ydata(), y)
        handles.append(Line2D([], [], color=color, linestyle=linestyle,
                              linewidth=1.65 if is_generated else 1.15,
                              marker="o" if is_generated else None,
                              markersize=2.65, markeredgewidth=0, label=label))
        audit[group] = {"positions": x.tolist(), "values": y.tolist()}
    axis.set_xlim(-20.4, -0.6)
    axis.set_ylim(0.40, 0.90)
    axis.set_xticks([-20, -15, -10, -5, -1])
    axis.set_yticks(np.arange(0.4, 0.91, 0.1))
    axis.set_xlabel("Position upstream of start codon (nt)", labelpad=5)
    axis.set_ylabel("Mean unpaired probability", labelpad=5)
    fig.legend(handles=handles[:3], loc="upper center", bbox_to_anchor=(0.52, 0.99),
               ncol=3, frameon=False, fontsize=6.9, handlelength=1.8,
               columnspacing=0.85, handletextpad=0.5, borderaxespad=0)
    fig.legend(handles=handles[3:], loc="upper center", bbox_to_anchor=(0.52, 0.918),
               ncol=2, frameon=False, fontsize=7.2, handlelength=2.0,
               columnspacing=1.5, handletextpad=0.5, borderaxespad=0)
    return {**save_figure(fig, output, "proximal_unpaired_probability", dpi),
            "plotted_profiles": audit, "data_points_preserved": 100,
            "encoding": "Original unsmoothed line profiles; markers on selected observed positions."}



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--output-dir', type=Path, default=ROOT/'figures')
    parser.add_argument('--dpi', type=int, default=600)
    args=parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8.2,
        'xtick.labelsize':7.6,'ytick.labelsize':7.6,'pdf.fonttype':42,'ps.fonttype':42,
        'figure.facecolor':'white','savefig.facecolor':'white'})
    plot_profiles(read_csv(args.data_dir/'proximal_structure_profile.csv'),args.output_dir,args.dpi)

if __name__ == '__main__':
    main()
