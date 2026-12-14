#!/usr/bin/env python3
"""Replot the paper's 3+2 guidance-sensitivity panels from saved CSV results.

Dependencies: matplotlib (no model checkpoints, torch, or pandas required).
Run from any directory: python plot_guidance_sensitivity_main.py
The input CSVs are kept separate: the two experiments have different measured
values at the default configuration. No values are pooled or overwritten.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnchoredOffsetbox, DrawingArea, HPacker, TextArea
from matplotlib.ticker import FormatStrFormatter


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SINGLE = ROOT / "results/figure_data/sensitivity/sweep_summary.csv"
DEFAULT_JOINT = ROOT / "results/figure_data/sensitivity/interaction_summary.csv"
MRL_COLOR = "#CC7C85"
CORR_COLOR = "#D7B778"
AXIS_COLOR = "black"
START_COLORS = {0.1: "#4C8FD3", 0.3: "#E46B69", 0.5: "#E6AC46"}
TEMP_MARKERS = {0.5: "s", 1.0: "X", 2.0: "o"}
SCALE_SIZES = {10.0: 18, 20.0: 42, 40.0: 76}
DEFAULT = (20.0, 0.3, 1.0)


def load_rows(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    numeric = (
        "guidance_scale", "guidance_start_filled_fraction", "guidance_temperature",
        "sequence_count", "independent_mrl_mean", "four_mer_corr", "mfe_mean",
        "unique_sequence_ratio", "parameter_value",
    )
    for row in rows:
        for key in numeric:
            if key in row:
                row[key] = float(row[key])
    return rows


def config(row: dict) -> tuple[float, float, float]:
    return (
        row["guidance_scale"], row["guidance_start_filled_fraction"],
        row["guidance_temperature"],
    )


def validate_inputs(single: list[dict], joint: list[dict]) -> None:
    expected = set(itertools.product((10.0, 20.0, 40.0), (0.1, 0.3, 0.5), (0.5, 1.0, 2.0)))
    if len(joint) != 27 or {config(row) for row in joint} != expected:
        raise ValueError("The joint CSV must contain each of the 27 configurations exactly once.")
    sweeps = {
        "guidance_scale": {0, 5, 10, 20, 40},
        "start_fraction": {0, 0.1, 0.3, 0.5, 0.7},
        "guidance_temperature": {0.5, 1, 2, 4},
    }
    for name, values in sweeps.items():
        rows = [row for row in single if row["sweep_name"] == name]
        if len(rows) != len(values) or {row["parameter_value"] for row in rows} != values:
            raise ValueError(f"Unexpected or repeated settings for {name}.")
        if sum(config(row) == DEFAULT for row in rows) != 1:
            raise ValueError(f"Expected one default configuration in {name}.")
    if any(row["sequence_count"] != 1000 for row in single + joint):
        raise ValueError("The figure caption assumes 1,000 sequences per setting.")


def style_axis(axis: plt.Axes) -> None:
    axis.set_facecolor("white")
    axis.grid(color="#E9E8E6", linewidth=0.6)
    axis.set_axisbelow(True)
    for spine in axis.spines.values():
        spine.set_color("#B9B6B2")
        spine.set_linewidth(0.65)
    axis.tick_params(length=2.7, width=0.65, pad=3)


def mark_default(
    axis: plt.Axes, x: float, y: float, *, marker: str, color: str,
    size: float = 42,
) -> None:
    """Highlight the existing marker with a black edge, preserving its encoding."""
    axis.scatter(
        [x], [y], marker=marker, s=size, facecolor=color,
        edgecolor="black", linewidth=0.8, alpha=0.95, zorder=8,
    )


def plot_individual(fig: plt.Figure, single: list[dict]) -> None:
    grid = fig.add_gridspec(
        1, 3, left=0.078, right=0.91, bottom=0.68, top=0.935, wspace=0.13,
    )
    names = ("guidance_scale", "start_fraction", "guidance_temperature")
    titles = ("Scale", "Start fraction", "Temperature")
    for index, (name, title) in enumerate(zip(names, titles)):
        axis = fig.add_subplot(grid[0, index])
        twin = axis.twinx()
        rows = sorted(
            (row for row in single if row["sweep_name"] == name),
            key=lambda row: row["parameter_value"],
        )
        x = [row["parameter_value"] for row in rows]
        style_axis(axis)
        axis.plot(
            x, [row["independent_mrl_mean"] for row in rows],
            color=MRL_COLOR, linewidth=1.1, alpha=0.56,
        )
        axis.scatter(
            x, [row["independent_mrl_mean"] for row in rows],
            s=42, marker="o", facecolor=MRL_COLOR, edgecolor="white",
            linewidth=0.4, alpha=0.95, zorder=3,
        )
        twin.plot(
            x, [row["four_mer_corr"] for row in rows],
            color=CORR_COLOR, linewidth=1.1, alpha=0.56,
        )
        twin.scatter(
            x, [row["four_mer_corr"] for row in rows],
            s=42, marker="s", facecolor=CORR_COLOR, edgecolor="white",
            linewidth=0.4, alpha=0.95, zorder=3,
        )
        axis.set_ylim(5.38, 6.10)
        axis.set_yticks([5.4, 5.6, 5.8, 6.0])
        twin.set_ylim(0.49, 0.97)
        twin.set_yticks([0.5, 0.7, 0.9])
        axis.tick_params(axis="y", colors=AXIS_COLOR, labelleft=index == 0)
        twin.tick_params(axis="y", colors=AXIS_COLOR, labelright=index == 2, length=2.7, pad=3)
        for spine in twin.spines.values():
            spine.set_visible(False)
        twin.set_zorder(axis.get_zorder() + 1)
        twin.patch.set_visible(False)
        ticks = {"guidance_scale": [0, 10, 20, 40],
                 "start_fraction": [0, 0.3, 0.5, 0.7]}.get(name, x)
        axis.set_xticks(ticks, [f"{value:g}" for value in ticks])
        if name == "guidance_temperature":
            # Keep the neighboring 0.5 and 1 tick labels distinct at column width.
            axis.get_xticklabels()[0].set_horizontalalignment("right")
        axis.margins(x=0.09)
        axis.set_xlabel(title, labelpad=4)
        if index == 0:
            axis.set_ylabel("Mean MRL", color=AXIS_COLOR, labelpad=4)
        if index == 2:
            twin.set_ylabel("4-mer corr.", color=AXIS_COLOR, labelpad=4)
        default = next(row for row in rows if config(row) == DEFAULT)
        # Place the outline in the foreground without changing its MRL coordinates.
        default_y = twin.transData.inverted().transform(
            axis.transData.transform((default["parameter_value"], default["independent_mrl_mean"]))
        )[1]
        mark_default(twin, default["parameter_value"], default_y,
                     marker="o", color=MRL_COLOR)


def plot_joint(fig: plt.Figure, joint: list[dict]) -> None:
    grid = fig.add_gridspec(
        1, 2, left=0.078, right=0.985, bottom=0.105, top=0.565, wspace=0.12,
    )
    default = next(row for row in joint if config(row) == DEFAULT)
    for index in range(2):
        axis = fig.add_subplot(grid[0, index])
        x_value = (
            (lambda row: row["four_mer_corr"])
            if index == 0 else (lambda row: -row["mfe_mean"])
        )
        style_axis(axis)
        for start, temperature in itertools.product(START_COLORS, TEMP_MARKERS):
            rows = sorted(
                (row for row in joint if
                 row["guidance_start_filled_fraction"] == start
                 and row["guidance_temperature"] == temperature),
                key=lambda row: row["guidance_scale"],
            )
            axis.plot(
                [x_value(row) for row in rows],
                [row["independent_mrl_mean"] for row in rows],
                color=START_COLORS[start], linewidth=1.1, alpha=0.56, zorder=2,
            )
            for row in rows:
                axis.scatter(
                    x_value(row), row["independent_mrl_mean"],
                    s=SCALE_SIZES[row["guidance_scale"]],
                    marker=TEMP_MARKERS[temperature], facecolor=START_COLORS[start],
                    edgecolor="white", linewidth=0.4, alpha=0.95, zorder=3,
                )
        mark_default(
            axis, x_value(default), default["independent_mrl_mean"],
            marker=TEMP_MARKERS[default["guidance_temperature"]],
            color=START_COLORS[default["guidance_start_filled_fraction"]],
            size=SCALE_SIZES[default["guidance_scale"]],
        )
        axis.set_ylim(5.75, 6.075)
        axis.set_yticks([5.8, 5.9, 6.0])
        axis.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        if index == 0:
            axis.set_ylabel("Mean MRL", labelpad=5)
            axis.set_xlim(0.46, 0.95)
            axis.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9])
            axis.set_xlabel("4-mer correlation", labelpad=5)
        else:
            axis.tick_params(labelleft=False)
            axis.set_xlim(11.65, 16.65)
            axis.set_xticks([12, 13, 14, 15, 16])
            axis.set_xlabel(r"$-$MFE (kcal/mol)", labelpad=5)


def add_legends(fig: plt.Figure) -> None:
    top_handles = [
        Line2D([], [], color=MRL_COLOR, marker="o", markersize=5, linewidth=1.1, label="Mean MRL"),
        Line2D([], [], color=CORR_COLOR, marker="s", markersize=5, linewidth=1.1, label="4-mer corr."),
        Line2D([], [], linestyle="none", marker="o", markersize=5.5,
               markerfacecolor="#C6C3C0", markeredgecolor="black", markeredgewidth=0.8,
               label="Default"),
    ]
    fig.legend(
        handles=top_handles, ncol=3, loc="center right", bbox_to_anchor=(0.99, 0.975),
        frameon=False, handlelength=1.3, columnspacing=1.1, handletextpad=0.45,
        borderaxespad=0, fontsize=9.5,
    )

    def legend_item(value: float, color: str, marker: str | None = None,
                    size: float = 5.5) -> HPacker:
        icon = DrawingArea(16, 11, 0, 0)
        if marker is None:
            icon.add_artist(Line2D([1, 15], [5.5, 5.5], color=color, linewidth=1.6))
        else:
            icon.add_artist(Line2D([8], [5.5], linestyle="none", marker=marker,
                                  color=color, markersize=size))
        label = TextArea(f"{value:g}", textprops={"fontsize": 9.5, "color": "#41403E"})
        return HPacker(children=[icon, label], align="center", pad=0, sep=2)

    def legend_group(title: str, items: list) -> HPacker:
        heading = TextArea(title, textprops={"fontsize": 9.5, "color": "#41403E"})
        return HPacker(children=[heading, *items], align="center", pad=0, sep=5)

    groups = [
        legend_group("Start", [legend_item(value, color) for value, color in START_COLORS.items()]),
        legend_group(r"$\tau_g$", [legend_item(value, "#82807D", marker)
                                 for value, marker in TEMP_MARKERS.items()]),
        legend_group("Scale", [legend_item(value, "#82807D", "o", size ** 0.5)
                               for value, size in SCALE_SIZES.items()]),
    ]
    compact_legend = AnchoredOffsetbox(
        loc="center", child=HPacker(children=groups, align="center", pad=0, sep=16),
        bbox_to_anchor=(0.53, 0.022), bbox_transform=fig.transFigure,
        frameon=False, pad=0, borderpad=0,
    )
    fig.add_artist(compact_legend)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--single-factor", type=Path, default=DEFAULT_SINGLE)
    parser.add_argument("--joint", type=Path, default=DEFAULT_JOINT)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures")
    parser.add_argument("--dpi", type=int, default=600)
    args = parser.parse_args()
    single, joint = load_rows(args.single_factor), load_rows(args.joint)
    validate_inputs(single, joint)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11,
        "axes.labelsize": 11, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
        "legend.fontsize": 9.5, "figure.facecolor": "white", "savefig.facecolor": "white",
        "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": True,
    })
    fig = plt.figure(figsize=(7.0, 6.6))
    fig.text(0.015, 0.967, "(a)  Reward–naturalness trade-off", fontsize=11.5, fontweight="semibold")
    fig.text(0.015, 0.59, "(b)  Effects of parameter combinations", fontsize=11.5, fontweight="semibold")
    plot_individual(fig, single)
    plot_joint(fig, joint)
    add_legends(fig)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = args.output_dir / "guidance_sensitivity_main"
    for extension in ("pdf", "png"):
        fig.savefig(stem.with_suffix(f".{extension}"), dpi=args.dpi)
    fig.savefig(args.output_dir / "guidance_sensitivity_main_preview.png", dpi=180)
    plt.close(fig)
    provenance = {
        "script": str(Path(__file__).resolve()),
        "inputs": [{"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                   for path in (args.single_factor, args.joint)],
        "joint_configurations": len(joint), "sequences_per_configuration": 1000,
        "individual_default": next(row for row in single if config(row) == DEFAULT),
        "joint_default": next(row for row in joint if config(row) == DEFAULT),
        "note": "Independent saved sweeps; no pooling, smoothing, or replacement of measurements.",
    }
    stem.with_suffix(".json").write_text(json.dumps(provenance, indent=2) + "\n")
    for extension in ("pdf", "png", "json"):
        print(stem.with_suffix(f".{extension}"))


if __name__ == "__main__":
    main()
