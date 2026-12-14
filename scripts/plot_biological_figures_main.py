#!/usr/bin/env python3
"""Redraw paper Figures 3 and 4 from saved biological-analysis CSVs.

Requires matplotlib and numpy. No inference, model checkpoints, or GPU needed.
Figure 3 uses violins for AUG counts and paired horizontal bars for 3-mers.
The original ten 3-mers, group order, sequence scores, and group labels are kept.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
BIO_DIR = ROOT / "results/figure_data/biological"
CONSTRAINT_DIR = ROOT / "results/figure_data/constraints"
GROUP_ORDER = (
    "human_high_mrl_anchor", "human_low_mrl_anchor", "natural_reference",
    "utrmar_unguided", "utrmar_guided",
)
GROUP_LABELS = (
    "High-MRL anchor", "Low-MRL anchor", "Natural reference",
    "UTRMAR unguided", "UTRMAR guided",
)
BLUE = "#77A4CB"
CORAL = "#E59679"
GRAY = "#B4B9C1"
GROUP_COLORS = ("#88ABA1", "#BA98A4", GRAY, BLUE, CORAL)
CONSTRAINT_GROUPS = (
    ("unconstrained_unguided", "top_like_constrained_unguided", "top_like_constrained_guided"),
    ("unconstrained_unguided", "kozak_constrained_unguided", "kozak_constrained_guided"),
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def style_axis(axis: plt.Axes, grid: str = "y") -> None:
    axis.set_facecolor("white")
    axis.set_axisbelow(True)
    axis.grid(axis=grid, color="#E9E8E6", linewidth=0.65)
    for side in ("left", "bottom"):
        axis.spines[side].set_color("#B8B5B1")
        axis.spines[side].set_linewidth(0.65)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.tick_params(colors="black", length=2.5, width=0.65, pad=3)


def save_figure(fig: plt.Figure, output: Path, name: str, dpi: int) -> None:
    for extension in ("pdf", "png"):
        path = output / f"{name}.{extension}"
        fig.savefig(path, dpi=dpi, facecolor="white")
        print(path)
    fig.savefig(output / f"{name}_preview.png", dpi=180, facecolor="white")
    plt.close(fig)


def count_frequencies(rows: list[dict]) -> list[dict]:
    if {row["group"] for row in rows} != set(GROUP_ORDER):
        raise ValueError("Unexpected biological-analysis groups.")
    result = []
    for metric in ("aug_total_count", "proximal_aug_count"):
        maximum = max(int(row[metric]) for row in rows)
        for group in GROUP_ORDER:
            values = [int(row[metric]) for row in rows if row["group"] == group]
            if not values or min(values) < 0:
                raise ValueError("AUG counts must be nonnegative and each group nonempty.")
            counts = Counter(values)
            for count in range(maximum + 1):
                result.append({
                    "metric": metric, "group": group, "aug_count": count,
                    "sequence_count": counts[count], "group_size": len(values),
                    "fraction": counts[count] / len(values),
                })
    return result


def draw_count_panel(axis: plt.Axes, rows: list[dict], metric: str,
                     title: str) -> None:
    arrays = [np.array([int(row[metric]) for row in rows if row["group"] == group])
              for group in GROUP_ORDER]
    maximum = max(int(values.max()) for values in arrays)
    style_axis(axis)
    violin = axis.violinplot(arrays, positions=range(5), widths=0.88,
                            showmeans=False, showmedians=False, showextrema=False,
                            points=400, bw_method="scott")
    for body, color in zip(violin["bodies"], GROUP_COLORS):
        body.set_facecolor(color)
        body.set_edgecolor(color)
        body.set_linewidth(0.85)
        body.set_alpha(0.87)
    labels = ("High\nMRL", "Low\nMRL", "Natural", "Unguided", "Guided")
    axis.set_xticks(range(5), labels, fontsize=8.5)
    axis.tick_params(axis="x", length=0, pad=6)
    axis.set_xlim(-0.55, 4.55)
    axis.set_ylim(-0.12, maximum + 0.25)
    axis.set_yticks(range(maximum + 1))
    axis.set_ylabel("AUG count", labelpad=4)
    axis.set_title(title, fontsize=11, pad=8)


def plot_figure3(aug_rows: list[dict], kmer_rows: list[dict], output: Path,
                 dpi: int, window: int) -> dict:
    frequencies = count_frequencies(aug_rows)
    # Same selection and order as plot_kmer_top_hits in the original analysis.
    selected = [row for row in kmer_rows if row["direction_consistent"].lower() == "true"][:10]
    if len(selected) != 10:
        raise ValueError("Expected ten direction-consistent 3-mers.")
    fig = plt.figure(figsize=(7.0, 6.7))
    fig.text(0.015, 0.97, "(a)  AUG count distributions", fontsize=12, fontweight="semibold")
    top = fig.add_gridspec(1, 2, left=0.075, right=0.985, bottom=0.61,
                          top=0.90, wspace=0.16)
    draw_count_panel(fig.add_subplot(top[0, 0]), aug_rows, "aug_total_count", "Entire 5′UTR")
    draw_count_panel(fig.add_subplot(top[0, 1]), aug_rows, "proximal_aug_count", f"Proximal {window} nt")
    fig.text(0.015, 0.51, "(b)  Proximal 3-mer enrichment", fontsize=12, fontweight="semibold")
    bottom = fig.add_gridspec(1, 1, left=0.10, right=0.985, bottom=0.075, top=0.435)
    axis = fig.add_subplot(bottom[0, 0])
    positions = np.arange(len(selected))
    style_axis(axis, grid="x")
    for offset, field, color in (
        (-0.145, "high_vs_low_log2_enrichment", BLUE),
        (0.145, "guided_vs_unguided_log2_enrichment", CORAL),
    ):
        axis.barh(positions + offset, [float(row[field]) for row in selected],
                  height=0.24, color=color, edgecolor="none", alpha=0.82, zorder=3)
    axis.axvline(0, color="#696865", linewidth=0.85, zorder=2)
    axis.set_yticks(positions, [row["kmer"] for row in selected], fontfamily="DejaVu Sans Mono")
    axis.tick_params(axis="y", length=0)
    axis.set_ylim(len(selected) - 0.4, -0.6)
    axis.set_xlim(-4.05, 0.80)
    axis.set_xticks([-4, -3, -2, -1, 0, 0.5])
    axis.set_xticklabels(["−4", "−3", "−2", "−1", "0", "0.5"])
    fig.text(0.54, 0.015, r"$\log_2$ enrichment", ha="center", fontsize=10.5)
    fig.legend(
        handles=[Patch(facecolor=BLUE, alpha=0.82, label="High vs. low MRL"),
                 Patch(facecolor=CORAL, alpha=0.82, label="Guided vs. unguided")],
        ncol=2, loc="center right", bbox_to_anchor=(0.985, 0.475), frameon=False,
        handlelength=1.3, columnspacing=1.5, borderaxespad=0, fontsize=9.5,
    )
    save_figure(fig, output, "biological_patterns_main", dpi)
    with (output / "biological_patterns_count_frequencies.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(frequencies[0]))
        writer.writeheader()
        writer.writerows(frequencies)
    return {"top_3mers": [row["kmer"] for row in selected],
            "group_sizes": dict(Counter(row["group"] for row in aug_rows)),
            "count_encoding": "Scott-bandwidth violins restricted to the observed count range.",
            "enrichment_encoding": "Paired horizontal bars on one continuous linear axis; original values and ordering."}


def plot_figure4(rows: list[dict], summaries: list[dict], output: Path, dpi: int) -> dict:
    expected = {group for experiment in CONSTRAINT_GROUPS for group in experiment}
    if {row["group"] for row in rows} != expected:
        raise ValueError("Unexpected constraint-experiment groups.")
    arrays = {group: np.array([float(row["independent_mrl"]) for row in rows
                              if row["group"] == group]) for group in expected}
    for summary in summaries:
        values = arrays[summary["group"]]
        if len(values) != int(summary["sequence_count"]):
            raise ValueError("Sequence counts differ from the original summary.")
        if not np.isclose(values.mean(), float(summary["independent_mrl_mean"]), atol=1e-10, rtol=0):
            raise ValueError("Computed mean differs from the original summary.")
    if any(len(values) != 1000 for values in arrays.values()):
        raise ValueError("The caption assumes 1,000 sequences per group.")
    for row in rows:
        if row["constraint"]:
            start = int(row["constraint_start_zero_based"])
            if row["sequence"][start:start + len(row["constraint"])] != row["constraint"]:
                raise ValueError("A saved sequence violates its named constraint.")
    fig = plt.figure(figsize=(7.0, 3.3))
    grid = fig.add_gridspec(1, 2, left=0.085, right=0.985, bottom=0.19, top=0.82, wspace=0.14)
    titles = ("(a)  5′TOP-like prefix", "(b)  Kozak-compatible suffix")
    motifs = ("CUUUUC", "AAAACC")
    labels = ("Unconstrained\nunguided", "Constrained\nunguided", "Constrained\nguided")
    for index, (groups, title, motif) in enumerate(zip(CONSTRAINT_GROUPS, titles, motifs)):
        axis = fig.add_subplot(grid[0, index])
        style_axis(axis)
        data = [arrays[group] for group in groups]
        violin = axis.violinplot(data, positions=[0, 1, 2], widths=0.76,
                                  showmeans=False, showmedians=False, showextrema=False,
                                  points=200, bw_method="scott")
        for body, color in zip(violin["bodies"], (BLUE, GRAY, CORAL)):
            body.set_facecolor(color)
            body.set_edgecolor(color)
            body.set_linewidth(0.85)
            body.set_alpha(0.60)
        means = [float(values.mean()) for values in data]
        for x, values in enumerate(data):
            q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75])
            axis.vlines(x, q1, q3, color="#66635E", linewidth=0.9, alpha=0.9, zorder=4)
            axis.hlines(median, x - 0.055, x + 0.055, color="#575551", linewidth=1, zorder=5)
        axis.scatter([0, 1, 2], means, s=14, color="#343331", edgecolors="none", zorder=6)
        axis.set_xlim(-0.53, 2.53)
        axis.set_ylim(2.35, 6.80)
        axis.set_yticks([3, 4, 5, 6])
        axis.set_xticks([0, 1, 2], labels, fontsize=9.5)
        axis.tick_params(axis="x", length=0, pad=6)
        if index == 0:
            axis.set_ylabel("Independent predicted MRL", labelpad=5)
        else:
            axis.tick_params(labelleft=False)
        position = axis.get_position()
        fig.text(position.x0, 0.95, title, fontsize=11.5, fontweight="semibold")
        fig.text((position.x0 + position.x1) / 2, 0.86, motif,
                  fontsize=11, ha="center", fontfamily="DejaVu Sans Mono", color="#62605C")
    save_figure(fig, output, "biological_constraints_main", dpi)
    return {"group_means": {group: float(values.mean()) for group, values in arrays.items()},
            "constraint_satisfaction_verified": True,
            "violin_bandwidth": "Scott; identical rule to the original matplotlib violinplot",
            "summary_markers": "Black dots show means; thin vertical segments span Q1-Q3 and horizontal ticks show medians."}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bio-dir", type=Path, default=BIO_DIR)
    parser.add_argument("--constraint-dir", type=Path, default=CONSTRAINT_DIR)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures")
    parser.add_argument("--dpi", type=int, default=600)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10.5, "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
        "figure.facecolor": "white", "savefig.facecolor": "white",
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    inputs = [args.bio_dir / "uaug_per_sequence.csv", args.bio_dir / "proximal_kmer_enrichment_3mer.csv",
              args.bio_dir / "run_summary.json", args.constraint_dir / "per_sequence_metrics.csv",
              args.constraint_dir / "group_summary.csv"]
    window = int(json.loads(inputs[2].read_text())["analysis_window"])
    figure3 = plot_figure3(read_csv(inputs[0]), read_csv(inputs[1]), args.output_dir, args.dpi, window)
    figure4 = plot_figure4(read_csv(inputs[3]), read_csv(inputs[4]), args.output_dir, args.dpi)
    provenance = {
        "original_plotting_sources": ["analyze_biological_significance_human_25to100.py",
                                      "evaluate_biological_constraint_guidance_human_50nt.py"],
        "inputs": [{"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                   for path in inputs],
        "figure3": figure3, "figure4": figure4,
        "saved_metadata_note": (
            "The saved unconstrained_unguided rows have guidance_enabled=True, whereas the current "
            "generation source explicitly passes guidance_enabled=False for this group. "
            "Plots retain the original group names and numerical results; metadata was not rewritten."
        ),
    }
    (args.output_dir / "biological_figures_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    main()
