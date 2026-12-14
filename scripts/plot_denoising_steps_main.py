#!/usr/bin/env python3
"""Restyle Figure 5 from its original saved sequence scores and bootstrap CIs.

Only presentation changes: retain the five step settings, both generation modes,
all MRL observations, standard 1.5-IQR boxplot whiskers, original set-level
correlations and the saved 2.5/97.5-percentile bootstrap bounds. No model inference
or new resampling is performed. Requires matplotlib and numpy.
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
from matplotlib.patches import Patch
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "results/figure_data/denoising"
STEPS = (1, 2, 5, 10, 50)
MODES = ("unguided", "guided")
COLORS = {"unguided": "#77A4CB", "guided": "#E59679"}
EDGES = {"unguided": "#587F9F", "guided": "#B9755D"}
NAME = "denoising_steps_mrl_box_4mer_ci_line"


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def load_data(directory):
    paths = {"sequences": directory / "all_per_sequence_metrics.csv",
             "summary": directory / "step_summary.csv",
             "ci": directory / "denoising_steps_4mer_bootstrap_summary.csv",
             "bootstrap": directory / "denoising_steps_4mer_bootstrap.csv"}
    rows = {key: read_csv(path) for key, path in paths.items()}
    summary = {row["setting_id"]: row for row in rows["summary"]}
    ci = {row["setting_id"]: row for row in rows["ci"]}
    expected = {f"{mode}_steps_{step}" for step in STEPS for mode in MODES}
    if set(summary) != expected or set(ci) != expected:
        raise ValueError("Expected exactly the original ten settings.")
    arrays = {}
    audit = []
    for step in STEPS:
        for mode in MODES:
            key = f"{mode}_steps_{step}"
            arrays[key] = np.array([float(row["independent_mrl"]) for row in rows["sequences"]
                                    if row["setting_id"] == key])
            samples = np.array([float(row["four_mer_corr_bootstrap"]) for row in rows["bootstrap"]
                                 if row["setting_id"] == key])
            values = arrays[key]
            if len(values) != int(summary[key]["sequence_count"]) or len(values) != 1000:
                raise ValueError(f"Unexpected sequence count for {key}")
            if not np.isfinite(values).all() or not np.isfinite(samples).all():
                raise ValueError(f"Non-finite input for {key}")
            np.testing.assert_allclose(values.mean(), float(summary[key]["independent_mrl_mean"]),
                                       rtol=0, atol=1e-12)
            np.testing.assert_allclose(np.median(values), float(summary[key]["independent_mrl_median"]),
                                       rtol=0, atol=1e-12)
            np.testing.assert_allclose(float(ci[key]["original_four_mer_corr"]),
                                       float(summary[key]["four_mer_corr"]), rtol=0, atol=1e-12)
            if len(samples) != int(ci[key]["num_bootstrap"]) or len(samples) != 1000:
                raise ValueError(f"Unexpected bootstrap count for {key}")
            bounds = [float(ci[key]["bootstrap_p025"]), float(ci[key]["bootstrap_p975"])]
            np.testing.assert_allclose(np.quantile(samples, [.025, .975]), bounds,
                                       rtol=0, atol=1e-12)
            audit.append({"setting_id": key, "sequence_count": len(values),
                          "mrl_mean": float(values.mean()), "mrl_median": float(np.median(values)),
                          "four_mer_corr": float(ci[key]["original_four_mer_corr"]),
                          "bootstrap_95_ci": bounds, "num_bootstrap": len(samples)})
    provenance = {"inputs": {key: {"path": str(path),
                                   "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                              for key, path in paths.items()},
                  "settings": audit,
                  "preserved": "All sequence scores, original correlations, and saved bootstrap percentile bounds.",
                  "boxplot": "Median and quartiles; 1.5-IQR whiskers; all outliers shown.",
                  "x_axis": "Equally spaced categorical step settings, as in the original figure."}
    return arrays, ci, provenance


def style_axis(axis):
    axis.set_facecolor("white")
    axis.set_axisbelow(True)
    axis.grid(axis="y", color="#E9E8E6", linewidth=.50)
    for side in ("left", "bottom"):
        axis.spines[side].set_color("#B8B5B1")
        axis.spines[side].set_linewidth(.55)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    axis.tick_params(colors="black", length=2.3, width=.55, pad=3)
    axis.set_xlim(-.55, 4.55)
    axis.set_xticks(np.arange(len(STEPS)), [str(step) for step in STEPS])


def plot(arrays, ci, output, dpi):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8,
        "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "figure.facecolor": "white", "savefig.facecolor": "white",
    })
    fig = plt.figure(figsize=(3.9, 4.4))
    top = fig.add_axes([.14, .56, .83, .345])
    bottom = fig.add_axes([.14, .12, .83, .315], sharex=top)
    for axis in (top, bottom):
        style_axis(axis)

    positions, values, modes = [], [], []
    for x, step in enumerate(STEPS):
        for offset, mode in zip((-.16, .16), MODES):
            positions.append(x+offset)
            values.append(arrays[f"{mode}_steps_{step}"])
            modes.append(mode)
    boxes = top.boxplot(
        values, positions=positions, widths=.245, patch_artist=True,
        manage_ticks=False, whis=1.5, showfliers=True,
        medianprops={"color": "#33404B", "linewidth": .9},
        whiskerprops={"color": "#818992", "linewidth": .6},
        capprops={"color": "#818992", "linewidth": .6},
        flierprops={"marker": "o", "markersize": 1.35, "markerfacecolor": "none",
                    "markeredgecolor": "#7D858E", "markeredgewidth": .30, "alpha": .42},
    )
    for patch, mode in zip(boxes["boxes"], modes):
        patch.set_facecolor(COLORS[mode])
        patch.set_edgecolor(EDGES[mode])
        patch.set_linewidth(.65)
        patch.set_alpha(.86)
    top.set_ylim(.5, 7.35)
    top.set_yticks(range(1, 8))
    top.set_ylabel("Independent predicted MRL", labelpad=4)

    x = np.arange(len(STEPS))
    for mode in MODES:
        rows = [ci[f"{mode}_steps_{step}"] for step in STEPS]
        original = np.array([float(row["original_four_mer_corr"]) for row in rows])
        lo = np.array([float(row["bootstrap_p025"]) for row in rows])
        hi = np.array([float(row["bootstrap_p975"]) for row in rows])
        bottom.errorbar(x, original, yerr=np.vstack((original-lo, hi-original)),
                        color=COLORS[mode], marker="o", markersize=3.9,
                        markeredgecolor="white", markeredgewidth=.4,
                        linewidth=1.25, elinewidth=.85, capsize=2.4, capthick=.85,
                        zorder=3)
    bottom.set_ylim(.08, .98)
    bottom.set_yticks([.2, .4, .6, .8])
    bottom.set_ylabel("4-mer correlation", labelpad=4)
    bottom.set_xlabel("Denoising steps", labelpad=5)

    fig.text(.14, .943, "(a)  MRL distribution", fontsize=9, fontweight="semibold")
    fig.text(.14, .480, "(b)  4-mer correlation", fontsize=9, fontweight="semibold")
    fig.text(.97, .480, "95% bootstrap CI", ha="right", fontsize=7, color="#666B70")
    fig.legend(handles=[Patch(facecolor=COLORS[mode], edgecolor=EDGES[mode],
                              linewidth=.55, alpha=.86, label=mode.capitalize()) for mode in MODES],
               loc="center right", bbox_to_anchor=(.975, .950), ncol=2,
               frameon=False, fontsize=7, handlelength=1.0, handleheight=.9,
               handletextpad=.45, columnspacing=.85, borderaxespad=0)
    for extension in ("pdf", "png"):
        path = output / f"{NAME}.{extension}"
        fig.savefig(path, dpi=dpi)
        print(path)
    fig.savefig(output / f"{NAME}_preview.png", dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "figures")
    parser.add_argument("--dpi", type=int, default=600)
    args = parser.parse_args()
    arrays, ci, audit = load_data(args.data_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plot(arrays, ci, args.output_dir, args.dpi)
    (args.output_dir / f"{NAME}.json").write_text(json.dumps(audit, indent=2)+"\n")
    print("Verified: 10 settings, 10,000 sequence scores, and all saved bootstrap bounds.")


if __name__ == "__main__":
    main()
