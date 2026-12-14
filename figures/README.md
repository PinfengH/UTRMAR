# Paper figures

[Back to the project README](../README.md)

The method diagrams below are the authors' original PNG exports. Click each
preview to open the full-resolution original. Their SVG display wrappers add
a white canvas so dark text remains readable in both light and dark themes.
Experimental plots use the saved numerical measurements in
[`results/figure_data/`](../results/figure_data/).

## Figure 1 — Training objective

[![Training diagram showing context encoding, local denoising, and cross-entropy and clean-embedding losses.](pipeline_readme.svg)](pipeline.png)

[Original PNG](pipeline.png)

## Figure 2 — Guided inference

[![Guided inference overview showing masked sequence construction, iterative token denoising, and soft-future predictor guidance.](denoise_readme.svg)](denoise.png)

[Original PNG](denoise.png)

## Figure 3 — Start-proximal sequence patterns

[![AUG count distributions and proximal 3-mer enrichment contrasts for natural anchors and generated sequences.](biological_patterns_main.png)](biological_patterns_main.pdf)

[PDF](biological_patterns_main.pdf) ·
[PNG](biological_patterns_main.png) ·
[Plotting code](../scripts/plot_biological_figures_main.py)

## Figure 4 — Motif-constrained generation

[![Predicted MRL distributions under a 5-prime TOP-like prefix and a Kozak-compatible suffix constraint.](biological_constraints_main.png)](biological_constraints_main.pdf)

[PDF](biological_constraints_main.pdf) ·
[PNG](biological_constraints_main.png) ·
[Plotting code](../scripts/plot_biological_figures_main.py)

## Figure 5 — Local denoising steps

[![Predicted MRL distributions and 4-mer correlation for unguided and guided generation with 1, 2, 5, 10, and 50 denoising steps.](denoising_steps_mrl_box_4mer_ci_line.png)](denoising_steps_mrl_box_4mer_ci_line.pdf)

[PDF](denoising_steps_mrl_box_4mer_ci_line.pdf) ·
[PNG](denoising_steps_mrl_box_4mer_ci_line.png) ·
[Plotting code](../scripts/plot_denoising_steps_main.py)

## Figure 6 — Guidance sensitivity

[![Guidance parameter effects on predicted MRL and 4-mer correlation, with joint parameter trajectories for composition and folding stability.](guidance_sensitivity_main.png)](guidance_sensitivity_main.pdf)

[PDF](guidance_sensitivity_main.pdf) ·
[PNG](guidance_sensitivity_main.png) ·
[Plotting code](../scripts/plot_guidance_sensitivity_main.py)

## Figure 7 — Start-proximal structural profiles

[![Mean unpaired probabilities over the 20 nucleotides upstream of the start codon for natural anchors and unguided and guided UTRMAR sequences.](proximal_unpaired_probability.png)](proximal_unpaired_probability.pdf)

[PDF](proximal_unpaired_probability.pdf) ·
[PNG](proximal_unpaired_probability.png) ·
[Plotting code](../scripts/plot_structural_profiles.py)

## Source files and reproduction

| Paper image name | Repository file |
|---|---|
| `training_pipeline.png` | [`pipeline.png`](pipeline.png) |
| `denoise.png` | [`denoise.png`](denoise.png) |
| `biological_patterns_main.png` | [`biological_patterns_main.png`](biological_patterns_main.png) |
| `constraint_mrl_violin_panel.png` | [`biological_constraints_main.png`](biological_constraints_main.png) |
| `denoising_steps_mrl_box_4mer_ci_line.png` | [`denoising_steps_mrl_box_4mer_ci_line.png`](denoising_steps_mrl_box_4mer_ci_line.png) |
| `guidance_sensitivity.png` | [`guidance_sensitivity_main.png`](guidance_sensitivity_main.png) |
| `proximal_unpaired_probability.png` | [`proximal_unpaired_probability.png`](proximal_unpaired_probability.png) |

The experimental plot commands are listed in the
[main README](../README.md#paper-figures-and-ablations). They use saved data
without rerunning model experiments. For source provenance and interpretation
notes, see [reproducibility details](../docs/reproducibility.md#saved-figure-provenance).
The method diagrams are schematic illustrations, not experimental measurements.
