# Paper-to-code map and evaluation conventions

This release packages the UTRMAR implementation, selected paper configurations,
saved plot measurements, and optional adapters. It is not a new run of the paper
experiments and does not promise one-command reproduction of every external
baseline. Full training, optional external baselines, and GPU-scale experiment
sweeps were not rerun during release preparation.

| Paper component | Entry point / configuration |
|---|---|
| Generator training | `utrmar-train`, `configs/train_human.json`, `train_fivespecies.json` |
| Main guided optimization | `utrmar-generate`, `configs/generate_{dataset}_{mrl,te}.json` |
| Main MRL evaluator | `utrmar-train-mrl`, `configs/train_mrl_evaluator.json` |
| Completion-TFG | `utrmar-sweep --experiment completion`; explicit future rollout, one future denoising step |
| Categorical-head ablation | `configs/train_*_categorical.json`, `generate_*_categorical.json` |
| Masking ablation | `configs/train_*_base_balanced.json`, `generate_*_base_balanced.json` |
| Label-supervised variant | `python -m utrmar.experiments.supervised`, optional DDG integration |
| Constrained generation | `--prefix`, `--suffix`; `utrmar-sweep --experiment constraints` |
| Denoising-step ablation | `utrmar-sweep --experiment denoising` |
| Guidance sensitivity | `utrmar-sweep --experiment guidance` or `joint-guidance` |
| UTR-LM cross-evaluation | `utrmar-evaluate --predictor utrlm-mrl` or `utrlm-te` |
| Biological sequence / constraint plots | `scripts/plot_biological_figures_main.py` |
| Denoising-step figure | `scripts/plot_denoising_steps_main.py` |
| Guidance sensitivity figure | `scripts/plot_guidance_sensitivity_main.py` |
| Appendix structural profiles | `scripts/plot_structural_profiles.py` |

The categorical model is trained with `prediction_mode=direct_categorical` and
`lambda_x0=0`. It is not a denoising model truncated to one step. The saved
categorical generation settings use one logit guidance update; they are the
reported exploratory settings, not a universal optimum or a proof of a matched
compute comparison. Base-balanced generation configurations preserve their
recorded guidance scales rather than assuming all ablations used scale 20.

Historical checkpoints expose some compatibility options beyond this paper.
Their parameter structure is retained for strict loading; unrelated experiment
launchers, schedulers, presentation editing, and exploratory analyses are excluded.

## Metrics

- **Mean**: mean predicted MRL/TE. MRL evaluator outputs are converted from
  normalized labels using the saved training mean and standard deviation.
- **4-mer correlation**: Pearson correlation between aggregate normalized
  4-mer counts over all windows in generated and reference sequences.
  Main-table reference is the **full natural corpus** (`all.fasta`), not only
  the 1,000-sequence reference cohort used to specify generated lengths.
- **Diversity**: for each sample, minimum normalized Hamming distance to a
  different sample of the same length. Duplicate sequences count as distance
  zero. The original evaluator falls back to normalized Levenshtein distance
  across other lengths for a singleton length group; this behavior is retained.
- **Novelty**: minimum normalized Hamming distance to a generator training
  sequence of the same length. Missing-length comparisons are excluded from
  the mean and counted explicitly; no zero is substituted.
- **MFE**: mean minimum free energy from ViennaRNA. This is a structural
  statistic, not a direct measurement of translation or biological validity.

The main table is based on 1,000 generated sequences per setting from one run.
The appendix cross-evaluation reports mean ± SD across three generation seeds;
that SD is distinct from within-run per-sequence score dispersion. The CLI saves
per-run results so these quantities can be kept separate.

## Sampling and portability

Generation preserves the original four-way nucleotide parameterization,
confidence-based position selection, cached soft future guidance, and checkpoint
structure. A requested N denoising steps entails the N-step trajectory and a
terminal denoiser evaluation; timings must use the same counting convention.

The JSON alongside a newly generated FASTA records arguments, checkpoint hash,
PyTorch version, and generation time. Timing excludes predictor/checkpoint
loading and is hardware-dependent. Existing inference exports are not suitable
for resuming optimizer state.

## Saved-figure provenance

`results/figure_data/provenance.json` records hashes of the original source
files and the columns retained in this release. The scripts use actual saved
measurements, not values digitized from screenshots. They can recreate plots
without running model inference. The training and inference diagrams are
author-provided PNGs, separate from the computed scientific plots.
`scripts/prepare_diagram_previews.py` embeds their original bytes into white SVG
canvases for readable GitHub previews; it does not redraw the diagrams.

One inherited metadata discrepancy is retained explicitly: the saved
`unconstrained_unguided` constraint-experiment rows have `guidance_enabled=True`,
whereas the generation source for that group passes `False`. The release has
not inferred which historical flag was applied or rewritten the saved values.
The plot source reports this discrepancy in its provenance output. A new
constraint sweep explicitly disables guidance for the unconstrained group.

The original single-parameter and joint-parameter sensitivity experiments have
separate measured default points; they are not merged into one experimental run.

## Release validation

Before publication, small CPU checks passed for:

- Training/backpropagation for denoising and categorical heads under both masks.
- Fixed prefix/suffix preservation in unguided, soft-future, and completion modes.
- Checkpoint round trips, metric edge cases, and CLI/config precedence (9 tests).
- A tiny synthetic training → generation → evaluation workflow.
- Strict loading of the two original generator checkpoints, with identical
  fixed-seed short sampled outputs before and after packaging.
- Identical MRL evaluator predictions after portable checkpoint export.
- Loading/scoring smoke checks for the existing UTR-Insight and MTtrans3R assets.
- Plot regeneration with saved-score and bootstrap-bound consistency checks.

These checks do not re-estimate any paper benchmark. See
`checkpoint_validation.json` for checkpoint checks. Optional third-party
training workflows and full GPU runs remain outside this release smoke test.
