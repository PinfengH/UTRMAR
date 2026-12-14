# UTRMAR

Code for **UTRMAR: Bridging Continuous Guidance and Local Control for 5′UTR Design** (KDD 2027).

Pinfeng Huang, Xuchen Li, and Kaixiong Zhou — North Carolina State University.

UTRMAR combines bidirectional masked autoregressive modeling, local continuous denoising,
and soft future estimates for predictor-guided generation of 25–100 nt 5′UTRs.

[![UTRMAR overview: masked sequence generation, local continuous denoising, and soft-future reward guidance.](figures/denoise_readme.svg)](figures/denoise.png)

**Guided generation.** At each generation step, UTRMAR refines an active nucleotide
through local continuous denoising. Soft estimates for unresolved positions let
a sequence-level predictor guide the active token before it is committed.

[Installation](#installation) · [Quick start](#quick-start) ·
[Pretrained weights](https://github.com/PinfengH/UTRMAR/releases/tag/v0.1.0) ·
[Training](#training-and-guidance) · [Paper figures](figures/README.md) ·
[Citation](#citation)

## Installation

Use Python 3.10 and a separate environment. Install the appropriate PyTorch
build for your CPU or CUDA environment, then install UTRMAR:

```bash
git clone https://github.com/PinfengH/UTRMAR.git
cd UTRMAR
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[plots,structure,predictors,test]'
```

Core release checks used Python 3.10 and PyTorch 2.6.0 on CPU.
Large-scale training and guided sampling should use a CUDA GPU. Optional
MOBO-5UTR, UTRGAN, and DDG integrations have additional dependencies;
see [baseline instructions](docs/baselines.md).

## Quick start

### Generate with pretrained models

Download the two paper generators and the separately trained MRL evaluator
from [release v0.1.0](https://github.com/PinfengH/UTRMAR/releases/tag/v0.1.0).
The download script verifies each file's SHA-256 checksum. No training is needed:

```bash
python scripts/download_checkpoints.py
utrmar-generate --checkpoint checkpoints/human.pth \
  --output runs/human_unguided/sequences.fasta --num-sequences 1000 \
  --length 50 --device cuda
```

| Checkpoint | Purpose | Size |
|---|---|---:|
| [human.pth](https://github.com/PinfengH/UTRMAR/releases/download/v0.1.0/human.pth) | Human25–100 generator | 25.16 MB |
| [fivespecies.pth](https://github.com/PinfengH/UTRMAR/releases/download/v0.1.0/fivespecies.pth) | FiveSpecies generator | 25.17 MB |
| [mrl_evaluator.pth](https://github.com/PinfengH/UTRMAR/releases/download/v0.1.0/mrl_evaluator.pth) | Separately trained MRL evaluator | 25.44 MB |

Use `checkpoints/fivespecies.pth` for the FiveSpecies generator. These are full
FP32 inference weights with model configuration; optimizer state and original
machine paths are excluded. They are hosted as release assets outside Git history.
For guidance, install the external predictor assets described in
[docs/assets.md](docs/assets.md). Checkpoint hashes and selection epochs are
recorded in [the checkpoint manifest](docs/checkpoints.json).

### Optional CPU training demo

This small, synthetic example checks the training → generation → evaluation
workflow. It does **not** reproduce a paper result. Here `checkpoint-last.pth`
is created locally by the one-epoch demo training run:

```bash
utrmar-train --config configs/demo_cpu.json
utrmar-generate --checkpoint runs/demo/checkpoint-last.pth \
  --output runs/demo/sequences.fasta --num-sequences 4 --length 25 \
  --steps 2 --device cpu --prefix CUUUUC --suffix AAAACC
utrmar-evaluate --fasta runs/demo/sequences.fasta \
  --natural-reference examples/tiny.fasta --training-reference examples/tiny.fasta \
  --output runs/demo/metrics.json --mfe
```

Use only trusted checkpoints: historical upstream checkpoints require Python
pickle deserialization. [Assets and data instructions](docs/assets.md) explain
which files are needed for each task.

## Training and guidance

[![UTRMAR training: masked context encoding, noisy token embeddings, local denoising, and two training losses.](figures/pipeline_readme.svg)](figures/pipeline.png)

**Training objective.** A masked sequence provides bidirectional context for
denoising a target nucleotide embedding. The model learns nucleotide prediction
and clean-embedding reconstruction jointly.

Prepare the Human25–100 and FiveSpecies source datasets as described in
[docs/assets.md](docs/assets.md). The public preparation script preserves
sequence order, verifies the paper corpus, and reconstructs the reference
cohorts from saved indices.

```bash
python scripts/prepare_paper_data.py \
  --human-csv data/GSM4084997_varying_length_25to100.csv \
  --fivespecies-fasta data/Fivespecies_species_energy_structure_energyNormalDist_214349sequence.fasta

utrmar-train --config configs/train_human.json
utrmar-train --config configs/train_fivespecies.json
utrmar-train-mrl --config configs/train_mrl_evaluator.json
```

Training configurations are taken from saved run/checkpoint metadata.
They request 300 generator epochs. The paper's Human checkpoint was selected
by validation loss (epoch 254, counting from 1); FiveSpecies uses the last
checkpoint (epoch 300). Filenames from older experiments are not used to infer
these settings.

Training writes `checkpoint-last.pth` after every completed epoch and updates
`checkpoint-best.pth` when validation loss improves. To use your own trained
model instead of a released weight file, pass its checkpoint path to
`utrmar-generate --checkpoint`.

After installing the external predictor assets:

```bash
utrmar-generate --config configs/generate_human_mrl.json
utrmar-generate --config configs/generate_human_te.json
utrmar-generate --config configs/generate_fivespecies_mrl.json
utrmar-generate --config configs/generate_fivespecies_te.json
```

JSON files provide defaults; explicit CLI options override them. For example,
add `--prefix CUUUUC` or `--suffix AAAACC` to constrain fixed positions.
The main generation configurations use the original ordered length lists and
seed 1. Different batch sizes, devices, or PyTorch versions can change sampled
sequences despite using the same seed.

## Evaluation

The main MRL evaluator is trained separately and is not used for guidance.
MTtrans3R supplies both the TE guidance objective and the main TE score.
UTR-LM is an additional cross-predictor evaluator for both tasks.

```bash
utrmar-evaluate --fasta runs/human_mrl/sequences.fasta \
  --natural-reference data/human/all.fasta \
  --training-reference data/human/train.fasta \
  --predictor mrl-evaluator --predictor-checkpoint checkpoints/mrl_evaluator.pth \
  --device cuda --mfe --output runs/human_mrl/metrics.json
```

Select `--predictor mttrans3r`, `utrlm-mrl`, or `utrlm-te` for the other
scores. Use one predictor per process because upstream ESM implementations
share Python package names. Output includes per-sequence CSV measurements,
summary JSON, input hashes, and the number of valid novelty comparisons.

See [reproducibility details](docs/reproducibility.md) for metric definitions,
reference populations, configuration mappings, and known limitations. Saved
UTRMAR generated samples are in `results/samples/`; experimental logs and
unrelated research scripts are excluded.

## Paper figures and ablations

Browse the [complete figure gallery](figures/README.md) for the two method
diagrams, biological analyses, constrained generation, denoising ablation,
guidance sensitivity, and appendix structural profiles. The original method
diagram PNGs are included at full resolution; click a preview to open its source.

Recreate the empirical figures directly from the saved numerical measurements:

```bash
python scripts/plot_biological_figures_main.py
python scripts/plot_denoising_steps_main.py
python scripts/plot_guidance_sensitivity_main.py
python scripts/plot_structural_profiles.py
```

Outputs are PDF and PNG files in `figures/`. These commands do not train or
sample models. The figure-data manifest records source hashes and retained
columns; figure scripts retain the measurements and validate their consistency.

To prepare new experiment runs, for example:

```bash
utrmar-sweep --base-config configs/generate_human_mrl.json \
  --experiment denoising --output-dir runs/denoising
```

This writes explicit configurations without executing them. Add `--run` to
sample. Other experiments are `guidance`, `joint-guidance`, `completion`, and
`constraints`. Categorical-head and base-balanced masking configurations are
provided separately. See [the paper-to-code map](docs/reproducibility.md).

## Repository layout

```text
src/utrmar/       Model, training, generation, evaluation, and adapters
configs/         Training/generation settings and saved reference indices
scripts/         Asset preparation and figure reproduction
integrations/    Optional RNA prefix-classifier integration
results/         Saved figure measurements and UTRMAR generated samples
figures/         Paper diagrams, experimental plots, and a figure gallery
docs/            Data, predictors, baselines, provenance, and validation notes
tests/           Small CPU checks for core behaviors
```

## Citation

```bibtex
@inproceedings{huang2027utrmar,
  title     = {UTRMAR: Bridging Continuous Guidance and Local Control for 5'UTR Design},
  author    = {Huang, Pinfeng and Li, Xuchen and Zhou, Kaixiong},
  booktitle = {Proceedings of the ACM SIGKDD Conference on Knowledge Discovery and Data Mining},
  year      = {2027}
}
```

## License and acknowledgments

Original UTRMAR code is MIT-licensed. Optional UTR-LM adapters and DDG
integration retain their respective GPL-3.0 and Apache-2.0 terms. External
predictor code, pretrained weights, and datasets retain their own terms.
See [NOTICE.md](NOTICE.md) before redistribution.

We thank the authors of UTR-Insight, UTR-LM, UTRGAN/MTtrans3R, Fast SeqProp,
MOBO-5UTR, DRAKES, and discrete diffusion guidance for their work.
