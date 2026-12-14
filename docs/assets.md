# Data and model assets

## Data

The release does not redistribute third-party training datasets.

- Human25–100: `GSM4084997_varying_length_25to100.csv`, using rows with
  `set=human`, sequence column `utr`, and MRL label `rl`.
  The source study/data are accessible through
  [GEO GSM4084997](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM4084997).
  The specific varying-length CSV is also distributed with the
  [UTR-LM project](https://github.com/a96123155/UTR-LM).
- FiveSpecies: `Fivespecies_species_energy_structure_energyNormalDist_214349sequence.fasta`
  from the UTR-LM FiveSpecies data, filtered to 25–100 nt.
- Prepared counts are 16,739 and 54,629 sequences, respectively. `T` is converted
  to `U`; the public preparer requires canonical sequences. The paper preparation
  script checks the SHA-256 digest of the full ordered sequence list and stops
  if a differently ordered or differently filtered corpus is supplied.

Run `scripts/prepare_paper_data.py` as in the README. It writes `all.fasta`,
`train.fasta`, `validation.fasta`, `reference_mrl.fasta`, and `reference_te.fasta`
under `data/human/` and `data/fivespecies/`. The generator split is 90/10 using
`torch.utils.data.random_split` with seed 1 and validation size `int(0.1*N)`.
Train the generator on `all.fasta`; its training program performs the split
internally. Passing `train.fasta` would split the data a second time.

The separately trained MRL evaluator reads the labeled CSV and uses its own
90/5/5 partition. It estimates label normalization from its training partition.
This is a separate optimization model, not evidence that all upstream
predictor pretraining datasets are disjoint.

## Authors' checkpoints

The authors' pretrained weights are available as assets in
[release v0.1.0](https://github.com/PinfengH/UTRMAR/releases/tag/v0.1.0).
Download all three into `checkpoints/` and verify their SHA-256 hashes with:

```bash
python scripts/download_checkpoints.py
```

The manifest `docs/checkpoints.json` records file sizes, checksums, and selected
epochs. The total download is approximately 75.76 MB.

| File | Purpose |
|---|---|
| [human.pth](https://github.com/PinfengH/UTRMAR/releases/download/v0.1.0/human.pth) | Human25–100 generator |
| [fivespecies.pth](https://github.com/PinfengH/UTRMAR/releases/download/v0.1.0/fivespecies.pth) | FiveSpecies generator |
| [mrl_evaluator.pth](https://github.com/PinfengH/UTRMAR/releases/download/v0.1.0/mrl_evaluator.pth) | Separately trained MRL evaluator |

These are FP32 inference exports of existing checkpoints. Model tensors are retained;
optimizer state and original machine paths are removed. The MRL export embeds
the generator architecture configuration so it does not depend on an old
training checkpoint path. To resume an interrupted training run, use its full
training checkpoint instead of these inference exports.

You can train your own models using the configurations in `configs/`. Update
the checkpoint paths in generation and evaluation commands to those training
outputs. `scripts/download_checkpoints.py` verifies existing files before skipping
them and refuses to overwrite a file with a different checksum. Use
`--output-dir` to choose another download directory.

## External predictors

Obtain each upstream repository and its weights from the original authors.
The default directories below can be replaced with the listed environment
variables. Do not install multiple customized `esm` trees into a shared global
site-packages directory.

| Predictor | Source/default directory | Override |
|---|---|---|
| UTR-Insight | [pansaichao/UTR_Insight](https://github.com/pansaichao/UTR_Insight), `third_party/UTR_Insight` | `UTRMAR_UTR_INSIGHT_ROOT` |
| UTR-LM | [a96123155/UTR-LM](https://github.com/a96123155/UTR-LM), `third_party/UTR-LM` | `UTRMAR_UTRLM_ROOT` |
| MTtrans3R | [ciceklab/UTRGAN](https://github.com/ciceklab/UTRGAN), `third_party/UTRGAN` | `UTRMAR_UTRGAN_ROOT` |

The UTR-Insight wrapper expects its customized `esm/` package at the repository
root and the following files:

```text
Model/utr_insight/model_epoch199.pkl
Model/utr_lm/ESM2SISS_FS4.22_fiveSpeciesCao_6layers_16heads_128embedsize_4096batchToks_lr1e-05_supervisedweight1.0_structureweight1.0_MLMLossMin_epoch115.pkl
```

The MTtrans3R wrapper expects:

```text
src/mrl_te_optimization/script/checkpoint/RL_hard_share_MTL/3R/schedule_MTL-model_best_cv1.pth
src/mrl_te_optimization/models/
```

It uses a 100-position input canvas and the PC3 task output, matching the
project's TE guidance implementation. Install the `predictors` extra for its
SciPy/scikit-learn/einops imports.

UTR-LM MRL evaluation uses:

```text
Model/Pretrained/ESM2SISS_FS4.1_fiveSpeciesCao_6layers_16heads_128embedsize_4096batchToks_lr1e-05_supervisedweight1.0_structureweight1.0_MLMLossMin_epoch93.pkl
Model/Downstream/MRL/Sample_rl_finetuneTrue_lr0.01_fold0_epoch299.pt
```

The MRL wrapper also uses the compatible customized ESM implementation from
UTR-Insight, so both source trees are needed. UTR-LM TE evaluation uses its
own `Scripts/esm/` tree and:

```text
Model/Pretrained/ESM2SI_3.1_fiveSpeciesCao_6layers_16heads_128embedsize_4096batchToks_MLMLossMin.pkl
Model/Downstream/TE_EL/HEK_te_log_finetuneTrue_lr0.01_fold0.pt
```

Run different predictors in separate processes. `--predictor-checkpoint` and
`--backbone-checkpoint` can override scoring weight paths. The TE cross-evaluator
is the HEK model, whereas the guidance objective uses PC3; scores need not share
an absolute scale.
