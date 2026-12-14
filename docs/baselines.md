# Optional baselines and supervised guidance

Install optional dependencies in separate environments where needed. External
source repositories and weights are not included in this release. Original
implementations remain attributable to their authors; see `NOTICE.md`.

## Fast SeqProp

The included PyTorch adapter uses per-sequence, per-nucleotide-channel logit
normalization and straight-through categorical sampling, with the same
UTR-Insight MRL or MTtrans3R TE objective as the corresponding UTRMAR task.
It follows [Fast SeqProp](https://github.com/johli/seqprop); it is not a verbatim
TensorFlow implementation of the original application.

```bash
python -m utrmar.baselines.fast_seqprop --config configs/fast_seqprop_human_mrl.json
```

The four paper configurations use 20 optimization steps, learning rate 0.001,
batch size 100, and seed 2013. Prepared `reference_{task}.fasta` files supply
ordered lengths; the third-party predictor assets are required.

## MOBO-5UTR

```bash
python -m pip install -e '.[mobo]'
python -m utrmar.baselines.mobo5utr --config configs/mobo5utr_human_mrl.json
```

Obtain the pretrained DNABERT-3 files using the instructions in
[MOBO-5UTR](https://github.com/hmdlab/mobo5utr) and place the encoder/tokenizer
files at `third_party/dnabert3`, or override `--dnabert_path`.
The adapter retains DNABERT features, a Gaussian-process surrogate, mutation
proposals, and expected-improvement selection, with a length-preserving
single-objective RNA task. This differs from the upstream fixed-length,
multi-objective benchmark. The paper configurations use 16 rounds for MRL and
32 for TE, 16 proposals per sequence, 512 initial observations, and seed 2013.
These correspond to selected intermediate rounds of a longer historical run.
The optional BoTorch/GPyTorch versions are pinned for its original API;
full baseline reruns were not performed as part of release checks.

## UTRGAN

Use the original [UTRGAN](https://github.com/ciceklab/UTRGAN) TensorFlow
environment and its predictor/model assets. Keep the upstream checkout in
`third_party/UTRGAN`. The public adapters are:

```bash
python -m utrmar.baselines.train_utrgan --help
python -m utrmar.baselines.utrgan_mrl --help
python -m utrmar.baselines.utrgan_te --help
```

Pass the trained generator through `--utrgan_generator_ckpt` and the upstream
environment's interpreter through `--python_executable` when using a separate
environment. The MRL objective remains FramePool, as in the original UTRGAN
implementation. The wrappers collect valid variable-length generated sequences;
they do not silently truncate sequences to match a requested length. Their
accepted output lengths can instead serve as reference lengths for other
methods. Explicit optimizer learning rate is supported to avoid ambiguity in
the historical UTRGAN exponent-based argument.

## CG, SMC, and TDS

The paper uses a shared discrete-diffusion checkpoint within each pretraining
setting. The external implementation derives from
[DRAKES](https://github.com/ChenyuWang-Monica/DRAKES), adapted to the RNA alphabet
and UTR predictors. That external generator and its full training/sampling tree
are not vendored here. An upstream checkout alone is not claimed to exactly
reproduce the paper's RNA baseline numbers. The public `utrmar-evaluate` command
can score their generated FASTA outputs with the same evaluation protocol.

## Label-supervised prefix guidance

This optional experiment uses a separately trained prefix classifier in the
[DDG framework](https://github.com/kuleshov-group/discrete-diffusion-guidance).
It differs from UTRMAR's default training-free soft-future guidance.

```bash
python scripts/setup_ddg.py
```

Set up the upstream DDG environment, then install this package in that
environment with `python -m pip install --no-deps -e .`. The setup script
copies the retained RNA integration from `integrations/ddg/` into a fresh
upstream checkout. It refuses to overwrite an existing checkout.

Train the classifier from that checkout, following its dependency requirements:

```bash
cd third_party/discrete-diffusion-guidance
PYTHONPATH=. python RNA/train_human_utr_mrl_ar_fudge.py \
  --input_csv ../../data/GSM4084997_varying_length_25to100.csv \
  --output_dir ../../runs/prefix_classifier --label_pctile 50
cd ../..
```

Use `python -m utrmar.experiments.supervised --help` to generate with a trained
classifier. Supply `--gamma` explicitly, the generator and classifier checkpoint
paths, the labeled CSV, and a reference FASTA. This sampler resolves positions
left to right for prefix scoring. Optional classifier training and sampling
were not rerun during public-release preparation. Run it in a separate
process/environment from ViennaRNA analysis because both dependencies use the
Python module name `RNA`.
