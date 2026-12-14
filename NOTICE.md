# Attribution and licensing

The original UTRMAR model, training/generation interfaces, analysis utilities,
and release documentation are provided under the MIT license in `LICENSE`.
The following components retain separate terms; the MIT license does not
relicense upstream code, models, datasets, or their weights.

- `src/utrmar/predictors/utrlm_mrl.py` and `utrlm_te.py`: UTR-LM-compatible
  adapters, distributed under GPL-3.0-only. The upstream UTR-LM code is by
  its respective authors at https://github.com/a96123155/UTR-LM.
  See `licenses/UTR-LM-GPL-3.0.txt`. These optional modules are imported only
  when UTR-LM evaluation is requested.
- `integrations/ddg/`: RNA integration for the Apache-2.0
  [Simple Guidance Mechanisms for Discrete Diffusion Models](https://github.com/kuleshov-group/discrete-diffusion-guidance)
  code by Yair Schiff, Subham Sekhar Sahoo, Hao Phung, and collaborators.
  Its license is retained in that directory. Local modifications add the
  human UTR dataset, tokenizer, configuration, and prefix-classifier workflow.
- Fast SeqProp: the PyTorch objective adapter follows the algorithm released
  by Johannes Linder and Georg Seelig at https://github.com/johli/seqprop.
  Its MIT license is retained in `licenses/SeqProp-MIT.txt`.
- MOBO-5UTR: the matched-length objective adapter is distinct from the original
  multi-objective task at https://github.com/hmdlab/mobo5utr.
  Its Apache-2.0 license is retained in `licenses/MOBO-5UTR-Apache-2.0.txt`.
- UTR-Insight and UTRGAN/MTtrans3R source and weights are external dependencies,
  obtained from their original repositories. They are not bundled or
  relicensed here. Consult their authors for applicable usage terms.
- CG/SMC/TDS external reference implementations are not vendored into this release.

The package-level license expression records both MIT and GPL components;
it does not imply that third-party repositories are MIT-licensed.
See `docs/external_sources.json` for source URLs and revisions inspected during
release preparation. Inspected revisions are not claims about the exact upstream
revision used by every historical experiment.
