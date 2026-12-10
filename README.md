# squared1-eval

A focused Square D1 replication repository for **three systems**:

1. **BC-RNN (no graphs):** upstream robomimic low-dimensional BC, two-layer 400-unit LSTM, five-mode action GMM.
2. **Temporal GNN BC:** three spatial message-passing layers, shared 64D GRU per node, pooling to 128D, five-mode GMM.
3. **SVReg raw all-stage scoring:** the pure Temporal BC policy supplies nominal actions; a separately trained Temporal SVReg encoder/predictor scores seven translation candidates against demonstration subgoal targets. Rotation and gripper remain BC. This is not the SVReg policy simply executing its BC head.

No retired graph/global-LSTM models, Slow SVReg, SADL, learned value heads, MRGIN, experiment queues or remote-host automation are included. The nongraph baseline legitimately still uses an LSTM.

## Layout

- `squared1/`: training, graph preprocessing, fixed-checkpoint evaluation, target-bank construction and raw planner.
- `configs/`: original hyperparameters with portable input/output placeholders; the exact 80 target-demo IDs.
- `evidence/`: per-episode outcomes, checksums and recorded aggregate results, separate from newly generated runs.
- `publication/blog/`: standalone HTML/CSS and only the displayed GIFs.
- `publication/colab/`: self-contained runnable algorithm notebook; older companion assets are retained.
- `publication/google-docs/`: consolidated ten-seed blog, editable DOCX, Google Doc link, HTML, media and result records.
- `docs/REPRODUCE.md`: installation and complete train → evaluate commands for seeds 101–105.

**Start with [the replication guide](docs/REPRODUCE.md).** Training is expensive and is never started automatically by installing or importing this repository. No dataset or trained checkpoint is bundled. Download the official dataset and train locally. Checkpoint hashes identify archived experiments; they are not downloadable weights. Reproducing an exact archived trajectory additionally requires the matching checkpoint and runtime. New training runs reproduce the protocol, not a guarantee of identical percentages across hardware.

## Earlier recorded results (successes / 100)

The updated ten-seed, six-scene-set study is in [the consolidated publication](publication/google-docs/README.md). The table below describes the earlier unclipped study.

| Test scenes | Method | 101 | 102 | 103 | 104 | 105 | Mean ± sample SD |
|---|---|---:|---:|---:|---:|---:|---:|
|950000–950099|Nongraph BC-RNN|64|58|66|55|59|60.4 ± 4.5|
|950000–950099|Temporal GNN BC|71|61|57|72|71|66.4 ± 6.9|
|1340000–1340099|Temporal GNN BC|73|65|70|65|59|66.4 ± 5.4|
|1340000–1340099|SVReg raw scoring|75|56|65|74|56|65.2 ± 9.3|

The two reset sets must not be collapsed into one matched three-way comparison. Raw scoring has 51 rescues and 57 regressions relative to contemporaneous pure Temporal BC. Each set contains 100 unique scenes reused across training seeds, not 500 independent scenes. The graph policy receives explicit link/fixture poses; this is not an equal-information or capacity-matched encoder ablation.

Our 300 × 100 update budget is shorter than MimicGen's 2,000-epoch recipe. Fixed-final reporting also differs from its best-checkpoint results. See the blog for the approximately 80.7% paper comparison and the distinction between MimicGen D1 and RoboMimic Square PH diffusion/flow results.

## Publications

Read the [consolidated Google Doc](https://docs.google.com/document/d/1Z47YYpn_I2sZCYWxVKY6qDXpgsb-oiwZA-rzmVk6E7A/edit), or download its [editable source and media](publication/google-docs/README.md). The consolidated article compares ten training seeds on six scene sets and separates motion forecasting from policy execution. The earlier standalone blog remains at `publication/blog/index.html`.

[Open the updated notebook in Google Colab](https://colab.research.google.com/github/harishbalasub/squared1-eval/blob/main/publication/colab/Graph_JEPA_MimicGen.ipynb). It embeds a small recorded input excerpt and per-seed results, so no companion ZIP upload is required. All 16 code cells passed locally. Teaching models are newly initialized; full simulator training and evaluation use the repository workflow and are not rerun by the tutorial.

## References

[MimicGen](https://arxiv.org/abs/2310.17596) · [robomimic](https://arxiv.org/abs/2108.03298) · [SVReg](https://arxiv.org/abs/2611.35007).

This is an experimental adaptation, not an official implementation of the SVReg visual-control paper. See [NOTICE](NOTICE.md) for upstream attribution and dataset/license responsibilities.
