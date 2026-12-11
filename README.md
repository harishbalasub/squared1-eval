# squared1-eval

A focused Square D1 replication repository for **three systems**:

1. **BC-RNN (no graphs):** upstream robomimic low-dimensional BC, two-layer 400-unit LSTM, five-mode action GMM.
2. **Temporal GNN BC:** three spatial message-passing layers, shared 64D GRU per node, pooling to 128D, five-mode GMM.
3. **SVReg raw all-stage scoring:** the pure Temporal BC policy supplies nominal actions; a separately trained Temporal SVReg encoder/predictor scores seven translation candidates against demonstration subgoal targets. Rotation and gripper remain BC. This is not the SVReg policy simply executing its BC head.

No retired graph/global-LSTM models, Slow SVReg, SADL, learned value heads, MRGIN, experiment queues or remote-host automation are included. The nongraph baseline legitimately still uses an LSTM.

For model explanations, tensor shapes, and a guided workflow, read the [User Guide](docs/USER_GUIDE.md).

## Layout

- `squared1/`: training, graph preprocessing, fixed-checkpoint evaluation, target-bank construction and raw planner.
- `configs/`: original hyperparameters with portable input/output placeholders; the exact 80 target-demo IDs.
- `evidence/`: per-episode outcomes, checksums and recorded aggregate results, separate from newly generated runs.
- `publication/blog/`: standalone HTML/CSS and only the displayed GIFs.
- `publication/colab/`: runnable offline algorithm notebook and its companion assets ZIP.
- `docs/REPRODUCE.md`: installation and train → evaluate commands, including optional clipped models for seeds 101–110.

**Start with [the replication guide](docs/REPRODUCE.md).** Training is expensive and is never started automatically by installing or importing this repository. No dataset or trained checkpoint is bundled. Download the official dataset and train locally. Checkpoint hashes identify archived experiments; they are not downloadable weights. Reproducing an exact archived trajectory additionally requires the matching checkpoint and runtime. New training runs reproduce the protocol, not a guarantee of identical percentages across hardware.

Optional **global gradient clipping** is supported for Temporal GNN BC and joint SVReg training with `--max-grad-norm 10`. Defaults remain unclipped, and Temporal BC keeps its original pooled readout. See the [clipping instructions](docs/REPRODUCE.md#optional-temporal-bc-and-svreg-gradient-clipping) and [clipped raw-scoring workflow](docs/REPRODUCE.md#clipped-svreg-raw-scoring-with-clipped-temporal-bc).

## Recorded results (successes / 100)

These results match the [latest blog](publication/blog/index.html): ten training seeds (101–110), six scene sets (A–F) with 100 scenes each, and 6,000 evaluated episodes per method. The 600 unique scenes are reused across the ten training seeds. Each policy/scorer fit uses 1,000 D1 demonstrations and 300 epochs × 100 updates = 30,000 optimization steps; evaluation uses the fixed epoch-300 checkpoint and a 400-step limit.

Success rates and ranges are percentages; SD is the sample standard deviation across training seeds, in percentage points. The **All sets** row first averages each seed across the six scene sets, then summarizes those ten averages.

### Imitation policies

| Scene set | BC-RNN — Mean ± SD (%) | BC-RNN — Min–max (%) | Temporal GNN BC — Mean ± SD (%) | Temporal GNN BC — Min–max (%) |
|---|---:|---:|---:|---:|
| Scene set A | 59.40 ± 5.30 | 48.00–66.00 | 67.80 ± 3.68 | 59.00–72.00 |
| Scene set B | 56.20 ± 3.33 | 50.00–61.00 | 61.90 ± 5.36 | 54.00–69.00 |
| Scene set C | 64.60 ± 6.15 | 55.00–73.00 | 64.30 ± 5.62 | 53.00–73.00 |
| Scene set D | 64.30 ± 4.83 | 56.00–73.00 | 66.70 ± 5.31 | 59.00–74.00 |
| Scene set E | 61.60 ± 6.69 | 52.00–70.00 | 65.30 ± 7.01 | 53.00–74.00 |
| Scene set F | 63.20 ± 4.21 | 56.00–69.00 | 66.80 ± 7.67 | 54.00–80.00 |
| All sets | 61.55 ± 3.88 | 54.33–65.67 | 65.47 ± 4.60 | 56.17–72.33 |

Temporal GNN BC averages **65.47%** success versus **61.55%** for BC-RNN, a **3.92 percentage-point** gain. It leads on five of the six scene-set means; BC-RNN is slightly ahead on scene set C.

### Latent planning

| Scene set | Temporal GNN BC — Mean ± SD (%) | Temporal GNN BC — Min–max (%) | SVReg stage scoring — Mean ± SD (%) | SVReg stage scoring — Min–max (%) |
|---|---:|---:|---:|---:|
| Scene set A | 67.80 ± 3.68 | 59.00–72.00 | 66.90 ± 5.43 | 58.00–74.00 |
| Scene set B | 61.90 ± 5.36 | 54.00–69.00 | 60.90 ± 3.70 | 56.00–67.00 |
| Scene set C | 64.30 ± 5.62 | 53.00–73.00 | 65.60 ± 6.08 | 57.00–73.00 |
| Scene set D | 66.70 ± 5.31 | 59.00–74.00 | 65.10 ± 6.71 | 56.00–80.00 |
| Scene set E | 65.30 ± 7.01 | 53.00–74.00 | 61.80 ± 9.19 | 48.00–74.00 |
| Scene set F | 66.80 ± 7.67 | 54.00–80.00 | 62.70 ± 5.54 | 53.00–71.00 |
| All sets | 65.47 ± 4.60 | 56.17–72.33 | 63.83 ± 4.76 | 56.83–71.00 |

SVReg stage scoring averages **63.83%**, **1.63 percentage points below** direct Temporal GNN BC. Across 6,000 paired episodes, scoring rescues **705** BC failures but reverses **803** BC successes: **98 fewer successes overall**. The same clipped Temporal GNN BC checkpoint supplies nominal actions for both comparisons.

The graph policy and joint SVReg model use global gradient clipping at L2 norm 10; BC-RNN retains the original baseline without that added clipping. The graph policy also receives explicit link/fixture poses. Differences in observations, capacity, and clipping mean this comparison does not isolate message passing as the cause of the improvement.

Our 300 × 100 update budget is shorter than MimicGen's 2,000-epoch recipe. Fixed-final reporting also differs from its best-checkpoint results. MimicGen D1 and RoboMimic Square PH diffusion/flow results use different protocols and should not be treated as interchangeable.

## Publications

Download the [standalone HTML blog](publication/blog/Graph_Learning_for_Robotic_Assembly.html) and open it in a browser. Its figures, equations, and styling are embedded in one file. The [document and article sources](publication/google-docs/README.md) include the editable Google Doc and DOCX snapshot. The consolidated article compares ten training seeds on six scene sets and separates motion forecasting from policy execution. The same article is available at `publication/blog/index.html`; interactive recordings are in the companion notebook.

[Open the updated notebook in Google Colab](https://colab.research.google.com/github/harishbalasub/squared1-eval/blob/main/publication/colab/Graph_JEPA_MimicGen.ipynb). It loads a small recorded input excerpt from a companion NumPy file (downloaded automatically from GitHub if needed) and embeds per-seed results, so no companion ZIP upload is required. All 18 code cells passed locally, including both interactive playback outputs. Run the visualization cells in Colab to activate their buttons and timelines. Teaching models are newly initialized; full simulator training and evaluation use the repository workflow and are not rerun by the tutorial.

## References

[MimicGen](https://arxiv.org/abs/2310.17596) · [robomimic](https://arxiv.org/abs/2108.03298) · [SVReg](https://arxiv.org/abs/2611.35007).

This is an experimental adaptation, not an official implementation of the SVReg visual-control paper. See [NOTICE](NOTICE.md) for upstream attribution and dataset/license responsibilities.
