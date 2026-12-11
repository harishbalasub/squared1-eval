# User Guide: Square D1 models and evaluation

This guide explains how the repository's code fits together. Start with the
[Colab tutorial](https://colab.research.google.com/github/harishbalasub/squared1-eval/blob/main/publication/colab/Graph_JEPA_MimicGen.ipynb)
to inspect the algorithms on a small recorded example. Use the
[reproduction guide](REPRODUCE.md) for the pinned simulator environment and full
training commands. The [blog](../publication/blog/index.html) explains the study
and its recorded results.

## Choose a workflow

| Goal | Entry point | Requirements and output |
|---|---|---|
| Understand graph encoding, memory, and candidate scoring | [Colab](../publication/colab/Graph_JEPA_MimicGen.ipynb) | CPU, a small recorded excerpt, teaching weights; includes small optimizer updates and saved-result summaries |
| Train a policy or scorer | [train.py](../squared1/train.py) | Simulator dependencies and the full dataset; writes configuration, logs, and checkpoints |
| Evaluate a policy directly | [evaluate.py](../squared1/evaluate.py) | Trained checkpoint and simulator; writes per-episode results |
| Compare direct BC with latent action scoring | [init_planner.py](../squared1/init_planner.py), [build_targets.py](../squared1/build_targets.py), [evaluate_raw.py](../squared1/evaluate_raw.py) | Two checkpoints and a target bank; writes matched `pure_bc`/`raw` outcomes |
| Inspect the latest ten-seed tables | Colab sections 5–6 and the [README](../README.md#imitation-policies) | Recorded measurements; no training or simulator evaluation |

The tutorial implements Temporal GNN BC and the SVReg teaching examples. Its
BC-RNN and motion-forecasting sections summarize recorded results. The forecasting
models use a separate four-node graph and live in
[RobotDynamics-CS224W-Stanford](https://github.com/Quinten-Wu504/RobotDynamics-CS224W-Stanford).
They are different from this repository's 16-node policy graph.

## The three systems

**Behavior cloning (BC)** learns actions from demonstration observations/actions.
The **BC-RNN** baseline uses a recurrent neural network (RNN): a two-layer,
400-unit long short-term memory (LSTM) network and a five-component Gaussian
mixture model (GMM) action head. Its implementation comes from robomimic;
[bc_rnn.json](../configs/bc_rnn.json) supplies this repository's settings.

**Temporal GNN BC** uses a graph neural network (GNN) to encode robot/scene
geometry, a shared gated recurrent unit (GRU) to maintain memory for each node,
and a GMM to predict actions. See [graph.py](../squared1/models/graph.py) and
[temporal_bc.py](../squared1/models/temporal_bc.py).

**SVReg stage scoring** uses a separately trained latent predictor with sliced
variance regularization (SVReg), inspired by a Joint Embedding Predictive
Architecture (JEPA). A latent is the model's learned feature vector. The nominal
action still comes from Temporal GNN BC; the scorer ranks nearby translation
actions. See [temporal_svreg.py](../squared1/models/temporal_svreg.py),
[objectives.py](../squared1/models/objectives.py), and [planner.py](../squared1/planner.py).
Executing the SVReg model's own BC head would be a different experiment.

## Read the model code through its tensor shapes

Let `B` be batch size, `T` sequence length, `N=16` nodes, `H=64` node-memory
width, and `D=128` pooled latent width. Square D1 actions have seven coordinates:
three translation, three rotation, and one gripper command.

| Representation | Shape | Meaning |
|---|---|---|
| Graph observation | `[B, T, 224]` | 16 nodes × 14 recorded values |
| Node input after augmentation | `[B*T, 16, 33]` | 14 pose/finger values + 16 type-embedding values + 3 role flags |
| Edge features | `[B*T, 46, 17]` | Relative displacement (3), distance (1), relative rotation (9), relation flags (4) |
| Spatial node features | `[B*T, 16, 64]` | Three message-passing rounds |
| Histories passed to the GRU | `[B*16, T, 64]` | Independent node sequences sharing one set of recurrent weights |
| Recurrent state | `[1, B*16, 64]` | One GRU layer, separate state for each sample/node |
| Pooled recurrent features | `[B, T, 192]` | End-effector memory, mean scene memory, global mean |
| Projected latent | `[B, T, 128]` | Shared feature vector for the action head and auxiliary predictor |
| GMM means/scales | `[B, T, 5, 7]` | Five mixture components over seven-dimensional actions |

Each node's 14 recorded values are position (3), rotation matrix (9), and two
finger coordinates, populated at the end-effector node. Positions are centered
on the robot base. Edges encode kinematics, possible interaction, assembly
compatibility, and support. Possible-interaction edges are designed relations;
they are not measurements of contact.

`CartesianGraphCore.forward_nodes()` returns node features. Its default
`forward()` pools spatial features and returns `[B, D]`. `NodeActor` instead
calls `forward_nodes()`, applies recurrence, then uses the core's readout to pool
the recurrent features. This ordering is important: memory belongs to nodes
before the graph is summarized.

`NodeActor.forward_train()` returns a distribution with batch shape `[B, T]`
and event shape `[7]`; `log_prob(actions)` is `[B, T]`. `forward()` samples
actions. `forward_step()` accepts one frame per sample and returns the action
and updated recurrent state. The production controller resets memory every
ten steps. Low-noise evaluation fixes component scales at `1e-4`, but mixture
sampling still depends on the seeded random stream.

The Colab retains a native encoder and a PyTorch Geometric (PyG) subclass to
check that their mean aggregations agree with identical weights. The production
encoder uses native PyTorch operations. The subclass is a teaching adapter with
the same parameters; it does not define a separate experimental architecture.

## Training and gradient clipping

Complete [environment setup and data preprocessing](REPRODUCE.md#1-environment)
first. Run the following commands from the repository root. The baseline reads
the original Square D1 HDF5 dataset; graph models read the graph-preprocessed
dataset created by [prepare_graph.py](../squared1/prepare_graph.py).

```bash
# One full training run per component, all with training seed 101.
bash scripts/run.sh -m squared1.train --model bc_rnn --seed 101 \
  --dataset data/core/square_d1.hdf5 --output runs/guide_training

bash scripts/run.sh -m squared1.train --model temporal_bc --seed 101 \
  --dataset data/graph/square_d1.hdf5 --output runs/guide_training \
  --max-grad-norm 10

bash scripts/run.sh -m squared1.train --model svreg --seed 101 \
  --dataset data/graph/square_d1.hdf5 --output runs/guide_training \
  --max-grad-norm 10
```

These are full training commands, not notebook-sized demonstrations. To check
integration first, add `--smoke` and use a separate output directory. The smoke
run performs two training updates and a tiny rollout; it cannot estimate task
success. The CLI supports training seeds 101–110. Run all required seeds for a
multi-seed comparison.

The production budget is 300 epochs × 100 optimizer updates, with batch size
100, padded ten-step windows, and Adam learning rate `0.001`. Here an epoch is
a fixed update budget. Evaluation uses epoch 300, not the checkpoint with the
best monitoring score.

BC minimizes action negative log-likelihood (NLL). Joint SVReg training adds
next-latent mean squared error and the sliced variance penalty, each with weight
one in the supplied configuration. Gradients pass through both the current and
future encoded branches. There is no stop-gradient target or exponential-moving-
average teacher, and no separate pretraining stage in this experiment.

`--max-grad-norm 10` applies one global L2 gradient cap after backpropagation and
before Adam. For SVReg it covers the policy and auxiliary predictor together.
It is supported for `temporal_bc` and `svreg`, is disabled when omitted, and is
not accepted for `bc_rnn`. It changes training, not the action limits or
inference API. See [gradient_clipping.py](../squared1/gradient_clipping.py).

Clipped run names include `_clip10`, for example
`runs/guide_training/temporal_bc_seed101_clip10`. A smoke run adds `_smoke`.
The CLI saves the resolved configuration and refuses to reuse an existing run
directory. `Policy_Grad_Norms` from the clipped production step is the sum of
squared gradient norms **after clipping**; cap 10 therefore corresponds to a
value at most approximately 100. The Colab prints the unsquared norm returned
**before clipping** by PyTorch, so these two displays should not be compared
as if they were the same quantity.

## How SVReg stage scoring works

1. The pure Temporal GNN BC checkpoint supplies a nominal action. The separate
   SVReg checkpoint supplies latent features and an action-conditioned predictor.
2. [build_targets.py](../squared1/build_targets.py) constructs a target bank from
   the 80 training-demo IDs in [target_demos.json](../configs/target_demos.json).
   It keeps complete milestone trajectories and requires at least 20. Each
   accepted trajectory supplies five subgoal targets at each of ten memory phases.
3. At episode initialization, the planner chooses eight target trajectories
   whose initial horizontal nut positions are nearest the reset nut position.
   During control, heuristic geometry/contact rules select approach, initial
   lift/securing, lift-clear, alignment, or final-goal targets.
4. The candidate set is the nominal action plus six translations: `±0.08` on
   each of three axes. Translation is clamped to `[-1, 1]`; rotation and gripper
   match BC. There are seven candidates, distinct from the eight target demos.
5. The predictor rolls out each fixed candidate for `min(5, 9-phase)` steps
   from the same causal memory. Scoring uses mean squared latent distance,
   normalized by the target bank's per-coordinate scale, to the nearest selected
   target at the rollout-end phase. The scale has a production floor of `0.1`.
6. The controller executes the chosen first action and replans on the next step.
   Phase 9 uses nominal BC to avoid crossing a recurrent reset. The actor and
   predictor weights remain frozen during evaluation.

Rebuild the target bank whenever the scorer checkpoint changes: its latent
coordinate system changes during training. A bank from another scorer is not a
compatible reference. [engine.py](../squared1/engine.py) maintains separate actor
and predictor memories and preserves the pure policy's action-sampling stream.

The Colab's `score_candidates()` illustrates the rollout/distance calculation.
Its example uses a recorded action, eight later teaching latents, and unit
scale; it does not implement target selection or claim successful control.

## Evaluate a trained system

After the full training commands above have completed, this example evaluates
seed 101 on scene set D (100 scenes starting at 2800000). The checkpoint helper
selects the unique epoch-300 checkpoint. Use a new directory for each evaluation.

```bash
pure=$(python scripts/final_checkpoint.py runs/guide_training/temporal_bc_seed101_clip10)
scorer=$(python scripts/final_checkpoint.py runs/guide_training/svreg_seed101_clip10)

# Direct Temporal GNN BC evaluation.
mkdir -p runs/guide_eval
bash scripts/run.sh -m squared1.evaluate "$pure" \
  runs/guide_eval/temporal_seed101_set_d.json --seed-start 2800000 --episodes 100

# Paired direct-BC and stage-scoring evaluation.
bash scripts/run.sh -m squared1.init_planner --pure "$pure" --svreg "$scorer" \
  --dataset data/graph/square_d1.hdf5 --run runs/guide_planning/seed101_set_d \
  --seed 101 --seed-start 2800000 --episodes 100
export SQUARED1_RUN="$PWD/runs/guide_planning/seed101_set_d"
bash scripts/run.sh -m squared1.build_targets
bash scripts/run.sh -m squared1.evaluate_raw
python scripts/compare.py "$SQUARED1_RUN/evaluation.json"
```

`SQUARED1_RUN` points to the planner directory containing `manifest.json` and
`targets.npz`; it is not the model training directory. The manifest records
checkpoint hashes, dataset path, training seed, scene IDs, and target-demo IDs.
The paired report stores `pure_bc` and `raw` arms and verifies matching initial
states. `scripts/compare.py` counts successes, rescues (raw succeeds where pure
BC fails), and regressions (the reverse).

For a planner smoke check, run `squared1.evaluate_raw --smoke` after building
targets. It uses duplicate rollouts on a separate scene and writes
`smoke_evaluation.json`; the normal evaluator writes `evaluation.json`.

To evaluate BC-RNN, pass its epoch-300 checkpoint to `squared1.evaluate` with
the same scene range. See the [reproduction guide](REPRODUCE.md) for complete
environment details and additional evaluation examples. The supplied simulator
entrypoints require CUDA and EGL rendering; CPU-only support in the Colab does
not imply CPU-only support for this full evaluation workflow.

## Read results and artifacts correctly

| Artifact | Purpose |
|---|---|
| Saved training configuration and checkpoints | Identify model settings, seed, clipping cap, and epoch |
| Planner `manifest.json` | Identify the paired checkpoints, data, and scene protocol |
| `targets.npz` and `target_report.json` | Scorer-specific target latents, scale, and accepted demonstrations |
| Direct evaluation JSON | Per-episode success, steps, initial-state hashes, and recorded errors |
| Paired `evaluation.json` | Outcomes and action/initial-state hashes for `pure_bc` and `raw` |
| Colab `blog_outputs/` | CSV summaries and plots recomputed from recorded measurements |
| `evidence/` | Packaged archival outcomes and provenance; separate from newly generated runs |

The latest control tables use training seeds 101–110 and six sets of 100 scenes.
Their starts are A: `950000`, B: `2700000`, C: `2710000`, D: `2800000`,
E: `2810000`, and F: `2820000`. These are 600 unique scenes reused across ten
training seeds, producing 6,000 episodes per method. For a combined row,
average sets within each seed, then compute the mean and sample standard
deviation (SD) across those ten averages. Do not average the six SDs.

`scripts/report.py` summarizes the bundled archival evidence; it does not scan
new run directories or regenerate the latest six-set table. Use the Colab for
the latest recorded-table aggregation and the JSON reports for new experiments.
The reproduction guide also retains commands for archival scene protocols;
specify scene IDs explicitly when running a particular comparison.

The recorded results are observations under the documented protocol. Graph
policies and BC-RNN differ in inputs, capacity, and clipping, so their score
difference does not isolate message passing. The interactive recordings use
unclipped checkpoints and illustrate the mechanisms, rather than episodes from
the clipped six-set study. No trained checkpoints or full dataset are bundled;
fresh training can produce different results.

## Common questions

- **Why did a command refuse an existing output?** Training, planner setup,
  target construction, and evaluation protect existing artifacts. Choose a fresh
  run/report path and keep the prior run for comparison.
- **Why does a model reload fail?** Use the pinned repository environment and
  the appropriate model registration through the provided entrypoints. Match
  graph data to graph models and rebuild targets for the selected scorer.
- **Why is `--max-grad-norm` unrecognized?** Update to a revision containing
  merged [PR #1](https://github.com/harishbalasub/squared1-eval/pull/1). It is
  available on `main`; use it on `squared1.train`, only for the graph models.
- **Why are Colab playback controls missing?** Run the display cell in a
  frontend that executes the sandboxed HTML/JavaScript iframe. A static preview
  does not validate playback. The assets load from GitHub or a local `assets/`
  directory.
- **Why don't notebook losses imply task success?** The notebook performs one
  update per teaching model on four short windows. Simulator success requires
  separately trained checkpoints and complete rollouts.
