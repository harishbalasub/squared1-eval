# Reproduce the Square D1 protocol

## 1. Environment

Reference: Linux, Python 3.11.18, NVIDIA GB10, PyTorch 2.9.1+cu130, torchvision 0.24.1, MuJoCo 2.3.2. CUDA GPU + EGL rendering is required by the simulator evaluation entrypoints. Other GPUs can use a compatible PyTorch build, but bitwise training/evaluation equivalence across hardware is not promised. Training uses the historical nondeterministic GPU kernels; inference explicitly enables deterministic arithmetic and seeds policy sampling.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# Select an appropriate official PyTorch wheel for your GPU. Reference build:
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
bash scripts/install_sources.sh
```

The source installer pins robosuite, robomimic and MimicGen to the recorded Git revisions. It refuses dirty dependency trees. Check upstream licensing before downloading data or redistributing derived assets. Optional-device warnings are not evidence of failed control; import errors must be resolved before training.

## 2. Download and preprocess data

```bash
bash scripts/run.sh -m mimicgen.scripts.download_datasets --download_dir data --dataset_type core --tasks square_d1
bash scripts/run.sh -m squared1.prepare_graph data/core/square_d1.hdf5 data/graph/square_d1.hdf5
```

Use the **core Square D1 1,000-demo** HDF5. Graph preprocessing restores every recorded simulator state and checks end-effector/object agreement. It writes atomically and refuses existing outputs. It does not use reward or future actions as graph features. For a preprocessing smoke only, add `--limit 2` and choose a different output filename. Record the file SHA256 of your downloaded dataset; compare against `evidence/data_checksums.json`. HDF5 compression/library versions can change the reconstructed graph file byte hash even when observation arrays agree; array equality is the decisive graph-preprocessing check. Do not train on the smoke subset for a reported result.

## 3. Train all required components

Three training components support the three systems. The planner needs **both** `temporal_bc` and `svreg` from the same training seed. The default configurations preserve 300 epochs × 100 updates, batch 100, padded ten-step windows, Adam 0.001, no gradient clipping, 1,000 demonstrations. No stop-gradient/EMA or projector is used by SVReg.

```bash
for seed in 101 102 103 104 105; do
  bash scripts/run.sh -m squared1.train --model bc_rnn --seed "$seed" --dataset data/core/square_d1.hdf5 --output runs/training
  bash scripts/run.sh -m squared1.train --model temporal_bc --seed "$seed" --dataset data/graph/square_d1.hdf5 --output runs/training
  bash scripts/run.sh -m squared1.train --model svreg --seed "$seed" --dataset data/graph/square_d1.hdf5 --output runs/training
done
```

To check each trainer before a full run, use `--smoke --output runs/smoke` (two updates, tiny rollout). This does not alter production configs. Output directories cannot be reused silently. An epoch is 100 minibatch updates, not a full traversal of the dataset. Monitoring uses separate reset scenes 960000–960049 every 100 epochs and is isolated from the training RNG. It is not the final evaluation.

### Optional Temporal BC and SVReg gradient clipping

Temporal GNN BC and SVReg support `--max-grad-norm`. Omit it to retain
historical unclipped training. This option keeps the original spatial graph,
node-wise GRU, pooled readout, and GMM head unchanged. It does not enable the
modified relational readout. Seeds 101–110 are accepted.

```bash
for seed in 101 102 103 104 105 106 107 108 109 110; do
  bash scripts/run.sh -m squared1.train --model temporal_bc --seed "$seed" \
    --dataset data/graph/square_d1.hdf5 --output runs/temporal_clipped \
    --max-grad-norm 10
done
mkdir -p runs/clipped_evaluation
checkpoint=$(python scripts/final_checkpoint.py runs/temporal_clipped/temporal_bc_seed101_clip10)
bash scripts/run.sh -m squared1.evaluate "$checkpoint" \
  runs/clipped_evaluation/seed101_950000.json --episodes 100 --seed-start 950000
```

The cap must be finite and positive and is supported for `temporal_bc` and `svreg`.
It applies to the combined L2 norm of all policy gradients after backward and
before each Adam update. Nonfinite gradients abort the clipped update. The
threshold is saved as `algo.max_grad_norm` in the run config and checkpoint;
clipped run names include `_clip10` (or the selected threshold). Evaluation
requires no clipping flag. Old checkpoints without this field remain supported.
The existing `Policy_Grad_Norms` log reports the sum of squared **post-clipping**
gradient norms, so a cap of 10 bounds that metric near 100, not 10.

Use `--smoke` with a separate output directory for a short integration check.
Training schedule, data, learning rate and checkpoint-selection rules otherwise
remain unchanged. This optional mode does not change the bundled archival scores.

## 4. Fixed-final imitation evaluations

Use epoch 300 even if an earlier checkpoint has better monitoring success. `final_checkpoint.py` requires exactly one epoch-300 match, including filenames with monitoring suffixes.

```bash
mkdir -p runs/evaluation
for seed in 101 102 103 104 105; do
  bc=$(python scripts/final_checkpoint.py "runs/training/bc_rnn_seed$seed")
  temporal=$(python scripts/final_checkpoint.py "runs/training/temporal_bc_seed$seed")
  bash scripts/run.sh -m squared1.evaluate "$bc" "runs/evaluation/bc_rnn_${seed}_950000.json" --seed-start 950000 --episodes 100
  bash scripts/run.sh -m squared1.evaluate "$temporal" "runs/evaluation/temporal_${seed}_950000.json" --seed-start 950000 --episodes 100
done
```

Optional `--video-dir NEW_DIRECTORY --video-episodes 1` records the first scene only. Never choose scenes after seeing outcomes. The evaluator refuses existing reports/videos, records initial-state hashes, and retains physics-error information. Original GMM low-noise evaluation still samples mixture components; deterministic arithmetic alone is insufficient without the seeded sampling stream.

## 5. Raw all-stage scoring and its matched pure-BC control

```bash
for seed in 101 102 103 104 105; do
  pure=$(python scripts/final_checkpoint.py "runs/training/temporal_bc_seed$seed")
  svreg=$(python scripts/final_checkpoint.py "runs/training/svreg_seed$seed")
  bash scripts/run.sh -m squared1.init_planner --pure "$pure" --svreg "$svreg" --dataset data/graph/square_d1.hdf5 --run "runs/planning/seed$seed" --seed "$seed"
  export SQUARED1_RUN="$PWD/runs/planning/seed$seed"
  bash scripts/run.sh -m squared1.build_targets
  bash scripts/run.sh -m squared1.evaluate_raw --smoke
  bash scripts/run.sh -m squared1.evaluate_raw
done
```

`--smoke` performs duplicate full rollouts on separate scene 980501 and checks exact action hashes for each arm; these are implementation checks, not primary outcomes. Production evaluates `pure_bc` and `raw` on 1340000–1340099. The output JSON contains both arms and checks paired initial-state hashes. No learned value/diagonal-metric heads are needed for raw scoring.

The target bank uses the exact 80 demo IDs in `configs/target_demos.json`, not test outcomes. Targets are encoded at each recurrent phase; at least 20 complete demonstration trajectories are required. Normalization uses their latent features with standard-deviation floor 0.1. The five stage rules use privileged geometry/contact; they are not verified semantic grasp/insertion labels. Candidates vary translation ±0.08 on each axis; H=min(5,9-phase), execute only the first action, replan, preserve BC rotation/gripper, and fall back to BC in memory phase 9. Both encoder and predictor are frozen.

For a new fully matched three-way comparison, additionally evaluate nongraph BC with `--seed-start 1340000`. Those are **new** results, not the historical blog baseline.

### Clipped SVReg raw scoring with clipped Temporal BC

Train a separate SVReg checkpoint with the same optional cap. This clips the
**combined** BC + latent-prediction + SVReg loss gradients globally across the
encoder, temporal GRU, action head, and auxiliary predictor, before each optimizer
step. It does not clip each loss or module independently. SVReg is joint training,
not a separate pretraining-only stage. The default loss weights remain unchanged.

```bash
for seed in 101 102 103 104 105 106 107 108 109 110; do
  bash scripts/run.sh -m squared1.train --model svreg --seed "$seed" \
    --dataset data/graph/square_d1.hdf5 --output runs/svreg_clipped \
    --max-grad-norm 10
  pure=$(python scripts/final_checkpoint.py "runs/temporal_clipped/temporal_bc_seed${seed}_clip10")
  scorer=$(python scripts/final_checkpoint.py "runs/svreg_clipped/svreg_seed${seed}_clip10")
  for start in 2800000 2810000 2820000; do
    run="runs/clipped_planning/seed${seed}_scenes${start}"
    bash scripts/run.sh -m squared1.init_planner --pure "$pure" --svreg "$scorer" \
      --dataset data/graph/square_d1.hdf5 --run "$run" --seed "$seed" \
      --seed-start "$start" --episodes 100
    export SQUARED1_RUN="$PWD/$run"
    bash scripts/run.sh -m squared1.build_targets
    bash scripts/run.sh -m squared1.evaluate_raw
done
done
```

Run the Temporal BC training block above first, or provide your existing clipped
Temporal BC checkpoints. The planner accepts training seeds 101–110 and pairs
both arms on the specified reset scenes. Each report contains `pure_bc` and `raw`;
the nominal BC policy is identical in both arms. To isolate scorer clipping,
compare original and clipped SVReg checkpoints using the same pure BC checkpoint,
scene IDs, and target-demo IDs. Always rebuild targets for a different scorer:
its latent representation changes during training. Clipping adds no inference
flag, candidate restriction, or new planner architecture. Both models are frozen
during scoring. Executing the SVReg action head directly is a different experiment.

These example scene pools have already been evaluated in this project; choose
new pools in advance for a new held-out test. Cap 10 is an experimental setting,
not a guarantee of improved success. Bundled archival results remain unchanged.

## 6. Reporting and limitations

```bash
python scripts/report.py  # recomputes bundled archival evidence, not runs/
python scripts/compare.py runs/planning/seed101/evaluation.json
```

Report all evaluated training seeds, mean and sample SD; same reset scenes are reused. A rescue means raw succeeds while pure BC fails, and a regression is the converse. Verify hashes before pairing. Never mix fixed-final scores with monitoring or select checkpoints on test success. No claim of statistical independence across 500 repeated seed–scene outcomes.

No trained checkpoint or full dataset is distributed. Archived checkpoint hashes are included for identification. To regenerate the exact archival scores you need those exact checkpoints, data and runtime; fresh training on another machine may differ. The repository refactor is validated separately from a complete 15-training-run reproduction. See `evidence/repository_validation.json` for the checks actually run; do not interpret a short smoke as confirmation of all reported scores.
