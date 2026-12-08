# SVReg decision playback

Open `publication/colab/svreg_playback_example.html` for a self-contained recording. It embeds video and actual per-step candidate distances; no server or checkpoint is required. The Colab notebook includes the same example.

The left video and right active stage/seven bars are synchronized. Lower distance is preferred; values are not probabilities. Bar scale is shared within a frame. Targets change with stage, so cross-stage distance is not a global progress measure. ±X/Y/Z are offsets to BC translation, not absolute movement directions. Rotation/gripper remain BC. Every tenth step is a memory-boundary BC fallback.

To record another scene using the installed simulation environment:

```bash
python -m squared1.visualize_svreg RUN_DIRECTORY OUTPUT_DIRECTORY --scene 1340000
```

RUN_DIRECTORY must contain the planner manifest.json with matching pure/SVReg checkpoint paths and SHA256 values, plus its targets.npz target bank. Use trusted checkpoints. The output directory must be new. This loads existing policies; it does not train or modify the run. A second, uninstrumented rollout must match every action exactly before the playback is written. Outputs are trace.json, rollout.mp4, and playback.html.

The example uses training seed 101, scene 1340000, 300-epoch checkpoints. It succeeded in 218 actions and matches archived initial state and action hashes. EGL cleanup warnings occurred after successful recording; no rollout physics error was reported. Browser rendering and hosted Colab execution have not been visually verified in this environment.
