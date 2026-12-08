# Temporal GNN BC visual playback

Open `publication/colab/Graph_JEPA_MimicGen.ipynb` and use sections 8–9. Upload the updated `colab_bundle.zip` in the asset-loading cell.

- **Watch immediately:** section 8 opens a self-contained recorded example, also available as `publication/colab/temporal_playback_example.html`. No simulator or GPU is required for playback.
- **Run a selected scene:** select a GPU Colab runtime, run the isolated simulator setup, upload a trusted pure Temporal BC checkpoint, then enter a scene seed and click Run. The random-scene button selects a reproducible seed. No demonstration dataset is needed.
- **Read the display:** simulator video and the moving 3D graph share a timeline. Choose one of three message rounds. Edges encode message norms; halos encode GRU update norms. Click a node to highlight its incoming messages. A timeline label identifies the policy's ten-step memory resets. The simulation and 3D graph are displayed side by side; the memory inspection panel has been removed. Use the frame buttons to inspect grasping and insertion.

The recorder uses read-only PyTorch forward hooks, not an additional forward pass. It does not change weights, actions or memory. Graph nodes use actual simulator poses. Directed message norms are not attention weights or causal importance. Geometry and diagnostics describe the pre-action state; the terminal frame holds the last memory and messages while showing final geometry. The graph's table plane is schematic, while node positions are measured.

## Run outside Colab

With the repository simulator environment installed:

```bash
bash scripts/run.sh -m squared1.visualize_temporal \
  /path/to/trusted/temporal_bc_epoch300.pth \
  runs/visual_scene950000 --scene 950000 --verify
```

This writes `rollout.mp4`, `trace.json` and a self-contained `playback.html`. Existing output directories are refused. `--verify` replays without hooks or rendering and requires exact action equality, initial-state equality and equal success. Errors stop the run; a partial video is not reported as a successful diagnostic capture. Checkpoints use pickle and must be trusted. Only pure Temporal GNN BC Square D1 checkpoints are accepted.

The local seed-101 checkpoint, when supplied by the experiment owner, is at `publication/colab/checkpoints/temporal_bc_seed101_epoch300.pth`. It is ignored by Git and **not included** in either ZIP or the public repository. Other users must supply a trained checkpoint. No checkpoint is uploaded to a service by these changes.

## Validation and boundaries

The bundled example uses the archived seed-101 epoch-300 checkpoint, scene 950000, and completes successfully in 151 steps. A real DGX rollout matches the uninstrumented duplicate action-for-action and matches the archived evaluation's initial-state hash, success and length. All ten-step memory resets were checked. See `temporal_visualization_validation.json` for hashes. The EGL renderer printed teardown warnings after completed verification; no rollout physics error was reported.

Hosted Colab dependency installation and browser layout have not been verified in this session. The isolated Python 3.11 runtime uses pinned simulator sources and PyTorch 2.9.1 CUDA 12.8; the original DGX uses CUDA 13. Exact archived results across hardware are not promised. Browser playback uses inline video and canvas, without CDN dependencies. Browser automation refused local-file preview in this session; JavaScript control logic and notebook syntax were checked separately.

After changing recorder sources, run `python scripts/package_temporal_visualization.py` to refresh the source ZIP in the Colab bundle. Re-record the example only when needed; this packaging command never launches simulator jobs. Existing notebook teaching cells and model/training code remain unchanged apart from the asset-presence check.
