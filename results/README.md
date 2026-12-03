# Results

Outputs of the Colab runs behind this repository. The Diffusion Policy checkpoints (about 1 GB each) are not included.

| Path | Run | Content |
|---|---|---|
| [`diffusion_policy/logs.json.txt`](diffusion_policy/logs.json.txt) | Diffusion Policy training, low-dim Push-T, Nov 2026 | Losses per step, test score every 50 epochs. Best: epoch 100, `test/mean_score` 0.894 |
| [`world_model/model.pt`](world_model/model.pt) | Hybrid world model, 300 epochs, Nov 2026 | The trained model (SSM gains + block MLP). `dp_wm.py --wm_dir results/world_model` loads it directly |
| [`world_model/metrics.json`](world_model/metrics.json) | same | Validation errors: one step and imagined rollouts of 1–32 steps, with the "block stays still" baseline |
| [`world_model/train_log.jsonl`](world_model/train_log.jsonl) | same | Training loss per epoch, validation error every 25 epochs |
| [`dp_wm/`](dp_wm/) | `dp_wm.py`, Dec 2 2026 | `summary.json` (scores per method and per episode), `examples_dp.png`, `examples_dp_wm.png` (first 8 test episodes) |
| [`demo/`](demo/) | `demo_compare.py`, Dec 2 2026 | Side-by-side videos for seeds 100003–100005, last frames, `demo_summary.json` |

## World model (validation, only where the block moves)

| | One step | 32 imagined steps (3.2 s) |
|---|---|---|
| Hybrid world model | block 0.150 px / 0.074°, robot 0.00002 px | block 0.666 px / 0.428° |
| Baseline: block stays still | block 3.56 px / 1.75° | block 53.26 px / 27.67° |

## Run of Dec 2 2026 (`dp_wm/`, 50 test episodes)

| Method | Sampler | Mean score | Success | Steps to success (mean) | World model error | Time |
|---|---|---|---|---|---|---|
| Diffusion Policy (original) | DDPM 100 | 0.824 | 48% (24/50) | 177 | – | 188 s |
| DP + world model selects | DDIM 16 × 16 plans | 0.937 | 78% (39/50) | 147 | 1.33 px | 253 s |

Demo (`demo/`), score per seed (step of success):

| Method | 100003 | 100004 | 100005 |
|---|---|---|---|
| Diffusion Policy (original) | 1.00 (128) | 1.00 (no success step) | 0.28 |
| DP + world model selects | 1.00 (114) | 1.00 (125) | 0.99 |

**Caveat: the Dec 2 runs did not use the world model in this folder.** A world model training run was interrupted at epoch 75 just before them and left `world_model/model.pt` on Drive; `find_world_model` picks that file before `world_model/hybrid/model.pt`, so `dp_wm/` and `demo/` used the epoch-75 model (one-step block error 0.30 px instead of 0.150 px, see its log). This is consistent with the higher world model error (1.33 px vs 0.70 px in the earlier run reported in [`../world_model/README.md`](../world_model/README.md)). To rerun with the 300-epoch model, delete or rename `world_model/model.pt` and `world_model/train_log.jsonl` on Drive (or pass `--wm_dir` pointing to `results/world_model`) and rerun sections 9 and 10.
