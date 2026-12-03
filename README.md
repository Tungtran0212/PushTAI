# PushTAI

Diffusion Policy on Push-T with a hybrid world model. Diffusion Policy proposes 16 candidate plans, a world model (a linear state-space model for the robot + an MLP for the T-block) imagines each one, and the robot executes the plan that brings the T-block closest to the goal. On the 50 Push-T test episodes this raises the success rate of the same trained policy from 34% to 74%, without retraining it.

| Method (50 test episodes) | Mean score | Success |
|---|---|---|
| Diffusion Policy, original sampler (DDPM 100) | 0.894 | 48% |
| Diffusion Policy, one sample (DDIM 16) | 0.879 | 34% |
| **DP proposes 16 plans + world model selects (DDIM 16)** | **0.944** | **74%** |

A later run of the current code ([`results/`](results/README.md), Dec 2 2026) gives 0.824 / 48% for the original Diffusion Policy and 0.937 / 78% with the world model; that run used a world model stopped at epoch 75 (see the caveat there).

Method, all numbers and caveats: [`world_model/README.md`](world_model/README.md). Full write-up: [`report/bao_cao_equations.docx`](report/bao_cao_equations.docx).

## Contents

| Path | What it is |
|---|---|
| [`colab_diffusion_policy.ipynb`](colab_diffusion_policy.ipynb) | Runs everything on Google Colab: environment, Diffusion Policy training, world model, comparison, demo videos |
| [`world_model/pusht_world_model.py`](world_model/pusht_world_model.py) | Hybrid world model (robot SSM + T-block MLP): training and evaluation |
| [`world_model/dp_wm.py`](world_model/dp_wm.py) | Original Diffusion Policy vs "DP proposes + world model selects" on the 50 test episodes |
| [`world_model/demo_compare.py`](world_model/demo_compare.py) | Side-by-side videos of both methods from the same initial state |
| [`world_model/README.md`](world_model/README.md) | Method, parameters, results, SSM derivation |
| [`results/`](results/) | Logs of the runs reported in the README and the report |
| [`report/`](report/) | The report (Word) and the scripts that convert its equations |

This repository holds only the new code. It runs inside the original [Diffusion Policy](https://github.com/real-stanford/diffusion_policy) code base, which provides the Push-T environment, the policy and its training script.

## Run on Google Colab (recommended)

1. Open [`colab_diffusion_policy.ipynb`](colab_diffusion_policy.ipynb) in Colab and pick a **GPU** runtime (T4 or A100).
2. Run the cells in order:

| Section | What it does | Time on a T4 |
|---|---|---|
| 1 | Mount Google Drive (outputs are saved there) | – |
| 2 | Clone real-stanford/diffusion_policy and this repo, copy `world_model/` into it | < 1 min |
| 3–4 | Build the Python 3.9 / PyTorch 1.12.1 environment, check the GPU, download the Push-T data | 10–15 min |
| 5a | Train Diffusion Policy (low-dim), 200 epochs | several hours |
| 6–7 | Evaluate the best checkpoint with the repo's own `eval.py`, watch a video | optional |
| 8 | Train the world model | a few minutes |
| 9 | Original Diffusion Policy vs DP + world model, 50 test episodes | 10–15 min |
| 10 | Side-by-side demo videos | a few minutes |

**Already have the checkpoints on Drive?** Run sections 1–4 and go straight to 9 and 10. Do **not** rerun 5a: it would resume and keep training in the same folder. Section 8 can be skipped if `world_model/model.pt` (or `world_model/hybrid/model.pt`) is already on Drive.

## Run elsewhere

```bash
git clone https://github.com/real-stanford/diffusion_policy.git
git clone https://github.com/Tungtran0212/PushTAI.git
cp -r PushTAI/world_model diffusion_policy/
cd diffusion_policy
# create the robodiff environment as described in the Diffusion Policy README,
# download data/pusht, and train a low-dim Diffusion Policy (or use your checkpoint)

python world_model/pusht_world_model.py --zarr data/pusht/pusht_cchi_v7_replay.zarr --out data/outputs/world_model
python world_model/dp_wm.py --dp_ckpt <diffusion_policy.ckpt> --wm_dir data/outputs/world_model
python world_model/demo_compare.py --dp_ckpt <diffusion_policy.ckpt> --wm_dir data/outputs/world_model
```

## Results files

[`results/`](results/README.md) holds the outputs of the Colab runs: the Diffusion Policy training log, the trained world model (`model.pt`, 0.8 MB, usable directly with `--wm_dir results/world_model`), the comparison of section 9 and the demo videos of section 10. Its README lists every file and the numbers of each run.

## Credits

Built on [Diffusion Policy: Visuomotor Policy Learning via Action Diffusion](https://diffusion-policy.cs.columbia.edu/) by Cheng Chi, Siyuan Feng, Yilun Du, Zhenjia Xu, Eric Cousineau, Benjamin Burchfiel and Shuran Song (RSS 2023), released under the MIT License; its license is kept in [`LICENSE`](LICENSE).
