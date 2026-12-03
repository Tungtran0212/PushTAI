# Diffusion Policy + hybrid world model on Push-T

Diffusion Policy proposes 16 candidate plans, a hybrid world model imagines each one, and the robot executes the plan that brings the T-block closest to the goal. On the 50 test episodes of Push-T this raises the success rate of the same trained policy from 34% to 74% (mean score 0.879 → 0.944). The policy is not retrained.

| Method (50 test episodes) | Mean score | Success | Time for 50 episodes |
|---|---|---|---|
| Diffusion Policy, original sampler (DDPM 100), evaluation during training | 0.894 | 48% (24/50) | – |
| Diffusion Policy, one sample (DDIM 16) | 0.879 | 34% (17/50) | 47 s |
| **DP proposes 16 plans + world model selects (DDIM 16)** | **0.944** | **74% (37/50)** | 270 s |

Details and caveats are in [Results](#5-results).

---

## 1. Idea

Diffusion Policy is **multimodal**: from the same observation it can produce different plans (walk around the left of the block, or the right). The original policy draws **one** plan per decision and executes it without checking it, so an unlucky draw can push the block the wrong way.

This folder adds a selection step and changes nothing else:

```
every 8 steps (0.8 s):
  observation (last 2 frames) ──> Diffusion Policy ──> 16 candidate plans (15 actions each)
                                                            │
  current state ──> hybrid world model imagines every plan for 15 steps (1.5 s)
                                                            │
                     cost = distance of the T-block to the goal ──> pick the lowest cost
                                                            │
                     execute the first 8 actions in the real simulator, then repeat
```

The hybrid world model has two parts:

- **Robot: a linear state-space model (SSM).** The robot follows each commanded target through a PD controller and is never deflected by contact, so its motion is exactly linear. The matrices A and B are computed from the controller gains, not learned.
- **T-block: an MLP.** Contact and friction are hard to write down, so a small network learns how much the block shifts and rotates in one step.

No learning happens during control: Diffusion Policy and the MLP only run forward, and the choice is an argmin over 16 numbers. Both networks are trained beforehand with gradient descent on an MSE loss.

---

## 2. Files

| File | Content |
|---|---|
| [`pusht_world_model.py`](pusht_world_model.py) | Hybrid world model: SSM for the robot, MLP for the T-block. Trains and evaluates it on the demonstration data |
| [`dp_wm.py`](dp_wm.py) | Compares the original Diffusion Policy (`dp`) with "DP proposes + world model selects" (`dp+wm`) on the 50 test episodes |
| [`demo_compare.py`](demo_compare.py) | Side-by-side videos of both methods from the same initial state |
| [`../colab_diffusion_policy.ipynb`](../colab_diffusion_policy.ipynb) | Colab notebook: environment, Diffusion Policy training, then sections 8–10 for this folder |

---

## 3. How to run

This folder runs inside a clone of [real-stanford/diffusion_policy](https://github.com/real-stanford/diffusion_policy): copy `world_model/` into the root of that clone, then run the commands below from that root, in its `robodiff` environment (Python 3.9, PyTorch 1.12.1). On Colab, the notebook does all of this: cell 2 clones both repositories and copies the folder, cell 3 builds the environment with micromamba.

```bash
# 1) train the world model (a few minutes on a GPU, no Diffusion Policy needed)
python world_model/pusht_world_model.py \
    --zarr data/pusht/pusht_cchi_v7_replay.zarr --out data/outputs/world_model

# 2) original Diffusion Policy vs DP + world model, 50 test episodes (~10 min on a T4)
python world_model/dp_wm.py --dp_ckpt <path/to/epoch=0100-test_mean_score=0.894.ckpt> \
    --wm_dir data/outputs/world_model

# 3) side-by-side videos
python world_model/demo_compare.py --dp_ckpt <same .ckpt> \
    --wm_dir data/outputs/world_model --seeds 100003,100004,100005
```

Useful options of `dp_wm.py`:

| Option | Default | Meaning |
|---|---|---|
| `--dp_sampler`, `--dp_steps` | `ddpm`, `100` | Sampler of the baseline. The default is the original Diffusion Policy. `ddim 16` gives the same sampler as `dp+wm` |
| `--wm_sampler`, `--wm_steps` | `ddim`, `16` | Sampler used to draw the candidates |
| `--n_candidates` | `16` | Plans proposed per decision |
| `--n_exec` | `8` | Actions executed per decision |
| `--seed` | `0` | Random seed; repeat with other seeds to measure the spread |

Outputs:

- `<out>/`: `model.pt`, `metrics.json`, `summary.json`, `comparison.png`, `rollout_example.png`
- `<out>/dp_wm/`: `summary.json`, `examples_dp.png`, `examples_dp_wm.png`
- `<out>/demo/`: `demo_seed<seed>.mp4`, `final_seed<seed>.png`, `demo_summary.json`

A world model trained with the earlier layout (`<out>/hybrid/model.pt`) is still found automatically.

---

## 4. Method

### 4.1 Push-T and the data

A circular robot (radius 15 px) pushes a T-shaped block on a 512 × 512 px table into a fixed goal pose (position (256, 256), angle π/4). An episode succeeds when the block covers more than 95% of the goal area.

- **State** (5 numbers): robot x, y; block x, y, angle.
- **Action** (2 numbers): the **target position** of the robot, not a velocity.

Physics of the env ([`pusht_env.py`](https://github.com/real-stanford/diffusion_policy/blob/main/diffusion_policy/env/pusht/pusht_env.py)):

| Property | Value and consequence |
|---|---|
| Control / simulation rate | 10 Hz / 100 Hz: each action = **10 substeps** |
| Robot controller | PD with k_p = 100, k_v = 20 |
| Robot body | Kinematic: contact **never** deflects it; it keeps its velocity between steps |
| T-block | `space.damping = 0`: the block stops as soon as it is not pushed |
| Consequence | The block pose almost fully describes the block, but the robot velocity is **not recorded** and must be recovered |

**Data:** `pusht_cchi_v7_replay.zarr`, about 200 human demonstrations recorded with a mouse. Each row is (state, action) **before** one `env.step`. Only positions are recorded.

- Diffusion Policy trains on 90 episodes (repo default), 2% held out.
- The world model uses all episodes as single-step transitions, split by episode: 90% train, 10% validation (2,595 transitions). In the validation set the block actually moves in 42.9% of the steps.

### 4.2 Diffusion Policy (the baseline)

Unchanged from the repo: config `train_diffusion_unet_lowdim_workspace`, task `pusht_lowdim`.

| Setting | Value |
|---|---|
| Observation | 9 keypoints of the T + robot position = 20 numbers, last 2 steps |
| Predicted / executed actions | 16 / 8 |
| Network | 1D conv U-Net with FiLM conditioning, channels 256-512-1024, 65.8 M parameters |
| Diffusion | 100 noise levels, squared-cosine schedule, the network predicts the noise |
| Optimiser | AdamW, lr 1e-4, weight decay 1e-6, cosine schedule with 500 warm-up steps, batch 256 |
| Weights used at test time | EMA (power 0.75, max decay 0.9999) |
| Training run | 200 epochs on Colab, test every 50 epochs; checkpoint **epoch 100** used everywhere |

### 4.3 Hybrid world model

**Robot part: linear SSM.** Per axis the state is position p and velocity v, the input is the commanded target u. One simulator step (Δt = 0.01 s) is

```
v' = v + Δt · (k_p · (u − p) − k_v · v)
p' = p + Δt · v'
```

which is linear: `[p', v'] = A_s [p, v] + B_s u` with `A_s = [[0.99, 0.008], [−1, 0.8]]`, `B_s = [0.01, 1]`. The command is held for 10 substeps, so one action is

```
x_{t+1} = A x_t + B u_t,   A = A_s^10,   B = (A_s^9 + … + A_s + I) B_s

A = [[ 0.704328,  0.029932],      B = [0.295672,
     [-3.741477, -0.006552]]           3.741477]
```

The x and y axes use the same A and B. **Velocity observer:** the data has no velocity, so the first row of the model written for the previous step is solved for `v_{t−1}` from `p_{t−1}, p_t, u_{t−1}`, then the second row gives `v_t`. At the start of an episode the robot is at rest (`v = 0`). Derivation and checks: [Appendix A](#appendix-a-the-robot-ssm).

**Block part: MLP in the block's frame.** All inputs are measured from the block centre and rotated into the block's orientation, so the same push looks the same wherever the block sits on the table.

| Input (block frame) | Numbers | Why |
|---|---|---|
| Robot position now | 2 | Where the robot touches the block |
| Commanded target | 2 | Where the robot is being pulled |
| Robot position at t+1, from the SSM | 2 | Where the robot will actually be: how far it pushes |
| Robot velocity, from the SSM (rotated only) | 2 | How hard and in which direction it moves |

Output: the block's shift along its own two axes and its rotation (3 numbers), rotated back to the table frame and added to the current pose.

| Training setting | Value |
|---|---|
| Network | 4 hidden layers × 256, SiLU; inputs and outputs standardised |
| Loss | MSE on the standardised block change |
| Optimiser | AdamW, lr 1e-3, weight decay 1e-5, cosine schedule |
| Batch / epochs | 1,024 / 300 |
| Checkpoint | best one-step validation error on steps where the block moves |

**Imagining a plan:** the two parts alternate step by step. At each step the SSM moves the robot, then the MLP moves the block using the block pose from the previous step and the robot motion from the SSM.

### 4.4 Selection

| Setting | Value |
|---|---|
| Candidates per decision | 16, drawn from the same observation as one GPU batch |
| Sampler for candidates | DDIM, 16 steps (reuses the network trained with DDPM; about 6× faster than DDPM 100) |
| Part of a plan scored | Actions 1–15 (action 0 belongs to the older observation frame and is dropped) |
| Part executed | Actions 1–8 (0.8 s); the other 7 are discarded and the cycle repeats |
| Cost | Mean distance (px) between the 8 corners of the imagined T and the 8 corners of the goal T, averaged over the 15 steps with weight k/15 on step k |

Scoring 15 steps lets the selector recognise a plan that first walks around the block and only pushes later. Executing 8 keeps the robot responsive, because imagined rollouts get less accurate with length.

### 4.5 Evaluation protocol

Identical to the repo's test runner (`pusht_lowdim.yaml`):

- 50 fixed initial states: seeds **100000–100049**, `legacy=True`;
- at most **300 steps** (30 s);
- score of an episode = **highest reward** reached (coverage / 0.95, capped at 1);
- **mean score** = average over the 50 episodes (`test/mean_score`);
- **success** = coverage above 95% at some point.

---

## 5. Results

### 5.1 Diffusion Policy training

| Epoch | `test/mean_score` | `train/mean_score` |
|---|---|---|
| 0 | 0.129 | 0.087 |
| 50 | 0.799 | 0.980 |
| **100** | **0.894** | 0.904 |
| 100, re-evaluated after resuming | 0.829 | – |
| 150 | 0.796 | – |
| 200 | 0.765 | – |

- At epoch 100: 24/50 episodes succeed, 5/50 score below 0.5.
- The lowest `val_loss` (about 0.04) was around epochs 30–50. A low denoising loss does not mean a high task score, so checkpoints are chosen by test score.
- Re-evaluating the same checkpoint gave 0.829 instead of 0.894: one 50-episode evaluation varies by about ±0.06.
- Colab disconnected around epoch 150. On resume, `training.num_epochs` counts **additional** epochs and the cosine learning rate restarts, so epochs 150 and 200 come from a restarted schedule.

### 5.2 Robot SSM

One-step robot position error on validation: about **0.00001 px**, i.e. the float32 rounding of the stored data. The SSM describes the robot exactly; no parameter is trained.

### 5.3 World model accuracy (validation, only where the block moves)

One step (0.1 s), 1,113 steps where the block moves:

| | Block position | Block angle | Robot position |
|---|---|---|---|
| **Hybrid world model** | 0.150 px | 0.074° | 0.00002 px |
| Baseline: block stays still | 3.56 px | 1.75° | – |

Imagined rollout with the real actions; the model feeds its own predictions back in (block px / block °):

| Steps | Hybrid world model | Block stays still |
|---|---|---|
| 1 (0.1 s) | 0.187 / 0.085 | 4.24 / 2.31 |
| 2 | 0.191 / 0.115 | 7.53 / 4.16 |
| 4 | 0.285 / 0.136 | 13.30 / 7.28 |
| 8 | 0.374 / 0.185 | 21.90 / 11.94 |
| 16 | 0.476 / 0.266 | 33.76 / 18.10 |
| 32 (3.2 s) | **0.666 / 0.428** | 53.26 / 27.67 |

The robot error stays below 0.0001 px at every horizon. After 3.2 s of imagination the block is off by 0.67 px, about 80 times less than the baseline. Figures: `comparison.png`, `rollout_example.png`.

### 5.4 Original Diffusion Policy vs DP + world model (50 test episodes)

| Method | Sampler | Mean score | Success | Steps to success (mean) | World model error | Time |
|---|---|---|---|---|---|---|
| Diffusion Policy, original | DDPM 100 | 0.894 | 48% (24/50) | – | – | – |
| Diffusion Policy, one sample | DDIM 16 | 0.879 | 34% (17/50) | 169 | – | 47 s |
| **DP + world model** | DDIM 16 × 16 plans | **0.944** | **74% (37/50)** | 149 | 0.70 px | 270 s |

- The DDPM 100 row is the evaluation logged during training (epoch 100), with the repo's own runner.
- The two DDIM rows come from one run of `dp_wm.py` on a Colab T4, with an earlier version of this script. In that version the baseline used the same DDIM 16 sampler as `dp+wm`, so those two rows differ **only** in the selection step.
- The current `dp_wm.py` runs the baseline with the original DDPM 100 sampler by default. Pass `--dp_sampler ddim --dp_steps 16` to reproduce the like-for-like comparison.
- "World model error" = distance between the T pose the world model predicted and the real one, after each executed plan.

**Run of the current script (Dec 2 2026, [`../results/dp_wm/`](../results/dp_wm/)):**

| Method | Sampler | Mean score | Success | Steps to success (mean) | World model error | Time |
|---|---|---|---|---|---|---|
| Diffusion Policy, original | DDPM 100 | 0.824 | 48% (24/50) | 177 | – | 188 s |
| DP + world model | DDIM 16 × 16 plans | 0.937 | 78% (39/50) | 147 | 1.33 px | 253 s |

This run used a world model whose training was stopped at epoch 75 (one-step block error 0.30 px instead of 0.150 px), not the 300-epoch model of 5.3; details in [`../results/README.md`](../results/README.md). The original sampler scored 0.824 here against 0.894 during training: the same checkpoint varies by about ±0.06 between evaluations.

### 5.5 Example episodes (`demo_compare.py`)

Earlier run (the like-for-like DDIM comparison above):

| Initial state | Diffusion Policy (original, DDPM 100) | DP + world model |
|---|---|---|
| Seed 100003 | 1.00, success at step 128 | 1.00, success at step 64 |
| Seed 100004 | 1.00, stays at the 95% threshold (no success step recorded) | 1.00, success at step 122 |
| Seed 100005 | 0.28 | 1.00, success at step 95 |

Run of Dec 2 2026, videos in [`../results/demo/`](../results/demo/) (same epoch-75 world model as above):

| Initial state | Diffusion Policy (original, DDPM 100) | DP + world model |
|---|---|---|
| Seed 100003 | 1.00, success at step 128 | 1.00, success at step 114 |
| Seed 100004 | 1.00, no success step recorded | 1.00, success at step 125 |
| Seed 100005 | 0.28 | 0.99 |

Single seeds vary between runs, because both the policy and the selection draw random samples.

---

## 6. Findings

1. **Selection helps a lot.** The same policy, given 16 tries and a judge, more than doubles its success rate (34% → 74%).
2. **The world model works because the plans are human-like.** Diffusion Policy proposes pushes that resemble the demonstrations, which is exactly the data the world model learned from. The world model never has to judge actions far from its training data.
3. **The SSM removes all robot error for free.** Writing the robot part from the controller makes it exact and leaves the MLP only the contact problem. Over 32 imagined steps the hybrid model stays within 0.7 px.

## 7. Limitations and next steps

- **One run per configuration.** A 50-episode evaluation varies by about ±0.06 in score; differences below about 0.05 are not significant. Repeat `dp_wm.py` with `--seed 1`, `--seed 2`.
- **About 6× more compute** per episode (270 s vs 47 s for 50 episodes).
- **Selection cannot invent a plan.** If all 16 proposals are poor, the best one is still poor.
- **Narrow training data.** The world model has only seen human pushes; it should not be trusted on very different actions (fast jerks, ramming the block).
- **The SSM uses the simulator's PD gains.** On a real robot the gains would have to be identified from data.

Next: vary `--n_candidates` (4, 8, 32) to measure the compute/success trade-off; train the world model on more varied pushes generated in simulation; move to image observations.

---

## Appendix A: the robot SSM

Per axis, one simulator substep:

```
p' = (1 − Δt² k_p) p + Δt (1 − Δt k_v) v + Δt² k_p u
v' = −Δt k_p p + (1 − Δt k_v) v + Δt k_p u
```

With k_p = 100, k_v = 20, Δt = 0.01: `A_s = [[0.99, 0.008], [−1, 0.8]]`, `B_s = [0.01, 1]`. Ten substeps with a fixed command give `A = A_s^10`, `B = Σ_{k=0..9} A_s^k B_s` (values in 4.3).

Checks:

- `A₁₁ + B₁ = 0.704328 + 0.295672 = 1` and `A₂₁ + B₂ = 0`: a robot resting on its target stays there.
- `B₁ ≈ 0.296`: in one action the robot covers about 30% of the distance to its target.
- `A₂₂ ≈ −0.007`: after 0.1 s the old velocity is almost forgotten; the controller is critically damped (`k_v = 2√k_p`).

Worked example: robot at rest at p = 100 px, command u = 110 px → `p_{t+1} = 0.704328·100 + 0.295672·110 = 102.96 px`, `v_{t+1} = −3.741477·100 + 3.741477·110 = 37.41 px/s`.

Velocity observer (positions only in the data):

```
v_{t−1} = (p_t − A₁₁ p_{t−1} − B₁ u_{t−1}) / A₁₂          (1 / A₁₂ ≈ 33.4)
v_t     = A₂₁ p_{t−1} + A₂₂ v_{t−1} + B₂ u_{t−1}
```

At the start of an episode `p_{t−1} = u_{t−1} = p_t`, which gives `v_t = 0`.

## Appendix B: references

1. C. Chi et al., "Diffusion Policy: Visuomotor Policy Learning via Action Diffusion," RSS 2023. [Project page](https://diffusion-policy.cs.columbia.edu/)
2. J. Ho, A. Jain, P. Abbeel, "Denoising Diffusion Probabilistic Models," NeurIPS 2020.
3. J. Song, C. Meng, S. Ermon, "Denoising Diffusion Implicit Models," ICLR 2021.
4. E. Perez et al., "FiLM: Visual Reasoning with a General Conditioning Layer," AAAI 2018.
5. D. Ha, J. Schmidhuber, "World Models," 2018.
