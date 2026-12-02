"""
Diffusion Policy proposes, the hybrid world model selects.

At every decision (every 8 steps = 0.8 s):
  1. Diffusion Policy draws K candidate plans (default 16) from the same observation. Each plan
     starts from different noise, so the plans differ (e.g. go around the left or the right of the block).
  2. The hybrid world model imagines each plan for 15 steps (1.5 s) and scores it by how far the
     T-block ends up from the goal (mean distance of the 8 T corners, later steps weighted more).
  3. The robot executes the first 8 actions of the lowest-cost plan in the real simulator.
No learning happens in this loop: both networks only run forward, the choice is an argmin.

Compared with the original Diffusion Policy of this repo (one sample per decision, DDPM 100 steps,
8 actions executed) on the same 50 test start states and with the same score as test/mean_score:
seeds 100000-100049 (legacy=True), at most 300 steps, episode score = max coverage / 0.95 capped at 1.

Methods:
  dp     : original Diffusion Policy, the baseline (sampler: --dp_sampler / --dp_steps, default DDPM 100).
  dp+wm  : DP proposes --n_candidates plans (sampler: --wm_sampler / --wm_steps, default DDIM 16),
           the world model selects one.

Run (from the repo root, robodiff env):
    python world_model/dp_wm.py --dp_ckpt <Diffusion Policy lowdim .ckpt> --wm_dir data/outputs/world_model
Outputs in <wm_dir>/dp_wm/: summary.json, examples_dp.png, examples_dp_wm.png
"""
import argparse
import collections
import json
import math
import os
import pathlib
import sys
import time
from types import SimpleNamespace

os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')

import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # repo root -> import diffusion_policy
sys.path.insert(0, str(HERE))
import pusht_world_model as wm  # noqa: E402
from diffusion_policy.env.pusht.pusht_keypoints_env import PushTKeypointsEnv  # noqa: E402

METHODS = ('dp', 'dp+wm')
METHOD_LABELS = {'dp': 'Diffusion Policy (original)', 'dp+wm': 'DP proposes + world model selects'}
METHOD_COLORS = {'dp': 'tab:gray', 'dp+wm': 'tab:blue'}

GOAL = (256.0, 256.0, math.pi / 4)  # goal_pose of the env
# the 8 corners of the T in the block frame (same as add_tee: scale 30, length 4)
TEE_LOCAL = [[-60, 30], [60, 30], [60, 0], [-60, 0], [-15, 30], [-15, 120], [15, 120], [15, 30]]


# ----------------------------------------------------------------------------
# Diffusion Policy
# ----------------------------------------------------------------------------

def load_dp_policy(ckpt_path, device, out_dir):
    """Load a Diffusion Policy checkpoint (same as eval.py)."""
    import dill
    import hydra
    payload = torch.load(open(ckpt_path, 'rb'), pickle_module=dill, map_location='cpu')
    cfg = payload['cfg']
    workspace = hydra.utils.get_class(cfg._target_)(cfg, output_dir=str(out_dir))
    workspace.load_payload(payload, exclude_keys=None, include_keys=None)
    policy = workspace.ema_model if cfg.training.use_ema else workspace.model
    policy.ddpm_scheduler = policy.noise_scheduler  # keep the original sampler
    return policy.to(device).eval()


def set_sampler(policy, sampler, steps):
    """Switch the sampler: 'ddpm' (as trained, the original) or 'ddim' (fewer steps). Can switch back and forth."""
    if not hasattr(policy, 'ddpm_scheduler'):
        policy.ddpm_scheduler = policy.noise_scheduler
    if sampler == 'ddim':
        # DDIM reuses the network trained with DDPM (same noising process), with far fewer steps
        from diffusers.schedulers.scheduling_ddim import DDIMScheduler
        c = policy.ddpm_scheduler.config
        policy.noise_scheduler = DDIMScheduler(
            num_train_timesteps=c.num_train_timesteps, beta_start=c.beta_start, beta_end=c.beta_end,
            beta_schedule=c.beta_schedule, clip_sample=c.clip_sample, set_alpha_to_one=True,
            steps_offset=0, prediction_type=c.prediction_type)
    else:
        policy.noise_scheduler = policy.ddpm_scheduler
    policy.num_inference_steps = steps


# ----------------------------------------------------------------------------
# Cost of a plan
# ----------------------------------------------------------------------------

def tee_keypoints(pos, ang, local):
    """The 8 T corners in world coordinates. pos (..., 2), ang (...) -> (..., 8, 2)."""
    c, s = torch.cos(ang)[..., None], torch.sin(ang)[..., None]
    x, y = local[:, 0], local[:, 1]
    return torch.stack([pos[..., 0:1] + c * x - s * y, pos[..., 1:2] + s * x + c * y], dim=-1)


class Cost:
    """Mean distance (px) between the 8 corners of the T and the 8 corners of the goal T.
    Using corners instead of (x, y, angle) puts position and angle in the same unit, pixels."""

    def __init__(self, device):
        self.local = torch.tensor(TEE_LOCAL, dtype=torch.float32, device=device)
        self.goal_kp = tee_keypoints(torch.tensor(GOAL[:2], device=device),
                                     torch.tensor(GOAL[2], device=device), self.local)

    def goal_dist(self, block_pos, block_ang):
        return (tee_keypoints(block_pos, block_ang, self.local) - self.goal_kp).norm(dim=-1).mean(-1)


@torch.no_grad()
def rollout_cost(model, cur, plans, cost_fn):
    """plans (E, K, H, 2) -> cost (E, K): each of the E episodes has K candidate plans.
    The world model imagines every plan; the cost is the goal distance averaged over the H steps,
    with weight k/H on step k so that a plan that ends well beats one that only starts well."""
    E, K, H, _ = plans.shape

    def rep(x):
        return x[:, None].expand(E, K, *x.shape[1:]).reshape(E * K, *x.shape[1:])

    agent, agent_prev, action_prev = rep(cur.agent), rep(cur.agent_prev), rep(cur.action_prev)
    block_pos, block_ang = rep(cur.block_pos), rep(cur.block_ang)
    acts = plans.reshape(E * K, H, 2)
    total, wsum = 0.0, 0.0
    for k in range(H):
        a = acts[:, k]
        new_agent, block_pos, block_ang = model.step(agent, agent_prev, action_prev, block_pos, block_ang, a)
        agent_prev, agent, action_prev = agent, new_agent, a
        w = (k + 1) / H
        total = total + w * cost_fn.goal_dist(block_pos, block_ang)
        wsum += w
    return (total / wsum).view(E, K)


@torch.no_grad()
def predict_after(model, cur, actions):
    """Where the world model expects the T-block after executing actions (E, n, 2)."""
    agent, agent_prev, action_prev = cur.agent, cur.agent_prev, cur.action_prev
    bp, ba = cur.block_pos, cur.block_ang
    for k in range(actions.shape[1]):
        new_agent, bp, ba = model.step(agent, agent_prev, action_prev, bp, ba, actions[:, k])
        agent_prev, agent, action_prev = agent, new_agent, actions[:, k]
    return bp, ba


def read_state(env):
    return (np.array([env.agent.position[0], env.agent.position[1]], dtype=np.float32),
            np.array([env.block.position[0], env.block.position[1]], dtype=np.float32),
            np.float32(env.block.angle))


# ----------------------------------------------------------------------------
# Run one method on all test episodes in parallel
# ----------------------------------------------------------------------------

def run_method(method, policy, model, kp_kwargs, args, device,
               seeds=None, frames_out=None, render_size=256):
    """frames_out: an empty dict -> filled with {episode: [(image, reward), ...]} for videos (demo_compare.py)."""
    if method == 'dp':
        set_sampler(policy, args.dp_sampler, args.dp_steps)
        K = 1
    elif method == 'dp+wm':
        set_sampler(policy, args.wm_sampler, args.wm_steps)
        K = args.n_candidates
    else:
        raise ValueError(f'unknown method {method}, expected one of {METHODS}')
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    cost_fn = Cost(device)
    T = lambda x: torch.tensor(np.asarray(x), device=device)  # noqa: E731

    if seeds is None:
        seeds = list(range(args.start_seed, args.start_seed + args.n_episodes))
    envs, hist = [], []
    for s in seeds:  # set up exactly like the Diffusion Policy test runner
        env = PushTKeypointsEnv(legacy=True, keypoint_visible_rate=1.0, agent_keypoints=False, **kp_kwargs)
        env.seed(s)
        o = env.reset()
        envs.append(env)
        Do = o.shape[0] // 2  # first half: coordinates; second half: visibility mask
        hist.append(collections.deque([o[:Do], o[:Do]], maxlen=policy.n_obs_steps))
    if frames_out is not None:
        for e, env in enumerate(envs):
            env.render_size = render_size
            frames_out[e] = [(env.render('rgb_array'), None)]
    E = len(envs)
    states = [read_state(e) for e in envs]
    agent = np.stack([s[0] for s in states])
    block_pos = np.stack([s[1] for s in states])
    block_ang = np.array([s[2] for s in states], dtype=np.float32)
    agent_prev, action_prev = agent.copy(), agent.copy()  # just reset: the robot is at rest
    trajs = [[s] for s in states]
    max_reward, success_step = np.zeros(E), np.full(E, -1)
    active = np.ones(E, dtype=bool)
    pred_err = []

    t, n_dec, t0 = 0, 0, time.time()
    while t < args.max_steps and active.any():
        # 1) Diffusion Policy proposes K plans per episode
        obs = T(np.stack([np.stack(list(h)) for h in hist]).astype(np.float32))  # (E, To, Do)
        with torch.no_grad():
            action_pred = policy.predict_action({'obs': obs.repeat_interleave(K, dim=0)})['action_pred']
        start = policy.n_obs_steps - 1  # action_pred[:, start] is the action for the current step
        cand = action_pred[:, start:].reshape(E, K, -1, 2)  # (E, K, 15, 2)

        # 2) select a plan
        n_exec = min(args.n_exec, args.max_steps - t)
        if method == 'dp':
            chosen = cand[:, 0]
        else:
            cur = SimpleNamespace(agent=T(agent), agent_prev=T(agent_prev), action_prev=T(action_prev),
                                  block_pos=T(block_pos), block_ang=T(block_ang))
            cost = rollout_cost(model, cur, cand, cost_fn)
            chosen = cand[torch.arange(E, device=device), cost.argmin(dim=1)]
            pred_pos, pred_ang = predict_after(model, cur, chosen[:, :n_exec])

        # 3) execute the first n_exec actions in the real simulator
        chosen_np = chosen.cpu().numpy().astype(np.float64)
        was_active = active.copy()
        for j in range(n_exec):
            for e in np.flatnonzero(active):
                o, reward, done, _ = envs[e].step(chosen_np[e, j])
                if frames_out is not None:
                    frames_out[e].append((envs[e].render('rgb_array'), float(reward)))
                hist[e].append(o[:o.shape[0] // 2])
                max_reward[e] = max(max_reward[e], reward)
                agent_prev[e], action_prev[e] = agent[e], chosen_np[e, j]
                agent[e], block_pos[e], block_ang[e] = read_state(envs[e])
                trajs[e].append(read_state(envs[e]))
                if done:  # coverage > 95%: success, stop this episode
                    active[e] = False
                    success_step[e] = t + j + 1
        t += n_exec
        n_dec += 1

        if method == 'dp+wm':  # how wrong was the world model on the plan it chose?
            full = was_active & active
            if full.any():
                actual = tee_keypoints(T(block_pos), T(block_ang), cost_fn.local)
                pred = tee_keypoints(pred_pos, pred_ang, cost_fn.local)
                pred_err.extend((actual - pred).norm(dim=-1).mean(-1)[T(full)].tolist())
        if n_dec % 10 == 0 or not active.any() or t >= args.max_steps:
            print(f'  step {t:3d}/{args.max_steps} | mean score so far {max_reward.mean():.3f} | '
                  f'successes {int((success_step >= 0).sum())}/{E} | {time.time() - t0:.0f}s')

    ok = success_step >= 0
    return {
        'sampler': f'{args.dp_sampler.upper()} {args.dp_steps}' if method == 'dp'
        else f'{args.wm_sampler.upper()} {args.wm_steps} x {K} plans',
        'mean_score': float(max_reward.mean()),
        'success_rate': float(ok.mean()),
        'mean_success_step': float(success_step[ok].mean()) if ok.any() else None,
        'pred_err_px': float(np.mean(pred_err)) if pred_err else None,
        'time_s': time.time() - t0,
        'episodes': [{'seed': s, 'max_reward': float(r), 'success_step': int(k)}
                     for s, r, k in zip(seeds, max_reward, success_step)],
    }, trajs


# ----------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------

def plot_examples(trajs, res, method, path, n=8):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    close = lambda p: np.vstack([p, p[:1]])  # noqa: E731
    color = METHOD_COLORS[method]
    n = min(n, len(trajs))
    fig, axes = plt.subplots(2, math.ceil(n / 2), figsize=(4 * math.ceil(n / 2), 8), squeeze=False)
    for ax, i in zip(axes.flat, range(n)):
        tr = trajs[i]
        for poly in wm.tee_polygons(np.array(GOAL[:2]), GOAL[2]):
            ax.fill(*poly.T, color='lightgreen', alpha=.7)
        for poly in wm.tee_polygons(tr[0][1], float(tr[0][2])):
            ax.plot(*close(poly).T, color='gray', ls='--', lw=1)
        for poly in wm.tee_polygons(tr[-1][1], float(tr[-1][2])):
            ax.fill(*poly.T, color=color, alpha=.45)
        ax.plot(*np.array([s[0] for s in tr]).T, color='black', lw=.6)
        ep = res['episodes'][i]
        ax.set_title(f"seed {ep['seed']}: score {ep['max_reward']:.2f}, {len(tr) - 1} steps", fontsize=9)
        ax.set_xlim(0, 512)
        ax.set_ylim(0, 512)
        ax.invert_yaxis()
        ax.set_aspect('equal')
        ax.set_xticks([])
        ax.set_yticks([])
    ax = axes.flat[0]
    ax.fill([], [], color='lightgreen', label='Goal')
    ax.plot([], [], color='gray', ls='--', label='T-block at start')
    ax.fill([], [], color=color, alpha=.45, label='T-block at end')
    ax.plot([], [], color='black', label='Robot path')
    ax.legend(fontsize=7, loc='lower right')
    fig.suptitle(f'{METHOD_LABELS[method]}: mean score {res["mean_score"]:.3f}, '
                 f'success {res["success_rate"]:.0%}')
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def add_common_args(p):
    p.add_argument('--dp_ckpt', required=True, help='Diffusion Policy lowdim checkpoint (.ckpt)')
    p.add_argument('--wm_dir', default='data/outputs/world_model', help='--out used for pusht_world_model.py')
    p.add_argument('--n_candidates', type=int, default=16, help='plans proposed per decision (dp+wm)')
    p.add_argument('--n_exec', type=int, default=8, help='actions executed per decision (original DP: 8)')
    p.add_argument('--dp_sampler', choices=['ddpm', 'ddim'], default='ddpm', help='sampler of the dp baseline')
    p.add_argument('--dp_steps', type=int, default=100, help='denoising steps of the dp baseline')
    p.add_argument('--wm_sampler', choices=['ddpm', 'ddim'], default='ddim', help='sampler for dp+wm')
    p.add_argument('--wm_steps', type=int, default=16, help='denoising steps for dp+wm')
    p.add_argument('--max_steps', type=int, default=300)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')


def load_models(args, methods, device, out_dir):
    policy = load_dp_policy(args.dp_ckpt, device, out_dir)
    model = None
    if 'dp+wm' in methods:
        path = wm.find_world_model(args.wm_dir)
        if path is None:
            sys.exit(f'No model.pt in {args.wm_dir}. Run pusht_world_model.py first.')
        model, _ = wm.load_world_model(path, device)
        print(f'World model: {path}')
    return policy, model


def main():
    p = argparse.ArgumentParser()
    add_common_args(p)
    p.add_argument('--methods', default='dp,dp+wm')
    p.add_argument('--n_episodes', type=int, default=50)
    p.add_argument('--start_seed', type=int, default=100000)
    args = p.parse_args()

    device = torch.device(args.device)
    out_dir = pathlib.Path(args.wm_dir) / 'dp_wm'
    out_dir.mkdir(parents=True, exist_ok=True)
    methods = [m.strip() for m in args.methods.split(',') if m.strip()]

    print(f'Diffusion Policy: {args.dp_ckpt}')
    policy, model = load_models(args, methods, device, out_dir)
    kp_kwargs = PushTKeypointsEnv.genenerate_keypoint_manager_params()

    summary = {'args': vars(args), 'results': {}}
    for method in methods:
        print(f'\n===== {METHOD_LABELS[method]} ({args.n_episodes} episodes in parallel) =====')
        res, trajs = run_method(method, policy, model, kp_kwargs, args, device)
        summary['results'][method] = res
        plot_examples(trajs, res, method, out_dir / f"examples_{method.replace('+', '_')}.png")
        with open(out_dir / 'summary.json', 'w') as f:
            json.dump(summary, f, indent=2)

    print(f'\n===== RESULTS ({args.n_episodes} test episodes, same score as test/mean_score) =====')
    print(f"{'Method':<34} | {'Sampler':<20} | {'Score':>6} | {'Success':>7} | {'Steps':>5} | "
          f"{'WM error':>8} | {'Time':>6}")
    for method, r in summary['results'].items():
        steps = f"{r['mean_success_step']:.0f}" if r['mean_success_step'] is not None else '-'
        err = f"{r['pred_err_px']:.2f}px" if r['pred_err_px'] is not None else '-'
        print(f"{METHOD_LABELS[method]:<34} | {r['sampler']:<20} | {r['mean_score']:>6.3f} | "
              f"{r['success_rate']:>7.0%} | {steps:>5} | {err:>8} | {r['time_s']:>5.0f}s")
    print('(Steps = mean steps to success, over successful episodes. WM error = distance between the '
          'T-block pose the world model predicted and the real one, after each executed plan.)')
    print(f'\nSaved to {out_dir}')


if __name__ == '__main__':
    main()
