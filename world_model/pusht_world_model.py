"""
Hybrid world model for Push-T: predicts how the robot and the T-block move.

    (state t, previous step, action t)  ->  state t+1

State : [agent_x, agent_y, block_x, block_y, block_angle] (pixels, radians).
Action: target position (x, y) of the robot; the robot follows it with a PD controller.

The model has two parts:
  robot   : a linear state-space model (SSM)  x_{t+1} = A x_t + B u_t,  x = [position, velocity],
            with A, B computed from the env physics (PD k_p=100, k_v=20, 100 Hz, 10 substeps).
            Nothing is learned here.
  T-block : an MLP (4 x 256, SiLU) that predicts the block's shift and rotation in one step,
            from 8 features expressed in the block's own frame:
            robot position, commanded target, next robot position (SSM), robot velocity (SSM).

The dataset records positions only; the SSM recovers the robot velocity exactly from
(position t-1, position t, action t-1) with an observer.

Run (from the repo root, robodiff env):
    python world_model/pusht_world_model.py \
        --zarr data/pusht/pusht_cchi_v7_replay.zarr --out data/outputs/world_model

Outputs in --out:
    model.pt, metrics.json, train_log.jsonl, summary.json, comparison.png, rollout_example.png
"""
import argparse
import json
import math
import pathlib
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import zarr

# Physical constants of the env (diffusion_policy/env/pusht/pusht_env.py)
ENV_KP, ENV_KV = 100.0, 20.0  # PD controller
SIM_DT = 0.01                 # sim_hz = 100
N_SUBSTEPS = 10               # sim_hz // control_hz, control_hz = 10

MOVE_POS_PX = 0.5             # threshold for "the block moved" in one step
MOVE_ANG_DEG = 0.5

LABEL = 'Hybrid world model (SSM + MLP)'
COLOR = 'tab:blue'


# ----------------------------------------------------------------------------
# Geometry
# ----------------------------------------------------------------------------

def wrap_angle(a):
    """Wrap an angle to [-pi, pi). Works for both numpy and torch."""
    return (a + math.pi) % (2 * math.pi) - math.pi


def rot(vec, theta):
    """Rotate 2D vectors (..., 2) by angles theta (...)."""
    c, s = torch.cos(theta), torch.sin(theta)
    x, y = vec[..., 0], vec[..., 1]
    return torch.stack([c * x - s * y, s * x + c * y], dim=-1)


# ----------------------------------------------------------------------------
# Robot part: linear SSM
# ----------------------------------------------------------------------------

def pd_ssm_matrices(kp, kv, dt=SIM_DT, n_sub=N_SUBSTEPS):
    """A (2x2), B (2,) for ONE coordinate axis, after n_sub substeps.

    Each substep is identical to env.step (the robot is a kinematic body, contact never deflects it):
        v' = v + dt * (kp * (u - p) - kv * v)
        p' = p + dt * v'
    """
    As = np.array([[1 - kp * dt * dt, dt * (1 - kv * dt)],
                   [-kp * dt, 1 - kv * dt]])
    Bs = np.array([kp * dt * dt, kp * dt])
    A, B = np.eye(2), np.zeros(2)
    for _ in range(n_sub):
        A, B = As @ A, As @ B + Bs
    return A, B


class AgentSSM:
    """x = [p, v] per axis (the x and y axes share A, B).  x_{t+1} = A x_t + B u_t."""

    def __init__(self, kp=ENV_KP, kv=ENV_KV):
        self.kp, self.kv = float(kp), float(kv)
        A, B = pd_ssm_matrices(self.kp, self.kv)
        # stored as Python floats so they work with both numpy and torch
        self.A = [[float(A[0, 0]), float(A[0, 1])], [float(A[1, 0]), float(A[1, 1])]]
        self.B = [float(B[0]), float(B[1])]

    def step(self, p, v, u):
        (a00, a01), (a10, a11) = self.A
        b0, b1 = self.B
        return a00 * p + a01 * v + b0 * u, a10 * p + a11 * v + b1 * u

    def velocity(self, p_prev, p, u_prev):
        """Observer: recover the velocity at t from p_{t-1}, p_t, u_{t-1}.
        Solve row 1 of x_t = A x_{t-1} + B u_{t-1} for v_{t-1}, then use row 2 to get v_t."""
        (a00, a01), (a10, a11) = self.A
        b0, b1 = self.B
        v_prev = (p - a00 * p_prev - b0 * u_prev) / a01
        return a10 * p_prev + a11 * v_prev + b1 * u_prev

    def predict_next(self, p_prev, p, u_prev, u):
        return self.step(p, self.velocity(p_prev, p, u_prev), u)[0]


def agent_ssm_error(ssm, data, idx):
    """One-step robot position error (pixels) of the SSM on transitions idx."""
    f = lambda a: a[idx].astype(np.float64)  # noqa: E731
    pred = ssm.predict_next(f(data.agent_prev), f(data.state)[:, 0:2],
                            f(data.action_prev), f(data.action))
    err = np.linalg.norm(pred - data.state[idx + 1, 0:2].astype(np.float64), axis=-1)
    return {'mean_px': float(err.mean()), 'p99_px': float(np.percentile(err, 99)),
            'max_px': float(err.max())}


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------

def load_data(zarr_path, val_ratio, seed):
    root = zarr.open(str(zarr_path), mode='r')
    state = root['data']['state'][:].astype(np.float32)    # (N, 5)
    action = root['data']['action'][:].astype(np.float32)  # (N, 2)
    ends = root['meta']['episode_ends'][:].astype(np.int64)
    starts = np.concatenate([[0], ends[:-1]])
    episodes = list(zip(starts.tolist(), ends.tolist()))

    data = make_dataset(state, action, episodes)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(episodes))
    n_val = max(1, int(round(len(episodes) * val_ratio)))
    data.val_eps = [episodes[i] for i in sorted(perm[:n_val])]
    data.train_eps = [episodes[i] for i in sorted(perm[n_val:])]
    return data


def make_dataset(state, action, episodes):
    """Pack the data. episodes: list of contiguous (start, end); state[t] is the state BEFORE action[t]."""
    # "Previous step" values. At the start of an episode the robot is at rest (just reset), so set
    # previous position = previous action = current position  <=>  velocity = 0.
    starts = np.array([s for s, _ in episodes], dtype=np.int64)
    is_start = np.zeros(len(state), dtype=bool)
    is_start[starts] = True
    agent_prev = np.where(is_start[:, None], state[:, 0:2], np.roll(state[:, 0:2], 1, axis=0))
    action_prev = np.where(is_start[:, None], state[:, 0:2], np.roll(action, 1, axis=0))
    return SimpleNamespace(
        state=state, action=action, episodes=list(episodes),
        agent_prev=agent_prev.astype(np.float32), action_prev=action_prev.astype(np.float32))


def transition_indices(episodes):
    """Index t of every transition t -> t+1 that lies entirely inside one episode."""
    return np.concatenate([np.arange(s, e - 1) for s, e in episodes]).astype(np.int64)


def to_torch(data, device):
    return SimpleNamespace(**{k: torch.from_numpy(getattr(data, k)).to(device)
                              for k in ('state', 'action', 'agent_prev', 'action_prev')})


def compute_features(ssm, agent, agent_prev, action_prev, block_pos, block_ang, action):
    """8 block-frame features: robot position, commanded target, next robot position (SSM),
    robot velocity (SSM). Positions are taken relative to the block centre and rotated into
    the block's orientation; the velocity is only rotated."""
    vel = ssm.velocity(agent_prev, agent, action_prev)
    agent_next, _ = ssm.step(agent, vel, action)
    inv = -block_ang
    points = [agent, action, agent_next]
    return torch.cat([rot(p - block_pos, inv) for p in points] + [rot(vel, inv)], dim=-1)


def compute_targets(s, s_next):
    """Block change in one step, in the block's frame: [shift x, shift y, rotation]."""
    d_block = rot(s_next[..., 2:4] - s[..., 2:4], -s[..., 4])
    d_ang = wrap_angle(s_next[..., 4] - s[..., 4])[..., None]
    return torch.cat([d_block, d_ang], dim=-1)


def build_xy(data, idx, ssm):
    t = torch.from_numpy(idx)
    S, A = torch.from_numpy(data.state), torch.from_numpy(data.action)
    AP, UP = torch.from_numpy(data.agent_prev), torch.from_numpy(data.action_prev)
    x = compute_features(ssm, S[t, 0:2], AP[t], UP[t], S[t, 2:4], S[t, 4], A[t])
    y = compute_targets(S[t], S[t + 1])
    return x, y


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------

class WorldModel(nn.Module):
    """Hybrid world model: linear SSM for the robot + MLP for the T-block."""

    def __init__(self, ssm, x, y, width=256, depth=4):
        super().__init__()
        self.ssm = ssm
        self.register_buffer('x_mean', x.mean(0))
        self.register_buffer('x_std', x.std(0).clamp_min(1e-6))
        self.register_buffer('y_mean', y.mean(0))
        self.register_buffer('y_std', y.std(0).clamp_min(1e-6))
        layers, d = [], x.shape[1]
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.SiLU()]
            d = width
        layers.append(nn.Linear(d, y.shape[1]))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        """Standardised output (used for the loss)."""
        return self.net((x - self.x_mean) / self.x_std)

    def predict_delta(self, x):
        return self.forward(x) * self.y_std + self.y_mean

    @torch.no_grad()
    def step(self, agent, agent_prev, action_prev, block_pos, block_ang, action):
        """One imagined step: returns (robot, block position, block angle) at t+1."""
        x = compute_features(self.ssm, agent, agent_prev, action_prev, block_pos, block_ang, action)
        delta = self.predict_delta(x)
        agent_next = self.ssm.predict_next(agent_prev, agent, action_prev, action)
        d_block = rot(delta[..., 0:2], block_ang)  # back to the table frame
        return agent_next, block_pos + d_block, block_ang + delta[..., 2]


def save_world_model(model, path, epoch, args):
    torch.save({'state_dict': model.state_dict(), 'kind': 'hybrid', 'frame': 'block', 'epoch': epoch,
                'ssm': [model.ssm.kp, model.ssm.kv], 'args': vars(args)}, path)


def load_world_model(path, device):
    """Load a trained model.pt. Returns (model, training args)."""
    ckpt = torch.load(path, map_location=device)
    sd = ckpt['state_dict']
    n_linear = len([k for k in sd if k.startswith('net.') and k.endswith('.weight')])
    model = WorldModel(AgentSSM(*ckpt['ssm']),
                       torch.zeros(2, sd['x_mean'].shape[0]), torch.zeros(2, sd['y_mean'].shape[0]),
                       width=sd['net.0.weight'].shape[0], depth=n_linear - 1)
    model.load_state_dict(sd)
    return model.to(device).eval(), ckpt['args']


def find_world_model(wm_dir):
    """model.pt in wm_dir, or in wm_dir/hybrid/ for runs made with the earlier layout."""
    wm_dir = pathlib.Path(wm_dir)
    for path in (wm_dir / 'model.pt', wm_dir / 'hybrid' / 'model.pt'):
        if path.exists():
            return path
    return None


# ----------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------

def _summary(mask, **errs):
    out = {'n': int(mask.sum())}
    for k, v in errs.items():
        out[k] = float(v[mask].mean()) if bool(mask.any()) else float('nan')
    return out


@torch.no_grad()
def eval_one_step(model, td, idx):
    t = torch.from_numpy(idx).to(td.state.device)
    S = td.state
    agent, block_pos, block_ang = model.step(S[t, 0:2], td.agent_prev[t], td.action_prev[t],
                                             S[t, 2:4], S[t, 4], td.action[t])
    nxt = S[t + 1]
    errs = dict(
        block_pos_px=torch.linalg.norm(block_pos - nxt[:, 2:4], dim=-1),
        block_ang_deg=torch.rad2deg(wrap_angle(block_ang - nxt[:, 4]).abs()),
        agent_px=torch.linalg.norm(agent - nxt[:, 0:2], dim=-1),
        no_change_pos_px=torch.linalg.norm(nxt[:, 2:4] - S[t, 2:4], dim=-1),
        no_change_ang_deg=torch.rad2deg(wrap_angle(nxt[:, 4] - S[t, 4]).abs()))
    moving = (errs['no_change_pos_px'] > MOVE_POS_PX) | (errs['no_change_ang_deg'] > MOVE_ANG_DEG)
    return {'moving_fraction': float(moving.float().mean()),
            'all': _summary(torch.ones_like(moving), **errs),
            'moving': _summary(moving, **errs)}


@torch.no_grad()
def rollout(model, td, starts, horizon):
    """Imagine `horizon` steps using the model's own predictions, with the real actions.
    Returns trajectories: block position (B, H+1, 2), block angle (B, H+1), robot (B, H+1, 2)."""
    t0 = torch.from_numpy(starts).to(td.state.device)
    S = td.state
    agent, agent_prev, action_prev = S[t0, 0:2], td.agent_prev[t0], td.action_prev[t0]
    block_pos, block_ang = S[t0, 2:4], S[t0, 4]
    pos, ang, ag = [block_pos], [block_ang], [agent]
    for k in range(horizon):
        action = td.action[t0 + k]
        new_agent, block_pos, block_ang = model.step(agent, agent_prev, action_prev,
                                                     block_pos, block_ang, action)
        agent_prev, agent, action_prev = agent, new_agent, action
        pos.append(block_pos)
        ang.append(block_ang)
        ag.append(agent)
    return torch.stack(pos, 1), torch.stack(ang, 1), torch.stack(ag, 1)


def rollout_windows(episodes, horizon, stride):
    starts = [t0 for s, e in episodes for t0 in range(s, e - horizon, stride)]  # t0+H <= e-1
    return np.array(starts, dtype=np.int64)


@torch.no_grad()
def eval_multi_step(model, td, episodes, horizons, stride):
    H = max(horizons)
    starts = rollout_windows(episodes, H, stride)
    pos, ang, ag = rollout(model, td, starts, H)
    t0 = torch.from_numpy(starts).to(td.state.device)
    S = td.state
    out = {}
    for h in horizons:
        true = S[t0 + h]
        errs = dict(
            block_pos_px=torch.linalg.norm(pos[:, h] - true[:, 2:4], dim=-1),
            block_ang_deg=torch.rad2deg(wrap_angle(ang[:, h] - true[:, 4]).abs()),
            agent_px=torch.linalg.norm(ag[:, h] - true[:, 0:2], dim=-1),
            no_change_pos_px=torch.linalg.norm(S[t0, 2:4] - true[:, 2:4], dim=-1),
            no_change_ang_deg=torch.rad2deg(wrap_angle(S[t0, 4] - true[:, 4]).abs()))
        moving = (errs['no_change_pos_px'] > 2.0) | (errs['no_change_ang_deg'] > 2.0)
        out[h] = {'all': _summary(torch.ones_like(moving), **errs),
                  'moving': _summary(moving, **errs)}
    return out


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------

def train_model(model, x_tr, y_tr, td, val_idx, args, out_dir):
    device = model.x_mean.device
    x = x_tr.to(device)
    y = (y_tr.to(device) - model.y_mean) / model.y_std
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = math.ceil(len(x) / args.batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * steps_per_epoch)

    best, t_start = None, time.time()
    with open(out_dir / 'train_log.jsonl', 'w') as log_f:
        for epoch in range(1, args.epochs + 1):
            model.train()
            perm = torch.randperm(len(x), device=device)
            total = 0.0
            for i in range(0, len(x), args.batch_size):
                b = perm[i:i + args.batch_size]
                loss = nn.functional.mse_loss(model(x[b]), y[b])
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                total += loss.item() * len(b)
            log = {'epoch': epoch, 'train_loss': total / len(x)}

            if epoch % args.eval_every == 0 or epoch == args.epochs:
                model.eval()
                one = eval_one_step(model, td, val_idx)['moving']
                log.update(val_block_pos_px=one['block_pos_px'], val_block_ang_deg=one['block_ang_deg'],
                           val_agent_px=one['agent_px'])
                score = one['block_pos_px'] + one['block_ang_deg']
                if best is None or score < best:
                    best = score
                    save_world_model(model, out_dir / 'model.pt', epoch, args)
                    log['saved'] = True
                print(f"  epoch {epoch:4d} | loss {log['train_loss']:.4f} | val (steps where the block moves): "
                      f"block {one['block_pos_px']:.2f}px {one['block_ang_deg']:.2f}°, "
                      f"robot {one['agent_px']:.5f}px | {time.time() - t_start:.0f}s")
            log_f.write(json.dumps(log) + '\n')

    ckpt = torch.load(out_dir / 'model.pt', map_location=device)
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    return ckpt['epoch']


# ----------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------

def tee_polygons(pos, ang, scale=30, length=4):
    """The two rectangles that form the T (same as add_tee in pusht_env.py)."""
    v1 = np.array([(-length * scale / 2, scale), (length * scale / 2, scale),
                   (length * scale / 2, 0), (-length * scale / 2, 0)])
    v2 = np.array([(-scale / 2, scale), (-scale / 2, length * scale),
                   (scale / 2, length * scale), (scale / 2, scale)])
    c, s = math.cos(ang), math.sin(ang)
    R = np.array([[c, -s], [s, c]])
    return [v @ R.T + pos for v in (v1, v2)]


def plot_comparison(metrics, horizons, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    specs = [('block_pos_px', 'no_change_pos_px', 'T-block position error (pixels)'),
             ('block_ang_deg', 'no_change_ang_deg', 'T-block angle error (degrees)'),
             ('agent_px', None, 'Robot position error (pixels)')]
    ms = metrics['multi_step']
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax, (key, base_key, title) in zip(axes, specs):
        ax.plot(horizons, [ms[h]['moving'][key] for h in horizons], 'o-', color=COLOR, label=LABEL)
        if base_key:
            ax.plot(horizons, [ms[h]['moving'][base_key] for h in horizons],
                    's--', color='gray', label='Baseline: block stays still')
        ax.set_xscale('log', base=2)
        ax.set_yscale('log')  # model errors are ~100x below the baseline; a linear scale would flatten them
        ax.set_xticks(horizons)
        ax.set_xticklabels([str(h) for h in horizons])
        ax.set_xlabel('Imagined steps (10 steps = 1 second)')
        ax.set_title(title + ' (log scale)')
        ax.grid(alpha=.3)
        ax.legend(fontsize=8)
    fig.suptitle('Validation: only segments where the T-block actually moves')
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_rollout_example(model, data, td, path, H=32):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    # the validation segment where the T-block moves/rotates the most within H steps
    S = data.state
    starts = rollout_windows(data.val_eps, H, 1)
    disp = np.linalg.norm(S[starts + H, 2:4] - S[starts, 2:4], axis=-1) \
        + np.degrees(np.abs(wrap_angle(S[starts + H, 4] - S[starts, 4])))
    t0 = int(starts[np.argmax(disp)])

    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    pos, ang, ag = (v[0].cpu().numpy() for v in rollout(model, td, np.array([t0]), H))
    for k in range(0, H + 1, 8):
        w = k / H
        for poly in tee_polygons(S[t0 + k, 2:4], S[t0 + k, 4]):
            ax.fill(*poly.T, color='tab:green', alpha=0.08 + 0.3 * w)
        for poly in tee_polygons(pos[k], ang[k]):
            ax.plot(*np.vstack([poly, poly[:1]]).T, color=COLOR, alpha=0.3 + 0.7 * w)
    ax.plot(*S[t0:t0 + H + 1, 0:2].T, '.-', color='black', ms=3, lw=1, label='Real robot')
    ax.plot(*ag.T, 'x--', color=COLOR, ms=4, lw=1, label='Predicted robot')
    ax.fill([], [], color='tab:green', alpha=.35, label='Real T-block')
    ax.plot([], [], color=COLOR, label='Predicted T-block')
    ax.set_xlim(0, 512)
    ax.set_ylim(0, 512)
    ax.invert_yaxis()  # same orientation as the env's rendered image
    ax.set_aspect('equal')
    ax.legend(loc='lower right', fontsize=8)
    ax.set_title(f'Imagined {H} steps ({H / 10:.1f} s) from one validation state,\n'
                 f'drawn every 8 steps (darker = later)', fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def print_results(metrics, horizons):
    one = metrics['one_step']
    print(f"Fraction of steps where the T-block moves: {one['moving_fraction']:.1%}")
    r = one['moving']
    print('One-step prediction, only steps where the block moves:')
    print(f"  {'World model':<18} block {r['block_pos_px']:7.3f}px {r['block_ang_deg']:7.3f}° | "
          f"robot {r['agent_px']:.5f}px")
    print(f"  {'Block stays still':<18} block {r['no_change_pos_px']:7.3f}px {r['no_change_ang_deg']:7.3f}°")
    print('Imagined rollout, only segments where the block moves:')
    print(f"{'steps':>5} | {'world model: block px / block ° / robot px':^44} | {'block stays still':^19}")
    for h in horizons:
        r = metrics['multi_step'][h]['moving']
        print(f"{h:>5} | {r['block_pos_px']:12.3f} {r['block_ang_deg']:12.3f} {r['agent_px']:14.5f}   "
              f"| {r['no_change_pos_px']:8.2f} {r['no_change_ang_deg']:8.2f}")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--zarr', default='data/pusht/pusht_cchi_v7_replay.zarr')
    p.add_argument('--out', default='data/outputs/world_model')
    p.add_argument('--epochs', type=int, default=300)
    p.add_argument('--batch_size', type=int, default=1024)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--weight_decay', type=float, default=1e-5)
    p.add_argument('--width', type=int, default=256)
    p.add_argument('--depth', type=int, default=4)
    p.add_argument('--val_ratio', type=float, default=0.1)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--eval_every', type=int, default=25)
    p.add_argument('--horizons', default='1,2,4,8,16,32')
    p.add_argument('--rollout_stride', type=int, default=4)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args()

    horizons = [int(h) for h in args.horizons.split(',')]
    out_dir = pathlib.Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    data = load_data(args.zarr, args.val_ratio, args.seed)
    train_idx, val_idx = transition_indices(data.train_eps), transition_indices(data.val_eps)
    print(f'Episodes: train {len(data.train_eps)}, val {len(data.val_eps)} | '
          f'transitions: train {len(train_idx)}, val {len(val_idx)}')

    # ---- 1) Robot SSM: does the controller physics match the data? ----
    ssm = AgentSSM(ENV_KP, ENV_KV)
    err = agent_ssm_error(ssm, data, val_idx)
    (a00, a01), (a10, a11) = ssm.A
    print('\n===== Robot part: linear SSM (from the PD controller, not trained) =====')
    print(f'A = [[{a00:.6f}, {a01:.6f}], [{a10:.6f}, {a11:.6f}]],  B = [{ssm.B[0]:.6f}, {ssm.B[1]:.6f}]')
    print(f"One-step robot error on validation: mean {err['mean_px']:.6f}px, "
          f"p99 {err['p99_px']:.6f}px, max {err['max_px']:.6f}px")
    if err['mean_px'] > 0.05:
        print('!!! The SSM does not match the data: check ENV_KP / ENV_KV against pusht_env.py.')

    # ---- 2) Block part: train the MLP ----
    td = to_torch(data, device)
    torch.manual_seed(args.seed)
    x_tr, y_tr = build_xy(data, train_idx, ssm)
    model = WorldModel(ssm, x_tr, y_tr, args.width, args.depth).to(device)
    print(f'\n===== Block part: MLP, {x_tr.shape[1]} inputs -> {y_tr.shape[1]} outputs, '
          f'{len(train_idx)} training transitions =====')
    best_epoch = train_model(model, x_tr, y_tr, td, val_idx, args, out_dir)
    metrics = {'best_epoch': best_epoch,
               'one_step': eval_one_step(model, td, val_idx),
               'multi_step': eval_multi_step(model, td, data.val_eps, horizons, args.rollout_stride)}
    with open(out_dir / 'metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)
    with open(out_dir / 'summary.json', 'w') as f:
        json.dump({'args': vars(args), 'agent_ssm': {'kp': ssm.kp, 'kv': ssm.kv, **err},
                   'metrics': metrics}, f, indent=2)
    plot_comparison(metrics, horizons, out_dir / 'comparison.png')
    plot_rollout_example(model, data, td, out_dir / 'rollout_example.png')

    # ---- 3) Results ----
    print(f'\n===== RESULTS (validation, best epoch {best_epoch}) =====')
    print_results(metrics, horizons)
    print(f'\nSaved to {out_dir}  (model.pt, comparison.png, rollout_example.png, summary.json)')


if __name__ == '__main__':
    main()
