"""
Side-by-side video: the original Diffusion Policy and "DP proposes + world model selects", started from
the SAME initial state. The frames use the Push-T env's own renderer, so they look like the evaluation
videos of the repo (green goal, grey T-block, blue robot, red cross = target commanded to the robot).

Run (from the repo root, robodiff env):
    python world_model/demo_compare.py --dp_ckpt <Diffusion Policy .ckpt> \
        --wm_dir data/outputs/world_model --seeds 100003,100004,100005
Outputs in <wm_dir>/demo/: demo_seed<seed>.mp4, final_seed<seed>.png, demo_summary.json
"""
import argparse
import json
import math
import os
import pathlib
import sys
from types import SimpleNamespace

os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')

import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # repo root -> import diffusion_policy
sys.path.insert(0, str(HERE))
import dp_wm  # noqa: E402
from diffusion_policy.env.pusht.pusht_keypoints_env import PushTKeypointsEnv  # noqa: E402


# ----------------------------------------------------------------------------
# Video
# ----------------------------------------------------------------------------

def load_fonts():
    """DejaVu Sans ships with matplotlib."""
    from matplotlib import font_manager
    from PIL import ImageFont
    reg = font_manager.findfont(font_manager.FontProperties(family='DejaVu Sans'))
    bold = font_manager.findfont(font_manager.FontProperties(family='DejaVu Sans', weight='bold'))
    return SimpleNamespace(title=ImageFont.truetype(bold, 17), name=ImageFont.truetype(bold, 14),
                           text=ImageFont.truetype(reg, 13))


def panel_info(frames):
    """Per frame: (current score, best score so far); and the success step (if any)."""
    cur, best, info = 0.0, 0.0, []
    for _, r in frames:
        if r is not None:
            cur, best = r, max(best, r)
        info.append((cur, best))
    success = next((i for i, (_, r) in enumerate(frames) if r is not None and r >= 1.0), None)
    return info, success


def compose(seed, methods, per_method, fonts, size, out_dir, fps):
    import imageio
    from PIL import Image, ImageDraw
    pad, title_h, head_h = 8, 34, 64
    W = len(methods) * size + (len(methods) + 1) * pad
    H = title_h + head_h + size + pad
    W, H = math.ceil(W / 16) * 16, math.ceil(H / 16) * 16  # multiples of 16 for the video encoder
    infos = {m: panel_info(per_method[m]) for m in methods}
    T = max(len(per_method[m]) for m in methods)
    path = out_dir / f'demo_seed{seed}.mp4'
    writer = imageio.get_writer(str(path), fps=fps, codec='libx264', quality=8, macro_block_size=16)
    canvas = None
    for t in range(T):
        canvas = Image.new('RGB', (W, H), (255, 255, 255))
        d = ImageDraw.Draw(canvas)
        d.text((pad, 8), f'Seed {seed} · same initial state · {t / 10:.1f} s',
               font=fonts.title, fill=(20, 20, 20))
        for i, m in enumerate(methods):
            frames = per_method[m]
            k = min(t, len(frames) - 1)  # an episode that ended early keeps its last frame
            x = pad + i * (size + pad)
            canvas.paste(Image.fromarray(frames[k][0]), (x, title_h + head_h))
            (cur, best), success = infos[m][0][k], infos[m][1]
            d.text((x, title_h + 2), dp_wm.METHOD_LABELS[m], font=fonts.name, fill=(20, 20, 20))
            d.text((x, title_h + 22), f'Step {k} · score {cur:.2f}', font=fonts.text, fill=(90, 90, 90))
            if success is not None and k >= success:
                d.text((x, title_h + 40), f'✓ Success at step {success}', font=fonts.text, fill=(0, 135, 60))
            else:
                d.text((x, title_h + 40), f'Best score {best:.2f}', font=fonts.text, fill=(90, 90, 90))
        writer.append_data(np.asarray(canvas))
    writer.close()
    canvas.save(out_dir / f'final_seed{seed}.png')
    return path


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    dp_wm.add_common_args(p)
    p.add_argument('--methods', default='dp,dp+wm')
    p.add_argument('--seeds', default='100003,100004,100005',
                   help='initial states (100000-100049 is the Diffusion Policy test set)')
    p.add_argument('--render_size', type=int, default=256)
    p.add_argument('--fps', type=int, default=10, help='10 = real time; 20 = twice as fast')
    args = p.parse_args()

    device = torch.device(args.device)
    methods = [m.strip() for m in args.methods.split(',') if m.strip()]
    seeds = [int(s) for s in args.seeds.split(',') if s.strip()]
    out_dir = pathlib.Path(args.wm_dir) / 'demo'
    out_dir.mkdir(parents=True, exist_ok=True)

    policy, model = dp_wm.load_models(args, methods, device, out_dir)
    kp_kwargs = PushTKeypointsEnv.genenerate_keypoint_manager_params()

    per_seed = {s: {} for s in seeds}
    summary = {'args': vars(args), 'results': {}}
    for m in methods:
        print(f'\n===== {dp_wm.METHOD_LABELS[m]} =====')
        frames = {}
        res, _ = dp_wm.run_method(m, policy, model, kp_kwargs, args, device, seeds=seeds,
                                  frames_out=frames, render_size=args.render_size)
        summary['results'][m] = res['episodes']
        for e, s in enumerate(seeds):
            per_seed[s][m] = frames[e]

    fonts = load_fonts()
    for s in seeds:
        path = compose(s, methods, per_seed[s], fonts, args.render_size, out_dir, args.fps)
        print(f'Wrote {path}')
    with open(out_dir / 'demo_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    print('\n===== Score per seed (in brackets: step of success) =====')
    print(f"{'Method':<34}" + ''.join(f' | {s:>12}' for s in seeds))
    for m in methods:
        cells = []
        for ep in summary['results'][m]:
            k = ep['success_step']
            cells.append(f"{ep['max_reward']:.2f}" + (f' ({k})' if k >= 0 else ''))
        print(f'{dp_wm.METHOD_LABELS[m]:<34}' + ''.join(f' | {c:>12}' for c in cells))
    print('(Single seeds vary between runs: both Diffusion Policy and the selection use random samples.)')
    print(f'\nSaved to {out_dir}')


if __name__ == '__main__':
    main()
