"""
Render MinAtar gameplay of trained agents (runs/<run_id>/model.pt) as MP4 clips
for the presentation video. Needs ffmpeg on PATH.

    python analysis/render_gameplay.py --out ../video_clips

Clips:
  games_overview.mp4        Breakout / Space Invaders / Asterix side by side
  asterix_comparison.mp4    the same Asterix games played by a fresh agent, one
                            trained on 8 prior segments, and 8 prior + L2
  breakout_channels.png     one frame split into the object channels the network sees
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from minatar import Environment
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
from dqn_minatar import to_obs  # noqa: E402
from plasticity.networks import minatar_qnet  # noqa: E402

BG, GRID, TEXT = (18, 18, 24), (40, 40, 50), (235, 235, 240)
# One colour per object channel; trails are drawn dimmer.
COLORS = {
    "paddle": (80, 160, 255), "ball": (255, 255, 255), "trail": (110, 110, 130), "brick": (240, 120, 60),
    "cannon": (80, 160, 255), "alien": (120, 220, 90), "alien_left": (120, 220, 90),
    "alien_right": (120, 220, 90), "friendly_bullet": (255, 255, 255), "enemy_bullet": (255, 90, 90),
    "player": (80, 160, 255), "enemy": (255, 90, 90), "gold": (255, 210, 60),
}
TITLES = {"breakout": "Breakout", "space_invaders": "Space Invaders", "asterix": "Asterix"}


def font(size):
    for name in ("segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


# --- agents ------------------------------------------------------------------
def load_agent(run_id: str, device="cpu"):
    """Greedy policy of a finished run, rebuilt from its meta.json config."""
    run = ROOT / "runs" / run_id
    cfg = json.loads((run / "meta.json").read_text())["config"]
    games = cfg["game"].split(",")
    n_ch = max([cfg.get("obs_channels", 0)] + [Environment(g).state_shape()[2] for g in games])
    net = minatar_qnet(n_ch, 6, cfg.get("conv_channels", 16), cfg.get("hidden", 128))
    net.load_state_dict(torch.load(run / "model.pt", map_location=device))
    net.eval()
    perm = np.arange(n_ch)

    @torch.no_grad()
    def act(state):
        x = torch.from_numpy(to_obs(state, perm)).float().unsqueeze(0)
        return int(net(x).argmax(1))
    return act


def play(game, agent, seed, steps, eps=0.01):
    """Run `steps` env steps; returns per-step (state, total points, episodes finished)."""
    env = Environment(game, sticky_action_prob=0.0)
    env.seed(seed)
    env.reset()
    rng = np.random.default_rng(seed)
    out, total, episodes = [], 0.0, 0
    for _ in range(steps):
        out.append((env.state().copy(), total, episodes))
        a = int(rng.integers(6)) if agent is None or rng.random() < eps else agent(env.state())
        r, done = env.act(a)
        total += r
        if done:
            episodes += 1
            env.reset()
    return out


# --- drawing -----------------------------------------------------------------
def draw_grid(state, game, size, only=None):
    """(10,10,C) bool state -> size x size RGB array. `only` = draw one channel."""
    names = Environment(game).env.channels
    img = np.zeros((10, 10, 3), np.uint8)
    img[:] = BG
    for name, c in sorted(names.items(), key=lambda kv: kv[0] != "trail"):  # trails underneath
        if only is not None and name != only:
            continue
        img[state[:, :, c]] = COLORS[name]
    cell = size // 10
    big = np.kron(img, np.ones((cell, cell, 1), np.uint8))
    big[::cell, :] = GRID
    big[:, ::cell] = GRID
    return big


def panel(state, game, title, subtitle, size=360, pad=14):
    f_title, f_sub = font(26), font(20)
    w, h = size + 2 * pad, size + 2 * pad + 80
    im = Image.new("RGB", (w, h), BG)
    d = ImageDraw.Draw(im)
    d.text((w // 2, pad + 14), title, fill=TEXT, font=f_title, anchor="mm")
    d.text((w // 2, pad + 46), subtitle, fill=(170, 170, 185), font=f_sub, anchor="mm")
    im.paste(Image.fromarray(draw_grid(state, game, size)), (pad, pad + 72))
    return im


def hstack(images, gap=10):
    w = sum(i.width for i in images) + gap * (len(images) - 1)
    out = Image.new("RGB", (w, max(i.height for i in images)), BG)
    x = 0
    for i in images:
        out.paste(i, (x, 0))
        x += i.width + gap
    return out


def write_mp4(frames, path, fps):
    w, h = frames[0].size
    w2, h2 = w + w % 2, h + h % 2  # x264 needs even sizes
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{w2}x{h2}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
           "-crf", "18", str(path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in frames:
        canvas = Image.new("RGB", (w2, h2), BG)
        canvas.paste(f, (0, 0))
        proc.stdin.write(canvas.tobytes())
    proc.stdin.close()
    proc.wait()
    print(f"saved {path}  ({len(frames) / fps:.0f} s)")


# --- clips -------------------------------------------------------------------
def per_game(step):
    """Running points per finished game (the measure the report uses)."""
    _, total, games = step
    return f"{total / games:.1f} points per game ({games} game{'s' if games > 1 else ''})" if games else "first game..."



def games_overview(out, fps, seconds, seed):
    n = fps * seconds
    rows = [
        ("breakout", "breakout_rr_1_s0", "trained DQN"),
        ("space_invaders", None, "random actions"),
        ("asterix", "kprior_rr1_none_k0_s0", "trained DQN"),
    ]
    traj = [(g, label, play(g, load_agent(r) if r else None, seed, n)) for g, r, label in rows]
    frames = [hstack([panel(t[i][0], g, TITLES[g], f"{label} · score {t[i][1]:.0f}") for g, label, t in traj])
              for i in range(n)]
    write_mp4(frames, out / "games_overview.mp4", fps)


def asterix_comparison(out, fps, seconds, seed, model_seed=2):
    n = fps * seconds
    rows = [
        (f"kprior_rr1_none_k0_s{model_seed}", "Fresh network"),
        (f"kprior_rr1_none_k8_s{model_seed}", "After 8 prior games"),
        (f"kprior_rr1_l2_k8_s{model_seed}", "8 prior games + L2"),
    ]
    traj = [(label, play("asterix", load_agent(r), seed, n)) for r, label in rows]
    frames = []
    for i in range(n):
        frames.append(hstack([panel(t[i][0], "asterix", label, per_game(t[i])) for label, t in traj]))
    write_mp4(frames, out / "asterix_comparison.mp4", fps)
    return {label: per_game(t[-1]) for label, t in traj}


def breakout_channels(out, seed, step=40):
    state = play("breakout", load_agent("breakout_rr_1_s0"), seed, step + 1)[step][0]
    names = Environment("breakout").env.channels
    panels = [panel(state, "breakout", "What the agent sees", "all channels")]
    panels += [panel(np.where(np.arange(len(names)) == c, state, False), "breakout", n, f"channel {c}")
               for n, c in names.items()]
    hstack(panels).save(out / "breakout_channels.png")
    print(f"saved {out / 'breakout_channels.png'}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=str(ROOT / "figures" / "video"))
    p.add_argument("--fps", type=int, default=12)
    p.add_argument("--seed", type=int, default=7, help="environment seed (same for every agent)")
    p.add_argument("--overview-seconds", type=int, default=12)
    p.add_argument("--comparison-seconds", type=int, default=30)
    p.add_argument("--comparison-seed", type=int, default=3, help="environment seed for the Asterix comparison")
    p.add_argument("--only", choices=["overview", "comparison", "channels"])
    args = p.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.only in (None, "channels"):
        breakout_channels(out, args.seed)
    if args.only in (None, "overview"):
        games_overview(out, args.fps, args.overview_seconds, args.seed)
    if args.only in (None, "comparison"):
        print(asterix_comparison(out, args.fps, args.comparison_seconds, args.comparison_seed))


if __name__ == "__main__":
    main()
