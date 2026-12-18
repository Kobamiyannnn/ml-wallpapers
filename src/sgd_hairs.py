"""Wallpaper 5: thousands of momentum-SGD trajectories drawn as faint hairlines.

7,000 runs of momentum SGD (beta = 0.992) on the loss of wallpaper 1, all started in a
disc at the upper left. A little gradient noise is added; the noise is correlated in
time, so each trajectory stays a smooth curve. Every line has 6 % opacity and the colour
comes only from how many lines overlap (white -> blue -> navy). splat.c accumulates the
line density.
"""
import os
import shutil
import subprocess
import sys
import tempfile
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image, ImageDraw

from landscape import loss

import argparse
ap = argparse.ArgumentParser()
ap.add_argument("out", nargs="?", default="sgd-hairs.png")
ap.add_argument("--size", default="2880x1864", help="WIDTHxHEIGHT, e.g. 3840x2160 for 4K")
args = ap.parse_args()
W, H = map(int, args.size.lower().split("x"))
OUT = args.out
A = W / H
OFF = (A - 2880 / 1864) / 2        # extra width split evenly left and right
M, K = 7000, 1600                  # trajectories, steps
LR, BETA = 0.00003, 0.992          # momentum SGD
SIGMA, RHO = 0.08, 0.999           # gradient-noise scale and its step-to-step correlation
START = (0.30, 0.85, 0.25)         # disc of starting points (x, y, radius)
ALPHA = 0.06                       # opacity of one line
HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(0)


def grad(P, h=1e-4):
    x, y = P[:, 0], P[:, 1]
    return np.stack([(loss(x + h, y) - loss(x - h, y)) / (2 * h),
                     (loss(x, y + h) - loss(x, y - h)) / (2 * h)], 1)


# ---------------- trajectories ----------------
cx, cy, r0 = START
rng.integers(0, 1, M)              # keeps the random stream identical to the original render
th = rng.uniform(0, 2 * np.pi, M)
rr = r0 * np.sqrt(rng.uniform(0, 1, M))
P = np.column_stack([cx + rr * np.cos(th), cy + rr * np.sin(th)])
V = np.zeros_like(P)
xi = rng.normal(size=(M, 2))
traj = np.empty((M, K, 2), np.float32)
traj[:, 0] = P
for k in range(1, K):
    g = grad(P)
    g = g / np.maximum(1.0, np.linalg.norm(g, axis=1, keepdims=True) / 3.0)   # clip steep far slopes
    xi = RHO * xi + np.sqrt(1 - RHO ** 2) * rng.normal(size=(M, 2))
    V = BETA * V - LR * (g + SIGMA * xi)
    P = P + V
    traj[:, k] = P

pix = np.empty_like(traj)
pix[..., 0] = (traj[..., 0] + OFF) * H
pix[..., 1] = (1 - traj[..., 1]) * H
w = (ALPHA * np.clip(np.arange(K, dtype=np.float32) / 12, 0, 1)) * np.ones((M, 1), np.float32)  # fade in at the start

# ---------------- line density (C) ----------------
splat = os.path.join(HERE, "..", "build", "splat")
if not os.path.exists(splat):
    os.makedirs(os.path.dirname(splat), exist_ok=True)
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    subprocess.run([cc, "-O3", os.path.join(HERE, "splat.c"), "-o", splat, "-lm"], check=True)
with tempfile.TemporaryDirectory() as tmp:
    pts, wts, dens = (os.path.join(tmp, n) for n in ("pts.bin", "w.bin", "dens.bin"))
    pix.astype(np.float32).tofile(pts)
    w.astype(np.float32).tofile(wts)
    subprocess.run([splat, str(W), str(H), str(M), str(K), pts, wts, dens], check=True)
    D = np.fromfile(dens, np.float32).reshape(H, W)

# ---------------- colour by density ----------------
t = 1 - np.exp(-D / (float(np.percentile(D, 99.7)) / 2.2))
stops = [(0.00, "#FFFFFF"), (0.22, "#D3E0F9"), (0.50, "#7DA2EC"), (0.78, "#2552C9"), (1.00, "#0A1F5E")]
cmap = LinearSegmentedColormap.from_list("w2b", stops, N=4096)
img = cmap(t)[..., :3] * 255
img += np.random.default_rng(1).random(img.shape) - 0.5
im = Image.fromarray(np.clip(img + 0.5, 0, 255).astype(np.uint8))

# red dot at the global minimum (drawn 4x supersampled for a smooth edge)
gx_, gy_ = np.meshgrid(np.linspace(1.1, 1.3, 401), np.linspace(0.17, 0.37, 401))
i = np.unravel_index(np.argmin(loss(gx_, gy_)), gx_.shape)
rx, ry, rad = (gx_[i] + OFF) * H * 4, (1 - gy_[i]) * H * 4, 5.5 * 4
mask = Image.new("L", (W * 4, H * 4), 0)
ImageDraw.Draw(mask).ellipse((rx - rad, ry - rad, rx + rad, ry + rad), fill=255)
im = Image.composite(Image.new("RGB", (W, H), (240, 48, 60)), im, mask.resize((W, H), Image.LANCZOS))
im.save(OUT)
print("saved", OUT)
