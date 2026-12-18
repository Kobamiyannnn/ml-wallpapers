"""Wallpaper 2: Gaussian process regression.

48 functions sampled from the posterior, the posterior mean (white), and the
predictive density as the background (white = unlikely, blue = likely).
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

import argparse
ap = argparse.ArgumentParser()
ap.add_argument("out", nargs="?", default="gaussian-process.png")
ap.add_argument("--size", default="2880x1864", help="WIDTHxHEIGHT, e.g. 3840x2160 for 4K")
args = ap.parse_args()
W, H = map(int, args.size.lower().split("x"))
OUT = args.out
N_SAMPLES, SEED = 48, 3

# data coords: x in [0, 1] across the width, y in [-1, 1] bottom -> top
Xo = np.array([0.09, 0.25, 0.31, 0.56, 0.63, 0.87])
Yo = np.array([0.10, 0.34, 0.24, -0.26, -0.12, 0.12])
RED_IDX = 4                         # observation drawn as the red dot

ell, sf, sn = 0.068, 0.38, 0.006   # RBF length scale, signal std, noise std


def k(a, b):
    return sf ** 2 * np.exp(-0.5 * (a[:, None] - b[None, :]) ** 2 / ell ** 2)


Kinv = np.linalg.inv(k(Xo, Xo) + sn ** 2 * np.eye(len(Xo)))
alpha = Kinv @ Yo


def posterior(xs):
    Ks = k(xs, Xo)
    mu = Ks @ alpha
    var = sf ** 2 - np.einsum("ij,jk,ik->i", Ks, Kinv, Ks)
    return mu, np.clip(var, 0, None)


# ---------------- background: predictive density ----------------
xcol = (np.arange(W) + 0.5) / W
yrow = 1 - 2 * (np.arange(H) + 0.5) / H
mu, var = posterior(xcol)
s0 = 0.05                           # display floor so the knots stay soft
sd = np.sqrt(var + sn ** 2 + s0 ** 2)
p = np.exp(-0.5 * ((yrow[:, None] - mu[None, :]) / sd[None, :]) ** 2) / (np.sqrt(2 * np.pi) * sd[None, :])
T = 1 - np.exp(-p * 0.42)          # 0 = white, 1 = deep blue

stops = [(0.00, "#FFFFFF"), (0.25, "#DCE7FB"), (0.55, "#7FA7EE"), (0.80, "#2D62D8"), (1.00, "#1D49C2")]
cmap = LinearSegmentedColormap.from_list("w2b", stops, N=4096)
bg = cmap(T)[..., :3]
rng = np.random.default_rng(11)
bg = bg + (rng.random(bg.shape) - 0.5) / 255.0
bg8 = (np.clip(bg, 0, 1) * 255 + 0.5).astype(np.uint8)

# ---------------- posterior samples ----------------
xs = np.linspace(-0.04, 1.04, 1400)
Ks = k(xs, Xo)
mus = Ks @ alpha
cov = k(xs, xs) - Ks @ Kinv @ Ks.T
cov = 0.5 * (cov + cov.T)
w_, V = np.linalg.eigh(cov)
L = V * np.sqrt(np.clip(w_, 0, None))
F = mus[None, :] + (L @ np.random.default_rng(SEED).standard_normal((len(xs), N_SAMPLES))).T

dpi = 100
px = 72 / dpi
fig = plt.figure(figsize=(W / dpi, H / dpi), dpi=dpi)
fig.patch.set_alpha(0)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 1); ax.set_ylim(-1, 1); ax.axis("off"); ax.patch.set_alpha(0)
ink = "#071A4A"
for f in F:
    ax.plot(xs, f, color="#0D2C80", lw=1.15 * px, alpha=0.32, solid_capstyle="round", zorder=4)
ax.plot(xs, mus, color="white", lw=1.6 * px, alpha=0.95, zorder=5)

msk = np.arange(len(Xo)) != RED_IDX
ax.scatter(Xo[msk], Yo[msk], s=(4.2 * px) ** 2 * 4, color=ink, lw=0, zorder=8)
ax.scatter(Xo[RED_IDX], Yo[RED_IDX], s=(7.5 * px) ** 2 * 4, color="#F0303C", lw=0, zorder=9)

plt.rcParams["mathtext.fontset"] = "stix"
ax.text(110 / W, -1 + 2 * 120 / H, r"$\mu(x_*) = \mathbf{k}_*^{\top}\,(K + \sigma_n^2 I)^{-1}\,\mathbf{y}$",
        fontsize=30 * px, color=ink, alpha=0.75, ha="left", va="bottom", zorder=10)

fig.canvas.draw()
layer = np.asarray(fig.canvas.buffer_rgba()).copy()
plt.close(fig)
a = layer[..., 3:4].astype(np.float32) / 255
out = bg8.astype(np.float32) * (1 - a) + layer[..., :3].astype(np.float32) * a
Image.fromarray(np.clip(out + 0.5, 0, 255).astype(np.uint8)).save(OUT)
print("saved", OUT)
