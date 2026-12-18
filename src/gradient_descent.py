"""Wallpaper 1: contour lines of a loss landscape and three optimiser trajectories.

The background colour is the loss itself (white = high, blue = low), so the colour
gradient points along the gradient of the loss.
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

from landscape import loss, tone, S, default_paths

import argparse
ap = argparse.ArgumentParser()
ap.add_argument("out", nargs="?", default="gradient-descent.png")
ap.add_argument("--size", default="2880x1864", help="WIDTHxHEIGHT, e.g. 3840x2160 for 4K")
args = ap.parse_args()
W, H = map(int, args.size.lower().split("x"))
OUT = args.out
A = W / H                          # visible domain: x in [-OFF, A - OFF], y in [0, 1] (y up)
OFF = (A - 2880 / 1864) / 2        # extra width (vs. the 2880x1864 original) split evenly left and right

xs = (np.arange(W) + 0.5) / H - OFF
ys = 1 - (np.arange(H) + 0.5) / H
X, Y = np.meshgrid(xs, ys)
Lmap = loss(X, Y)
Lmap -= Lmap.min()
T = tone(Lmap)

# ---------------- background: white -> blue by loss ----------------
stops = [(0.00, "#1D49C2"), (0.18, "#2D62D8"), (0.42, "#7DA6EE"), (0.70, "#CFDDF8"), (1.00, "#FFFFFF")]
cmap = LinearSegmentedColormap.from_list("w2b", stops, N=4096)
bg = cmap(T)[..., :3]
rng = np.random.default_rng(7)
bg = bg + (rng.random(bg.shape) - 0.5) / 255.0      # dither against banding
bg8 = (np.clip(bg, 0, 1) * 255 + 0.5).astype(np.uint8)

# ---------------- line layer ----------------
dpi = 100
px = 72 / dpi                      # linewidth (pt) for 1 px
fig = plt.figure(figsize=(W / dpi, H / dpi), dpi=dpi)
fig.patch.set_alpha(0)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(-OFF, A - OFF); ax.set_ylim(0, 1)
ax.axis("off"); ax.patch.set_alpha(0)

# contour levels equally spaced in tone; each line is slightly darker (light ground)
# or slightly lighter (deep blue ground) than the colour it sits on
tl = np.linspace(0.03, 0.985, 34)
levels = -S * np.log(1 - tl)
navy = np.array([0.06, 0.18, 0.52])
cols = []
for t in tl:
    c = np.array(cmap(t)[:3])
    cols.append(tuple(c * 0.84 + 0.16) if t < 0.30 else tuple(c * 0.80 + navy * 0.20))
ax.contour(X, Y, Lmap, levels=levels, colors=cols, linewidths=1.4 * px, antialiased=True)

# ---------------- optimiser trajectories ----------------
ink = "#071A4A"
gm = np.unravel_index(np.argmin(Lmap), Lmap.shape)
gmin = np.array([X[gm], Y[gm]])
for P in default_paths().values():
    d = np.hypot(*(P - gmin).T) * H
    hit = np.where(d < 10)[0]                  # end the path at the red dot
    if len(hit):
        P = np.vstack([P[:hit[0]], gmin])
    ax.plot(P[:, 0], P[:, 1], color=ink, lw=1.6 * px, alpha=0.85, solid_capstyle="round", zorder=5)
    keep = [0]
    for i in range(1, len(P)):                 # one dot per iterate, at least 13 px apart
        if np.hypot(*(P[i] - P[keep[-1]])) * H >= 13:
            keep.append(i)
    K = P[keep[1:]]
    ax.scatter(K[:, 0], K[:, 1], s=(3.0 * px) ** 2 * 4, color=ink, alpha=0.85, lw=0, zorder=6)
    ax.scatter([P[0, 0]], [P[0, 1]], s=(9 * px) ** 2, facecolor="none", edgecolor=ink, lw=1.4 * px, zorder=6)

# red dot at the global minimum
ax.scatter([gmin[0]], [gmin[1]], s=(5.5 * px) ** 2 * 4, facecolor="#F0303C", edgecolor="none", lw=0, zorder=9)

plt.rcParams["mathtext.fontset"] = "stix"
ax.text(110 / H - OFF, 120 / H, r"$\theta_{t+1} = \theta_t - \eta\,\nabla_{\theta}\,\mathcal{L}(\theta_t)$",
        fontsize=30 * px, color=ink, alpha=0.75, ha="left", va="bottom", zorder=8)

fig.canvas.draw()
layer = np.asarray(fig.canvas.buffer_rgba()).copy()
plt.close(fig)
a = layer[..., 3:4].astype(np.float32) / 255
out = bg8.astype(np.float32) * (1 - a) + layer[..., :3].astype(np.float32) * a
Image.fromarray(np.clip(out + 0.5, 0, 255).astype(np.uint8)).save(OUT)
print("saved", OUT)
