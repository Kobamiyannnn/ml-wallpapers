"""Wallpaper 3: flow-matching trajectories in (x, y, t) space.

Noise samples at t = 0 flow to a 2D spiral at t = 1. The trajectories are not from a
trained model: they integrate the exact marginal velocity field of the linear
(rectified-flow) probability path for the empirical spiral dataset, i.e. the field a
model v_theta is trained to approximate.
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from PIL import Image

import argparse
ap = argparse.ArgumentParser()
ap.add_argument("out", nargs="?", default="flow-matching-3d.png")
ap.add_argument("--size", default="2880x1864", help="WIDTHxHEIGHT, e.g. 3840x2160 for 4K")
args = ap.parse_args()
W, H = map(int, args.size.lower().split("x"))
OUT = args.out

# ---------------- trajectories ----------------
rng = np.random.default_rng(5)
N = 900                                                   # spiral dataset
th = np.sort(rng.uniform(0.75 * np.pi, 3.6 * np.pi, N))
r = 0.21 * th
D = np.stack([r * np.cos(th), r * np.sin(th)], 1)
D += rng.normal(0, 0.035, D.shape)
D -= D.mean(0)

M = 560                                                   # noise samples (300 are drawn)
x = rng.normal(0, 1.0, (M, 2))
K = 260
ts = 1 - 10 ** (-3.2 * np.arange(K + 1) / K)              # geometric steps toward t = 1
traj = [x.copy()]
for i in range(K):
    t, dt = ts[i], ts[i + 1] - ts[i]
    # x_t = (1 - t) x0 + t x1  =>  u(x, t) = E[x1 - x0 | x_t = x] = (E[x1 | x_t = x] - x) / (1 - t)
    logw = -np.sum((x[:, None, :] - t * D[None, :, :]) ** 2, -1) / (2 * (1 - t) ** 2)
    logw -= logw.max(1, keepdims=True)
    w = np.exp(logw)
    w /= w.sum(1, keepdims=True)
    x = x + dt * (w @ D - x) / (1 - t)
    traj.append(x.copy())
idx = np.argmin(np.sum((x[:, None, :] - D[None, :, :]) ** 2, -1), 1)
traj.append(D[idx])                                       # snap to the data point it reached
ts = np.append(ts, 1.0)
traj = np.stack(traj, 1)[:300]
M, K, _ = traj.shape

# ---------------- camera ----------------
LT = 10.0                                                 # length of the t axis in world units


def world(t, xy):                                         # t -> world X, data (x, y) -> world (Z, Y)
    return np.stack([(t - 0.5) * LT, xy[..., 1], xy[..., 0]], -1)


az, el, dist, focal = np.deg2rad(48), np.deg2rad(17), 13.0, 2050 * H / 1864   # same vertical field of view at any size
target = np.array([0.0, -0.2, 0.0])
cam = target + dist * np.array([np.cos(el) * np.sin(az), np.sin(el), np.cos(el) * np.cos(az)])
fwd = target - cam; fwd /= np.linalg.norm(fwd)
right = np.cross(fwd, [0, 1, 0]); right /= np.linalg.norm(right)
up = np.cross(right, fwd)


def project(P):
    Q = P - cam
    zf = Q @ fwd
    return 0.50 * W + focal * (Q @ right) / zf, 0.45 * H - focal * (Q @ up) / zf, zf


# ---------------- background: vertical white -> blue ----------------
yy = (np.arange(H) + 0.5) / H
g = np.clip((yy - 0.22) / 0.78, 0, 1) ** 1.35
stops = [(0.00, "#FFFFFF"), (0.35, "#DCE7FB"), (0.70, "#6F9BEA"), (1.00, "#1D49C2")]
cmap = LinearSegmentedColormap.from_list("w2b", stops, N=4096)
bg = np.repeat(cmap(g)[:, None, :3], W, 1)
bg = bg + (np.random.default_rng(3).random(bg.shape) - 0.5) / 255.0
bg8 = (np.clip(bg, 0, 1) * 255 + 0.5).astype(np.uint8)

dpi = 100
px = 72 / dpi
fig = plt.figure(figsize=(W / dpi, H / dpi), dpi=dpi); fig.patch.set_alpha(0)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off"); ax.patch.set_alpha(0)
navy = np.array(to_rgb("#0B2A78"))

# floor grid
floorY = -3.4
lines = [np.stack([np.linspace(-14, 14, 200), np.full(200, floorY), np.full(200, zc)], 1) for zc in np.linspace(-20, 20, 41)]
lines += [np.stack([np.full(200, xc), np.full(200, floorY), np.linspace(-20, 20, 200)], 1) for xc in np.linspace(-14, 14, 29)]
segs, cols = [], []
for P in lines:
    sx, sy, z = project(P)
    for i in range(len(P) - 1):
        if z[i] > 0.5 and z[i + 1] > 0.5:
            segs.append([(sx[i], sy[i]), (sx[i + 1], sy[i + 1])])
            cols.append((1, 1, 1, 0.55 * np.clip(1 - (z[i] - 6) / 20, 0, 1)))
ax.add_collection(LineCollection(segs, colors=cols, linewidths=1.0 * px, zorder=1))

# t = 0, 0.5, 1 frames
S = 2.5
sq = np.array([[-S, -S], [S, -S], [S, S], [-S, S], [-S, -S]])
for t, al in ((0.0, 0.45), (0.5, 0.22), (1.0, 0.45)):
    fx, fy, _ = project(world(np.full(5, t), sq))
    ax.plot(fx, fy, color=navy, lw=1.1 * px, alpha=al, zorder=2)
    lx, ly, _ = project(world(np.array([t]), np.array([[-S, S]])))
    ax.text(lx[0], ly[0] - 14, f"t = {t:.1f}", fontsize=15 * px, color=navy, alpha=0.7,
            ha="left", va="bottom", family=["Inter", "DejaVu Sans"], zorder=2)

# trajectories, slightly stronger when nearer to the camera
P3 = world(np.broadcast_to(ts, (M, K)), traj)
sx, sy, z = project(P3)
segs = np.stack([np.stack([sx[:, :-1], sy[:, :-1]], -1), np.stack([sx[:, 1:], sy[:, 1:]], -1)], 2).reshape(-1, 2, 2)
zz = (0.5 * (z[:, :-1] + z[:, 1:])).reshape(-1)
near = 1 - (zz - z.min()) / (z.max() - z.min())
cols = np.zeros((len(segs), 4)); cols[:, :3] = navy; cols[:, 3] = 0.10 + 0.22 * near
ax.add_collection(LineCollection(segs, colors=cols, linewidths=(0.9 + 0.5 * near) * px, zorder=3))

ax.scatter(sx[:, 0], sy[:, 0], s=(1.8 * px) ** 2 * 4, color=navy, alpha=0.7, lw=0, zorder=4)
ax.scatter(sx[:, -1], sy[:, -1], s=(2.6 * px) ** 2 * 4, color="#071A4A", alpha=0.9, lw=0, zorder=4)
km = int(np.argmin(np.abs(ts - 0.5)))
ax.scatter(sx[:, km], sy[:, km], s=(1.5 * px) ** 2 * 4, color=navy, alpha=0.45, lw=0, zorder=4)

# one trajectory on the outer arm, ending at the red dot
hi = 209
ax.plot(sx[hi], sy[hi], color="#071A4A", lw=1.4 * px, alpha=0.85, zorder=5)
ax.scatter(sx[hi, -1], sy[hi, -1], s=(5.5 * px) ** 2 * 4, color="#F0303C", lw=0, zorder=6)

plt.rcParams["mathtext.fontset"] = "stix"
ax.text(110, H - 120, r"$\dot{\mathbf{x}}_t = v_\theta(\mathbf{x}_t,\, t)$",
        fontsize=30 * px, color="white", alpha=0.9, ha="left", va="bottom", zorder=10)

fig.canvas.draw()
layer = np.asarray(fig.canvas.buffer_rgba()).copy(); plt.close(fig)
a = layer[..., 3:4].astype(np.float32) / 255
out = bg8.astype(np.float32) * (1 - a) + layer[..., :3].astype(np.float32) * a
Image.fromarray(np.clip(out + 0.5, 0, 255).astype(np.uint8)).save(OUT)
print("saved", OUT)
