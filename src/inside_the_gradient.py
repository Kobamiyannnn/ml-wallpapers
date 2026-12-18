"""Wallpaper 4: the loss landscape of wallpaper 1, seen from the momentum optimiser.

The landscape is a heightfield (height and colour from the loss). The camera sits on
the 13th momentum iterate and looks at the global minimum. The surface is ray-marched
by march.c; contour lines, a parameter-space grid and the path ahead are drawn on top.

usage: python3 inside_the_gradient.py OUT.png [--path-color white|navy]
"""
import argparse
import os
import shutil
import subprocess
import tempfile
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from PIL import Image

from landscape import loss, S, run_momentum

ap = argparse.ArgumentParser()
ap.add_argument("out", nargs="?", default="inside-the-gradient.png")
ap.add_argument("--path-color", choices=["white", "navy"], default="white")
ap.add_argument("--size", default="2880x1864", help="WIDTHxHEIGHT, e.g. 3840x2160 for 4K")
args = ap.parse_args()

W, H = map(int, args.size.lower().split("x"))
HS = 0.40                 # terrain height scale
CAM_K = 13                # camera on this momentum iterate
CAM_H = 0.035             # camera height above the surface
FOV_F = 0.62              # focal length / width of the 2880x1864 original
DFOG = 2.2                # fog distance
N_LEVELS = 60             # contour levels (equally spaced in tone)
GRID = 0.04               # parameter-space grid spacing
HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------- landscape ----------------
gx_, gy_ = np.meshgrid(np.linspace(1.1, 1.3, 801), np.linspace(0.17, 0.37, 801))
Lg = loss(gx_, gy_)
im_ = np.unravel_index(np.argmin(Lg), Lg.shape)
GMIN, LMIN = np.array([gx_[im_], gy_[im_]]), Lg[im_]


def tone(x, y):
    return 1 - np.exp(-(loss(x, y) - LMIN) / S)


def height(x, y):
    return HS * tone(x, y)


Pm = run_momentum((0.06, 0.80), 0.0040, 0.90, 260)

# ---------------- ray march (C) ----------------
march = os.path.join(HERE, "..", "build", "march")
if not os.path.exists(march):
    os.makedirs(os.path.dirname(march), exist_ok=True)
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    src = os.path.join(HERE, "march.c")
    try:      # OpenMP if the compiler has it (gcc), plain build otherwise (Apple clang)
        subprocess.run([cc, "-O3", "-ffast-math", "-fopenmp", src, "-o", march, "-lm"], check=True, capture_output=True)
    except subprocess.CalledProcessError:
        subprocess.run([cc, "-O3", "-ffast-math", src, "-o", march, "-lm"], check=True)

X0, X1, Y0, Y1 = -1.2, 2.8, -1.2, 2.2
GW, GH = 2400, 2040
HX, HY = np.meshgrid(np.linspace(X0, X1, GW).astype(np.float32), np.linspace(Y0, Y1, GH).astype(np.float32))

cxy = Pm[CAM_K]
cam = np.array([cxy[0], cxy[1], height(*cxy) + CAM_H])
tgt = np.array([GMIN[0], GMIN[1], height(*GMIN) - 0.02])
fwd = tgt - cam; fwd /= np.linalg.norm(fwd)
right = np.cross(fwd, [0, 0, 1]); right /= np.linalg.norm(right)
up = np.cross(right, fwd)
f = FOV_F * 2880 / 1864 * H     # same vertical field of view at any size
cxp, cyp = W / 2, H / 2

with tempfile.TemporaryDirectory() as tmp:
    hf_path, hit_path = os.path.join(tmp, "hf.bin"), os.path.join(tmp, "hit.bin")
    height(HX, HY).astype(np.float32).tofile(hf_path)
    cmd = [march, W, H, f, cxp, cyp, *cam, *fwd, *right, *up, hf_path, GW, GH, X0, Y0,
           (X1 - X0) / (GW - 1), (Y1 - Y0) / (GH - 1), hit_path, 12.0]
    subprocess.run([str(c) for c in cmd], check=True)
    hit = np.fromfile(hit_path, np.float32).reshape(H, W, 4)
hx, hy, ht = hit[..., 0], hit[..., 1], hit[..., 3]
sky = ht < 0

# ---------------- surface shading ----------------
stops = [(0.00, "#1D49C2"), (0.18, "#2D62D8"), (0.42, "#7DA6EE"), (0.70, "#CFDDF8"), (1.00, "#FFFFFF")]
cmap = LinearSegmentedColormap.from_list("w2b", stops, N=4096)
T = np.where(sky, 1.0, tone(hx, hy)).astype(np.float32)
col = cmap(T)[..., :3].astype(np.float32)
e = 2e-4
dzx = (height(hx + e, hy) - height(hx - e, hy)) / (2 * e)
dzy = (height(hx, hy + e) - height(hx, hy - e)) / (2 * e)
nrm = np.stack([-dzx, -dzy, np.ones_like(dzx)], -1)
nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
light = np.array([-0.45, 0.35, 0.82]); light /= np.linalg.norm(light)
col = col * (0.80 + 0.20 * np.clip(nrm @ light, 0, 1).astype(np.float32)[..., None])

# white contour lines, antialiased with a screen-space derivative (like fwidth in a shader)
tl0, tl1 = 0.015, 0.99
dl = (tl1 - tl0) / (N_LEVELS - 1)
q = (T - tl0) / dl
dv = np.abs(q - np.round(q)) * dl
gy_, gx_ = np.gradient(T)
fw = np.abs(gx_) + np.abs(gy_) + 1e-7
a_line = (np.clip(1 - dv / (fw * 0.75), 0, 1) * np.clip(1 - fw / (0.45 * dl), 0, 1)
          * ((q > -0.5) & (q < N_LEVELS - 0.5)) * (~sky) * 0.75)
col = col * (1 - a_line[..., None]) + a_line[..., None]

# faint white grid in parameter space (theta_1, theta_2), draped on the terrain
ga = np.zeros_like(T)
for coord in (hx, hy):
    dd = np.abs(coord / GRID - np.round(coord / GRID)) * GRID
    g1, g0 = np.gradient(coord)
    fwg = np.abs(g0) + np.abs(g1) + 1e-7
    ga = np.maximum(ga, np.clip(1 - dd / (fwg * 0.6), 0, 1) * np.clip(1 - fwg / (0.35 * GRID), 0, 1))
ga = ga * (~sky) * 0.55 * 0.7
col = col * (1 - ga[..., None]) + ga[..., None]

# sky and fog
jj = (np.arange(H) + 0.5) / H
tsky = np.clip(jj / 0.55, 0, 1)[:, None] ** 2
skycol = (1 - tsky) * 1.0 + tsky * np.array(to_rgb("#EEF3FD"), np.float32)
skyimg = np.repeat(skycol[:, None, :], W, 1)
fog = (1 - np.exp(-np.maximum(ht, 0) / DFOG))[..., None] * 0.92
col = col * (1 - fog) + skyimg * fog
col = np.where(sky[..., None], skyimg, col)


# ---------------- the path ahead (occlusion-tested against the ray-march depth) ----------------
def proj(P):
    Q = P - cam
    zf = Q @ fwd
    return cxp + f * (Q @ right) / zf, cyp - f * (Q @ up) / zf, zf, np.linalg.norm(Q, axis=-1)


def visible(sx, sy, zf, dist):
    ix = np.clip(np.round(sx - 0.5).astype(int), 0, W - 1)
    iy = np.clip(np.round(sy - 0.5).astype(int), 0, H - 1)
    inside = (zf > 0.01) & (sx >= 0) & (sx < W) & (sy >= 0) & (sy < H)
    th = ht[iy, ix]
    return inside & ((th < 0) | (dist <= th + 0.004 + 0.004 * dist))


dpi = 100
px = 72 / dpi
fig = plt.figure(figsize=(W / dpi, H / dpi), dpi=dpi); fig.patch.set_alpha(0)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off"); ax.patch.set_alpha(0)
ink = np.array(to_rgb("#FFFFFF" if args.path_color == "white" else "#071A4A"))
lift = 0.004

P2 = Pm
hitm = np.where(np.hypot(*(P2 - GMIN).T) < 0.010)[0]
if len(hitm):
    P2 = np.vstack([P2[:hitm[0]], GMIN])
P2 = np.vstack([Pm[CAM_K] + 0.10 * (Pm[CAM_K + 1] - Pm[CAM_K]), P2[CAM_K + 1:]])   # start just in front of the camera
Dn = [P2[0]]
for a, b in zip(P2[:-1], P2[1:]):
    Dn += [a + (b - a) * s for s in np.linspace(0, 1, 11)[1:]]
Dn = np.array(Dn)
P3 = np.column_stack([Dn, height(Dn[:, 0], Dn[:, 1]) + lift])
sx, sy, zf, dist = proj(P3)
vis = visible(sx, sy, zf, dist)
vis[-12:] |= zf[-12:] > 0.01
segs, cols, lws = [], [], []
for i in range(len(P3) - 1):
    if vis[i] and vis[i + 1]:
        segs.append([(sx[i], sy[i]), (sx[i + 1], sy[i + 1])])
        cols.append((*ink, 0.9 * (1 - 0.85 * (1 - np.exp(-dist[i] / DFOG)))))
        lws.append(np.clip(0.9 + 0.25 / max(dist[i], 0.05), 0.9, 2.2) * px)
ax.add_collection(LineCollection(segs, colors=cols, linewidths=lws, capstyle="round", zorder=5))

Q3 = np.column_stack([P2, height(P2[:, 0], P2[:, 1]) + lift])
qx, qy, qz, qd = proj(Q3)
qv = visible(qx, qy, qz, qd)
last = None
for i in range(1, len(Q3) - 1):            # one dot per iterate, at least 11 px apart
    if not qv[i] or (last is not None and np.hypot(qx[i] - last[0], qy[i] - last[1]) < 11):
        continue
    r = np.clip(1.2 + 0.6 / max(qd[i], 0.05), 2.0, 4.5)
    ax.scatter([qx[i]], [qy[i]], s=(r * px) ** 2 * 4, color=ink,
               alpha=0.9 * (1 - 0.85 * (1 - np.exp(-qd[i] / DFOG))), lw=0, zorder=6)
    last = (qx[i], qy[i])

rx, ry, _, _ = proj(np.array([[GMIN[0], GMIN[1], height(*GMIN) + lift]]))
ax.scatter(rx, ry, s=(5.5 * px) ** 2 * 4, color="#F0303C", lw=0, zorder=9)

fig.canvas.draw()
layer = np.asarray(fig.canvas.buffer_rgba()).astype(np.float32); plt.close(fig)
a = layer[..., 3:4] / 255
img = col * 255 * (1 - a) + layer[..., :3] * a
img = img + (np.random.default_rng(1).random(img.shape, dtype=np.float32) - 0.5)
Image.fromarray(np.clip(img + 0.5, 0, 255).astype(np.uint8)).save(args.out)
print("saved", args.out)
