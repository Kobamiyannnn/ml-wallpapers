"""Loss landscape and optimisers shared by gradient_descent.py and inside_the_gradient.py.

Coordinates: x in [0, 2880/1864], y in [0, 1] (y up), matching the 2D wallpaper.
"""
import numpy as np

G = np.array([1.20, 0.27])          # centre of the global-minimum basin
_phi = np.deg2rad(-28)
_ca, _sa = np.cos(_phi), np.sin(_phi)

S = 0.9                             # scale of the loss -> tone mapping


def loss(x, y):
    dx, dy = x - G[0], y - G[1]
    u = _ca * dx + _sa * dy
    v = -_sa * dx + _ca * dy
    bowl = (u / 1.05) ** 2 + (v / 0.36) ** 2                                             # narrow, tilted valley
    well = -0.55 * np.exp(-((x - 0.42) ** 2 + (y - 0.40) ** 2) / (2 * 0.075 ** 2))      # local minimum
    hill = 0.35 * np.exp(-((x - 0.86) ** 2 + (y - 0.66) ** 2) / (2 * 0.11 ** 2))        # hill
    well2 = -0.18 * np.exp(-((x - 1.32) ** 2 + (y - 0.78) ** 2) / (2 * 0.09 ** 2))      # shallow local minimum
    return bowl + well + hill + well2


def tone(L):
    """Map loss (already shifted so the minimum is 0) to [0, 1): 0 = minimum (blue), 1 = high (white)."""
    return 1 - np.exp(-L / S)


def grad(p, h=1e-5):
    x, y = p
    return np.array([(loss(x + h, y) - loss(x - h, y)) / (2 * h),
                     (loss(x, y + h) - loss(x, y - h)) / (2 * h)])


def run_gd(p0, lr, n):
    p = np.array(p0, float)
    path = [p.copy()]
    for _ in range(n):
        p = p - lr * grad(p)
        path.append(p.copy())
    return np.array(path)


def run_momentum(p0, lr, beta, n):
    p = np.array(p0, float)
    v = np.zeros(2)
    path = [p.copy()]
    for _ in range(n):
        v = beta * v - lr * grad(p)
        p = p + v
        path.append(p.copy())
    return np.array(path)


def run_adam(p0, lr, n, b1=0.9, b2=0.999, eps=1e-8):
    """Adam with a 1/sqrt(1 + t/40) learning-rate decay so it settles at the minimum."""
    p = np.array(p0, float)
    m = np.zeros(2)
    s = np.zeros(2)
    path = [p.copy()]
    for t in range(1, n + 1):
        g = grad(p)
        m = b1 * m + (1 - b1) * g
        s = b2 * s + (1 - b2) * g * g
        mh = m / (1 - b1 ** t)
        sh = s / (1 - b2 ** t)
        p = p - lr / np.sqrt(1 + t / 40) * mh / (np.sqrt(sh) + eps)
        path.append(p.copy())
    return np.array(path)


# the three runs drawn in the wallpapers
def default_paths():
    return {
        "gd": run_gd((0.08, 0.14), 0.010, 90),                  # trapped in the local minimum
        "momentum": run_momentum((0.06, 0.80), 0.0040, 0.90, 260),  # overshoots, then comes back
        "adam": run_adam((1.47, 0.89), 0.014, 3000),            # sign-like straight descent
    }
