"""Pure numpy anchor geometry (no torch, no cv2). Coordinates are normalized to [0,1]^2 as (x = column, y = row) / 224 (cell centers at (i+0.5)/14 on the DINO grid).
Contents: farthest point sampling on a cloth mask, kNN spring graph, rest lengths, cloth size, convex hull area, random anchors, initial-flat frame rule,
M1 patch weights, mask->anchor for the per-frame variant (M3-remask)."""
from __future__ import annotations

import hashlib

import numpy as np

IMG = 224
GRID = 14


def mask_points(mask):
    """bool (H,W) -> (N,2) float64 normalized pixel centers (x,y)/H. Row-major order (deterministic)."""
    ys, xs = np.nonzero(mask)
    h = mask.shape[0]
    return np.stack([(xs + 0.5) / h, (ys + 0.5) / h], 1).astype(np.float64)


def fps(points, K):
    """Farthest point sampling. Start = the point closest to the centroid (no RNG, deterministic); ties -> lowest index.
    points (N,2) -> (indices (K,)). If N < K the list is padded by cycling through the sampled points (flag via len(unique) < K)."""
    n = len(points)
    if n == 0:
        raise ValueError("empty point set (no cloth pixels)")
    c = points.mean(0)
    first = int(np.argmin(((points - c) ** 2).sum(1)))
    idx = [first]
    d = ((points - points[first]) ** 2).sum(1)
    while len(idx) < min(K, n):
        j = int(np.argmax(d))
        idx.append(j)
        d = np.minimum(d, ((points - points[j]) ** 2).sum(1))
    if len(idx) < K:
        idx = (idx * (K // len(idx) + 1))[:K]
    return np.asarray(idx, np.int64)


def fps_from_mask(mask, K):
    """bool mask (224,224) -> (K,2) normalized anchor coordinates (FPS on cloth pixels)."""
    pts = mask_points(mask)
    return pts[fps(pts, K)]


def knn_edges(p, n):
    """p (K,2) -> int array (K*n,2) of directed edges (i,j): j in the n nearest neighbours of i (self excluded, ties -> lower index)."""
    K = len(p)
    n = min(n, K - 1)
    d = ((p[:, None] - p[None]) ** 2).sum(-1)
    np.fill_diagonal(d, np.inf)
    nb = np.argsort(d, axis=1, kind="stable")[:, :n]
    return np.stack([np.repeat(np.arange(K), n), nb.reshape(-1)], 1).astype(np.int64)


def rest_lengths(p0, edges):
    return np.sqrt(((p0[edges[:, 0]] - p0[edges[:, 1]]) ** 2).sum(-1))


def scalar_rest(p0, n):
    """M3-remask scalar l = mean neighbour distance of the first-frame anchors (design 4-E)."""
    e = knn_edges(p0, n)
    return float(rest_lengths(p0, e).mean())


def cloth_size(area_px, img=IMG):
    """first-frame cloth size sqrt(area)/img (normalized units). Used as the unit of L_coord / L_spring / anchor error."""
    return float(np.sqrt(max(float(area_px), 1.0)) / img)


def hull_area(p):
    """Convex hull area of points (K,2) (monotone chain, shoelace). Normalized units^2."""
    pts = sorted(set(map(tuple, np.round(np.asarray(p, np.float64), 12))))
    if len(pts) < 3:
        return 0.0

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for q in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], q) <= 0:
            lo.pop()
        lo.append(q)
    for q in reversed(pts):
        while len(up) >= 2 and cross(up[-2], up[-1], q) <= 0:
            up.pop()
        up.append(q)
    h = lo[:-1] + up[:-1]
    if len(h) < 3:
        return 0.0
    x = np.array([a[0] for a in h])
    y = np.array([a[1] for a in h])
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def random_anchors(K, key, margin=0.05, base_seed=17000):
    """M2-rand: K points uniform in [margin,1-margin]^2 anywhere in the image (background included). Fixed per episode key (str)."""
    h = int(hashlib.sha256(("%d|%s" % (base_seed, key)).encode()).hexdigest()[:8], 16)
    rng = np.random.RandomState(h)
    return margin + (1 - 2 * margin) * rng.rand(K, 2)


def is_initial_flat(raw_frame, flat_max_raw_frame):
    """Initial flat frame rule (CHANGES.md item 3): raw frame index <= flat_max_raw_frame (config anchor.flat_max_raw_frame = 5 -> macro frames 0 and 1)."""
    return np.asarray(raw_frame) <= flat_max_raw_frame


def first_nonzero_action(actions):
    """actions (T,A) -> index of the first row with any nonzero entry (-1 if none). Used to document why the rule above is ~5 (all episodes: 3)."""
    nz = np.nonzero(np.abs(np.asarray(actions)).sum(1) > 0)[0]
    return int(nz[0]) if len(nz) else -1


def patch_class_fractions(mask, grid=GRID):
    """bool (224,224) -> cloth fraction per 16x16 cell (grid*grid,), row-major (same order as DINO patch tokens)."""
    h = mask.shape[0]
    c = h // grid
    return mask[: c * grid, : c * grid].reshape(grid, c, grid, c).mean((1, 3)).reshape(-1)


def patch_weights(mask, w_cloth, w_boundary, w_bg, grid=GRID):
    """M1 weights per patch (196,): background (cloth fraction 0) -> w_bg, pure cloth (fraction 1) -> w_cloth, mixed cell (0<fraction<1) -> w_boundary.
    Definition is a proposal (CHANGES.md); computed from the TARGET frame mask."""
    f = patch_class_fractions(mask, grid)
    w = np.full(f.shape, float(w_bg))
    w[f >= 1.0 - 1e-9] = w_cloth
    w[(f > 0) & (f < 1.0 - 1e-9)] = w_boundary
    return w


def slice_count(n_actions, n_frames_slice, frameskip):
    """Slices per episode of the branch TrajSlicerDataset: T - nf*frameskip + 1 (T = number of actions)."""
    return max(0, n_actions - n_frames_slice * frameskip + 1)


def steps_per_epoch(n_train_eps, n_actions, nf, frameskip, batch):
    import math
    return int(math.ceil(n_train_eps * slice_count(n_actions, nf, frameskip) / batch))
