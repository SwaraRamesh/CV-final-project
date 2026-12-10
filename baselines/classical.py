"""
Classical baseline: 2D tracking + multi-view triangulation, assuming the world is static.

This is the "find common features between photos" pipeline from Milestone 2, kept only as a
baseline. ARROW replaces it with one feed-forward network.

For each query (source frame s, pixel uv):
  1. track uv from frame s into every other input frame with pyramidal Lucas-Kanade optical
     flow, keeping only tracks that pass a forward-backward consistency check
  2. triangulate one 3D point from all views that kept the track (linear DLT, known cameras)
  3. reject points behind a camera, with large reprojection error, or with too little parallax
  4. rejected / untrackable queries fall back to the source ray at the dataset depth prior
     (exactly what const_depth predicts)
  5. return the point in the reference camera's coords, the same at every target time

It uses the same inputs as the model (images, cameras, intrinsics, query pixel), so it is a
fair baseline. It should do well on static background and fail on moving objects.
"""

import cv2
import numpy as np

from baselines.simple import DEFAULT_DEPTH
from utils.geometry import (apply_transform, batch_to_np, denormalize, invert_pose,
                            source_ray_point)


def _gray_u8(images):
    rgb = denormalize(images)  # [N,H,W,3]
    return [cv2.cvtColor((im * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY) for im in rgb]


def triangulate_sample(s, depth_prior=DEFAULT_DEPTH, fb_thresh=1.0, max_reproj=3.0,
                       min_angle_deg=1.0, lk_win=21):
    """One sample (numpy dict). Returns xyz_ref [Q,3] and the accepted-triangulation mask [Q]."""
    gray = _gray_u8(s["images"])
    N, (H, W) = len(gray), gray[0].shape
    K = s["intrinsics"].astype(np.float64)
    c2w = s["cam_poses"].astype(np.float64)
    w2c = invert_pose(c2w)
    uv, src, ref = s["query_uv"].astype(np.float64), s["query_src_idx"], s["query_ref_idx"]
    Q = len(uv)

    # 1. LK tracks with forward-backward check
    obs = np.full((Q, N, 2), np.nan)
    obs[np.arange(Q), src] = uv
    lk = dict(winSize=(lk_win, lk_win), maxLevel=3,
              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    for i in np.unique(src):
        qs = np.flatnonzero(src == i)
        p0 = uv[qs].astype(np.float32).reshape(-1, 1, 2)
        for j in range(N):
            if j == i:
                continue
            p1, st1, _ = cv2.calcOpticalFlowPyrLK(gray[i], gray[j], p0, None, **lk)
            p0b, st2, _ = cv2.calcOpticalFlowPyrLK(gray[j], gray[i], p1, None, **lk)
            p1, p0b = p1.reshape(-1, 2), p0b.reshape(-1, 2)
            ok = ((st1.ravel() == 1) & (st2.ravel() == 1)
                  & (np.linalg.norm(p0b - p0.reshape(-1, 2), axis=1) < fb_thresh)
                  & (p1[:, 0] >= 0) & (p1[:, 0] < W) & (p1[:, 1] >= 0) & (p1[:, 1] < H))
            obs[qs[ok], j] = p1[ok]

    # 2. DLT in normalized image coords (better conditioned than raw pixels)
    seen = ~np.isnan(obs[..., 0])  # [Q,N]
    xn = (np.nan_to_num(obs) - K[None, :, :2, 2]) / K[None, :, [0, 1], [0, 1]]  # [Q,N,2]
    P = w2c[:, :3, :]  # [N,3,4]
    r1 = xn[..., 0:1] * P[None, :, 2] - P[None, :, 0]
    r2 = xn[..., 1:2] * P[None, :, 2] - P[None, :, 1]
    A = np.stack([r1, r2], 2) * seen[..., None, None]  # unseen views -> zero rows
    _, _, Vt = np.linalg.svd(A.reshape(Q, 2 * N, 4))
    Xh = Vt[:, -1]
    with np.errstate(divide="ignore", invalid="ignore"):
        X = Xh[:, :3] / Xh[:, 3:4]

    # 3. checks
    Xc = apply_transform(w2c[None], X[:, None])  # [Q,N,3] in each camera
    with np.errstate(divide="ignore", invalid="ignore"):
        proj = np.einsum("nij,qnj->qni", K, Xc)
        proj = proj[..., :2] / proj[..., 2:3]
        reproj = np.where(seen, np.linalg.norm(proj - np.nan_to_num(obs), axis=-1), 0).max(1)
        centers = c2w[:, :3, 3]
        rays = X[:, None] - centers[None]  # [Q,N,3]
        rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
        r_src = rays[np.arange(Q), src]
        cosang = np.einsum("qnk,qk->qn", rays, r_src)
        angle = np.degrees(np.arccos(np.clip(np.where(seen, cosang, 1.0), -1, 1))).max(1)
    in_front = np.where(seen, Xc[..., 2] > 0.05, True).all(1)
    ok = ((seen.sum(1) >= 2) & np.isfinite(X).all(1) & in_front
          & (reproj < max_reproj) & (angle >= min_angle_deg))

    # 4. fallback on the source ray at the dataset depth prior (same as const_depth).
    # (A per-clip median of the accepted points is biased toward near points, since far
    # points have less parallax and get rejected more, so it did worse in testing.)
    xyz_ref = source_ray_point(s, np.full(Q, depth_prior))
    # 5. accepted points -> reference camera coords
    xyz_ref[ok] = apply_transform(w2c[ref[ok]], X[ok])
    return xyz_ref.astype(np.float32), ok


def make_triangulation(depth_prior=DEFAULT_DEPTH, **kwargs):
    def triangulation(batch):
        b = batch_to_np(batch)
        out = [triangulate_sample({k: v[i] for k, v in b.items()}, depth_prior, **kwargs)[0]
               for i in range(len(b["images"]))]
        return np.stack(out)
    return triangulation
