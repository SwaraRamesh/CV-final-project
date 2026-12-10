"""
Simple baselines. Every baseline should use xyz_pred [B,Q,3] in the reference camera's coords, 
where B is the number of clips, Q is the number of questions per clip (default 256).

Oracle references (these use ground truth, so will be better than our model):
  static_oracle  GroundTruth position at the SOURCE time, assuming the point never moves.
                 Exact for static points, so its error = how much things move.
  linear_oracle  reads the Ground Truth positions at the source frame and its neighbor frame (toward the target),
                 then assumes a constant-velocity to find the location at our target time.

Non-oracle (same inputs as the model):
  const_depth    put every query on its source pixel's ray at one fixed depth (the median
                 training-set depth). this should be the worst one, that knows nearly nothing
"""

import numpy as np

from utils.geometry import batch_to_np, source_depth, source_ray_point, to_np

DEFAULT_DEPTH = 5.0  # only used if no depth prior was fitted on the train split


def static_oracle(batch):
    return to_np(batch["xyz_source"])


def linear_oracle(batch):
    b = batch_to_np(batch)
    track = b["xyz_track"].astype(np.float64)  # [B,Q,N,3]
    B, Q, N, _ = track.shape
    valid = b.get("track_valid", np.ones((B, Q, N)))
    src, tgt, ts = b["query_src_idx"], b["query_tgt_idx"], b["timestamps"]

    # neighbor frame on the side of the target; at the clip ends use the other side
    nb = np.where(tgt >= src, src + 1, src - 1)
    nb = np.where(nb >= N, src - 1, nb)
    nb = np.clip(np.where(nb < 0, src + 1, nb), 0, N - 1)

    bi, qi = np.arange(B)[:, None], np.arange(Q)[None, :]
    x_s, x_n = track[bi, qi, src], track[bi, qi, nb]
    t_s, t_n = ts[bi, src], ts[bi, nb]
    dt = t_n - t_s
    ok = (nb != src) & (valid[bi, qi, nb] > 0.5) & (np.abs(dt) > 1e-8)
    vel = np.where(ok[..., None], (x_n - x_s) / np.where(ok, dt, 1.0)[..., None], 0.0)
    return (x_s + vel * (b["query_tgt_time"] - t_s)[..., None]).astype(np.float32)


def make_const_depth(depth=DEFAULT_DEPTH):
    def const_depth(batch):
        b = batch_to_np(batch)
        out = [source_ray_point({k: v[i] for k, v in b.items()}, np.full(b["query_uv"].shape[1], depth))
               for i in range(len(b["images"]))]
        return np.stack(out).astype(np.float32)
    const_depth.depth = depth
    return const_depth


def fit_depth_prior(loader, max_batches=20):
    """Median source-camera depth of query points on (ideally) the TRAIN split.
    Uses GT, which is fine: it is a dataset statistic, like a learned bias."""
    depths = []
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        b = batch_to_np(batch)
        for j in range(len(b["images"])):
            s = {k: v[j] for k, v in b.items()}
            depths.append(source_depth(s, s["xyz_source"]))
    return float(np.median(np.concatenate(depths)))
