"""Turn a loader sample (+ optional predictions) into things to draw: colored points, tracks, cameras."""

import numpy as np

from utils.geometry import denormalize, invert_pose, ref_to_frame, to_np


def query_colors(s):
    """RGB in [0,1] of each query's source pixel. s: single sample (numpy). Returns [Q,3]."""
    imgs = denormalize(s["images"])  # [N,H,W,3]
    N, H, W, _ = imgs.shape
    uv = to_np(s["query_uv"])
    u = np.clip(np.floor(uv[:, 0]).astype(int), 0, W - 1)
    v = np.clip(np.floor(uv[:, 1]).astype(int), 0, H - 1)
    return imgs[to_np(s["query_src_idx"]), v, u]


def points_in_frame(s, xyz=None, frame=0):
    """Per-query points (default: GT xyz_target) moved into camera `frame` coords. [Q,3]."""
    xyz = s["xyz_target"] if xyz is None else xyz
    return ref_to_frame(xyz, s["query_ref_idx"], s["cam_poses"], frame)


def camera_wireframes(s, frame=0, scale=0.3):
    """Frustum line segments for every input camera, in camera `frame` coords.
    Returns a list (one per camera) of [k,2,3] segment arrays."""
    c2w = to_np(s["cam_poses"]).astype(np.float64)
    K = to_np(s["intrinsics"]).astype(np.float64)
    H, W = s["images"].shape[-2:]
    to_frame = invert_pose(c2w[frame])
    out = []
    for n in range(len(c2w)):
        corners = np.array([[0, 0], [W, 0], [W, H], [0, H]], np.float64)
        rays = np.stack([(corners[:, 0] - K[n, 0, 2]) / K[n, 0, 0],
                         (corners[:, 1] - K[n, 1, 2]) / K[n, 1, 1], np.ones(4)], 1) * scale
        pts = np.concatenate([np.zeros((1, 3)), rays])  # apex + 4 corners, camera n coords
        pts = pts @ c2w[n, :3, :3].T + c2w[n, :3, 3]
        pts = pts @ to_frame[:3, :3].T + to_frame[:3, 3]
        segs = [(0, i) for i in range(1, 5)] + [(1, 2), (2, 3), (3, 4), (4, 1)]
        out.append(np.stack([[pts[a], pts[b]] for a, b in segs]))
    return out


def make_track_queries(s, num_tracks=64, seed=0, src_frame=None, ref_frame=None, moving_frac=0.5):
    """Expand a sample into full-track queries for viz.

    Picks `num_tracks` of the sample's queries and asks for every frame time, so the result
    has Q' = num_tracks * N queries (ordered track-major: q' = k*N + n). Needs xyz_track
    (from the loader). Run the model on add_batch_dim(result), then reshape its output
    to [num_tracks, N, 3].

    src_frame / ref_frame: force all tracks to start in / be expressed in one frame (optional).
    moving_frac: fraction of tracks taken from the most-moving points (uses GT, only for picking).
    """
    rng = np.random.default_rng(seed)
    N = len(s["timestamps"])
    cand = np.arange(len(s["query_uv"]))
    if src_frame is not None:
        cand = cand[s["query_src_idx"] == src_frame]
    valid = s.get("track_valid", np.ones(s["xyz_track"].shape[:2]))
    cand = cand[valid[cand].all(1) > 0.5]
    # half the tracks from the points that move the most (otherwise most tracks are static dots)
    motion = np.linalg.norm(np.ptp(s["xyz_track"][cand], axis=1), axis=1)
    n_moving = min(int(moving_frac * num_tracks), int((motion > 1e-3).sum()))
    moving = cand[np.argsort(-motion)[:n_moving]]
    rest = np.setdiff1d(cand, moving)
    pick = np.concatenate([moving, rng.choice(rest, min(num_tracks - n_moving, len(rest)), replace=False)])
    K = len(pick)
    ref = s["query_ref_idx"][pick] if ref_frame is None else np.full(K, ref_frame)

    xyz_track = s["xyz_track"][pick]  # [K,N,3] in each pick's ORIGINAL ref cam
    if ref_frame is not None:  # re-express in the forced ref cam
        xyz_track = ref_to_frame(xyz_track, s["query_ref_idx"][pick], s["cam_poses"], ref_frame)

    rep = lambda a: np.repeat(a, N, axis=0)
    tgt = np.tile(np.arange(N), K)
    out = {k: s[k] for k in ("images", "cam_poses", "intrinsics", "timestamps")}
    out.update(
        query_src_idx=rep(s["query_src_idx"][pick]),
        query_uv=rep(s["query_uv"][pick]),
        query_tgt_idx=tgt,
        query_tgt_time=s["timestamps"][tgt],
        query_ref_idx=rep(ref),
        xyz_target=xyz_track.reshape(K * N, 3).astype(np.float32),
        visibility=s["track_visibility"][pick].reshape(-1).astype(np.float32),
        xyz_source=rep(xyz_track[np.arange(K), s["query_src_idx"][pick]]).astype(np.float32),
        xyz_track=rep(xyz_track).astype(np.float32),
        track_visibility=rep(s["track_visibility"][pick]),
        track_valid=rep(valid[pick]),
    )
    out["query_src_idx"] = out["query_src_idx"].astype(np.int64)
    out["query_tgt_idx"] = out["query_tgt_idx"].astype(np.int64)
    out["query_ref_idx"] = out["query_ref_idx"].astype(np.int64)
    return out, (K, N)


def snapshot_queries(s, tgt_frame=0):
    """Same queries, but all asking for the point at ONE time (frame tgt_frame's timestamp).
    Gives a clean point cloud of the whole scene at that moment (no smearing of moving parts)."""
    out = dict(s)
    Q = len(s["query_uv"])
    out["query_tgt_idx"] = np.full(Q, tgt_frame, np.int64)
    out["query_tgt_time"] = np.full(Q, s["timestamps"][tgt_frame], np.float32)
    out["xyz_target"] = s["xyz_track"][:, tgt_frame]
    out["visibility"] = s["track_visibility"][:, tgt_frame]
    return out


def tracks_in_frame(ts, xyz, shape, frame=0):
    """Track-query sample ts + per-query points [K*N,3] -> tracks [K,N,3] in camera `frame` coords."""
    return points_in_frame(ts, xyz, frame).reshape(*shape, 3)
