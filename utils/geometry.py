"""Small numpy geometry helpers shared by baselines/ and viz/ (conventions: docs/INTERFACE.md)."""

import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def to_np(x):
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def batch_to_np(batch):
    """Dict of tensors/arrays -> dict of numpy arrays."""
    return {k: to_np(v) for k, v in batch.items()}


def unbatch(batch, b=0):
    """Pick sample b out of a batched dict (numpy). Leaves per-sample dicts alone."""
    batch = batch_to_np(batch)
    if batch["images"].ndim == 4:  # already a single sample [N,3,H,W]
        return batch
    return {k: v[b] for k, v in batch.items()}


def add_batch_dim(sample, as_torch=True):
    """Single-sample numpy dict -> batch of 1 (torch tensors if torch is installed)."""
    out = {k: np.asarray(v)[None] for k, v in sample.items()}
    if as_torch:
        try:
            import torch
            out = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in out.items()}
        except ImportError:
            pass
    return out


def denormalize(images):
    """ImageNet-normalized [...,3,H,W] -> RGB [...,H,W,3] floats in [0,1]."""
    x = np.moveaxis(to_np(images), -3, -1) * IMAGENET_STD + IMAGENET_MEAN
    return np.clip(x, 0.0, 1.0)


def apply_transform(T, X):
    """T [...,4,4] applied to points X [...,3] (broadcasts)."""
    return np.einsum("...ij,...j->...i", T[..., :3, :3], X) + T[..., :3, 3]


def invert_pose(T):
    """Inverse of rigid transforms [...,4,4]."""
    R, t = T[..., :3, :3], T[..., :3, 3]
    out = np.zeros_like(T)
    out[..., :3, :3] = np.swapaxes(R, -1, -2)
    out[..., :3, 3] = -np.einsum("...ji,...j->...i", R, t)
    out[..., 3, 3] = 1.0
    return out


def ref_to_frame(xyz, ref_idx, cam_poses, frame=0):
    """Move per-query points from their own reference cameras into one common frame.

    xyz [Q,3] or [Q,N,3], ref_idx [Q], cam_poses [N,4,4] (c2w).
    frame: camera index to express the points in, or None for world coords.
    """
    xyz = to_np(xyz).astype(np.float64)
    cam_poses = to_np(cam_poses).astype(np.float64)
    c2w_ref = cam_poses[to_np(ref_idx)]  # [Q,4,4]
    if xyz.ndim == 3:
        c2w_ref = c2w_ref[:, None]
    world = apply_transform(c2w_ref, xyz)
    if frame is None:
        return world
    return apply_transform(invert_pose(cam_poses[frame]), world)


def unproject(uv, depth, K):
    """Pixels uv [...,2] at camera depth (z) [...] -> camera coords [...,3]. K [...,3,3]."""
    x = (uv[..., 0] - K[..., 0, 2]) / K[..., 0, 0]
    y = (uv[..., 1] - K[..., 1, 2]) / K[..., 1, 1]
    return np.stack([x, y, np.ones_like(x)], -1) * depth[..., None]


def project(X_cam, K):
    """Camera coords [...,3] -> pixels [...,2]."""
    p = np.einsum("...ij,...j->...i", K, X_cam)
    return p[..., :2] / p[..., 2:3]


def source_ray_point(s, depth):
    """For one sample s: point on each query's source ray at source-camera depth [Q],
    returned in the query's reference-camera coords [Q,3]."""
    c2w = s["cam_poses"].astype(np.float64)
    K = s["intrinsics"].astype(np.float64)
    src, ref = s["query_src_idx"], s["query_ref_idx"]
    X_cam = unproject(s["query_uv"].astype(np.float64), np.asarray(depth, np.float64), K[src])
    world = apply_transform(c2w[src], X_cam)
    return apply_transform(invert_pose(c2w[ref]), world)


def source_depth(s, xyz_ref):
    """Depth (z) of per-query points [Q,3] (given in ref cam coords) seen from their source camera."""
    c2w = s["cam_poses"].astype(np.float64)
    src, ref = s["query_src_idx"], s["query_ref_idx"]
    world = apply_transform(c2w[ref], xyz_ref.astype(np.float64))
    return apply_transform(invert_pose(c2w[src]), world)[:, 2]
