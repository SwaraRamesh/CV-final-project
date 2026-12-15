"""
evaluation metrics

all errors are given as the 3d Euclidean(L2)distances between predicted and groundtruth positions, in the reference  cams coordinates

Reported nums:
  mean_l2 / median_l2:average and median 3D error (scene units)

  scaled by median

  acc@T:fraction of queries with error< T scene units

  rel_acc@T:fraction with error < T*(dist of the GT point from the camera). Scale free, so it is comparable
  across scenes whose units differ.

  *_visible / *_occluded:the same, split by whether the point is visible in the target frame
"""

import numpy as np

ABS_THRESHOLDS = (0.05, 0.10, 0.20)
REL_THRESHOLDS = (0.05, 0.10, 0.20)


def to_numpy(x):
    if hasattr(x, "detach"): 
        x = x.detach().cpu().numpy()
    return np.asarray(x)


class MetricAccumulator:
    """Collect errs batch by batch, then call summary()at the end"""

    def __init__(self):
        self.err, self.gt_dist, self.vis = [], [], []

    def update(self, xyz_pred, xyz_target, visibility=None):
        pred = to_numpy(xyz_pred).reshape(-1, 3).astype(np.float64)
        gt = to_numpy(xyz_target).reshape(-1, 3).astype(np.float64)
        self.err.append(np.linalg.norm(pred - gt, axis=1))
        self.gt_dist.append(np.linalg.norm(gt, axis =1))

        if visibility is None:
            visibility = np.ones(len(gt))

        self.vis.append(to_numpy(visibility).reshape(-1) > 0.5)

    def summary(self):
        err = np.concatenate(self.err)
        dist = np.concatenate(self.gt_dist)
        vis = np.concatenate(self.vis)
        out = {"num_queries": int(len(err))}
        out.update(_stats(err, dist, ""))

        if vis.any():
            out.update(_stats(err[vis], dist[vis], "_visible"))

        if (~vis).any():
            out.update(_stats(err[~vis], dist[~vis], "_occluded"))
            
        return out


def _stats(err, dist, suffix):
    s = {f"mean_l2{suffix}": float(err.mean()),f"median_l2{suffix}": float(np.median(err))}
    for t in ABS_THRESHOLDS:s[f"acc@{t}{suffix}"] = float((err < t).mean())
    rel = err / np.maximum(dist, 1e-6)
    for t in REL_THRESHOLDS:s[f"rel_acc@{t}{suffix}"]= float((rel < t).mean())
    return s


def compute_metrics(xyz_pred, xyz_target, visibility=None):
    """Oneshot for a single batch."""
    acc = MetricAccumulator()
    acc.update(xyz_pred, xyz_target, visibility)
    return acc.summary()


def format_table(results):
    """results: {method_name: summary_dict} to markdown table string."""
    cols = ["mean_l2", "median_l2"] + [f"acc@{t}" for t in ABS_THRESHOLDS] \
        + [f"rel_acc@{t}" for t in REL_THRESHOLDS] + ["mean_l2_visible", "mean_l2_occluded"]
    lines = ["| method | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for name, r in results.items():
        vals = [f"{r[c]:.3f}" if c in r else "-" for c in cols]
        lines.append(f"| {name} | " + " | ".join(vals) + " |")
    return "\n".join(lines)