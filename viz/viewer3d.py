"""
Interactive 3D viewer (Plotly -> standalone HTML, also works inline in Colab/Jupyter).

  point cloud : each query's 3D point, colored by its source pixel, plus the input cameras
  tracks      : each point's 3D position at every frame time, drawn as a trail
  GT vs pred  : side-by-side scenes with the same axes (pred can also be colored by error)

Everything is drawn in ONE common camera's coords (default: camera 0), since each query's
answer lives in its own reference camera. View is from behind that camera, +y down.

CLI (writes <out>/pointcloud.html and <out>/tracks.html):
  python -m viz.viewer3d --root datasets/pointodyssey/sample --split val                       # GT only
  python -m viz.viewer3d --root datasets/pointodyssey/sample --split val --method triangulation  # GT vs baseline
  python -m viz.viewer3d --root datasets/pointodyssey/sample --checkpoint ckpt.pt # GT vs model
"""

import argparse
import os

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from utils.geometry import add_batch_dim, to_np
from viz.common import (camera_wireframes, make_track_queries, points_in_frame, query_colors,
                        snapshot_queries, tracks_in_frame)

# sequential single-hue ramp (blue, light -> dark) for error magnitude
ERROR_SCALE = [[0.0, "#cce3fd"], [0.25, "#84b9f3"], [0.5, "#338ced"], [0.75, "#1b64be"], [1.0, "#0e3d7e"]]
CAM_COLOR, CAM_MAIN_COLOR = "#9c9c9c", "#191919"


def _rgb_strings(rgb):
    c = (np.clip(rgb, 0, 1) * 255).astype(int)
    return [f"rgb({r},{g},{b})" for r, g, b in c]


def _scene_layout(lo, hi):
    pad = 0.05 * (hi - lo).max()
    lo, hi = lo - pad, hi + pad
    ext = hi - lo
    return dict(
        xaxis=dict(range=[lo[0], hi[0]], title="x"),
        yaxis=dict(range=[lo[1], hi[1]], title="y (down)"),
        zaxis=dict(range=[lo[2], hi[2]], title="z (forward)"),
        aspectmode="manual", aspectratio=dict(x=ext[0] / ext.max(), y=ext[1] / ext.max(), z=ext[2] / ext.max()),
        camera=dict(up=dict(x=0, y=-1, z=0), eye=dict(x=-0.3, y=-0.9, z=-1.6)),
    )


def _bounds(s, frame, *arrays, q=(1, 99)):
    """Robust bounds (percentiles) so a few far-off predictions don't squash the view,
    widened to include every camera center."""
    pts = np.concatenate([a.reshape(-1, 3) for a in arrays if a is not None])
    pts = pts[np.isfinite(pts).all(1)]
    lo, hi = np.percentile(pts, q[0], axis=0), np.percentile(pts, q[1], axis=0)
    cams = np.stack([segs[0, 0] for segs in camera_wireframes(s, frame, 0.0)])
    return np.minimum(lo, cams.min(0)), np.maximum(hi, cams.max(0))


def _camera_traces(s, frame, scale):
    traces = []
    for n, segs in enumerate(camera_wireframes(s, frame, scale)):
        xyz = np.concatenate([np.concatenate([seg, np.full((1, 3), np.nan)]) for seg in segs])
        main = n == frame
        traces.append(go.Scatter3d(
            x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], mode="lines", showlegend=False, hoverinfo="skip",
            line=dict(color=CAM_MAIN_COLOR if main else CAM_COLOR, width=4 if main else 2)))
        traces.append(go.Scatter3d(
            x=[segs[0, 0, 0]], y=[segs[0, 0, 1]], z=[segs[0, 0, 2]], mode="text", text=[f"cam {n}"],
            textfont=dict(color=CAM_MAIN_COLOR if main else CAM_COLOR, size=11),
            showlegend=False, hoverinfo="skip"))
    return traces


def _hover(s, err=None):
    lines = []
    for q in range(len(s["query_uv"])):
        t = (f"q{q} src {s['query_src_idx'][q]} tgt {s['query_tgt_idx'][q]} ref {s['query_ref_idx'][q]}"
             f"<br>uv ({s['query_uv'][q][0]:.0f}, {s['query_uv'][q][1]:.0f})"
             f" {'visible' if s['visibility'][q] > 0.5 else 'occluded'} at target")
        if err is not None:
            t += f"<br>error {err[q]:.3f}"
        lines.append(t)
    return lines


def point_cloud_figure(s, pred=None, frame=0, color_by="rgb", point_size=3, cam_scale=None,
                       title="ARROW point cloud"):
    """s: single sample (numpy dict). pred: [Q,3] predictions in ref-cam coords (optional).
    color_by: 'rgb' (source pixel color) or 'error' (pred colored by L2 error)."""
    gt = points_in_frame(s, None, frame)
    rgb = _rgb_strings(query_colors(s))
    pr = None if pred is None else points_in_frame(s, to_np(pred), frame)
    err = None if pred is None else np.linalg.norm(to_np(pred) - s["xyz_target"], axis=1)
    lo, hi = _bounds(s, frame, gt, pr)
    cam_scale = cam_scale or 0.08 * float((hi - lo).max())

    cols = 1 if pred is None else 2
    fig = make_subplots(rows=1, cols=cols, specs=[[{"type": "scene"}] * cols], horizontal_spacing=0.02,
                        subplot_titles=["Ground truth"] if pred is None else ["Ground truth", "Prediction"])
    fig.add_trace(go.Scatter3d(x=gt[:, 0], y=gt[:, 1], z=gt[:, 2], mode="markers", name="GT",
                               marker=dict(size=point_size, color=rgb), text=_hover(s, err),
                               hoverinfo="text"), 1, 1)
    for tr in _camera_traces(s, frame, cam_scale):
        fig.add_trace(tr, 1, 1)
    if pred is not None:
        if color_by == "error":
            hi_err = float(np.percentile(err, 95)) or 1.0
            marker = dict(size=point_size, color=err, colorscale=ERROR_SCALE, cmin=0, cmax=hi_err,
                          colorbar=dict(title="L2 error", len=0.6))
        else:
            marker = dict(size=point_size, color=rgb)
        fig.add_trace(go.Scatter3d(x=pr[:, 0], y=pr[:, 1], z=pr[:, 2], mode="markers", name="pred",
                                   marker=marker, text=_hover(s, err), hoverinfo="text"), 1, 2)
        for tr in _camera_traces(s, frame, cam_scale):
            fig.add_trace(tr, 1, 2)
    layout = _scene_layout(lo, hi)
    fig.update_layout(title=title, showlegend=False, height=650, margin=dict(l=0, r=0, t=60, b=0),
                      scene=layout, **({"scene2": layout} if pred is not None else {}))
    return fig


def tracks_figure(ts, shape, pred=None, frame=0, title="ARROW 3D tracks", show_points=True):
    """ts, shape = make_track_queries(sample). pred: [K*N,3] predictions for ts (optional).
    Each track is a line through the point's position at frames 0..N-1, in its source color;
    the dot marks the last frame."""
    K, N = shape
    gt = tracks_in_frame(ts, ts["xyz_target"], shape, frame)
    pr = None if pred is None else tracks_in_frame(ts, to_np(pred), shape, frame)
    rgb = _rgb_strings(query_colors(ts)[::N])
    vis = ts["visibility"].reshape(K, N)
    lo, hi = _bounds(ts, frame, gt, pr)
    cam_scale = 0.08 * float((hi - lo).max())

    cols = 1 if pred is None else 2
    fig = make_subplots(rows=1, cols=cols, specs=[[{"type": "scene"}] * cols], horizontal_spacing=0.02,
                        subplot_titles=["Ground-truth tracks"] if pred is None
                        else ["Ground-truth tracks", "Predicted tracks"])
    for c, tracks in enumerate([gt] if pred is None else [gt, pr], start=1):
        for k in range(K):
            hov = [f"track {k} frame {n} ({'visible' if vis[k, n] > 0.5 else 'occluded'})"
                   + ("" if pred is None else f"<br>error {np.linalg.norm(pr[k, n] - gt[k, n]):.3f}")
                   for n in range(N)]
            fig.add_trace(go.Scatter3d(
                x=tracks[k, :, 0], y=tracks[k, :, 1], z=tracks[k, :, 2],
                mode="lines+markers" if show_points else "lines", showlegend=False,
                line=dict(color=rgb[k], width=4),
                marker=dict(size=[2] * (N - 1) + [5], color=rgb[k]),
                text=hov, hoverinfo="text"), 1, c)
        for tr in _camera_traces(ts, frame, cam_scale):
            fig.add_trace(tr, 1, c)
    layout = _scene_layout(lo, hi)
    fig.update_layout(title=title, height=650, margin=dict(l=0, r=0, t=60, b=0),
                      scene=layout, **({"scene2": layout} if pred is not None else {}))
    return fig


def predict_single(predict_fn, s):
    """Run a batch predict_fn on one numpy sample -> [Q,3] numpy."""
    return to_np(predict_fn(add_batch_dim(s)))[0]


def get_predict_fn(method=None, checkpoint=None, depth_prior=None):
    if checkpoint:
        from eval.evaluate import load_model_predict_fn
        return load_model_predict_fn(checkpoint)
    if method:
        from baselines import get_baselines
        from baselines.simple import DEFAULT_DEPTH
        return get_baselines(depth_prior or DEFAULT_DEPTH)[method]
    return None


def main():
    from data.pointodyssey_loader import PointOdysseyClips

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="datasets/pointodyssey/sample")
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--idx", type=int, default=0, help="which clip of the split")
    ap.add_argument("--frames", type=int, default=4)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--queries", type=int, default=2000, help="points in the point cloud")
    ap.add_argument("--tracks", type=int, default=60)
    ap.add_argument("--tgt_frame", type=int, default=0,
                    help="point cloud shows every point at this frame's time; -1 = loader's random target times")
    ap.add_argument("--view_frame", type=int, default=0, help="camera whose coords everything is drawn in")
    ap.add_argument("--method", default=None, help="baseline to show as the prediction, e.g. triangulation")
    ap.add_argument("--checkpoint", default=None, help="model checkpoint (uses eval.evaluate.load_model_predict_fn)")
    ap.add_argument("--depth_prior", type=float, default=None)
    ap.add_argument("--color_by", default="rgb", choices=["rgb", "error"])
    ap.add_argument("--embed_js", action="store_true", help="embed plotly.js (works offline, +3.5 MB per file)")
    ap.add_argument("--out", default="results/viz")
    args = ap.parse_args()

    core = PointOdysseyClips(args.root, split=args.split, num_frames=args.frames, stride=args.stride,
                             num_queries=args.queries, num_samples=args.idx + 1)
    s = core.get_sample(args.idx)
    if args.tgt_frame >= 0:
        s = snapshot_queries(s, args.tgt_frame)
    fn = get_predict_fn(args.method, args.checkpoint, args.depth_prior)
    name = "model" if args.checkpoint else args.method
    pred = None if fn is None else predict_single(fn, s)

    os.makedirs(args.out, exist_ok=True)
    js = True if args.embed_js else "cdn"
    t = f"{os.path.basename(args.root.rstrip('/'))} {args.split} clip {args.idx}" + (f" | pred: {name}" if name else "")
    fig = point_cloud_figure(s, pred, args.view_frame, args.color_by, title=f"Point cloud | {t}")
    fig.write_html(os.path.join(args.out, "pointcloud.html"), include_plotlyjs=js)

    ts, shape = make_track_queries(s, args.tracks)
    tpred = None if fn is None else predict_single(fn, ts)
    fig = tracks_figure(ts, shape, tpred, args.view_frame, title=f"Tracks | {t}")
    fig.write_html(os.path.join(args.out, "tracks.html"), include_plotlyjs=js)
    if pred is not None:
        print(f"{name}: mean L2 {np.linalg.norm(pred - s['xyz_target'], axis=1).mean():.3f} on the point cloud, "
              f"{np.linalg.norm(tpred - ts['xyz_target'], axis=1).mean():.3f} on the tracks")
    print("wrote", os.path.join(args.out, "pointcloud.html"), "and", os.path.join(args.out, "tracks.html"))


if __name__ == "__main__":
    main()
