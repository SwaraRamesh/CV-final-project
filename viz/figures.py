"""
Static figures for the report and demo (matplotlib -> PNG / GIF). No browser needed.

  qualitative_figure : source image with query points | GT 3D | predicted 3D
  rotating_gif       : GT vs prediction (point cloud or tracks), orbiting camera, for slides

CLI (writes into <out>/):
  python -m viz.figures --root datasets/pointodyssey/sample --split test --method triangulation
  python -m viz.figures --root datasets/pointodyssey/sample --split test --checkpoint ckpt.pt
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from PIL import Image  # noqa: E402

from utils.geometry import denormalize, to_np  # noqa: E402
from viz.common import (make_track_queries, points_in_frame, query_colors, snapshot_queries,  # noqa: E402
                        tracks_in_frame)

# sequential single-hue ramp (light -> dark blue) for error magnitude
ERROR_CMAP = LinearSegmentedColormap.from_list(
    "err", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"


def _style_3d(ax, lo, hi, title):
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(hi - lo)
    ax.set_xlabel("x", color=INK_2); ax.set_ylabel("depth z", color=INK_2); ax.set_zlabel("up (-y)", color=INK_2)
    ax.tick_params(colors=INK_2, labelsize=7)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.pane.set_facecolor("white"); a.pane.set_edgecolor(GRID); a._axinfo["grid"]["color"] = GRID
    ax.set_title(title, color=INK, fontsize=11)


def _plot_coords(X):
    """OpenCV camera coords -> plot coords (x right, depth into the screen, up = -y)."""
    return np.stack([X[..., 0], X[..., 2], -X[..., 1]], -1)


def _limits(*arrays):
    pts = np.concatenate([a.reshape(-1, 3) for a in arrays if a is not None])
    pts = pts[np.isfinite(pts).all(1)]
    lo, hi = np.percentile(pts, 1, 0), np.percentile(pts, 99, 0)
    pad = 0.05 * (hi - lo).max()
    return lo - pad, hi + pad


def qualitative_figure(s, pred, path=None, frame=0, title=None, elev=20, azim=-70):
    """One clip: (a) source frame with that frame's queries colored by 3D error,
    (b) GT point cloud, (c) predicted point cloud (same view and limits)."""
    gt = _plot_coords(points_in_frame(s, None, frame))
    pr = _plot_coords(points_in_frame(s, to_np(pred), frame))
    rgb = query_colors(s)
    err = np.linalg.norm(to_np(pred) - s["xyz_target"], axis=1)
    lo, hi = _limits(gt, pr)

    fig = plt.figure(figsize=(15, 5), facecolor="white")
    ax = fig.add_subplot(1, 3, 1)
    m = s["query_src_idx"] == frame
    ax.imshow(denormalize(s["images"][frame]))
    sc = ax.scatter(*s["query_uv"][m].T, c=err[m], cmap=ERROR_CMAP, vmin=0,
                    vmax=np.percentile(err, 95), s=14, edgecolors="white", linewidths=0.4)
    cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.02)
    cb.set_label("3D error (scene units)", color=INK_2)
    ax.set_title(f"source frame {frame}: queries colored by error", color=INK, fontsize=11)
    ax.axis("off")
    for i, (P, name) in enumerate([(gt, "Ground truth"), (pr, "Prediction")]):
        a3 = fig.add_subplot(1, 3, i + 2, projection="3d")
        a3.scatter(*P.T, c=rgb, s=3, depthshade=False)
        a3.view_init(elev=elev, azim=azim)
        _style_3d(a3, lo, hi, name)
    fig.suptitle(title or f"mean 3D error {err.mean():.3f}", color=INK, y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    if path:
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    return fig


def rotating_gif(panels, path, colors, tracks=False, n_frames=36, sweep=60, elev=20, fps=8, size=(10, 5)):
    """panels: list of (title, points) with points [P,3] (point cloud) or [K,N,3] (tracks, tracks=True),
    all in one camera's OpenCV coords. colors: [P,3] or [K,3] RGB in [0,1].
    The camera swings +-sweep/2 degrees around the scene."""
    P = [_plot_coords(p) for _, p in panels]
    lo, hi = _limits(*P)
    frames = []
    for i in range(n_frames):
        azim = -90 + 0.5 * sweep * np.sin(2 * np.pi * i / n_frames)
        fig = plt.figure(figsize=size, facecolor="white")
        for j, ((title, _), pts) in enumerate(zip(panels, P)):
            ax = fig.add_subplot(1, len(P), j + 1, projection="3d")
            if tracks:
                for k in range(len(pts)):
                    ax.plot(*pts[k].T, color=colors[k], lw=1.5)
                    ax.scatter(*pts[k, -1], color=colors[k], s=10, depthshade=False)
            else:
                ax.scatter(*pts.T, c=colors, s=3, depthshade=False)
            ax.view_init(elev=elev, azim=azim)
            _style_3d(ax, lo, hi, title)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]))
        plt.close(fig)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0)
    return path


def main():
    from data.pointodyssey_loader import PointOdysseyClips
    from viz.viewer3d import get_predict_fn, predict_single

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="datasets/pointodyssey/sample")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--clips", type=int, nargs="+", default=[0, 1, 2], help="clip indices to draw")
    ap.add_argument("--frames", type=int, default=4)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--queries", type=int, default=1500)
    ap.add_argument("--tracks", type=int, default=50)
    ap.add_argument("--method", default=None, help="baseline name, e.g. triangulation")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--depth_prior", type=float, default=None)
    ap.add_argument("--no_gif", action="store_true")
    ap.add_argument("--out", default="results/figures")
    args = ap.parse_args()
    fn = get_predict_fn(args.method, args.checkpoint, args.depth_prior)
    if fn is None:
        ap.error("give --method or --checkpoint")
    name = "model" if args.checkpoint else args.method

    core = PointOdysseyClips(args.root, split=args.split, num_frames=args.frames, stride=args.stride,
                             num_queries=args.queries, num_samples=max(args.clips) + 1)
    os.makedirs(args.out, exist_ok=True)
    for c in args.clips:
        s = snapshot_queries(core.get_sample(c), 0)
        pred = predict_single(fn, s)
        p = os.path.join(args.out, f"qualitative_{name}_clip{c}.png")
        qualitative_figure(s, pred, p, title=f"{name}, {args.split} clip {c}: "
                           f"mean 3D error {np.linalg.norm(pred - s['xyz_target'], axis=1).mean():.3f}")
        print("wrote", p)
        if args.no_gif:
            continue
        p = os.path.join(args.out, f"pointcloud_{name}_clip{c}.gif")
        rotating_gif([("Ground truth", points_in_frame(s)), (f"Prediction ({name})", points_in_frame(s, pred))],
                     p, query_colors(s))
        print("wrote", p)
        ts, shape = make_track_queries(s, args.tracks)
        tp = predict_single(fn, ts)
        p = os.path.join(args.out, f"tracks_{name}_clip{c}.gif")
        rotating_gif([("Ground-truth tracks", tracks_in_frame(ts, ts["xyz_target"], shape)),
                      (f"Predicted tracks ({name})", tracks_in_frame(ts, tp, shape))],
                     p, query_colors(ts)[::shape[1]], tracks=True)
        print("wrote", p)


if __name__ == "__main__":
    main()
