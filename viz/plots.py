"""
Results JSON (from experiments/run_ablations.py) -> report figures (PNG + SVG).

  ablation_frames.png      mean L2 and rel_acc@0.1 vs number of input frames (same time span)
  ablation_viewpoints.png  same vs frame stride (camera baseline / time gap)
  query_types.png          rel_acc@0.1 per query type at N=4, stride=5

The table view of every chart is in results/ablations_<split>.md.

  python -m viz.plots results/ablations_test.json --out results/figures
"""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Fixed method -> color (validated categorical palette; color follows the method, never its rank).
METHOD_COLORS = {
    "model": "#257de0",          # blue
    "triangulation": "#f47230",  # orange
    "const_depth": "#00b894",    # aqua
    "static_oracle": "#f2a600",  # yellow
    "linear_oracle": "#ee7fac",  # magenta
}
SPARE_COLORS = ["#008a17", "#6a4ce2", "#ec4647"]  # next slots, for extra methods (e.g. model variants)
METHOD_ORDER = ["model", "triangulation", "const_depth", "static_oracle", "linear_oracle"]
LABELS = {"model": "ARROW (ours)", "triangulation": "LK + triangulation", "const_depth": "constant depth",
          "static_oracle": "static (oracle)", "linear_oracle": "linear motion (oracle)"}
QT_LABELS = {"all": "all", "same_time": "same time", "diff_time": "different time", "visible": "visible",
             "occluded": "occluded", "ref_is_src": "ref = source cam", "ref_not_src": "ref ≠ source cam"}
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
METRICS = [("mean_l2", "mean 3D error (lower is better)"), ("rel_acc@0.1", "rel. accuracy @10% (higher is better)")]


def color_of(method, methods):
    if method in METHOD_COLORS:
        return METHOD_COLORS[method]
    extra = [m for m in methods if m not in METHOD_COLORS]
    return SPARE_COLORS[extra.index(method) % len(SPARE_COLORS)]


def _order(methods):
    return sorted(methods, key=lambda m: (METHOD_ORDER.index(m) if m in METHOD_ORDER else 99, m))


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def ablation_figure(records, experiment, knob, xlabel, path):
    rows = [r for r in records if r["experiment"] == experiment and r["query_type"] == "all"]
    if not rows:
        return None
    methods = _order({r["method"] for r in rows})
    xs = sorted({r[knob] for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), facecolor="white")
    for ax, (metric, title) in zip(axes, METRICS):
        ends = []
        for m in methods:
            pts = sorted((r[knob], r[metric]) for r in rows if r["method"] == m)
            x, y = zip(*pts)
            oracle = m.endswith("_oracle")
            ax.plot(x, y, color=color_of(m, methods), lw=2, ls=(0, (4, 2)) if oracle else "-",
                    marker="o", ms=7, mec="white", mew=2, label=LABELS.get(m, m))
            ends.append([x[-1], y[-1], LABELS.get(m, m)])
        ax.set_xticks(xs)
        ax.set_xlabel(xlabel, color=INK_2)
        ax.set_title(title, color=INK, fontsize=11, loc="left")
        ax.set_xlim(xs[0] - 0.05 * (xs[-1] - xs[0]), xs[-1] + 0.45 * (xs[-1] - xs[0]))
        if metric.startswith("rel_acc"):
            ax.set_ylim(0, 1.02)
        else:
            ax.set_ylim(bottom=0)
        _style(ax)
        # direct labels at line ends (text ink, not series color), pushed apart if they overlap
        lo, hi = ax.get_ylim()
        gap = 0.06 * (hi - lo)
        ends.sort(key=lambda e: e[1])
        ys = [e[1] for e in ends]
        for i in range(1, len(ys)):
            ys[i] = max(ys[i], ys[i - 1] + gap)
        shift = max(0.0, ys[-1] - hi) if ys else 0.0  # keep the top label inside the axes
        dx = 0.04 * (xs[-1] - xs[0])
        for (x, _, label), ly in zip(ends, ys):
            ax.text(x + dx, ly - shift, label, va="center", fontsize=8.5, color=INK, clip_on=False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(methods), frameon=False, fontsize=9,
               labelcolor=INK, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    _save(fig, path)
    return path


def query_type_figure(records, path, metric="rel_acc@0.1"):
    rows = [r for r in records if r["experiment"] == "query_types"]
    if not rows:
        return None
    methods = _order({r["method"] for r in rows})
    qts = [q for q in QT_LABELS if any(r["query_type"] == q for r in rows)]
    val = {(r["method"], r["query_type"]): r[metric] for r in rows}
    fig, ax = plt.subplots(figsize=(11, 4.2), facecolor="white")
    group_w = 0.8
    w = group_w / len(methods)
    x = np.arange(len(qts))
    for i, m in enumerate(methods):
        y = [val.get((m, q), np.nan) for q in qts]
        ax.bar(x - group_w / 2 + (i + 0.5) * w, y, width=w * 0.86,  # gap between adjacent bars
               color=color_of(m, methods), label=LABELS.get(m, m),
               hatch="//" if m.endswith("_oracle") else None, edgecolor="white", lw=0)
    ax.set_xticks(x, [QT_LABELS[q] for q in qts])
    ax.set_ylim(0, 1)
    ax.set_title(f"{metric.replace('rel_acc@', 'relative accuracy @ ')} by query type "
                 f"(higher is better; hatched = oracle)", color=INK, fontsize=11, loc="left")
    _style(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=len(methods), frameon=False, fontsize=9)
    fig.tight_layout()
    _save(fig, path)
    return path


def _save(fig, path):
    fig.savefig(path, dpi=200, bbox_inches="tight")
    fig.savefig(os.path.splitext(path)[0] + ".svg", bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", help="results/ablations_<split>.json")
    ap.add_argument("--out", default="results/figures")
    args = ap.parse_args()
    with open(args.results) as f:
        records = json.load(f)
    os.makedirs(args.out, exist_ok=True)
    spans = {(r["num_frames"] - 1) * r["stride"] for r in records if r["experiment"] == "frames"}
    span_note = f" (same {spans.pop()}-frame stretch of video)" if len(spans) == 1 else ""
    ablation_figure(records, "frames", "num_frames", "number of input frames N" + span_note,
                    os.path.join(args.out, "ablation_frames.png"))
    ablation_figure(records, "viewpoints", "stride", "frame stride (camera baseline / time gap)",
                    os.path.join(args.out, "ablation_viewpoints.png"))
    query_type_figure(records, os.path.join(args.out, "query_types.png"))


if __name__ == "__main__":
    main()
