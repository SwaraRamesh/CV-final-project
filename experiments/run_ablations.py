"""
Experiment / ablation runner (Member 4, with Member 1's loader + metrics).

Experiments (each config = one pass over the split; every method sees the same queries):
  frames      N in {2, 4, 8} frames over the SAME 21-frame stretch (stride 21 / 7 / 3)
                                                    -> do more views of the same moment help?
  viewpoints  stride in {2, 5, 10} at N = 4         -> wider camera baseline + longer time gaps
Query types (sliced from the same predictions, no extra passes):
  all, same_time (tgt == src), diff_time, visible / occluded (at target time),
  ref_is_src (answer in the source camera) / ref_not_src (answer in another camera)
Methods: const_depth, triangulation, static_oracle, linear_oracle (+ model with --checkpoint).

  python -m experiments.run_ablations --root datasets/pointodyssey/sample --split test
  python -m experiments.run_ablations --root datasets/pointodyssey/sample --split val --num_samples 16   # quick check
  python -m viz.plots results/ablations_test.json                                       # figures + tables

Writes results/ablations_<split>.json (list of records, see docs/INTERFACE.md) and
results/ablations_<split>.md (markdown tables).
"""

import argparse
import json
import os
import time

import numpy as np

from baselines import ORACLES, fit_depth_prior, get_baselines
from eval.metrics import MetricAccumulator
from utils.geometry import to_np

# frames: the clip always covers FRAMES_SPAN video frames, and N only sets how many of them we
# look at, so "more views" is not mixed up with "a longer stretch of video". Same span -> the
# loader picks the same start frame for every N, so clip k is the same window at N = 2, 4, 8.
# The span has to divide by N - 1 and fit inside the split (val/test are 10% of each video).
FRAMES_SPAN = 21
EXPERIMENTS = {
    "frames": [dict(num_frames=n, stride=FRAMES_SPAN // (n - 1)) for n in (2, 4, 8)],  # strides 21, 7, 3
    "viewpoints": [dict(num_frames=4, stride=s) for s in (2, 5, 10)],
}
assert all(FRAMES_SPAN % (c["num_frames"] - 1) == 0 for c in EXPERIMENTS["frames"]), "span must divide by N-1"
DEFAULT_CONFIG = dict(num_frames=4, stride=5)

QUERY_TYPES = {
    "all": lambda d: np.ones_like(d["src"], bool),
    "same_time": lambda d: d["src"] == d["tgt"],
    "diff_time": lambda d: d["src"] != d["tgt"],
    "visible": lambda d: d["vis"] > 0.5,
    "occluded": lambda d: d["vis"] <= 0.5,
    "ref_is_src": lambda d: d["ref"] == d["src"],
    "ref_not_src": lambda d: d["ref"] != d["src"],
}


def run_config(methods, loader):
    """One pass: predictions of every method + query metadata, flattened over the split."""
    keep = {"pred": {m: [] for m in methods}, "gt": [], "vis": [], "src": [], "tgt": [], "ref": []}
    failed = {}
    for batch in loader:
        for name, fn in methods.items():
            if name in failed:
                continue
            try:
                keep["pred"][name].append(to_np(fn(batch)).reshape(-1, 3))
            except Exception as e:  # e.g. a model that doesn't support this N
                failed[name] = f"{type(e).__name__}: {e}"
                print(f"  ! {name} failed, skipping it for this config: {failed[name]}")
        keep["gt"].append(to_np(batch["xyz_target"]).reshape(-1, 3))
        keep["vis"].append(to_np(batch["visibility"]).reshape(-1))
        for k, key in (("src", "query_src_idx"), ("tgt", "query_tgt_idx"), ("ref", "query_ref_idx")):
            keep[k].append(to_np(batch[key]).reshape(-1))
    d = {k: np.concatenate(v) for k, v in keep.items() if k != "pred"}
    d["pred"] = {m: np.concatenate(v) for m, v in keep["pred"].items() if m not in failed and v}
    return d


def summarize(d):
    """-> {method: {query_type: metrics}}"""
    out = {}
    for name, pred in d["pred"].items():
        out[name] = {}
        for qt, fn in QUERY_TYPES.items():
            m = fn(d)
            if m.sum() == 0:
                continue
            acc = MetricAccumulator()
            acc.update(pred[m], d["gt"][m], d["vis"][m])
            out[name][qt] = acc.summary()
    return out


def markdown_tables(records, split):
    cols = ["mean_l2", "median_l2", "rel_acc@0.05", "rel_acc@0.1", "rel_acc@0.2"]
    lines = [f"# ARROW results ({split} split)", "",
             "Methods ending in `_oracle` read ground-truth 3D and are reference points, not competitors.", ""]
    for exp, configs in EXPERIMENTS.items():
        knob = "num_frames" if exp == "frames" else "stride"
        note = f", same {FRAMES_SPAN}-frame span" if exp == "frames" else ""
        lines += [f"## Experiment: {exp} (varying `{knob}`{note}, all queries)", "",
                  "| method | num_frames | stride | " + " | ".join(cols) + " | queries |",
                  "|---" * (len(cols) + 4) + "|"]
        rows = [r for r in records if r["experiment"] == exp and r["query_type"] == "all"]
        for r in sorted(rows, key=lambda r: (r["method"], r[knob])):
            lines.append(f"| {r['method']} | {r['num_frames']} | {r['stride']} | "
                         + " | ".join(f"{r[c]:.3f}" for c in cols) + f" | {r['num_queries']} |")
        lines.append("")
    qts = list(QUERY_TYPES)
    for metric in ("mean_l2", "rel_acc@0.1"):
        lines += [f"## Query types at N={DEFAULT_CONFIG['num_frames']}, stride={DEFAULT_CONFIG['stride']}: {metric}", "",
                  "| method | " + " | ".join(qts) + " |", "|---" * (len(qts) + 1) + "|"]
        rows = [r for r in records if r["experiment"] == "query_types"]
        for m in sorted({r["method"] for r in rows}):
            vals = {r["query_type"]: r[metric] for r in rows if r["method"] == m}
            lines.append(f"| {m} | " + " | ".join(f"{vals[q]:.3f}" if q in vals else "-" for q in qts) + " |")
        lines.append("")
    return "\n".join(lines)


def main():
    from data.pointodyssey_loader import get_pointodyssey_loader

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="datasets/pointodyssey/sample")
    ap.add_argument("--split", default="test", choices=["val", "test", "train"])
    ap.add_argument("--experiments", nargs="+", default=list(EXPERIMENTS), choices=list(EXPERIMENTS))
    ap.add_argument("--methods", nargs="+", default=None, help="subset of methods (default: all)")
    ap.add_argument("--checkpoint", default=None, help="model checkpoint -> adds method 'model'")
    ap.add_argument("--num_samples", type=int, default=100, help="clips per config")
    ap.add_argument("--num_queries", type=int, default=256)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--depth_prior", type=float, default=None, help="skip fitting it on the train split")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    loader_kw = dict(num_queries=args.num_queries, batch_size=args.batch_size)
    prior = args.depth_prior
    if prior is None:
        prior = fit_depth_prior(get_pointodyssey_loader(args.root, "train", num_samples=40, **loader_kw,
                                                        **DEFAULT_CONFIG))
        print(f"depth prior (median train depth): {prior:.3f}")
    methods = get_baselines(prior)
    if args.checkpoint:
        from eval.evaluate import load_model_predict_fn
        methods["model"] = load_model_predict_fn(args.checkpoint)
    if args.methods:
        methods = {k: v for k, v in methods.items() if k in args.methods}

    # unique configs across experiments, so the shared default config runs once
    todo = {(exp, i): cfg for exp in args.experiments for i, cfg in enumerate(EXPERIMENTS[exp])}
    cache, records = {}, []
    for (exp, _), cfg in todo.items():
        key = (cfg["num_frames"], cfg["stride"])
        if key not in cache:
            t0 = time.time()
            try:
                loader = get_pointodyssey_loader(args.root, args.split, num_samples=args.num_samples,
                                                 **loader_kw, **cfg)
            except ValueError as e:
                print(f"skip N={key[0]} stride={key[1]}: {e}")
                cache[key] = None
                continue
            cache[key] = summarize(run_config(methods, loader))
            print(f"N={key[0]} stride={key[1]}: done in {time.time() - t0:.0f}s")
        if cache[key] is None:
            continue
        for name, per_qt in cache[key].items():
            r = per_qt["all"]
            records.append(dict(experiment=exp, method=name, oracle=name in ORACLES, split=args.split,
                                query_type="all", **cfg, **r))
    # query-type breakdown at the default config
    key = (DEFAULT_CONFIG["num_frames"], DEFAULT_CONFIG["stride"])
    if cache.get(key) is None and key not in cache:
        loader = get_pointodyssey_loader(args.root, args.split, num_samples=args.num_samples,
                                         **loader_kw, **DEFAULT_CONFIG)
        cache[key] = summarize(run_config(methods, loader))
    if cache.get(key):
        for name, per_qt in cache[key].items():
            for qt, r in per_qt.items():
                records.append(dict(experiment="query_types", method=name, oracle=name in ORACLES,
                                    split=args.split, query_type=qt, **DEFAULT_CONFIG, **r))

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"ablations_{args.split}.json")
    with open(path, "w") as f:
        json.dump(records, f, indent=1)
    md = markdown_tables(records, args.split)
    with open(path.replace(".json", ".md"), "w") as f:
        f.write(md)
    print(md)
    print("saved", path, "and", path.replace(".json", ".md"))


if __name__ == "__main__":
    main()
