"""
evaluation script

Run from the repo root:
  python -m eval.evaluate --split val  # baselines only
  python -m eval.evaluate --split test --frames 2 4 8 # framecount 

to eval the trained model, whoever working on the ML part shud fill in load_model_predict_fn() below
(load checkpoint -> return a function batch -> xyz_pred [B, Q, 3]), then:
  python -m eval.evaluate --split test --checkpoint path/to/model.pt

Results are printed as a markdown table and saved to results/<split>.json.

"""

import argparse
import json
import os

from baselines import get_baselines
from baselines.simple import static_oracle as static_baseline  # noqa: F401 (old name, kept for imports)
from eval.metrics import MetricAccumulator, format_table, to_numpy

# const_depth, static_oracle, linear_oracle, triangulation (see baselines/)
# experiments/run_ablations.py refits the depth prior on the train split
BASELINES = get_baselines()


def load_model_predict_fn(checkpoint, device="cpu"):
    raise NotImplementedError("Member 3: fill in load_model_predict_fn() for your model")


def evaluate(predict_fn, loader, query_filter=None):
    """predict_fn(batch) -> xyz_pred. loader yields dict batches.
    query_filter(batch) -> bool mask [B, Q] to evaluate only some query types."""
    acc = MetricAccumulator()
    for batch in loader:
        pred = to_numpy(predict_fn(batch))
        gt= to_numpy(batch["xyz_target"])
        vis = to_numpy(batch["visibility"])
        if query_filter is not None:
            m =to_numpy(query_filter(batch)).astype(bool)
            pred, gt, vis = pred[m], gt[m], vis[m]
        acc.update(pred, gt, vis)
    return acc.summary()


def same_time(batch):
    return to_numpy(batch["query_src_idx"]) == to_numpy(batch["query_tgt_idx"])


def different_time(batch):
    return ~same_time(batch)


def main():
    from data.pointodyssey_loader import get_pointodyssey_loader

    ap =argparse.ArgumentParser()
    ap.add_argument("--root", default="datasets/pointodyssey/sample")
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--frames", type=int, nargs="+", default=[4])
    ap.add_argument("--num_samples", type=int, default=50)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--checkpoint", default=None)

    args = ap.parse_args()

    methods = dict(BASELINES)
    if args.checkpoint:
        methods["model"] = load_model_predict_fn(args.checkpoint)

    results = {}
    for n in args.frames:
        loader = get_pointodyssey_loader(args.root, split=args.split, batch_size=4,num_frames=n, stride=args.stride,
        num_samples=args.num_samples)
        for name, fn in methods.items():
            tag = f"{name} (N={n})"
            results[tag] = evaluate(fn, loader)
            results[tag + " same-time"] = evaluate(fn, loader, same_time)
            results[tag + " diff-time"] = evaluate(fn, loader, different_time)

    print(format_table(results))
    os.makedirs("results", exist_ok=True)
    out = f"results/{args.split}.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print("saved", out)


if __name__ == "__main__":
    main()