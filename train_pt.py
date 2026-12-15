import argparse
import csv
import io
import json

import time


from data import pointodyssey_loader as pointLoad

import math
import os
import numpy as np
import torch
from torch.utils.data import DataLoader



from model.arrow_pt import ArrowPT, compute_loss

APD_THRESHOLDS = (0.1, 0.3, 0.5, 1.0)
pointLoad.SPLITS["all"] = (0.0, 1.0)

# (patch from the Colab notebook) a clip with no valid query points raises RuntimeError:
# try a few other clips instead of crashing the whole run
_original_get_sample = pointLoad.PointOdysseyClips.get_sample


def _safe_get_sample(self, idx):
    for k in range(20):
        try:
            return _original_get_sample(self, idx + k * 1000003)
        except RuntimeError:
            pass
    return _original_get_sample(self, idx)


pointLoad.PointOdysseyClips.get_sample = _safe_get_sample

# (Modal) a network volume reads ~180k small JPGs very slowly, so modal_data.py::pack joins each scene's
# JPGs into rgbs.bin + rgbs_index.npy. frame_path() then hands PIL the same JPG bytes from that file,
# so the decoded pixels are identical. Scenes without a pack still read rgbs/*.jpg as before.
_original_scene_init = pointLoad.PointOdysseyScene.__init__
_original_frame_path = pointLoad.PointOdysseyScene.frame_path


def _packed_scene_init(self, scene_dir):
    index = os.path.join(scene_dir, "rgbs_index.npy")
    self._pack = None
    if os.path.exists(index):
        self._pack_off = np.load(index)
        self._pack = np.memmap(os.path.join(scene_dir, "rgbs.bin"), dtype=np.uint8, mode="r")
    _original_scene_init(self, scene_dir)


def _packed_frame_path(self, t):
    if getattr(self, "_pack", None) is None:
        return _original_frame_path(self, t)
    return io.BytesIO(self._pack[self._pack_off[t]:self._pack_off[t + 1]].tobytes())


pointLoad.PointOdysseyScene.__init__ = _packed_scene_init
pointLoad.PointOdysseyScene.frame_path = _packed_frame_path


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--train_root", default="datasets/pointodyssey/train")
    p.add_argument("--val_root", default="datasets/pointodyssey/val")
    p.add_argument("--test_root", default="datasets/pointodyssey/sample")
    p.add_argument("--test_split", default="test")
    p.add_argument("--frames", type=int, default=4)
    p.add_argument("--stride", type=int, default=5)
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--num_queries", type=int, default=128)
    p.add_argument("--max_points", type=int, default=3000)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--num_samples", type=int, default=4000)
    p.add_argument("--val_samples", type=int, default=200)
    p.add_argument("--test_samples", type=int, default=50)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--backbone_lr", type=float, default=2e-5)
    p.add_argument("--weight_decay", type=float, default=0.05)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--backbone", default="vit_small_patch14_dinov2.lvd142m")
    p.add_argument("--no_pretrained", action="store_true")
    p.add_argument("--freeze_backbone", action="store_true")
    p.add_argument("--no_time", action="store_true")
    p.add_argument("--device", default="auto")
    p.add_argument("--out", default="checkpoints")
    p.add_argument("--name", default="arrow_pt")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--test", action="store_true")
    p.add_argument("--overfit", action="store_true")
    p.add_argument("--overfit_steps", type=int, default=150)
    p.add_argument("--eval_only", default=None)
    p.add_argument("--init", default=None, help="start from this checkpoint's weights (new LR schedule)")
    return p.parse_args()


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def limit_points(max_points):
    original = pointLoad.PointOdysseyScene.__init__
    if getattr(original, "_limited", False):
        return

    def init(self, scene_dir):
        original(self, scene_dir)
        P = self.trajs_3d.shape[1]
        if max_points and P > max_points:
            keep = np.sort(np.random.default_rng(0).choice(P, max_points, replace=False))
            for k in ("trajs_2d", "trajs_3d", "valids", "visibs"):
                setattr(self, k, np.ascontiguousarray(getattr(self, k)[:, keep]))

    init._limited = True
    pointLoad.PointOdysseyScene.__init__ = init


def make_dataset(root, split, num_samples, args, seed_offset=0):
    use_all = split == "all"
    ds = pointLoad.PointOdysseyDataset(root, split="train" if use_all else split, num_frames=args.frames,
                                 stride=args.stride, size=args.size, num_queries=args.num_queries,
                                 num_samples=num_samples, seed=args.seed + seed_offset)
    if use_all:
        ds.core.split = "all"
    return ds


def build_model(args, pretrained=None):
    if pretrained is None:
        pretrained = not args.no_pretrained
    return ArrowPT(backbone=args.backbone, pretrained=pretrained, img_size=args.size,
                   dropout=args.dropout, use_time=not args.no_time)


def to_device(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def autocast(device):
    return torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda")





@torch.no_grad()
def evaluate(model, loader, device, frames, with_static=False):
    model.eval()
    rec = {k: [] for k in ("model", "static", "gt_norm", "vis", "same")}
    for batch in loader:
        batch = to_device(batch, device)
        with autocast(device):
            pred, _ = model(batch)
        pred = pred.float()
        gt = batch["xyz_target"].float()
        s = gt.norm(dim=-1).median(dim=1, keepdim=True).values / pred.norm(dim=-1).median(dim=1, keepdim=True).values.clamp_min(1e-8)
        pred = pred * s.unsqueeze(-1)
        rec["model"].append((pred - gt).norm(dim=-1).flatten().cpu())
        rec["static"].append((batch["xyz_source"].float() - gt).norm(dim=-1).flatten().cpu())
        rec["gt_norm"].append(gt.norm(dim=-1).clamp_min(1e-8).flatten().cpu())
        rec["vis"].append((batch["visibility"] > 0.5).flatten().cpu())
        rec["same"].append((batch["query_tgt_idx"] == batch["query_src_idx"]).flatten().cpu())
    rec = {k: torch.cat(v) for k, v in rec.items()}
    subsets = {"": torch.ones_like(rec["vis"]), " same-time": rec["same"], " diff-time": ~rec["same"],
               " visible": rec["vis"], " occluded": ~rec["vis"]}
    methods = ("static", "model") if with_static else ("model",)
    results = {}
    for m in methods:
        rel = rec[m] / rec["gt_norm"]
        for suffix, sub in subsets.items():
            results[f"{m}_aligned (N={frames}){suffix}" if m == "model" else f"static (N={frames}){suffix}"] = summarize(rec[m], rel, sub)
    return results


def print_table(results):
    cols = ["mean_l2", "median_l2", "acc@0.05", "acc@0.1", "rel_acc@0.1", "rel_acc@0.2", "apd"]
    print("| method | " + " | ".join(cols) + " |")
    print("|---" * (len(cols) + 1) + "|")
    for name, res in results.items():
        if res is not None:
            print(f"| {name} | " + " | ".join(f"{res[c]:.3f}" for c in cols) + " |")


def random_batch(args, device, B=2):
    N, Q, S = args.frames, args.num_queries, args.size



    return {
        "images": torch.randn(B, N, 3, S, S, device=device),
        "timestamps": torch.linspace(0, 1, N, device=device).expand(B, N).contiguous(),
        "query_uv": torch.rand(B, Q, 2, device=device) * (S - 1),
        "query_src_idx": torch.randint(0, N, (B, Q), device=device),
        "query_tgt_idx": torch.randint(0, N, (B, Q), device=device),
        "query_ref_idx": torch.randint(0, N, (B, Q), device=device),

        "xyz_target": torch.randn(B, Q, 3, device=device) + torch.tensor([0.0, 0.0, 3.0], device=device),
        "visibility": (torch.rand(B, Q, device=device) > 0.2).float(),
    }


def run_test(args, device):
    model = build_model(args).to(device)
    n_bb = sum(p.numel() for p in model.backbone_parameters())
    n_all = sum(p.numel() for p in model.parameters())
    print(f"params: backbone {n_bb / 1e6:.1f}M, total {n_all / 1e6:.1f}M")
    batch = random_batch(args, device)
    t0 = time.time()
    with autocast(device):
        xyz, vis = model(batch)
        loss, logs = compute_loss(xyz, vis, batch)
    loss.backward()
    print(f"xyz {tuple(xyz.shape)}  vis {tuple(vis.shape)}  loss {logs}")
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    ok = all(torch.isfinite(g).all() for g in grads)
    print(f"parameters with gradients: {len(grads)}, are all finite: {ok}")
    print(f"one forward run  and backward run on batch of 2: {time.time() - t0:.2f}s")
    assert xyz.shape == batch["xyz_target"].shape and vis.shape == batch["visibility"].shape
    assert ok, "non-finite gradients"
    print("TEST OK")

def summarize(err, rel, subset):
    keep = subset & torch.isfinite(err)
    if subset.sum() == 0 or keep.sum() == 0:
        return None
    e, r = err[keep], rel[keep]
    res = {"num_queries": int(subset.sum()), "mean_l2": e.mean().item(), "median_l2": e.median().item()}
    for t in (0.05, 0.1, 0.2):
        res[f"acc@{t}"] = (e < t).float().mean().item()
        res[f"rel_acc@{t}"] = (r < t).float().mean().item()
    res["apd"] = float(np.mean([(e < t).float().mean().item() for t in APD_THRESHOLDS]))
    return res

def train_step(model, batch, opt, sched, scaler, device):
    model.train()
    with autocast(device):
        xyz, vis = model(batch)
        loss, logs = compute_loss(xyz, vis, batch)
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(opt)
    scaler.update()
    sched.step()
    return logs

def make_optimizer(model, args, total_steps):
    groups = [{"params": model.head_parameters(), "lr": args.lr}]
    if args.freeze_backbone:
        for p in model.backbone_parameters():
            p.requires_grad_(False)
    else:
        groups.append({"params": list(model.backbone_parameters()), "lr": args.backbone_lr})
    opt = torch.optim.AdamW(groups, weight_decay=args.weight_decay)

    def lr_lambda(step):
        if step < args.warmup:
            return (step + 1) / args.warmup
        progress = (step - args.warmup) / max(1, total_steps - args.warmup)
        return 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))

    return opt, torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)





def run_overfit(args, device):
    limit_points(args.max_points)
    args.warmup = 10
    ds = make_dataset(args.train_root, "all", args.batch_size, args)
    batch = to_device(next(iter(DataLoader(ds, batch_size=args.batch_size))), device)
    model = build_model(args).to(device)
    opt, sched = make_optimizer(model, args, args.overfit_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    for step in range(args.overfit_steps):
        logs = train_step(model, batch, opt, sched, scaler, device)
        if step % 10 == 0 or step == args.overfit_steps - 1:
            print(f"step {step:4d}  l3d {logs['l3d']:.4f}  vis {logs['vis']:.4f}")
    print("OVERFIT DONE: l3d should have dropped a lot, should be below 0.1")


def run_eval(args, device):
    ck = torch.load(args.eval_only, map_location="cpu", weights_only=False)
    saved = argparse.Namespace(**ck["args"])
    ourmodel = build_model(saved, pretrained=False)
    ourmodel.load_state_dict(ck["model"])
    ourmodel.to(device)
    print(f"loaded {args.eval_only} (epoch {ck['epoch']}, value with relative accuracy: rel_acc@0.1 {ck['val']['rel_acc@0.1']:.3f})")



    saved.seed = args.seed
    dataset = make_dataset(args.test_root, args.test_split, args.test_samples, saved)
    dl = DataLoader(dataset, batch_size=4, num_workers=0)
    results = evaluate(ourmodel, dl, device, saved.frames, with_static=True)
    print_table(results)
    os.makedirs("results", exist_ok=True)
    out = os.path.join("results", f"test_{saved.name}.json")
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"saved {out}")

def run_train(args, device):
    limit_points(args.max_points)
    torch.manual_seed(args.seed)
    train_ds = make_dataset(args.train_root, "all", args.num_samples, args)
    val_ds = make_dataset(args.val_root, "all", args.val_samples, args, seed_offset=1)
    print(f"train scenes: {len(train_ds.core.scenes)}  val scenes: {len(val_ds.core.scenes)}")
    loader_kw = dict(batch_size=args.batch_size, num_workers=args.workers, pin_memory=device.type == "cuda",
                     persistent_workers=args.workers > 0)
    train_dl = DataLoader(train_ds, shuffle=True, drop_last=True, **loader_kw)
    val_dl = DataLoader(val_ds, shuffle=False, **loader_kw)

    model = build_model(args, pretrained=False if args.init else None)
    if args.init:
        ck = torch.load(args.init, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        print(f"continuing from {args.init} (epoch {ck['epoch']}, val rel_acc@0.1 {ck['val']['rel_acc@0.1']:.3f})")
    model = model.to(device)
    total = args.epochs * len(train_dl)
    opt, sched = make_optimizer(model, args, total)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    run_dir = os.path.join(args.out, args.name)
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    log_path = os.path.join(run_dir, "log.csv")
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_l3d", "val_rel_acc@0.1", "val_rel_acc@0.2", "val_mean_l2", "val_apd", "minutes"])

    best, step, t0 = -1.0, 0, time.time()
    for epoch in range(1, args.epochs + 1):
        running = []
        for batch in train_dl:
            logs = train_step(model, to_device(batch, device), opt, sched, scaler, device)
            running.append(logs["l3d"])
            step += 1
            if step % 50 == 0:
                print(f"epoch {epoch} step {step}/{total}  l3d {np.mean(running[-50:]):.4f}  "
                      f"{(time.time() - t0) / 60:.1f} min")
        val = evaluate(model, val_dl, device, args.frames)[f"model_aligned (N={args.frames})"]
        minutes = (time.time() - t0) / 60
        print(f"== epoch {epoch}: train l3d {np.mean(running):.4f} | val rel_acc@0.1 {val['rel_acc@0.1']:.3f} "
              f"rel_acc@0.2 {val['rel_acc@0.2']:.3f} mean_l2 {val['mean_l2']:.3f} apd {val['apd']:.3f} | {minutes:.1f} min")
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, f"{np.mean(running):.4f}", f"{val['rel_acc@0.1']:.4f}",
                                    f"{val['rel_acc@0.2']:.4f}", f"{val['mean_l2']:.4f}", f"{val['apd']:.4f}", f"{minutes:.1f}"])
        ckpt = {"model": model.state_dict(), "args": vars(args), "epoch": epoch, "val": val}
        torch.save(ckpt, os.path.join(run_dir, "last.pt"))
        if val["rel_acc@0.1"] > best:
            best = val["rel_acc@0.1"]
            torch.save(ckpt, os.path.join(run_dir, "best.pt"))
            print(f"   saved best.pt (val rel_acc@0.1 {best:.3f})")
    print(f"completed, best val using relative accuracy: rel_acc@0.1 {best:.3f}. checkpoints in {run_dir}")





def main():
    args = get_args()
    device = pick_device(args.device)
    print(f"device: {device}")
    if args.test:
        run_test(args, device)
    elif args.overfit:
        run_overfit(args, device)
    elif args.eval_only:
        run_eval(args, device)
    else:
        run_train(args, device)


if __name__ == "__main__":
    main()
