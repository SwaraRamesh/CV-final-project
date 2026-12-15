from __future__ import annotations

import argparse
from dataclasses import dataclass, fields

import torch
from torch.utils.data import DataLoader

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# all settings for loader, model, training, eval to sue
@dataclass
class Config:
    data: str = "dummy"
    num_frames: int = 4
    num_queries: int = 256
    batch_size: int = 2
    num_workers: int = 0
    num_samples: int = 100
    seed: int = 0
    height: int = 224
    width: int = 224
    
    pointodyssey_root: str = "datasets/pointodyssey/sample"
    stride: int = 5

    #loader uses its own split
    split_mode: str = "time"
    image_norm: str = "none"

    patch_size: int = 16
    dim: int = 256
    mlp_ratio: float = 4.0
    dropout: float = 0.0
    num_heads: int = 8
    enc_depth: int = 4
    dec_depth: int = 4
    use_time: bool = False
    grad_ckpt: bool = False
    use_plucker: bool = False

    # loss weights
    vis_weight: float = 0.1
    conf_weight: float = 0.2
    disp_weight: float = 0.1

    # training and rates
    lr: float = 1e-4
    weight_decay: float = 0.05
    epochs: int = 50
    grad_clip: float = 1.0
    amp: bool = True
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # patches side and total, by image size
    @property
    def grid_h(self) -> int:
        return self.height // self.patch_size

    @property
    def grid_w(self) -> int:
        return self.width // self.patch_size

    @property
    def num_patches(self) -> int:
        return self.grid_h * self.grid_w

    def __post_init__(self):
        for field in fields(self):
            if getattr(self, field.name) is None:
                raise ValueError(f"Field {field.name} is not set in Config")
        
        divisible = self.height % self.patch_size == 0 and self.width % self.patch_size == 0
        assert divisible, "H and W must be divisible by patch_size"
        assert self.dim % self.num_heads == 0, "dim must be divisible by num_heads"
        assert self.data in ("dummy", "toy", "pointodyssey"), f"unknown data '{self.data}'"

def to_bool(text):
    return text.lower() in ("1", "true", "yes")


# flag for all fields
def config_from_cli(argv=None) -> Config:
    parser = argparse.ArgumentParser()
    for field in fields(Config):
        kind = to_bool if field.type == "bool" else type(field.default)
        parser.add_argument(f"--{field.name}", type=kind, default=field.default)
    args = parser.parse_args(argv)

    cfg = Config()
    for field in fields(Config):
        value = getattr(args, field.name)
        if value is not None:
            setattr(cfg, field.name, value)
    cfg.__post_init__()
    return cfg

# pick type of dataset
def get_dataset(cfg: Config, split: str = "train"):
    # val/test get a different seed
    seed = cfg.seed + (0 if split == "train" else 10_000)
    common = dict(num_samples=cfg.num_samples, num_frames=cfg.num_frames, height=cfg.height,
                  width=cfg.width, num_queries=cfg.num_queries, seed=seed)
    
    #random tensors for tests
    if cfg.data == "dummy":
        try:
            from data.dummy_loader import DummyArrowDataset
        except ImportError:
            from dummy_loader import DummyArrowDataset
        return DummyArrowDataset(**common)

    if cfg.data == "toy":
        from data.toy import ToyArrowDataset
        return ToyArrowDataset(**common)
    
    # real point odyssey data
    if cfg.data == "pointodyssey":
        assert cfg.height == cfg.width, "real loader center-crops to a square: set height == width"
        from data.pointodyssey_loader import PointOdysseyDataset
        return PointOdysseyDataset(
            root=cfg.pointodyssey_root,
            split=split,
            num_frames=cfg.num_frames,
            stride=cfg.stride,
            size=cfg.height,
            num_queries=cfg.num_queries,
            num_samples=cfg.num_samples,
            seed=cfg.seed
        )
    raise ValueError(cfg.data)

# drop last uneven batch
def get_loader(cfg: Config, split: str = "train") -> DataLoader:
    train = split == "train"
    dataset = get_dataset(cfg, split)
    return DataLoader(dataset, batch_size=cfg.batch_size, shuffle=train, num_workers=cfg.num_workers, drop_last=train)

# move batch to device
def prepare_batch(batch: dict, cfg: Config, device=None) -> dict:
    if device is None:
        device = cfg.device
    batch = {key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in batch.items()}
    if cfg.image_norm == "imagenet":
        mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, device=device).view(1, 1, 3, 1, 1)
        batch["images"] = (batch["images"] - mean) / std
    elif cfg.image_norm != "none":
        raise ValueError(cfg.image_norm)
    return batch

# cttching bugs
def check_batch(batch: dict, cfg: Config, atol: float = 1e-3) -> None:
    size = batch["images"].shape[0]
    frames, queries = cfg.num_frames, cfg.num_queries

    # shapes
    shapes = {
        "images": (size, frames, 3, cfg.height, cfg.width),
        "xyz_target": (size, queries, 3),
        "cam_poses": (size, frames, 4, 4),
        "intrinsics": (size, frames, 3, 3),
        "timestamps": (size, frames),
        "query_src_idx": (size, queries),
        "query_uv": (size, queries, 2),
        "query_tgt_idx": (size, queries),
        "query_tgt_time": (size, queries),
        "query_ref_idx": (size, queries),
        "visibility": (size, queries),
    }
    for key, shape in shapes.items():
        assert batch[key].shape == shape, f"{key} has shape {tuple(batch[key].shape)}, expected {shape}"

    # point at real frames
    for key in ("query_src_idx", "query_tgt_idx", "query_ref_idx"):
        assert batch[key].dtype == torch.long
        assert batch[key].min() >= 0 and batch[key].max() < frames

    # query pixels
    uv = batch["query_uv"]
    inside = uv.min() >= 0 and uv[..., 0].max() < cfg.width and uv[..., 1].max() < cfg.height
    assert inside, f"uv out of bounds: {uv.min()}, {uv.max()} for H={cfg.height}, W={cfg.width}"

    times = batch["timestamps"]
    assert (times >= 0).all() and (times <= 1).all(), "timestamps outside [0,1]"
    assert set(batch["visibility"].unique().tolist()) <= {0.0, 1.0}, "visibility must be 0 or 1"

    # real rotations for cam poses
    rotation = batch["cam_poses"][..., :3, :3]
    eye = torch.eye(3, device=rotation.device, dtype=rotation.dtype).expand_as(rotation)
    assert torch.allclose(rotation.transpose(-2, -1) @ rotation, eye, atol=atol), "cam_poses rotation not orthogonal"

    det = torch.det(rotation)
    assert torch.allclose(det, torch.ones_like(det), atol=atol), "cam_poses rotation not proper (det != 1)"

    bottom = batch["cam_poses"][..., 3, :]
    want = torch.tensor([0., 0., 0., 1.], device=bottom.device, dtype=bottom.dtype)
    assert torch.allclose(bottom, want.expand_as(bottom), atol=atol), "cam_poses bottom row not [0,0,0,1]"

    # no nan or inf
    for key, value in batch.items():
        if isinstance(value, torch.Tensor) and value.is_floating_point():
            assert not torch.isnan(value).any(), f"{key} contains NaN"
            assert not torch.isinf(value).any(), f"{key} contains Inf"


        
# which patch does query pixel fall under
def patch_index_from_uv(uv: torch.Tensor, cfg: Config) -> torch.Tensor:
    u_idx = torch.clamp((uv[..., 0] / cfg.patch_size).long(), 0, cfg.grid_w - 1)
    v_idx = torch.clamp((uv[..., 1] / cfg.patch_size).long(), 0, cfg.grid_h - 1)
    return v_idx * cfg.grid_w + u_idx


if __name__ == "__main__":
    cfg = config_from_cli()
    print(cfg)

    batch = next(iter(get_loader(cfg, split="train")))
    batch = prepare_batch(batch, cfg)
    check_batch(batch, cfg)

    print("batch shapes:")
    for key, value in batch.items():
        print(f"{key}: {value.shape if isinstance(value, torch.Tensor) else type(value)}")

    idx = patch_index_from_uv(batch["query_uv"], cfg)
    assert idx.min() >= 0 and idx.max() < cfg.num_patches
    print("ok: batch matches the contract")