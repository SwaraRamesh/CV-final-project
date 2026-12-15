
from dataclasses import replace

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from config import Config, get_loader, prepare_batch, check_batch

# fourier features
def fourier(x, num_freqs, include_input=True):
    frequency = 2.0 ** torch.linspace(0.0, num_freqs - 1, num_freqs, device = x.device)

    if include_input:
        features = [x]
    else:
        features = []

    for f in frequency:
        features.append(torch.sin(f * x))
        features.append(torch.cos(f * x))

    return torch.cat(features, dim = -1)

# pixels of patch centers
def centers(cfg):
    size = cfg.patch_size

    y = torch.arange(size // 2, cfg.height, size, device =  cfg.device)
    x = torch.arange(size // 2, cfg.width, size, device = cfg.device)

    mesh_y, mesh_x = torch.meshgrid(y, x, indexing="ij")

    return torch.stack([mesh_x.flatten(), mesh_y.flatten()], dim = -1)

# plucker ray for each patch (info)
def coordinates(camera_to_world, camera, coordinates_uv):
    device = camera_to_world.device.type

    with torch.autocast(device_type = device, enabled = False):
        camera_to_world = camera_to_world.float()
        camera = camera.float()
        coordinates_uv = coordinates_uv.float().to(camera_to_world.device)

        pixels = torch.cat([coordinates_uv, torch.ones_like(coordinates_uv[..., :1])], dim = -1)

        inverse_camera = torch.linalg.inv(camera)
        d_cam = torch.einsum("bnij,pj->bnpi", inverse_camera, pixels)

        rotation = camera_to_world[:, :, :3, :3]

        world = torch.matmul(d_cam, rotation.transpose(-1, -2))
        world = F.normalize(world, dim = -1)

        center = camera_to_world[:, :, :3, 3]
        center = center[:, :, None, :]
        center = center.expand_as(world)

        scene = torch.cross(center, world, dim = -1)

        return torch.cat([world, scene], dim = -1)

# self attentoin
class Attention(nn.Module):
    def __init__(self, dim, heads, drop = 0.0):
        super().__init__()

        self.heads = heads
        self.linear = nn.Linear(dim, dim * 3)
        self.project = nn.Linear(dim, dim)
        self.drop = drop

    def forward(self, x):
        size, length, dim = x.shape
        head = dim // self.heads

        linear = self.linear(x)
        linear = linear.reshape(size, length, 3, self.heads, head)
        linear = linear.permute(2, 0, 3, 1, 4)

        query = linear[0]
        key = linear[1]
        value = linear[2]

        if self.training:
            drop = self.drop
        else:
            drop = 0.0

        output = F.scaled_dot_product_attention(query, key, value, dropout_p = drop)

        out = output.transpose(1, 2)
        out = out.reshape(size, length, dim)

        return self.project(out)

class Block(nn.Module):
    def __init__(self, dim, heads, ratio, drop):
        super().__init__()

        self.layer_norm = nn.LayerNorm(dim)
        self.attention = Attention(dim, heads, drop)
        self.layer_norm2 = nn.LayerNorm(dim)

        dim_hidden = int(dim * ratio)

        self.mlp = nn.Sequential(
            nn.Linear(dim, dim_hidden),
            nn.GELU(),
            nn.Linear(dim_hidden, dim),
            nn.Dropout(drop)
        )

    def forward(self, x):
        x = x + self.attention(self.layer_norm(x))
        x = x + self.mlp(self.layer_norm2(x))

        return x

# attention within and across frames
class EncoderLayer(nn.Module):
    def __init__(self, dim, heads, ratio, dropout):
        super().__init__()

        self.frame = Block(dim, heads, ratio, dropout)
        self.frame2 = Block(dim, heads, ratio, dropout)

    def forward(self, x):
        B, N, P, D = x.shape

        x = x.reshape(B * N, P, D)
        x = self.frame(x)
        x = x.reshape(B, N, P, D)

        x = x.reshape(B, N * P, D)
        x = self.frame2(x)
        x = x.reshape(B, N, P, D)

        return x

# image encoder, scene tokens and id token per frame
class Encoder(nn.Module):
    def __init__(self, config):
        super().__init__()
 
        self.config = config
        dim = config.dim
        patches = config.num_patches
        self.checkpoint = getattr(config, "grad_ckpt", False)
        self.patch = nn.Conv2d(3, dim, kernel_size = config.patch_size, stride = config.patch_size)

        self.position = nn.Parameter(torch.zeros(1, 1, patches, dim))
        self.token = nn.Parameter(torch.zeros(1, 1, 1, dim))

        # not in our main runs
        if config.use_plucker:
            self.project = nn.Sequential(
                nn.Linear(6, dim),
                nn.GELU(),
                nn.Linear(dim, dim)
            )

        # optional
        if config.use_time:
            self.frequency = 8
            self.mlp = nn.Sequential(
                nn.Linear(1 + 2 * self.frequency, dim),
                nn.GELU(),
                nn.Linear(dim, dim)
            )

        self.register_buffer("patch_uv", centers(config), persistent = False)

        self.layers = nn.ModuleList([
            EncoderLayer(dim, config.num_heads, config.mlp_ratio, config.dropout)
            for i in range(config.enc_depth)
        ])

        self.layer_norm = nn.LayerNorm(dim)

        self.apply(self._init)
        nn.init.trunc_normal_(self.position, std = 0.02)
        nn.init.trunc_normal_(self.token, std = 0.02)

    def _init(self, module):
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std = 0.02)

            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.LayerNorm):
            nn.init.zeros_(module.bias)
            nn.init.ones_(module.weight)

    def forward(self, images, cam_poses, intrinsics, timestamps):
        B, N, C, H, W = images.shape
        dim = self.config.dim
        patches = self.config.num_patches

        x = self.patch(images.flatten(0, 1))
        x = x.flatten(2).transpose(1, 2)
        x = x.reshape(B, N, patches, dim)

        # position of patch
        x = x + self.position

        if self.config.use_plucker:
            rays = coordinates(cam_poses, intrinsics, self.patch_uv)
            project = self.project(rays)
            x = x + project

        if self.config.use_time:
            f = fourier(timestamps.unsqueeze(-1), self.frequency)
            time = self.mlp(f).unsqueeze(2)
            x = x + time

        # id token
        tokens = self.token.expand(B, N, 1, dim)
        x = torch.cat([tokens, x], dim = 2)

        for layer in self.layers:
            if self.checkpoint and self.training:
                x = checkpoint(layer, x, use_reentrant=False)
            else:
                x = layer(x)

        x = self.layer_norm(x)

        patch_tokens = x[:, :, 1:, :]
        observations = x[:, :, 0, :]

        return patch_tokens, observations

if __name__ == "__main__":
    config = Config()
    config.__post_init__()

    model = Encoder(config).to(config.device)
    print(model)

    height, width = config.height, config.width
    length = 0.8 * max(height, width)

    camera = torch.tensor([
        [length, 0, width / 2],
        [0, length, height / 2],
        [0, 0, 1.]
    ]).expand(1, 1, 3, 3)

    camera_to_world = torch.eye(4).expand(1, 1, 4, 4)
    center = torch.tensor([[width / 2, height / 2]])

    ray = coordinates(camera_to_world, camera, center)
    ray = ray[0, 0, 0]

    expected = torch.tensor([0., 0, 1, 0, 0, 0])

    assert torch.allclose(ray, expected, atol = 1e-5), ray

    print("plucker coordinates test passed.")

    loader = get_loader(config)
    batch = prepare_batch(next(iter(loader)), config)
    check_batch(batch, config)

    output, ids = model(
        batch["images"],
        batch["cam_poses"],
        batch["intrinsics"],
        batch["timestamps"]
    )

    assert output.shape == (
        config.batch_size, config.num_frames,
        config.num_patches, config.dim
    )

    assert ids.shape == (
        config.batch_size, config.num_frames, config.dim
    )

    print("dummy batch:", tuple(output.shape))

    for frames in [1, 2, 4]:
        frame = replace(config, num_frames = frames)

        loader = get_loader(frame)
        batch = prepare_batch(next(iter(loader)), frame)

        output, ids = model(
            batch["images"],
            batch["cam_poses"],
            batch["intrinsics"],
            batch["timestamps"]
        )

        assert output.shape == (config.batch_size, frames, config.num_patches, config.dim)
        assert ids.shape == (config.batch_size, frames, config.dim)

        print(frames, output.shape)

    print("ok")

    dummy_loader = get_loader(config, split = "train")
    batch = prepare_batch(next(iter(dummy_loader)), config)
    check_batch(batch, config)
