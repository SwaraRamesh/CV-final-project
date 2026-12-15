import math

import torch
import torch.nn as nn

#fourier features
def f_features(x, frequency):
    features = [x]

    for i in range(frequency):
        freq = (2.0 ** i) * math.pi
        features.append(torch.sin(freq * x))
        features.append(torch.cos(freq * x))

    return torch.cat(features, dim = -1)

# creating tokens
class QueryEncoder(nn.Module):
    def __init__(self, cfg, freq = 8, crop = 5):
        super().__init__()

        assert crop > 0 and crop % 2 == 1

        dim = cfg.dim
        self.freq = freq
        self.crop = crop

        # location, frame ids, patch
        self.uv_mlp = nn.Sequential(
            nn.Linear(2 * (1 + 2 * freq), dim),
            nn.GELU(),
            nn.Linear(dim, dim)
        )

        self.rel_mlp = nn.Sequential(
            nn.Linear(3 * dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim)
        )

        self.rgb_mlp = nn.Sequential(
            nn.Linear(3 * crop * crop, dim),
            nn.GELU(),
            nn.Linear(dim, dim)
        )

    def extract(self, images, uv, src_index):
        size, frames, channels, height, width = images.shape
        queries = uv.shape[1]

        u = uv[:, :, 0].long()
        v = uv[:, :, 1].long()

        radius = self.crop // 2
        offset = torch.arange(-radius, radius + 1, device = images.device)

        mesh_y, mesh_x = torch.meshgrid(offset, offset, indexing = "ij")

        x = (u.unsqueeze(-1) + mesh_x.flatten()).clamp(0, width - 1)
        y = (v.unsqueeze(-1) + mesh_y.flatten()).clamp(0, height - 1)

        images = images.permute(0, 1, 3, 4, 2)
        idx = torch.arange(size, device = images.device).view(size, 1, 1)

        crop = images[idx, src_index.unsqueeze(-1), y, x]
        return crop.reshape(size, queries, -1)

    def forward(self, images, ids, query_uv, source, target, reference):
        size, frames, channels, height, width = images.shape

        # pixel location
        scale = query_uv.new_tensor([width, height])
        uv_norm = (query_uv + 0.5) / scale
        uv_features = f_features(uv_norm, self.freq)
        
        uv_embed = self.uv_mlp(uv_features)

        # frame ids
        idx = torch.arange(size, device = images.device)
        idx = idx.unsqueeze(1)

        feats = torch.cat([ids[idx, source], ids[idx, target], ids[idx, reference]], dim = -1)
        rel_emb = self.rel_mlp(feats)

        # patch
        rgb_feats = self.extract(images, query_uv, source)
        rgb_embed = self.rgb_mlp(rgb_feats)

        out = uv_embed + rel_emb + rgb_embed
        return out

if __name__ == "__main__":
    from types import SimpleNamespace

    cfg = SimpleNamespace(dim = 256)
    size, frames, queries, height, width = 2, 4, 8, 224, 224

    images = torch.rand(size, frames, 3, height, width)
    ids = torch.rand(size, frames, cfg.dim)

    query_uv = torch.rand(size, queries, 2) * torch.tensor([width, height])

    src = torch.randint(0, frames, (size, queries))
    tgt = torch.randint(0, frames, (size, queries))
    ref = torch.randint(0, frames, (size, queries))

    model = QueryEncoder(cfg)

    out = model(images, ids, query_uv, src, tgt, ref)

    assert out.shape == (size, queries, cfg.dim)
    assert torch.isfinite(out).all()
    print("query encoder test passed:", out.shape)
