import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

# sin/cos at few frequencies to be able to tell apart close values
def fourier(x, num_bands):
    frequencies = (2.0 ** torch.arange(num_bands, device=x.device, dtype=x.dtype)) * math.pi
    angles = x.unsqueeze(-1) * frequencies

    features = torch.cat([angles.sin(), angles.cos()], dim=-1)
    return features.flatten(-2)

# queries look at scene then mlp
class CrossBlock(nn.Module):
    def __init__(self, dim, heads, mlp_ratio=4.0, dropout=0.0):
        super().__init__()

        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm_mlp = nn.LayerNorm(dim)

        hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim)
        )

    def forward(self, queries, context):
        # normalize scene tokes first
        context = self.norm_kv(context)

        attended = self.attn(self.norm_q(queries), context, context, need_weights=False)[0]
        # residual after attention and mlp
        queries = queries + attended
        queries = queries + self.mlp(self.norm_mlp(queries))
        
        return queries

# pretrained dinov2 for image encoding
class ArrowPT(nn.Module):
    def __init__(self, backbone="vit_small_patch14_dinov2.lvd142m", pretrained=True, img_size=224,
                 max_frames=8, dim=384, heads=6, fuse_depth=2, dec_depth=4, dropout=0.1, use_time=True):
        super().__init__()

        # fine tune
        self.backbone = timm.create_model(backbone, pretrained=pretrained, img_size=img_size, num_classes=0)
        backbone_dim = self.backbone.num_features

        self.img_size = img_size
        # patches per side
        self.grid = img_size // self.backbone.patch_embed.patch_size[0]
        self.use_time = use_time

        # scene
        self.proj = nn.Linear(backbone_dim, dim)
        self.frame_emb = nn.Embedding(max_frames, dim)
        self.time_proj = nn.Linear(16, dim)
        self.fuse = nn.ModuleList([
            nn.TransformerEncoderLayer(dim, heads, dim * 4, dropout, activation="gelu", batch_first=True, norm_first=True)
            for i in range(fuse_depth)
        ])

        # query
        self.q_uv = nn.Linear(32, dim)
        self.q_feat = nn.Linear(backbone_dim, dim)
        self.q_time = nn.Linear(32, dim)
        self.role_src = nn.Embedding(max_frames, dim)
        self.role_tgt = nn.Embedding(max_frames, dim)
        self.role_ref = nn.Embedding(max_frames, dim)
        self.q_norm = nn.LayerNorm(dim)

        # decoder, prediction
        self.dec = nn.ModuleList([
            CrossBlock(dim, heads, dropout=dropout)
            for i in range(dec_depth)
        ])

        self.head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, 4)
        )

    def backbone_parameters(self):
        return self.backbone.parameters()

    # non backbone
    def head_parameters(self):
        return [param for name, param in self.named_parameters() if not name.startswith("backbone.")]

    def encode(self, images, timestamps):
        size, frames = images.shape[:2]
        tokens = self.backbone.forward_features(images.flatten(0, 1))
        # keep only patches
        tokens = tokens[:, self.backbone.num_prefix_tokens:]
        patches = tokens.shape[1]
        
        #keep 2d map
        feature_map = tokens.transpose(1, 2)
        feature_map = feature_map.reshape(size, frames, -1, self.grid, self.grid)

        scene = self.proj(tokens)
        scene = scene.view(size, frames, patches, -1)
        # where did each token come from
        scene = scene + self.frame_emb.weight[:frames].view(1, frames, 1, -1)

        if self.use_time:
            time = self.time_proj(fourier(timestamps.unsqueeze(-1), 8))
            scene = scene + time.unsqueeze(2)

        scene = scene.reshape(size, frames * patches, -1)

        for layer in self.fuse:
            scene = layer(scene)
        return scene, feature_map

    def forward(self, batch):
        images = batch["images"]
        size, frames = images.shape[:2]

        scene, feature_map = self.encode(images, batch["timestamps"])

        query_uv = batch["query_uv"]
        src = batch["query_src_idx"]
        target = batch["query_tgt_idx"]
        reference = batch["query_ref_idx"]
        num_queries = query_uv.shape[1]

        grid = (query_uv + 0.5) / self.img_size * 2 - 1
        grid = grid.unsqueeze(2).to(feature_map.dtype)

        # sample frames at query pixel
        sampled = F.grid_sample(feature_map.flatten(1, 2), grid, align_corners=False)
        sampled = sampled.squeeze(-1)
        sampled = sampled.reshape(size, frames, -1, num_queries)
        sampled = sampled.permute(0, 3, 1, 2)

        # build query, where, what it looks like, which frames
        idx = src.view(size, num_queries, 1, 1)
        idx = idx.expand(-1, -1, 1, sampled.shape[-1])
        appearance = sampled.gather(2, idx).squeeze(2)

        query = self.q_uv(fourier(query_uv / self.img_size, 8))
        query = query + self.q_feat(appearance.to(scene.dtype))
        query = query + self.role_src(src) + self.role_tgt(target) + self.role_ref(reference)
        
        if self.use_time:
            timestamps = batch["timestamps"]
            query_times = torch.stack([timestamps.gather(1, src), timestamps.gather(1, target)], dim=-1)
            query = query + self.q_time(fourier(query_times, 8))

        query = self.q_norm(query)

        # search scene tokens
        for block in self.dec:
            query = block(query, scene)

        out = self.head(query)
        return out[..., :3], out[..., 3]

def compute_loss(pred_xyz, vis_logit, batch, vis_weight=0.1):
    target = batch["xyz_target"].float()

    # scale wont matter
    scale = target.norm(dim=-1)
    scale = scale.median(dim=1, keepdim=True).values
    scale = scale.clamp_min(1e-6).unsqueeze(-1)

    error = pred_xyz.float() - target / scale
    loss3d = error.abs().sum(-1).mean()

    lossvis = F.binary_cross_entropy_with_logits(vis_logit.float(), batch["visibility"].float())

    loss = loss3d + vis_weight * lossvis
    return loss, {"loss": loss.item(), "l3d": loss3d.item(), "vis": lossvis.item()}