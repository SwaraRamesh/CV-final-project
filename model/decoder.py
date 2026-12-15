import torch
import torch.nn as nn
import torch.nn.functional as F

class CrossAttention(nn.Module):
    def __init__(self, dim, heads, dropout = 0.0):
        super().__init__()

        assert dim % heads == 0

        self.heads = heads
        self.heads_dim = dim // heads

        self.query_projection = nn.Linear(dim, dim)
        self.key_projection = nn.Linear(dim, 2 * dim)
        self.output = nn.Linear(dim, dim)
        self.drop = dropout

    def forward(self, queries, context):
        size, num_queries, dim = queries.shape
        length = context.shape[1]

        query = self.query_projection(queries)
        query = query.reshape(size, num_queries, self.heads, self.heads_dim)
        query = query.permute(0, 2, 1, 3)

        key_value = self.key_projection(context)
        key_value = key_value.reshape(size, length, 2, self.heads, self.heads_dim)
        key_value = key_value.permute(2, 0, 3, 1, 4)

        key = key_value[0]
        value = key_value[1]

        if self.training:
            drop = self.drop
        else:
            drop = 0.0

        output = F.scaled_dot_product_attention(query, key, value, dropout_p = drop)
        # merge hte heads back
        output = output.transpose(1, 2)
        output = output.reshape(size, num_queries, dim)

        return self.output(output)

# cross attentoin
class DecoderBlock(nn.Module):
    def __init__(self, dim, heads, mlp, dropout):
        super().__init__()

        self.query_norm = nn.LayerNorm(dim)
        self.context_norm = nn.LayerNorm(dim)
        self.mlp_norm = nn.LayerNorm(dim)
        self.cross_attention = CrossAttention(dim, heads, dropout)
        hidden_dim = int(dim * mlp)

        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, queries, context):
        query = self.query_norm(queries)
        context = self.context_norm(context)
        queries = queries + self.cross_attention(query, context)
        queries = queries + self.mlp(self.mlp_norm(queries))

        return queries

# decoder and prediction
class QueryDecoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        dim = config.dim

        self.layers = nn.ModuleList([
            DecoderBlock(dim, config.num_heads, config.mlp_ratio, config.dropout)
            for i in range(config.dec_depth)
        ])

        self.norm = nn.LayerNorm(dim)

        # xyz, motion, vis, confidence
        self.coordinates_head = nn.Linear(dim, 3)
        self.displacement_head = nn.Linear(dim, 3)
        self.visibility_head = nn.Linear(dim, 1)
        self.confidence_head = nn.Linear(dim, 1)

    def forward(self, queries, tokens):
        # flattening frames and patches into a list of scene tokens
        token = tokens.flatten(1, 2)

        for layer in self.layers:
            queries = layer(queries, token)

        queries = self.norm(queries)

        coordinates = self.coordinates_head(queries)

        confidence = self.confidence_head(queries)
        confidence = confidence.squeeze(-1)
        # confidence >= 1
        confidence = 1.0 + F.softplus(confidence)

        visibility = self.visibility_head(queries)
        visibility = visibility.squeeze(-1)

        displacement = self.displacement_head(queries)

        return {
            "coordinates": coordinates,
            "confidence": confidence,
            "visibility": visibility,
            "displacement": displacement
        }


if __name__ == "__main__":
    from types import SimpleNamespace

    config = SimpleNamespace(
        dim = 256,
        num_heads = 8,
        dec_depth = 4,
        mlp_ratio = 4.0,
        dropout = 0.0
    )

    size = 2
    frames = 4
    patches = 196
    queries = 256
    dim = config.dim

    scene_tokens = torch.rand(size, frames, patches, dim)
    query_tokens = torch.rand(size, queries, dim)

    decoder = QueryDecoder(config)
    output = decoder(query_tokens, scene_tokens)

    assert output["coordinates"].shape == (size, queries, 3)
    assert output["confidence"].shape == (size, queries)
    assert output["visibility"].shape == (size, queries)
    assert output["displacement"].shape == (size, queries, 3)

    for key, value in output.items():
        assert torch.isfinite(value).all()
        print(key, value.shape)

    loss = 0
    for value in output.values():
        loss = loss + value.sum()

    loss.backward()

    for parameter in decoder.parameters():
        assert parameter.grad is not None

    decoder.eval()

    with torch.no_grad():
        output_all = decoder(query_tokens, scene_tokens)["coordinates"]
        single = decoder(query_tokens[:, :1], scene_tokens)["coordinates"]

        torch.testing.assert_close(
            output_all[:, :1], single, rtol = 1e-4, atol = 1e-5
        )

        print("backward pass, query, and decoder tests passed")
