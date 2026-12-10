"""SSA v004: semantic alignment with spatial garment-token preservation."""
import torch
from torch import nn


class SpatialScaleWiseSemanticAlignmentV004(nn.Module):
    """Align person/garment semantics, then decode them back to garment space.

    The returned tensor has exactly the same [B, N_garment, C] shape as the
    original garment feature.  The zero-initialized output projection makes
    the module an identity mapping at initialization.
    """

    def __init__(self, channels, inner_dim=128, num_heads=4, num_queries=32):
        super().__init__()
        if inner_dim % num_heads or num_queries < 1:
            raise ValueError("inner_dim must divide num_heads; queries must be positive")
        self.channels = channels
        self.num_queries = num_queries

        self.cloth_norm = nn.LayerNorm(channels)
        self.person_norm = nn.LayerNorm(channels)
        self.cloth_in = nn.Linear(channels, inner_dim)
        self.person_in = nn.Linear(channels, inner_dim)

        self.cloth_queries = nn.Parameter(torch.randn(1, num_queries, inner_dim) * 0.02)
        self.person_queries = nn.Parameter(torch.randn(1, num_queries, inner_dim) * 0.02)
        self.cloth_extract = nn.MultiheadAttention(inner_dim, num_heads, batch_first=True)
        self.person_extract = nn.MultiheadAttention(inner_dim, num_heads, batch_first=True)
        self.cloth_cross = nn.MultiheadAttention(inner_dim, num_heads, batch_first=True)
        self.person_cross = nn.MultiheadAttention(inner_dim, num_heads, batch_first=True)
        self.cloth_local_norm = nn.LayerNorm(inner_dim)
        self.person_local_norm = nn.LayerNorm(inner_dim)

        # Semantic slots are an intermediate representation only.  Garment
        # spatial tokens query the slots so the output keeps N_garment tokens.
        self.slot_norm = nn.LayerNorm(inner_dim)
        self.spatial_query_norm = nn.LayerNorm(inner_dim)
        self.spatial_decode = nn.MultiheadAttention(inner_dim, num_heads, batch_first=True)
        self.spatial_ff_norm = nn.LayerNorm(inner_dim)
        self.spatial_ff = nn.Sequential(
            nn.Linear(inner_dim, inner_dim * 4),
            nn.GELU(),
            nn.Linear(inner_dim * 4, inner_dim),
        )
        self.delta_out = nn.Linear(inner_dim, channels)
        nn.init.zeros_(self.delta_out.weight)
        nn.init.zeros_(self.delta_out.bias)

    def forward(self, cloth, person):
        if cloth.ndim != 3 or person.ndim != 3:
            raise ValueError("SSA expects [batch, tokens, channels]")
        if (
            cloth.shape[0] != person.shape[0]
            or cloth.shape[2] != self.channels
            or person.shape[2] != self.channels
        ):
            raise ValueError("SSA batch/channels mismatch")

        output_dtype = cloth.dtype
        # Keep adapter math in fp32 while the frozen SDXL backbone may use fp16.
        with torch.autocast(device_type=cloth.device.type, enabled=False):
            dtype = self.cloth_in.weight.dtype
            original = cloth.to(dtype)
            c = self.cloth_in(self.cloth_norm(original))
            p = self.person_in(self.person_norm(person.to(dtype)))

            cq = self.cloth_queries.expand(c.shape[0], -1, -1)
            pq = self.person_queries.expand(p.shape[0], -1, -1)
            c_local = cq + self.cloth_extract(cq, c, c, need_weights=False)[0]
            p_local = pq + self.person_extract(pq, p, p, need_weights=False)[0]

            cn = self.cloth_local_norm(c_local)
            pn = self.person_local_norm(p_local)
            c_aligned = c_local + self.cloth_cross(cn, pn, pn, need_weights=False)[0]
            p_aligned = p_local + self.person_cross(pn, cn, cn, need_weights=False)[0]
            slots = self.slot_norm(torch.cat([c_aligned, p_aligned], dim=1))

            decoded = self.spatial_decode(
                self.spatial_query_norm(c), slots, slots, need_weights=False
            )[0]
            decoded = decoded + self.spatial_ff(self.spatial_ff_norm(decoded))
            delta = self.delta_out(decoded)
            return (original + delta).to(output_dtype)
