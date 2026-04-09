from functools import partial

import torch
import torch.nn.functional as F
from einops import rearrange, reduce
from torch import nn

from shared.utils import exists


class WeightStandardizedConv2d(nn.Conv2d):
    """
    https://arxiv.org/abs/1903.10520
    weight standardization purportedly works synergistically with group normalization
    """

    def forward(self, x):
        eps = 1e-5 if x.dtype == torch.float32 else 1e-3

        weight = self.weight
        mean = reduce(weight, "o ... -> o 1 1 1", "mean")
        var = reduce(weight, "o ... -> o 1 1 1", partial(torch.var, unbiased=False))
        normalized_weight = (weight - mean) * (var + eps).rsqrt()

        return F.conv2d(
            x,
            normalized_weight,
            self.bias,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )


class Block(nn.Module):
    def __init__(self, dim, dim_out, groups=8):
        super(Block, self).__init__()
        self.proj = WeightStandardizedConv2d(dim, dim_out, 3, padding=1)
        self.norm = nn.GroupNorm(groups, dim_out)
        self.act = nn.SiLU()

    def forward(self, x, scale_shift=None):
        x = self.proj(x)
        x = self.norm(x)

        if exists(scale_shift):
            scale, shift = scale_shift
            x = x * (scale + 1) + shift

        x = self.act(x)
        return x


class ResnetBlock(nn.Module):
    def __init__(
        self,
        dim,
        dim_out,
        *,
        time_emb_dim=None,
        cond_dim=None,
        groups=8
    ):
        super().__init__()

        self.cond_dim = cond_dim

        # ===== TIME =====
        self.time_mlp = (
            nn.Sequential(
                nn.SiLU(),
                nn.Linear(time_emb_dim, dim_out * 2)
            )
            if exists(time_emb_dim)
            else None
        )

        self.cond_mlp = (
            nn.Sequential(
                nn.Conv2d(cond_dim, cond_dim, 1),
                nn.SiLU(),
                nn.Conv2d(cond_dim, cond_dim, 1)
            )
            if exists(cond_dim)
            else None
        )

        input_dim = dim + (cond_dim if exists(cond_dim) else 0)

        self.block1 = Block(input_dim, dim_out, groups=groups)
        self.block2 = Block(dim_out, dim_out, groups=groups)

        self.res_conv = (
            nn.Conv2d(dim, dim_out, 1)
            if dim != dim_out
            else nn.Identity()
        )

    def forward(self, x, time_emb=None, cond_feat=None):
        scale_shift = None

        # ===== TIME =====
        if exists(self.time_mlp) and exists(time_emb):
            t = self.time_mlp(time_emb)
            t = rearrange(t, "b c -> b c 1 1")
            scale_shift = t.chunk(2, dim=1)

        # ===== CONDITION =====
        if exists(self.cond_mlp) and exists(cond_feat):
            if cond_feat.shape[-2:] != x.shape[-2:]:
                cond_feat = F.interpolate(cond_feat, size=x.shape[-2:])

            cond_feat = self.cond_mlp(cond_feat)

            h = torch.cat([x, cond_feat], dim=1)
        else:
            h = x

        # ===== BLOCKS =====
        h = self.block1(h, scale_shift=scale_shift)
        h = self.block2(h)

        return h + self.res_conv(x)


