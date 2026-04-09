import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

from shared.utils import exists


class Attention(nn.Module):
    def __init__(self, dim, cond_dim=None, heads=4, dim_head=32):
        super().__init__()

        self.heads = heads
        self.scale = dim_head ** -0.5
        hidden_dim = heads * dim_head

        self.is_self = cond_dim is None

        if self.is_self:
            self.to_qkv = nn.Conv2d(dim, hidden_dim * 3, 1, bias=False)
        else:
            self.to_q = nn.Conv2d(dim, hidden_dim, 1, bias=False)
            self.to_k = nn.Conv2d(cond_dim, hidden_dim, 1, bias=False)
            self.to_v = nn.Conv2d(cond_dim, hidden_dim, 1, bias=False)

        self.to_out = nn.Conv2d(hidden_dim, dim, 1)

    def forward(self, x, cond=None):
        b, c, h, w = x.shape

        if self.is_self:
            qkv = self.to_qkv(x).chunk(3, dim=1)
            q, k, v = map(
                lambda t: rearrange(t, "b (h c) x y -> b h c (x y)", h=self.heads),
                qkv
            )
        else:
            assert exists(cond), f"[cond={cond}] not provided"

            if cond.shape[-2:] != (h, w):
                cond = F.interpolate(cond, size=(h, w), mode="nearest")

            q = self.to_q(x)
            k = self.to_k(cond)
            v = self.to_v(cond)

            q, k, v = map(
                lambda t: rearrange(t, "b (h c) x y -> b h c (x y)", h=self.heads),
                (q, k, v)
            )

        q = q * self.scale

        sim = torch.einsum("b h d i, b h d j -> b h i j", q, k)
        sim = sim - sim.amax(dim=-1, keepdim=True).detach()
        attn = sim.softmax(dim=-1)

        out = torch.einsum("b h i j, b h d j -> b h i d", attn, v)
        out = rearrange(out, "b h (x y) d -> b (h d) x y", x=h, y=w)

        return self.to_out(out)


class LinearAttention(nn.Module):
    def __init__(self, dim, cond_dim=None, heads=4, dim_head=32):
        super().__init__()

        self.heads = heads
        self.scale = dim_head ** -0.5
        hidden_dim = heads * dim_head

        self.is_self = cond_dim is None

        if self.is_self:
            self.to_qkv = nn.Conv2d(dim, hidden_dim * 3, 1, bias=False)
        else:
            self.to_q = nn.Conv2d(dim, hidden_dim, 1, bias=False)
            self.to_k = nn.Conv2d(cond_dim, hidden_dim, 1, bias=False)
            self.to_v = nn.Conv2d(cond_dim, hidden_dim, 1, bias=False)

        self.to_out = nn.Conv2d(hidden_dim, dim, 1)

    def forward(self, x, cond=None):
        b, c, h, w = x.shape

        if self.is_self:
            qkv = self.to_qkv(x).chunk(3, dim=1)
            q, k, v = map(
                lambda t: rearrange(t, "b (h c) x y -> b h c (x y)", h=self.heads),
                qkv
            )
        else:
            assert exists(cond), f"[cond={cond}] not provided"

            if cond.shape[-2:] != (h, w):
                cond = F.interpolate(cond, size=(h, w), mode="nearest")

            q = self.to_q(x)
            k = self.to_k(cond)
            v = self.to_v(cond)

            q, k, v = map(
                lambda t: rearrange(t, "b (h c) x y -> b h c (x y)", h=self.heads),
                (q, k, v)
            )

        q = q.softmax(dim=-2)
        k = k.softmax(dim=-1)
        q = q * self.scale

        context = torch.einsum("b h d n, b h e n -> b h d e", k, v)
        out = torch.einsum("b h d e, b h d n -> b h e n", context, q)

        out = rearrange(out, "b h c (x y) -> b (h c) x y", h=self.heads, x=h, y=w)

        return self.to_out(out)

