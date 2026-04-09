from functools import partial

import torch
from torch import nn

from models.attention import LinearAttention, Attention
from models.normalization import PreNorm
from models.position_embedding import SinusoidalPositionEmbeddings
from models.residual import Residual
from models.resnet import ResnetBlock
from shared.utils import default, DotDict
from einops.layers.torch import Rearrange

def Upsample(dim, dim_out=None):
    return nn.Sequential(
        nn.Upsample(scale_factor=2, mode="nearest"),
        nn.Conv2d(dim, default(dim_out, dim), 3, padding=1),
    )


def Downsample(dim, dim_out=None):
    # No More Strided Convolutions or Pooling
    return nn.Sequential(
        Rearrange("b c (h p1) (w p2) -> b (c p1 p2) h w", p1=2, p2=2),
        nn.Conv2d(dim * 4, default(dim_out, dim), 1),
    )

class Unet(nn.Module):
    def __init__(self, h: DotDict):
        super().__init__()

        self.h = h
        self.dim = h.dim
        self.init_dim = getattr(h, "init_dim", None)
        self.out_dim = getattr(h, "out_dim", None)
        self.dim_mults = getattr(h, "dim_mults", (1, 2, 4, 8))
        self.channels = getattr(h, "channels", 3)
        self.condition = getattr(h, "condition", False)
        self.resnet_block_groups = getattr(h, "resnet_block_groups", 4)

        # input channels
        input_channels = self.channels * (2 if self.condition else 1)

        init_dim = default(self.init_dim, self.dim)
        self.init_conv = nn.Conv2d(input_channels, init_dim, 1, padding=0)

        dims = [init_dim, *map(lambda m: self.dim * m, self.dim_mults)]
        in_out = list(zip(dims[:-1], dims[1:]))

        block_klass = partial(ResnetBlock, groups=self.resnet_block_groups)

        # time embedding
        time_dim = self.dim * 4

        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(self.dim),
            nn.Linear(self.dim, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim),
        )

        # direction embedding
        self.direction_emb = nn.Embedding(2, time_dim)

        # downs
        self.downs = nn.ModuleList([])
        self.ups = nn.ModuleList([])
        num_resolutions = len(in_out)

        for ind, (dim_in, dim_out) in enumerate(in_out):
            is_last = ind >= (num_resolutions - 1)

            self.downs.append(
                nn.ModuleList(
                    [
                        block_klass(dim_in, dim_in, time_emb_dim=time_dim),
                        block_klass(dim_in, dim_in, time_emb_dim=time_dim),
                        Residual(PreNorm(dim_in, LinearAttention(dim_in))),
                        Downsample(dim_in, dim_out)
                        if not is_last
                        else nn.Conv2d(dim_in, dim_out, 3, padding=1),
                    ]
                )
            )

        # middle
        mid_dim = dims[-1]
        self.mid_block1 = block_klass(mid_dim, mid_dim, time_emb_dim=time_dim)
        self.mid_attn = Residual(PreNorm(mid_dim, Attention(mid_dim)))
        self.mid_block2 = block_klass(mid_dim, mid_dim, time_emb_dim=time_dim)

        # ups
        for ind, (dim_in, dim_out) in enumerate(reversed(in_out)):
            is_last = ind == (len(in_out) - 1)

            self.ups.append(
                nn.ModuleList(
                    [
                        block_klass(dim_out + dim_in, dim_out, time_emb_dim=time_dim),
                        block_klass(dim_out + dim_in, dim_out, time_emb_dim=time_dim),
                        Residual(PreNorm(dim_out, LinearAttention(dim_out))),
                        Upsample(dim_out, dim_in)
                        if not is_last
                        else nn.Conv2d(dim_out, dim_in, 3, padding=1),
                    ]
                )
            )

        self.out_dim = default(self.out_dim, self.channels)

        self.final_res_block = block_klass(self.dim * 2, self.dim, time_emb_dim=time_dim)
        self.final_conv = nn.Conv2d(self.dim, self.out_dim, 1)

    def forward(self, x, time, direction, x_self_cond=None):
        # condition
        if self.condition:
            x_self_cond = default(x_self_cond, lambda: torch.zeros_like(x))
            x = torch.cat((x_self_cond, x), dim=1)

        x = self.init_conv(x)
        r = x.clone()

        # time embedding
        t = self.time_mlp(time)

        # direction embedding
        direction = direction.long()
        d = self.direction_emb(direction)

        # fusion
        t = t + d

        h = []

        # down
        for block1, block2, attn, downsample in self.downs:
            x = block1(x, t)
            h.append(x)

            x = block2(x, t)
            x = attn(x)
            h.append(x)

            x = downsample(x)

        # middle
        x = self.mid_block1(x, t)
        x = self.mid_attn(x)
        x = self.mid_block2(x, t)

        # up
        for block1, block2, attn, upsample in self.ups:
            x = torch.cat((x, h.pop()), dim=1)
            x = block1(x, t)

            x = torch.cat((x, h.pop()), dim=1)
            x = block2(x, t)
            x = attn(x)

            x = upsample(x)

        x = torch.cat((x, r), dim=1)

        x = self.final_res_block(x, t)
        return self.final_conv(x)

    def load_model(self, path, device="cuda"):
        checkpoint = torch.load(path, map_location=device)
        self.load_state_dict(checkpoint["model"])
