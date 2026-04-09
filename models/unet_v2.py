import torch
from einops.layers.torch import Rearrange
from torch import nn

from models.attention_cross import LinearAttention, Attention
from models.normalization_v1 import PreNorm
from models.position_embedding import SinusoidalPositionEmbeddings
from models.residual import Residual
from models.resnet_v1 import ResnetBlock
from shared.utils import default, DotDict, exists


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

class ConditionEncoder(nn.Module):
    def __init__(self, dim, dim_mults=(1, 2, 4, 8), channels=3):
        super().__init__()

        dims = [dim, *map(lambda m: dim * m, dim_mults)]
        in_out = list(zip(dims[:-1], dims[1:]))

        self.init_conv = nn.Conv2d(channels, dim, 3, padding=1)

        self.downs = nn.ModuleList([])

        for ind, (dim_in, dim_out) in enumerate(in_out):
            is_last = ind >= (len(in_out) - 1)

            self.downs.append(
                nn.ModuleList([
                    nn.Conv2d(dim_in, dim_in, 3, padding=1),
                    nn.SiLU(),
                    Downsample(dim_in, dim_out)
                    if not is_last else nn.Conv2d(dim_in, dim_out, 3, padding=1),
                ])
            )

    def forward(self, cond):
        feats = []

        x = self.init_conv(cond)
        feats.append(x)  # niveau 0

        for conv, act, down in self.downs:
            x = act(conv(x))
            x = down(x)
            feats.append(x)

        return feats  # [c0, c1, c2, c3, c4]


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

        # ===== INIT =====
        input_channels = self.channels
        init_dim = default(self.init_dim, self.dim)
        self.init_conv = nn.Conv2d(input_channels, init_dim, 1)

        dims = [init_dim, *map(lambda m: self.dim * m, self.dim_mults)]
        in_out = list(zip(dims[:-1], dims[1:]))

        # ===== CONDITION ENCODER =====
        self.cond_encoder = (
            ConditionEncoder(self.dim, self.dim_mults, self.channels)
            if self.condition else None
        )

        # ===== TIME =====
        time_dim = self.dim * 4

        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(self.dim),
            nn.Linear(self.dim, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim),
        )

        # ===== DOWN =====
        self.downs = nn.ModuleList([])
        self.ups = nn.ModuleList([])

        num_resolutions = len(in_out)

        for ind, (dim_in, dim_out) in enumerate(in_out):
            is_last = ind >= (num_resolutions - 1)

            cond_dim_level = dims[ind] if self.condition else None

            self.downs.append(
                nn.ModuleList([
                    ResnetBlock(dim_in, dim_in, time_emb_dim=time_dim, cond_dim=cond_dim_level, groups=self.resnet_block_groups),
                    ResnetBlock(dim_in, dim_in, time_emb_dim=time_dim, cond_dim=cond_dim_level, groups=self.resnet_block_groups),
                    Residual(PreNorm(dim_in, LinearAttention(dim_in, cond_dim_level))),
                    Downsample(dim_in, dim_out)
                    if not is_last else nn.Conv2d(dim_in, dim_out, 3, padding=1),
                ])
            )

        # ===== MID =====
        mid_dim = dims[-1]
        cond_dim_mid = mid_dim if self.condition else None

        self.mid_block1 = ResnetBlock(mid_dim, mid_dim, time_emb_dim=time_dim, cond_dim=cond_dim_mid, groups=self.resnet_block_groups)
        self.mid_attn = Residual(PreNorm(mid_dim, Attention(mid_dim, cond_dim_mid)))
        self.mid_block2 = ResnetBlock(mid_dim, mid_dim, time_emb_dim=time_dim, cond_dim=cond_dim_mid, groups=self.resnet_block_groups)

        # ===== UP =====
        for ind, (dim_in, dim_out) in enumerate(reversed(in_out)):
            is_last = ind == (len(in_out) - 1)

            cond_dim_level = dims[-(ind + 2)] if self.condition else None

            self.ups.append(
                nn.ModuleList([
                    ResnetBlock(dim_out + dim_in, dim_out, time_emb_dim=time_dim, cond_dim=cond_dim_level, groups=self.resnet_block_groups),
                    ResnetBlock(dim_out + dim_in, dim_out, time_emb_dim=time_dim, cond_dim=cond_dim_level, groups=self.resnet_block_groups),
                    Residual(PreNorm(dim_out, LinearAttention(dim_out, cond_dim_level))),
                    Upsample(dim_out, dim_in)
                    if not is_last else nn.Conv2d(dim_out, dim_in, 3, padding=1),
                ])
            )

        # ===== FINAL =====
        self.out_dim = default(self.out_dim, self.channels)

        cond_dim_final = init_dim if self.condition else None

        self.final_res_block = ResnetBlock(self.dim * 2, self.dim, time_emb_dim=time_dim, cond_dim=cond_dim_final, groups=self.resnet_block_groups)
        self.final_conv = nn.Conv2d(self.dim, self.out_dim, 1)

    def forward(self, x, time, cond=None):

        if self.condition:
            assert exists(cond), "cond requis en mode conditionnel"

        cond_feats = self.cond_encoder(cond) if self.condition else None

        x = self.init_conv(x)
        r = x.clone()

        t = self.time_mlp(time)

        h = []

        # ===== DOWN =====
        for i, (block1, block2, attn, downsample) in enumerate(self.downs):
            cond_i = cond_feats[i] if exists(cond_feats) else None

            x = block1(x, t, cond_i)
            h.append(x)

            x = block2(x, t, cond_i)
            x = attn(x, cond_i)
            h.append(x)

            x = downsample(x)

        # ===== MID =====
        cond_mid = cond_feats[-1] if exists(cond_feats) else None

        x = self.mid_block1(x, t, cond_mid)
        x = self.mid_attn(x, cond_mid)
        x = self.mid_block2(x, t, cond_mid)

        # ===== UP =====
        for i, (block1, block2, attn, upsample) in enumerate(self.ups):
            cond_i = cond_feats[-(i + 2)] if exists(cond_feats) else None

            x = torch.cat((x, h.pop()), dim=1)
            x = block1(x, t, cond_i)

            x = torch.cat((x, h.pop()), dim=1)
            x = block2(x, t, cond_i)
            x = attn(x, cond_i)

            x = upsample(x)

        # ===== FINAL =====
        cond_final = cond_feats[0] if exists(cond_feats) else None

        x = torch.cat((x, r), dim=1)
        x = self.final_res_block(x, t, cond_final)

        return self.final_conv(x)

    def get_nb_parameters(self):
        return sum(p.numel() for p in self.parameters()) / 1e6

    def load_model(self, path, device="cuda"):
        checkpoint = torch.load(path, map_location=device)
        self.load_state_dict(checkpoint["model"])



def check(dim=64):
    h = DotDict()
    h.dim = dim
    h.init_dim = None
    h.out_dim = None
    h.dim_mults = (1, 2, 4, 8)
    h.channels = 3
    h.condition = True
    h.resnet_block_groups = 4
    device = "cpu"
    timesteps = 500
    n = 1
    m = Unet(h).to(device)
    nb_params = m.get_nb_parameters()
    x = torch.randn(n, h.channels, h.dim, h.dim)
    cond = torch.rand_like(x)
    t = torch.randint(0, timesteps, (n,), device=device)
    pred_noise = m(x, t, cond)

    print(f"Model params: {nb_params: .2f} M")
    print(f"Noise: {x.shape}, Predicted noise: {pred_noise.shape}")




