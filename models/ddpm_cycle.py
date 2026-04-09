import torch
import torch.nn.functional as F
from torch import nn

from shared.utils import DotDict, extract, get_betas


class DDPM(nn.Module):
    def __init__(self, h: DotDict):
        super().__init__()
        self.h = h
        self.timesteps = h.timesteps
        self.beta_scheduler = h.beta_scheduler
        self.device = h.device

        self.betas = get_betas(self.timesteps, self.beta_scheduler).to(self.device)

        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.0)
        self.sqrt_recip_alphas = torch.sqrt(1.0 / self.alphas)

        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1. - self.alphas_cumprod)

        self.posterior_variance = self.betas * (1. - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)

    def q_sample(self, x_start, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x_start)

        sqrt_alphas_cumprod_t = extract(self.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_one_minus_alphas_cumprod_t = extract(
            self.sqrt_one_minus_alphas_cumprod, t, x_start.shape
        )

        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise, noise


    @torch.no_grad()
    def p_sample(self, model, cond, x, direction, t, t_index):
        betas_t = extract(self.betas, t, x.shape)
        sqrt_one_minus_alphas_cumprod_t = extract(
            self.sqrt_one_minus_alphas_cumprod, t, x.shape
        )
        sqrt_recip_alphas_t = extract(self.sqrt_recip_alphas, t, x.shape)

        # Equation 11 in the paper
        # Use our model (noise predictor) to predict the mean
        model_mean = sqrt_recip_alphas_t * (
                x - betas_t * model(x, t, direction, cond) / sqrt_one_minus_alphas_cumprod_t
        )

        if t_index == 0:
            return model_mean
        else:
            posterior_variance_t = extract(self.posterior_variance, t, x.shape)
            noise = torch.randn_like(x)
            # Algorithm 2 line 4:
            return model_mean + torch.sqrt(posterior_variance_t) * noise

    @torch.no_grad()
    def p_sample_loop(self, model, cond, direction):
        b = cond.shape[0]
        # start from pure noise (for each example in the batch)
        img = torch.randn_like(cond)
        imgs = []

        for i in reversed(range(0, self.timesteps)):
            img = self.p_sample(model, cond, img, direction, torch.full((b,), i, device=self.device, dtype=torch.long), i)
            imgs.append(img)

        return imgs

    @torch.no_grad()
    def sample(self, model, cond, direction):
        return self.p_sample_loop(model, cond, direction)
