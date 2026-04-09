import json
from inspect import isfunction
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from einops import rearrange
from torch import nn


def get_files_from_list(list_file):
    with open(list_file, "r") as f:
        return [line.strip() for line in f if line.strip()]

def get_files_from_dir(directory, ext):
    return sorted(str(p) for p in Path(directory).glob(f"*{ext}"))

def get_files(files_list: str, files_folder: str, ext: str):
    result = []
    files_list = files_list.strip()
    files_folder = files_folder.strip()
    if files_list != "":
        result = get_files_from_list(files_list)
    elif files_folder != "":
        result = get_files_from_dir(files_folder, ext)
    return result

def get_project_name(path):
    return ".".join(Path(path).parts[1:])

class DotDict(dict):
    def __getattr__(self, key):
        if key in self:
            value = self[key]
            if isinstance(value, dict) and not isinstance(value, DotDict):
                value = DotDict(value)
                self[key] = value
            return value
        raise AttributeError(key)

    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__

class EarlyStopping:
    def __init__(self, h: DotDict):
        """
        criteria = {
            "val_l1": "min",
            "val_gan": "min",
            "val_psnr": "max"
        }
        """
        self.patience = h.patience
        self.criteria = h.criteria

        self.best = {
            name: float("inf") if mode == "min" else -float("inf")
            for name, mode in self.criteria.items()
        }

        self.counter = 0

    def step(self, metrics: DotDict):

        improved = False

        for name, mode in self.criteria.items():

            value = metrics[name]

            if mode == "min" and value < self.best[name]:
                self.best[name] = value
                improved = True

            elif mode == "max" and value > self.best[name]:
                self.best[name] = value
                improved = True

        if improved:
            self.counter = 0
            return False

        self.counter += 1
        return self.counter >= self.patience


def load_config(path):
    with open(path, "r") as f:
        config_dict = yaml.safe_load(f)
    return DotDict(config_dict)

def load_json(path):
    """
    Charge un fichier json
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    return data

def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def get_activation_fn(act_name):
    if act_name == "tanh":
        act = nn.Tanh()
    elif act_name == "sigmoid":
        act = nn.Sigmoid()
    else:
        raise ValueError("activation not defined")

    return act

def get_fidelity_loss(c, c_hat, methods=None):
    if methods is None:
        methods = ["l1", "l2"]

    loss = 0
    if "l1" in methods:
        loss += F.l1_loss(c, c_hat)

    if "l2" in methods:
        loss += F.mse_loss(c, c_hat)
    return loss

def normalize_minus1_to_1(t):
    return (t * 2) - 1

def clamp_tensor_minus_1_to_1(t):
    return clamp_tensor(t, -1.0, 1.0)

def clamp_tensor_0_to_1(t):
    return clamp_tensor(t, 0.0, 1.0)

def clamp_tensor(t, a, b):
    return torch.clamp(t, a, b)

def unnormalize(t):
    return (t + 1) / 2

def chw_to_hwc(t):
    t = rearrange(t, "c h w -> h w c")
    return t

def scale_to_255(t):
    return t * 255.0

def to_numpy_uint8(t):
    return t.detach().cpu().numpy().astype(np.uint8)

def denormalize(x):
    x = unnormalize(x)
    return clamp_tensor_0_to_1(x)


###########################################################
#                   FROM CODE                             #
###########################################################

def exists(x):
    return x is not None

def default(val, d):
    if exists(val):
        return val
    return d() if isfunction(d) else d


def num_to_groups(num, divisor):
    groups = num // divisor
    remainder = num % divisor
    arr = [divisor] * groups
    if remainder > 0:
        arr.append(remainder)
    return arr


def cosine_beta_schedule(timesteps, s=0.008):
    """
    cosine schedule as proposed in https://arxiv.org/abs/2102.09672
    """
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * torch.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    # betas = torch.clamp(betas, 0.0001, 0.9999)
    betas = torch.clamp(betas, 0.0001, 0.02)
    return betas

def linear_beta_schedule(timesteps):
    beta_start = 0.0001
    beta_end = 0.02
    return torch.linspace(beta_start, beta_end, timesteps)

def quadratic_beta_schedule(timesteps):
    beta_start = 0.0001
    beta_end = 0.02
    return torch.linspace(beta_start**0.5, beta_end**0.5, timesteps) ** 2

def sigmoid_beta_schedule(timesteps):
    beta_start = 0.0001
    beta_end = 0.02
    betas = torch.linspace(-6, 6, timesteps)
    return torch.sigmoid(betas) * (beta_end - beta_start) + beta_start

def get_betas(timesteps, method="linear"):
    if method == "linear":
        return linear_beta_schedule(timesteps)
    elif method == "quadratic":
        return quadratic_beta_schedule(timesteps)
    elif method == "sigmoid":
        return sigmoid_beta_schedule(timesteps)
    elif method == "cosine":
        return cosine_beta_schedule(timesteps, s=0.008)
    else:
        raise ValueError("method not defined")


def extract(a, t, x_shape):
    t = t.to(a.device)
    out = a[t]
    return rearrange(out, "b -> b" + " 1" * (len(x_shape) - 1))




def p_losses(noise, predicted_noise, loss_type="l1"):
    if loss_type == 'l1':
        loss = F.l1_loss(noise, predicted_noise)
    elif loss_type == 'l2':
        loss = F.mse_loss(noise, predicted_noise)
    elif loss_type == "huber":
        loss = F.smooth_l1_loss(noise, predicted_noise)
    else:
        raise NotImplementedError()

    return loss
