import argparse
import os

import numpy as np
import torch
from einops import rearrange
from matplotlib import pyplot as plt
from torch.utils.data import DataLoader
from torchvision.utils import make_grid
from tqdm import tqdm

from models.dataset_eval import EvalDatasetCycle, get_test_transforms
from models.ddpm_cycle import DDPM
from models.unet_cycle import Unet
from shared.utils import load_config, DotDict, get_files, exists


def seed_everything(seed=42):
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True


def get_model(cfg_unet: DotDict, cfg_ddpm: DotDict, device: str):
    ddpm = DDPM(cfg_ddpm).to(device)
    unet = Unet(cfg_unet.model).to(device)
    unet.load_model(cfg_unet.path, device=device)
    return ddpm, unet

def plot_generation_grid(cell_size, all_images, path, title):
    imgs_bt = torch.stack(all_images, dim=1)
    b, t = imgs_bt.shape[:2]

    imgs = rearrange(imgs_bt, 'b t c h w -> (b t) c h w')

    grid = make_grid(
        imgs,
        nrow=t,
        normalize=True,
        value_range=(-1, 1)
    )

    grid = rearrange(grid, 'c h w -> h w c').cpu().numpy()

    fig, ax = plt.subplots(figsize=(t * cell_size, b * cell_size))
    ax.imshow(grid)
    ax.axis("off")

    ax.set_title(title, fontsize=18, fontweight="bold", pad=40)

    col_width = grid.shape[1] / t

    for i in range(t):
        x = (i + 0.5) * col_width

        label = "cond" if i == 0 else f"gen_{i}"

        ax.text(
            x,
            -5,
            label,
            ha="center",
            va="bottom",
            fontsize=15,
            fontweight="bold"
        )

    plt.savefig(path, bbox_inches="tight", pad_inches=0.2)
    plt.close()

def get_cond_value(cond, cond_value):
    if not exists(cond_value):
        return cond

    if cond_value == 0:
        cond = torch.zeros_like(cond)
    elif cond_value == 1:
        cond = torch.ones_like(cond)
    elif cond_value == 2: # red
        cond = torch.zeros_like(cond)
        cond[:, 0, :, :] = 1
    elif cond_value == 3: # green
        cond = torch.zeros_like(cond)
        cond[:, 1, :, :] = 1
    elif cond_value == 4: # blue
        cond = torch.zeros_like(cond)
        cond[:, 2, :, :] = 1
    else:
        raise f"cond_value={cond_value} not handled yet"

    return cond

def eval_model(h: DotDict):
    device = h.model.device
    name = h.model.name
    direction = h.model.direction
    cond_value = getattr(h.model, "cond_value", None)
    for (ddpm_cfg, unet_cfg, data_cfg) in tqdm(zip(h.ddpm, h.unet, h.data), total=len(h.ddpm)):
        # =========================
        # Load model
        # =========================
        ddpm_cfg = DotDict(ddpm_cfg)
        unet_cfg = DotDict(unet_cfg)
        ddpm, unet = get_model(unet_cfg, ddpm_cfg, device)

        d = DotDict(data_cfg)

        # =========================
        # Dataset
        # =========================
        paths = get_files(d.files_list, d.files_folder, d.ext)
        transforms = get_test_transforms(image_size=d.image_size)

        dataset = EvalDatasetCycle(paths, direction, d.nb_images, transforms=transforms)
        dataloader = DataLoader(dataset, batch_size=d.nb_images)

        cond, dto = next(iter(dataloader))
        cond = cond.to(device)
        dto = dto.to(device)
        cond = get_cond_value(cond, cond_value)



        # =========================
        # Générations
        # =========================
        all_images = [cond]

        for _ in tqdm(range(d.to_generate)):
            generated = ddpm.sample(unet, cond, dto)[-1]
            all_images.append(generated)

        # =========================
        # Output path
        # =========================
        os.makedirs(d.output_folder, exist_ok=True)

        save_path = os.path.join(
            d.output_folder,
            f"{d.prefix}_grid.png"
        )

        # =========================
        # Plot
        # =========================
        plot_generation_grid(
            cell_size=d.cell_size,
            all_images=all_images,
            path=save_path,
            title=f"{name.upper()} | DirTo={direction} | {d.name} | {ddpm_cfg.beta_scheduler} | T={ddpm_cfg.timesteps}"
        )

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Eval Model")
    parser.add_argument('--config',
                        type=str,
                        default="configs/eval.yaml",
                        help='Configuration file')
    args = parser.parse_args()
    args = load_config(args.config)
    seed_everything()
    eval_model(args)