import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from einops import rearrange
from matplotlib import pyplot as plt
from torch.utils.data import DataLoader
from torchvision.utils import make_grid
from tqdm import tqdm

from models.dataset_celeba_hp import get_celeba_hq_images, is_male, is_female, get_train_valid_transforms, CelebaDataset
from models.dataset_edges2shoes import get_edges2shoes_images
from shared.utils import DotDict, load_config


def build_cond_celeba_hq_split(cfg: DotDict):

    # =========================
    # Load images
    # =========================
    image_paths = get_celeba_hq_images(cfg.files_list, cfg.files_folder, cfg.ext)
    image_paths = sorted(image_paths)

    # =========================
    # Split male / female
    # =========================
    male_paths = [p for p in image_paths if is_male(p)]
    female_paths = [p for p in image_paths if is_female(p)]

    rng = np.random.RandomState(cfg.seed)
    rng.shuffle(male_paths)
    rng.shuffle(female_paths)

    # =========================
    # Duplication pour équilibrer
    # =========================
    if len(male_paths) > len(female_paths):
        diff = len(male_paths) - len(female_paths)
        extra = rng.choice(female_paths, size=diff, replace=True)
        female_paths = female_paths + list(extra)

    elif len(female_paths) > len(male_paths):
        diff = len(female_paths) - len(male_paths)
        extra = rng.choice(male_paths, size=diff, replace=True)
        male_paths = male_paths + list(extra)

    # =========================
    # Maintenant même taille
    # =========================
    assert len(male_paths) == len(female_paths)

    n = len(male_paths)

    # =========================
    # Output dir
    # =========================
    save_dir = Path(cfg.output_folder)
    save_dir.mkdir(parents=True, exist_ok=True)

    # =========================
    # Build pairs
    # =========================
    for i in tqdm(range(n), total=n):

        male_img = Image.open(male_paths[i]).convert("RGB")
        female_img = Image.open(female_paths[i]).convert("RGB")

        # =========================
        # Resize si tailles différentes
        # =========================
        if male_img.size != female_img.size:
            female_img = female_img.resize(male_img.size)

        w, h = male_img.size

        # =========================
        # Create combined image
        # =========================
        combined = Image.new("RGB", (2 * w, h))

        # A | B
        combined.paste(male_img, (0, 0))     # cond
        combined.paste(female_img, (w, 0))   # target

        # =========================
        # Save
        # =========================
        filename = f"{i+1:05d}_AB.{cfg.ext}"
        combined.save(save_dir / filename)

    print(f"Saved {n} paired images to {save_dir}")


def build_cond_celeba_hq_dataset(cfg: DotDict):
    data = DotDict(cfg.data)
    build_cond_celeba_hq_split(data.train)
    build_cond_celeba_hq_split(data.valid)

def plot_square_grid(images, nb_rows, cell_size, path, title):

    grid = make_grid(
        images,
        nrow=nb_rows,
        normalize=True,
        value_range=(-1, 1)
    )

    grid = rearrange(grid, 'c h w -> h w c').cpu().numpy()

    fig, ax = plt.subplots(figsize=(nb_rows * cell_size, nb_rows * cell_size))
    ax.imshow(grid)
    ax.axis("off")

    ax.set_title(title, fontsize=22, fontweight="bold", pad=60)

    # ================================
    # TITRES colonnes
    # ================================
    col_width = grid.shape[1] / nb_rows

    for i in range(nb_rows):
        label = "cond" if i % 2 == 0 else "target"
        x = (i + 0.5) * col_width

        ax.text(
            x,
            -5,
            label,
            ha="center",
            va="bottom",
            fontsize=18,
            fontweight="bold"
        )

    plt.savefig(path, bbox_inches="tight", pad_inches=0.2)
    plt.close()


def sample_celeba_hq(cfg: DotDict):
    data = cfg.sample

    image_paths = get_edges2shoes_images(
        data.files_list, data.files_folder, data.ext
    )
    image_paths = sorted(image_paths)

    rng = np.random.RandomState(data.seed)
    rng.shuffle(image_paths)

    nb_images = data.nb_rows ** 2
    nb_pairs = nb_images // 2

    paths = image_paths[:nb_pairs]

    transforms = get_train_valid_transforms(image_size=data.image_size)

    dataset = CelebaDataset(
        paths,
        transforms.valid.cond,
        transforms.valid.target,
        data.pct,
        data.direction
    )

    loader = DataLoader(dataset, batch_size=nb_pairs)

    cond, target = next(iter(loader))  # [b, C, H, W]

    # ================================
    # Réorganisation cond, target
    # ================================
    # interleave: cond1, target1, cond2, target2, ...
    images = torch.stack([cond, target], dim=1)   # [b, 2, C, H, W]
    images = rearrange(images, 'b t c h w -> (b t) c h w')  # [2*b, C, H, W]

    assert images.shape[0] == nb_images

    plot_square_grid(
        images,
        nb_rows=data.nb_rows,
        cell_size=data.cell_size,
        path=f"{data.output_folder}/{data.prefix}_{data.nb_rows}.png",
        title=f"{data.name} [{data.direction}]"
    )

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Build Cond CelebA-HP Dataset")
    parser.add_argument('--config',
                        type=str,
                        default="configs/build_cond_celeba_hq.yaml",
                        help='Configuration file')
    args = parser.parse_args()
    args = load_config(args.config)

    if "build" in args.mode:
        build_cond_celeba_hq_dataset(args)

    if "sample" in args.mode:
        sample_celeba_hq(args)