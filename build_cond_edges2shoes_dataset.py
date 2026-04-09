import argparse
import os

import numpy as np
import torch
from PIL import Image
from einops import rearrange
from matplotlib import pyplot as plt
from torch.utils.data import DataLoader
from torchvision.utils import make_grid
from tqdm import tqdm

from models.dataset_edges2shoes import get_edges2shoes_images, get_train_valid_transforms, Edges2ShoesDataset
from shared.utils import load_config, DotDict


def get_test_paths(cfg: DotDict):
    # =========================
    # Load all images
    # =========================
    image_paths = get_edges2shoes_images(cfg.files_list, cfg.files_folder, cfg.ext)

    # =========================
    # Reproductibilité
    # =========================
    image_paths = sorted(image_paths)

    rng = np.random.RandomState(cfg.seed)
    rng.shuffle(image_paths)
    # =========================
    # Split test (taille fixe)
    # =========================
    test_size = cfg.test_size
    assert test_size < len(image_paths), f"test_size[{test_size}] trop grand"

    test_paths = image_paths[:test_size]

    return test_paths


def build_cond_test_split(cfg: DotDict):
    data = cfg.data
    test_paths = get_test_paths(data)

    # dossiers de sortie
    edge_dir = os.path.join(data.output_folder, "edges")
    shoe_dir = os.path.join(data.output_folder, "shoes")

    os.makedirs(edge_dir, exist_ok=True)
    os.makedirs(shoe_dir, exist_ok=True)

    for path in tqdm(test_paths, total=len(test_paths)):
        img = Image.open(path).convert("RGB")
        w, h = img.size

        # split
        edge = img.crop((0, 0, w // 2, h))
        shoe = img.crop((w // 2, 0, w, h))

        # nom de base (sans extension)
        base_name = os.path.splitext(os.path.basename(path))[0]

        # sauvegarde
        edge.save(os.path.join(edge_dir, f"{base_name}_edge.jpg"))
        shoe.save(os.path.join(shoe_dir, f"{base_name}_shoe.jpg"))



def plot_cond_target_square_grid(cond, target, cell_size, path, title):
    """
    cond, target: [B, C, H, W]
    Grid: n x n blocs, chaque bloc = (cond, target)
    """

    b = cond.shape[0]
    n = int(np.sqrt(b))
    assert n * n == b, "Le nombre d'images doit être un carré parfait"

    # ================================
    # Construire les paires (cond, target)
    # ================================
    pairs = torch.stack([cond, target], dim=1)  # [B, 2, C, H, W]

    # ================================
    # Réorganiser en grille n x n
    # ================================
    pairs = rearrange(pairs, '(i j) t c h w -> i j t c h w', i=n, j=n)

    # concat cond et target horizontalement (dans chaque bloc)
    pairs = rearrange(pairs, 'i j t c h w -> i j (t c) h w')

    # remettre en batch
    imgs = rearrange(pairs, 'i j c h w -> (i j) c h w')

    # ================================
    # GRID
    # ================================
    grid = make_grid(
        imgs,
        nrow=n,  # n blocs par ligne
        normalize=True,
        value_range=(-1, 1)
    )

    grid = rearrange(grid, 'c h w -> h w c').cpu().numpy()

    fig, ax = plt.subplots(figsize=(n * cell_size * 2, n * cell_size))
    ax.imshow(grid)
    ax.axis("off")

    ax.set_title(title, fontsize=18, fontweight="bold", pad=40)

    # ================================
    # TITRES (cond / target répétés)
    # ================================
    total_cols = n * 2
    col_width = grid.shape[1] / total_cols

    for j in range(n):
        for k, label in enumerate(["cond", "target"]):
            col_idx = j * 2 + k
            x = (col_idx + 0.5) * col_width

            ax.text(
                x,
                -5,
                label,
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold"
            )

    plt.savefig(path, bbox_inches="tight", pad_inches=0.2)
    plt.close()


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


def sample_edges2shoes(cfg: DotDict):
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

    dataset = Edges2ShoesDataset(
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

    os.makedirs(data.output_folder, exist_ok=True)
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
                        default="configs/build_cond_edges2shoes.yaml",
                        help='Configuration file')
    args = parser.parse_args()
    args = load_config(args.config)
    if "build" in args.mode:
        build_cond_test_split(args)

    if "sample" in args.mode:
        sample_edges2shoes(args)