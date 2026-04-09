import argparse
import os

import torch
from einops import rearrange
from matplotlib import pyplot as plt
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from torchvision.utils import make_grid
from tqdm import tqdm

from models.dataset_celeba_hp import get_train_valid_transforms, CelebaDataset, get_celeba_hq_images
from models.dataset_edges2shoes import get_edges2shoes_images, Edges2ShoesDataset
from models.ddpm import DDPM
from shared.utils import load_config, DotDict


def get_ddpm(cfg: DotDict, ts):
    h = DotDict(cfg)
    h.timesteps = ts
    m = DDPM(h).to(h.device)
    return m

def check_ddpm(m: DDPM):
    print("\n" + "="*50)
    print(f"Checking DDPM | scheduler={m.beta_scheduler} | timesteps={m.timesteps}")
    print("="*50)

    betas = m.betas
    alphas = m.alphas
    alphas_cumprod = m.alphas_cumprod
    ts = m.timesteps

    # -------------------------------------------------
    # 1. Basic stats
    # -------------------------------------------------
    print("\n[1] Basic stats")
    print(f"betas     min/max : {betas.min().item():.6f} / {betas.max().item():.6f}")
    print(f"alphas    min/max : {alphas.min().item():.6f} / {alphas.max().item():.6f}")
    print(f"alpha_bar start   : {alphas_cumprod[0].item():.6f}")
    print(f"alpha_bar end     : {alphas_cumprod[-1].item():.6f}")

    # -------------------------------------------------
    # 2. Stability checks
    # -------------------------------------------------
    print("\n[2] Stability checks")

    if betas.max() > 0.05:
        print("[WARNING] betas too large → risk of explosion")

    if alphas.min() < 1e-3:
        print("[WARNING] alphas too close to 0 → instability")

    if torch.isnan(betas).any():
        print("[ERROR] NaNs in betas")

    if torch.isnan(alphas).any():
        print("[ERROR] NaNs in alphas")

    if torch.isnan(alphas_cumprod).any():
        print("[ERROR] NaNs in alphas_cumprod")

    # -------------------------------------------------
    # 3. Monotonicity
    # -------------------------------------------------
    print("\n[3] Monotonicity")

    if not torch.all(betas[1:] >= betas[:-1]).item():
        print("[WARNING] betas not increasing")

    if not torch.all(alphas_cumprod[1:] <= alphas_cumprod[:-1]).item():
        print("[ERROR] alphas_cumprod not decreasing")

    # -------------------------------------------------
    # 4. Adaptive timestep probing
    # -------------------------------------------------
    print("\n[4] Noise progression")

    probe_ts = sorted({0, int(0.05 * ts), int(0.1 * ts), int(0.25 * ts), int(0.5 * ts), int(0.75 * ts), ts - 1})

    for t in probe_ts:
        t = min(max(t, 0), ts - 1)
        print(f"t={t:4d} → alpha_bar={alphas_cumprod[t].item():.6f}")

    # -------------------------------------------------
    # 5. Interpretation
    # -------------------------------------------------
    print("\n[5] Interpretation")

    early_t = min(int(0.1 * ts), ts - 1)
    mid_t = min(int(0.5 * ts), ts - 1)

    if alphas_cumprod[early_t] < 0.9:
        print("[WARNING] Too much noise too early")

    if alphas_cumprod[mid_t] < 0.3:
        print("[WARNING] Very aggressive noise in mid diffusion")

    if alphas_cumprod[-1] > 0.01:
        print("[WARNING] Not enough noise at final step")

    if alphas_cumprod[-1] < 1e-5:
        print("[WARNING] Extremely aggressive diffusion (risk instability)")

    # -------------------------------------------------
    # 6. Posterior variance
    # -------------------------------------------------
    print("\n[6] Posterior variance")

    pv = m.posterior_variance
    print(f"posterior_variance min/max : {pv.min().item():.6f} / {pv.max().item():.6f}")

    if (pv < 0).any():
        print("[ERROR] Negative posterior variance")

    if torch.isnan(pv).any():
        print("[ERROR] NaNs in posterior variance")

    # -------------------------------------------------
    # 7. Reverse stability (CRITICAL)
    # -------------------------------------------------
    print("\n[7] Reverse process stability")

    sra = m.sqrt_recip_alphas
    print(f"sqrt_recip_alphas max : {sra.max().item():.6f}")

    if sra.max() > 10:
        print("[WARNING] Potential explosion in reverse process")

    if sra.max() > 50:
        print("[ERROR] HIGH RISK: will produce black/white images")

    # -------------------------------------------------
    # 8. Final verdict
    # -------------------------------------------------
    print("\n[8] Verdict")

    if betas.max() <= 0.02 and alphas.min() > 1e-3:
        print("[OK] Scheduler looks stable")
    else:
        print("[WARNING] Scheduler likely unstable (see warnings)")

    print("="*50 + "\n")






def plot_timesteps_grid(cell_size, all_images, timesteps, path, title):

    # =========================
    # Stack → [b, t, c, h, w]
    # =========================
    imgs_bt = torch.stack(all_images, dim=1)
    b, t = imgs_bt.shape[:2]

    # =========================
    # Flatten avec rearrange
    # =========================
    imgs = rearrange(imgs_bt, 'b t c h w -> (b t) c h w')

    # =========================
    # Grid
    # =========================
    grid = make_grid(
        imgs,
        nrow=t,
        normalize=True,
        value_range=(-1, 1)
    )

    grid = rearrange(grid, 'c h w -> h w c').cpu().numpy()

    # =========================
    # Plot
    # =========================
    fig, ax = plt.subplots(figsize=(t * cell_size, b * cell_size))
    ax.imshow(grid)
    ax.axis("off")

    # =========================
    # Titre proche de l'image
    # =========================
    ax.set_title(
        title,
        fontsize=18,
        fontweight="bold",
        pad=40
    )

    # =========================
    # Titres colonnes
    # =========================
    col_width = grid.shape[1] / t

    for i in range(t):
        x = (i + 0.5) * col_width

        if i == 0:
            label = "cond"
        elif i == 1:
            label = "target"
        elif i == t - 1:
            label = "noise"
        else:
            label = f"t={timesteps[i-2]}"

        ax.text(
            x,
            -5,
            label,
            ha="center",
            va="bottom",
            fontsize=15,
            fontweight="bold"
        )

    # =========================
    # Save
    # =========================
    plt.savefig(path, bbox_inches="tight", pad_inches=0.3)
    plt.close()




def check_timesteps_celeba(cfg: DotDict):
    d = DotDict(cfg.data)

    # =========================
    # Dataset
    # =========================
    paths = get_celeba_hq_images(d.input_list, d.input_dir, d.ext)
    _, test_paths = train_test_split(
        paths,
        test_size=d.nb_images,
        shuffle=True,
        random_state=d.seed
    )

    transforms = get_train_valid_transforms(image_size=d.image_size)

    test_dataset = CelebaDataset(test_paths, transforms.valid.cond, transforms.valid.target, d.pct, d.direction)
    test_loader = DataLoader(test_dataset, batch_size=d.nb_images)

    cond, target = next(iter(test_loader))
    cond = cond.to(cfg.ddpm.device)
    target = target.to(cfg.ddpm.device)

    # =========================
    # Stockage images
    # =========================
    all_images = [cond, target]

    # Première colonne = image réelle

    # =========================
    # Forward diffusion
    # =========================
    for ts in tqdm(cfg.timesteps):
        t = torch.full((target.shape[0],), ts - 1, device=cond.device, dtype=torch.long)

        m = get_ddpm(cfg.ddpm, ts)
        check_ddpm(m)
        zt, _ = m.q_sample(target, t)

        all_images.append(zt)

    # =========================
    # Dernière colonne = bruit pur
    # =========================
    noise = torch.randn_like(target)
    all_images.append(noise)

    os.makedirs(d.output_dir, exist_ok=True)
    save_path = f"{d.output_dir}/grid_{d.nb_images}_sch_{cfg.ddpm.beta_scheduler}_{d.direction}.{d.ext}"
    plot_timesteps_grid(d.cell_size, all_images, cfg.timesteps, save_path, f"Scheduler: {cfg.ddpm.beta_scheduler}")


def check_timesteps_edges2shoes(cfg: DotDict):
    d = DotDict(cfg.data)

    # =========================
    # Dataset
    # =========================
    paths = get_edges2shoes_images(d.input_list, d.input_dir, d.ext)
    _, test_paths = train_test_split(
        paths,
        test_size=d.nb_images,
        shuffle=True,
        random_state=d.seed
    )

    transforms = get_train_valid_transforms(image_size=d.image_size)

    test_dataset = Edges2ShoesDataset(test_paths, transforms.valid.cond, transforms.valid.target, d.pct, d.direction)
    test_loader = DataLoader(test_dataset, batch_size=d.nb_images)

    cond, target = next(iter(test_loader))
    cond = cond.to(cfg.ddpm.device)
    target = target.to(cfg.ddpm.device)

    # =========================
    # Stockage images
    # =========================
    all_images = [cond, target]

    # Première colonne = image réelle

    # =========================
    # Forward diffusion
    # =========================
    for ts in tqdm(cfg.timesteps):
        t = torch.full((target.shape[0],), ts - 1, device=cond.device, dtype=torch.long)

        m = get_ddpm(cfg.ddpm, ts)
        check_ddpm(m)
        zt, _ = m.q_sample(target, t)

        all_images.append(zt)

    # =========================
    # Dernière colonne = bruit pur
    # =========================
    noise = torch.randn_like(target)
    all_images.append(noise)

    os.makedirs(d.output_dir, exist_ok=True)
    save_path = f"{d.output_dir}/grid_{d.nb_images}_sch_{cfg.ddpm.beta_scheduler}_{d.direction}.{d.ext}"
    plot_timesteps_grid(d.cell_size, all_images, cfg.timesteps, save_path, f"Scheduler: {cfg.ddpm.beta_scheduler}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Check Timesteps")
    parser.add_argument('--config',
                        type=str,
                        default="configs/check_timesteps_celeba_hq.yaml",
                        help='Configuration file')
    args = parser.parse_args()
    args = load_config(args.config)

    if args.data.name == "celeba_hq":
        check_timesteps_celeba(args)

    if args.data.name == "edges2shoes":
        check_timesteps_edges2shoes(args)