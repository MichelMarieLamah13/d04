import glob
import os
import time

import torch
from einops import rearrange
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from torch import nn
from torchvision.utils import make_grid

from models.ddpm_cycle import DDPM
from models.kid_metric import KidMetric
from models.unet_cycle import Unet
from shared.utils import DotDict, p_losses, denormalize


class Trainer(nn.Module):

    def __init__(self, h: DotDict):
        super().__init__()

        self.h = h
        self.device = h.model.device

        # =========================
        # MODEL
        # =========================
        self.model = Unet(h.unet).to(self.device)
        self.channels = h.unet.channels
        self.image_size = h.dataloader.image_size

        self.ddpm = DDPM(h.ddpm)

        # =========================
        # OPTIMIZER
        # =========================
        self.optim = torch.optim.Adam(
            self.model.parameters(),
            lr=h.optimizer.learning_rate,
            betas=(h.optimizer.beta1, h.optimizer.beta2)
        )

        self.scheduler = torch.optim.lr_scheduler.ExponentialLR(
            self.optim, gamma=h.optimizer.gamma
        )

        # =========================
        # TRAIN PARAMS
        # =========================
        self.num_epochs = h.training.number_epochs
        self.print_idx = h.training.print_idx

        self.loss_type = h.training.loss_type
        self.kidm = KidMetric(device=self.device)

        print(
            f"{time.strftime('%m-%d %H:%M:%S')} Model parameters = {self.get_nb_parameters():.2f} M",
            flush=True
        )

    # =====================================================
    # PARAM COUNT
    # =====================================================
    def get_nb_parameters(self):
        return sum(p.numel() for p in self.model.parameters()) / 1e6


    # =====================================================
    # DIFFUSION LOSS
    # =====================================================
    def get_loss(self, cond, x, direction):

        b = x.shape[0]

        # timestep
        t = torch.randint(
            0, self.ddpm.timesteps, (b,), device=self.device
        )

        # bruit
        noise = torch.randn_like(x)

        # forward diffusion
        z_t, noise = self.ddpm.q_sample(x, t, noise)

        # prédiction
        pred_noise = self.model(z_t, t, direction, cond)

        # loss (L2)
        loss = p_losses(pred_noise, noise, self.loss_type)

        return loss


    # =====================================================
    # TRAIN STEP
    # =====================================================
    def train_step(self, cond, x, direction):

        loss = self.get_loss(cond, x, direction)

        self.optim.zero_grad()
        loss.backward()
        self.optim.step()

        return loss.item()

    # =====================================================
    # TRAIN LOOP
    # =====================================================
    def train_model(self, epoch, global_step, loader, ex):

        self.train()

        total_loss = 0.0
        n = 0

        for step, (cond, target, direction) in enumerate(loader, start=1):

            start_time = time.time()

            x = target.to(self.device, non_blocking=True)
            cond = cond.to(self.device, non_blocking=True)
            direction = direction.to(self.device, non_blocking=True)

            loss = self.train_step(cond, x, direction)
            total_loss += loss
            n += x.shape[0]

            if step == 1 or step % self.print_idx == 0:
                print(
                    f"[Epoch {epoch}/{self.num_epochs}] "
                    f"Step {step}/{len(loader)} "
                    f"Global {global_step} "
                    f"Time/step {time.time() - start_time:.4f}\n"
                    f"\tLOSS = {loss:.4e}",
                    flush=True
                )
            if epoch == 1 or epoch % self.print_idx == 0:
                ex.log({
                    "loss/train/step": loss
                }, global_step)

            global_step += 1

        n = max(1, n)
        avg_loss = total_loss / n

        ex.log({
            "loss/train/epoch": avg_loss
        }, global_step)

        self.scheduler.step()

        return DotDict({
            "loss": avg_loss,
            "global_step": global_step,
            "to_print": f"\tTRAIN_LOSS = {avg_loss:.4e}\n"
        })


    # =====================================================
    # VALIDATION
    # =====================================================
    def validate_model(self, epoch, global_step, loader, ex):

        self.eval()

        total_loss = 0.0
        total_kid = 0.0
        n = 0

        # ===============================
        # Metrics
        # ===============================

        with torch.no_grad():

            for step, (cond, target, direction) in enumerate(loader, start=1):

                start_time = time.time()

                # -------------------------
                # Data
                # -------------------------
                x = target.to(self.device, non_blocking=True)
                cond = cond.to(self.device, non_blocking=True)
                direction = direction.to(self.device, non_blocking=True)

                # -------------------------
                # Loss
                # -------------------------
                loss = self.get_loss(cond, x, direction)
                total_loss += loss.item()

                # -------------------------
                # Generate samples
                # -------------------------
                b = x.shape[0]
                n += b

                all_generated = self.ddpm.sample(self.model, cond, direction)

                generated = all_generated[-1]

                kid = self.kidm(x, generated)
                total_kid += kid.item()


                # -------------------------
                # Print
                # -------------------------
                if step == 1 or step == len(loader):
                    print(
                        f"Validation: [Epoch {epoch}/{self.num_epochs}] "
                        f"Step {step}/{len(loader)} "
                        f"Time/step {time.time() - start_time:.4f}\n"
                        f"\tLOSS = {loss.item():.4e}\n",
                        f"\tKID = {kid.item():.4e}",
                        flush=True
                    )

        # ===============================
        # Compute metrics
        # ===============================
        n = max(1, n)
        avg_loss = total_loss / n
        avg_kid = total_kid / n

        # ===============================
        # Print
        # ===============================
        to_print = (
            f"\tVALID_LOSS = {avg_loss:.4e}\n"
            f"\tVALID_KID = {avg_kid:.4e}\n"
        )

        # ===============================
        # Log
        # ===============================
        ex.log({
            "loss/valid/loss": avg_loss,
            "metric/valid/kid": avg_kid,
        }, global_step)

        return DotDict({
            "loss": avg_loss,
            "kid": avg_kid,
            "to_print": to_print
        })

    # =====================================================
    # SAMPLING
    # =====================================================
    @torch.no_grad()
    def sample(self, cond, direction):
        return self.ddpm.sample(self.model, cond, direction)

    # =====================================================
    # SAVE EXAMPLES
    # =====================================================

    def save_examples(self, epoch, save_dir, loader):

        self.eval()

        os.makedirs(save_dir, exist_ok=True)

        conds, targets, directions = next(iter(loader))
        conds = conds.to(self.device)
        targets = targets.to(self.device)
        directions = directions.to(self.device)

        all_generated_targets = self.sample(conds, directions)

        preds = all_generated_targets[-1].cpu()
        conds = conds.cpu()
        targets = targets.cpu()

        # =========================
        # Denormalize
        # =========================
        preds = denormalize(preds)
        conds = denormalize(conds)
        targets = denormalize(targets)

        n_samples = conds.shape[0]

        # =========================
        # Construire (cond, target, pred)
        # =========================
        images = []

        for i in range(n_samples):
            images.append(conds[i])
            images.append(targets[i])
            images.append(preds[i])

        images = torch.stack(images)  # [3*n_samples, C, H, W]

        # =========================
        # Grid
        # =========================
        n_cols = 12

        grid = make_grid(
            images,
            nrow=n_cols,
            normalize=True
        )

        grid = rearrange(grid, 'c h w -> h w c').cpu().numpy()

        # =========================
        # Plot
        # =========================
        n_rows = (len(images) + n_cols - 1) // n_cols

        fig, ax = plt.subplots(figsize=(n_cols * 2, n_rows * 2))
        ax.imshow(grid, vmin=0, vmax=1)
        ax.axis("off")

        # =========================
        # Titres colonnes
        # =========================
        col_width = grid.shape[1] / n_cols

        for c in range(n_cols):
            x = (c + 0.5) * col_width

            if c % 3 == 0:
                label = "cond"
            elif c % 3 == 1:
                label = "target"
            else:
                label = "pred"

            ax.text(
                x,
                -5,
                label,
                ha="center",
                va="bottom",
                fontsize=12,
                fontweight="bold"
            )

        # =========================
        # Titre global
        # =========================
        ax.set_title(
            f"Epoch: {epoch}",
            fontsize=18,
            fontweight="bold",
            pad=40
        )

        # =========================
        # Save
        # =========================
        path = os.path.join(save_dir, f"grid_{epoch:04d}.png")
        plt.savefig(path, bbox_inches="tight", pad_inches=0.3)
        plt.close()

        print(f"Saved grid to: {path}")

    # =====================================================
    # SAVE / LOAD
    # =====================================================
    def save_model(self, path, data, delete=False, is_best=False, prefix=''):

        if delete:

            folder = os.path.dirname(path)

            if not is_best:
                old_files = glob.glob(f'{folder}/model_*.tar')
            else:
                old_files = glob.glob(f'{folder}/best{prefix}*.tar')

            for file in old_files:
                os.remove(file)

        state_dict = data.copy()

        state_dict["model"] = self.model.state_dict()

        state_dict["optim"] = self.optim.state_dict()

        state_dict["scheduler"] = self.scheduler.state_dict()

        torch.save(state_dict, path)

    def load_model(self, path, info, full_model=False):

        checkpoint = torch.load(path, map_location=self.device)

        self.model.load_state_dict(checkpoint["model"])

        result = info.copy()

        if full_model:

            if "optim" in checkpoint:
                self.optim.load_state_dict(checkpoint["optim"])

            if "scheduler" in checkpoint:
                self.scheduler.load_state_dict(checkpoint["scheduler"])

            for k in info.keys():
                if k in checkpoint:
                    result[k] = checkpoint[k]

        return result