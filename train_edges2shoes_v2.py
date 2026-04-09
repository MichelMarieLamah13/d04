import warnings

from models.dataset_edges2shoes import get_train_valid_transforms, Edges2ShoesDataset, split_dataset_paths
from trainer.trainer_edeges2shoes_v2 import Trainer

warnings.filterwarnings("ignore")
import os
import time

import numpy as np
import torch

from shared.utils import load_config, DotDict, get_project_name, EarlyStopping

# Disable TF32 for compute quebec: avoid degrading performance
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

import wandb
from dotenv import load_dotenv
from sacred import Experiment
from sacred.observers import FileStorageObserver
from torch.utils.data import DataLoader

ex = Experiment(name="DDPM CelebA HP")


def print_best_metrics(values, names):
    to_print = ""
    for k, name in names.items():
        to_print += f"\t{name} = {values[k]:.4e}\n"
    return to_print

def seed_everything(seed=42):
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True

@ex.config
def my_config():
    cfg = "configs/train_celeba.yaml"
    config = load_config(cfg)
    config.file = cfg
    logs_dir = f"{config.logs.dir}/{config.model.name}/{config.dataloader.name}/{config.training.loss_type}/{config.ddpm.beta_scheduler}/{config.dataloader.direction}/"
    ex.observers.append(FileStorageObserver(logs_dir))
    ex.add_config(config)


@ex.automain
def main(_run, _config):
    args = DotDict(_run.config)
    # GET output directory
    if len(_run.observers) > 1:
        args.output_dir = _run.observers[1].dir
    else:
        args.output_dir = _run.observers[0].dir

    load_dotenv()
    wandb.init(
        project=get_project_name(args.output_dir),  # Specify your project
        config=args
    )
    # SET seed for reproductibility
    seed_everything(args.training.seed)

    best_losses = {
        "valid_kid": np.inf,
        "valid_loss": np.inf,
        "train_loss": np.inf,
    }
    metrics = {
        "valid_kid": "BEST_VALID_KID",
        "valid_loss": "BEST_VALID_LOSS",
        "train_loss": "BEST_TRAIN_LOSS",
    }

    epoch = 1
    global_step = 1

    info = {
        "valid_kid": best_losses["valid_kid"],
        "valid_loss": best_losses["valid_loss"],
        "train_loss": best_losses["valid_loss"],
        "epoch": epoch,
        "global_step": global_step,
    }
    early_stopping = EarlyStopping(args.early_stopping)
    m_early_stopping = DotDict()
    trainer = Trainer(args)

    if args.training.from_model != "":
        trainer.load_model(args.training.from_model, info, full_model=False)
        print(f"Only generator loaded from {args.training.from_model}!", flush=True)
    elif args.training.from_last != "":
        info = trainer.load_model(args.training.from_last, info, full_model=True)
        best_losses["valid_kid"] = info["valid_kid"]
        best_losses["valid_loss"] = info["valid_loss"]
        best_losses["train_loss"] = info["train_loss"]
        epoch = info["epoch"] + 1
        global_step = info["global_step"] + 1

        print(f"Model {args.training.from_last} loaded from previous state!", flush=True)
    else:
        print(f"Training from scratch", flush=True)

    train_paths, valid_paths, test_paths = split_dataset_paths(args.dataloader)
    transforms = get_train_valid_transforms(image_size=args.dataloader.image_size)

    train_dataset = Edges2ShoesDataset(train_paths, transforms.train.cond, transforms.train.target, args.dataloader.pct, args.dataloader.direction)
    valid_dataset = Edges2ShoesDataset(valid_paths, transforms.valid.cond, transforms.valid.target, args.dataloader.pct, args.dataloader.direction)
    test_dataset = Edges2ShoesDataset(test_paths, transforms.valid.cond,  transforms.valid.target, args.dataloader.pct, args.dataloader.direction)

    train_loader = DataLoader(train_dataset,
                              batch_size=args.dataloader.batch_size,
                              shuffle=True,
                              pin_memory=True,
                              persistent_workers=True,
                              num_workers=args.dataloader.number_workers)
    valid_loader = DataLoader(valid_dataset,
                              batch_size=args.dataloader.batch_size // 2,
                              shuffle=False,
                              pin_memory=True,
                              persistent_workers=True,
                              num_workers=args.dataloader.number_workers//2)
    test_loader = DataLoader(test_dataset,
                              batch_size=args.dataloader.test_size,
                              shuffle=False,
                              pin_memory=True)

    os.makedirs(f"{args.output_dir}/models", exist_ok=True)
    score_file = open(f"{args.output_dir}/models/score.txt", "a+")


    while True:
        start_time = time.time()
        train_result = trainer.train_model(epoch, global_step, train_loader, wandb)
        global_step = train_result.global_step
        info["global_step"] = global_step
        info["epoch"] = epoch
        valid_result = trainer.validate_model(epoch, global_step, valid_loader, wandb)

        to_log = {}

        # =========================================
        # VALID - BEST COMPUTATION
        # =========================================

        valid_kid = valid_result.kid
        best_valid_kid = best_losses["valid_kid"]
        best_losses["valid_kid"] = min(best_valid_kid, valid_kid)
        to_log["best_loss/valid/kid"] = best_losses["valid_kid"]
        info["valid_kid"] = best_losses["valid_kid"]
        m_early_stopping.valid_kid = valid_kid

        valid_loss = valid_result.loss
        best_valid_loss = best_losses["valid_loss"]
        best_losses["valid_loss"] = min(best_valid_loss, valid_loss)
        to_log["best_loss/valid/loss"] = best_losses["valid_loss"]
        info["valid_loss"] = best_losses["valid_loss"]
        m_early_stopping.valid_loss = valid_loss

        # =========================================
        # TRAIN - BEST COMPUTATION
        # =========================================

        train_loss = train_result.loss
        best_train_loss = best_losses["train_loss"]
        best_losses["train_loss"] = min(best_train_loss, train_loss)
        to_log["best_loss/train/loss"] = best_losses["train_loss"]
        info["train_loss"] = best_losses["train_loss"]
        m_early_stopping.train_loss = train_loss

        to_print = (
            f"[Epoch {epoch}/{args.training.number_epochs}]: Terminated in {time.time() - start_time:.4e} s\n"
            f"{train_result.to_print}"
            f"{valid_result.to_print}"
            f"{print_best_metrics(best_losses, metrics)}"
        )
        print(to_print, flush=True)

        trainer.save_model(
            f"{args.output_dir}/models/model_{epoch:04d}_{global_step:08d}.tar",
            info,
            delete=True,
            is_best=False
        )

        # =========================================
        # VALID - BEST MODEL SAVING
        # =========================================
        if valid_kid <= best_valid_kid:
            trainer.save_model(
                f"{args.output_dir}/models/best_valid_kid_{epoch:04d}_{global_step:08d}.tar",
                info,
                delete=True,
                is_best=True,
                prefix="_valid_kid"
            )

        if valid_loss <= best_valid_loss:
            trainer.save_model(
                f"{args.output_dir}/models/best_valid_loss_{epoch:04d}_{global_step:08d}.tar",
                info,
                delete=True,
                is_best=True,
                prefix="_valid_loss"
            )

        # =========================================
        # TRAIN - BEST MODEL SAVING
        # =========================================
        if train_loss <= best_train_loss:
            trainer.save_model(
                f"{args.output_dir}/models/best_train_loss_{epoch:04d}_{global_step:08d}.tar",
                info,
                delete=True,
                is_best=True,
                prefix="_train_loss"
            )


        score_file.write(f"{to_print}\n")
        score_file.flush()
        wandb.log(to_log, global_step)

        is_patience_reached = early_stopping.step(m_early_stopping)

        save_examples = (
                early_stopping.counter == 0
                or epoch % args.save_examples.save_idx == 0
        )

        if save_examples:
            trainer.save_examples(
                epoch,
                f"{args.output_dir}/samples/",
                test_loader
            )

        if epoch >= args.training.number_epochs:
            break

        if is_patience_reached:
            break

        epoch += 1