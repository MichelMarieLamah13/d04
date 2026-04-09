from glob import glob
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torchvision.transforms import Resize, CenterCrop, ToTensor, Compose, Lambda

from shared.utils import DotDict, normalize_minus1_to_1, get_files_from_list


def is_male(path):
    return Path(path).parent.name.lower() == "male"

def is_female(path):
    return Path(path).parent.name.lower() == "female"

def get_celeba_hq_images_from_dir(root, ext):
    return glob(root + f"**/*.{ext}", recursive=True)

def get_celeba_hq_images_from_list(path):
    paths = get_files_from_list(path)
    return paths

def get_celeba_hq_images(files_list: str, files_folder: str, ext: str):
    file_list = files_list.strip()
    files_folder = files_folder.strip()
    ext = ext.lstrip(".")
    assert len(file_list) > 0 or len(files_folder) > 0, "Need to provide list of paths or directory"

    if len(file_list) > 0:
        return get_celeba_hq_images_from_list(file_list)
    else:
        return get_celeba_hq_images_from_dir(files_folder, ext)

class CelebaDataset(Dataset):
    def __init__(self, data, cond_transforms=None, target_transforms = None, dataset_percent=100, direction="M2W"):
        self.usable_length_pct = dataset_percent
        self.data = data[:(int(len(data) * self.usable_length_pct / 100))]
        self.cond_transforms = cond_transforms
        self.target_transforms = target_transforms
        assert direction in ["M2W", "W2M"], "Direction need to be either M2W or W2M"
        self.direction = direction

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        path = self.data[idx]
        img = Image.open(path).convert("RGB")

        w, h = img.size

        left = img.crop((0, 0, w // 2, h))
        right = img.crop((w // 2, 0, w, h))

        if self.direction == "M2W":
            cond = left
            target = right
        else:  # BtoA
            cond = right
            target = left


        if self.cond_transforms:
            cond = self.cond_transforms(cond)

        if self.target_transforms:
            target = self.target_transforms(target)

        return cond, target



def get_train_valid_transforms(image_size=128):
    transforms = Compose([
        Resize(image_size),
        CenterCrop(image_size),
        ToTensor(),
        Lambda(normalize_minus1_to_1),
    ])
    train = DotDict({
        'cond': transforms,
        'target': transforms,
    })

    valid = DotDict({
        'cond': transforms,
        'target': transforms,
    })


    transforms = DotDict({
        'train': train,
        'valid': valid,
    })
    return transforms


def split_dataset_paths(cfg: DotDict):
    # =========================
    # Load images
    # =========================
    image_paths = get_celeba_hq_images(cfg.files_list, cfg.files_folder, cfg.ext)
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
    remaining_paths = image_paths[test_size:]

    # =========================
    # Split train / valid (%)
    # =========================
    train_paths, valid_paths = train_test_split(
        remaining_paths,
        test_size=cfg.valid_size,
        shuffle=True,
        random_state=cfg.seed
    )

    return train_paths, valid_paths, test_paths




