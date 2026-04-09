from PIL import Image
from torch.utils.data import Dataset


class DatasetCycle(Dataset):
    def __init__(self, data, cond_transforms=None, target_transforms=None, dataset_percent=100):
        self.usable_length_pct = dataset_percent
        self.data = data[:int(len(data) * self.usable_length_pct / 100)]
        self.cond_transforms = cond_transforms
        self.target_transforms = target_transforms

    def __len__(self):
        return len(self.data) * 2

    def __getitem__(self, idx):
        pair_idx = idx // 2
        path = self.data[pair_idx]

        img = Image.open(path).convert("RGB")
        w, h = img.size

        left = img.crop((0, 0, w // 2, h))
        right = img.crop((w // 2, 0, w, h))

        if idx % 2 == 0:
            cond, target = left, right
            direction = 0
        else:
            cond, target = right, left
            direction = 1

        if self.cond_transforms:
            cond = self.cond_transforms(cond)

        if self.target_transforms:
            target = self.target_transforms(target)

        return cond, target, direction