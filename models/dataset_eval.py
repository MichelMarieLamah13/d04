from torch.utils.data import Dataset
from torchvision.transforms import Compose, Resize, CenterCrop, ToTensor, Lambda

from shared.utils import exists, normalize_minus1_to_1
from PIL import Image

def get_test_transforms(image_size=128):
    transforms = Compose([
        Resize(image_size),
        CenterCrop(image_size),
        ToTensor(),
        Lambda(normalize_minus1_to_1),
    ])
    return transforms

class EvalDataset(Dataset):
    def __init__(self, data, nb=None, transforms=None):
        self.data = data[:nb] if exists(nb) else data
        self.transforms = transforms

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        path = self.data[idx]
        img = Image.open(path).convert("RGB")

        if exists(self.transforms):
            img = self.transforms(img)

        return img

class EvalDatasetCycle(Dataset):
    def __init__(self, data, direction, nb=None, transforms=None):
        self.data = data[:nb] if exists(nb) else data
        self.transforms = transforms
        self.direction = direction

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        path = self.data[idx]
        img = Image.open(path).convert("RGB")

        if exists(self.transforms):
            img = self.transforms(img)

        return img, self.direction