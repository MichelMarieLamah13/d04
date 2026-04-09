import torch
import torchvision
from torch import nn
from torchvision.transforms import Lambda, ToPILImage, Compose, Resize, ToTensor, Normalize

from shared.utils import clamp_tensor_minus_1_to_1, unnormalize, chw_to_hwc, to_numpy_uint8, scale_to_255

reverse_transform = Compose([
    Lambda(clamp_tensor_minus_1_to_1),
    Lambda(unnormalize),
    Lambda(chw_to_hwc),
    Lambda(scale_to_255),
    Lambda(to_numpy_uint8),
    ToPILImage(),
])

kid_transforms = Compose([
    reverse_transform,
    Resize(75),
    # CenterCrop(75),
    ToTensor(),
    Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

class KidMetric(nn.Module):
    def __init__(self, gamma=3.0, device='cuda'):
        super().__init__()
        self.device = device
        self.backbone = torchvision.models.inception_v3(weights='DEFAULT', progress=True).to(self.device)
        self.backbone.dropout = nn.Identity()
        self.backbone.fc = nn.Identity()
        # self.backbone = nn.Sequential(*list(self.backbone.children())[:-2])
        for param in self.backbone.parameters():
            param.requires_grad = False
        self.backbone.eval()
        self.gamma = gamma

    def polynomial_kernel(self, x1, x2):
        feature_dimensions = x1.size(1)
        kernel = (x1 @ x2.transpose(0, 1) / feature_dimensions + 1.0) ** self.gamma
        return kernel

    def forward(self, real, generated):
        x1 = torch.cat([kid_transforms(t)[None] for t in real]).to(self.device)
        x2 = torch.cat([kid_transforms(t)[None] for t in generated]).to(self.device)

        with torch.no_grad():
            x1 = self.backbone(x1)
            x2 = self.backbone(x2)

        kernel_real = self.polynomial_kernel(x1, x1)
        kernel_generated = self.polynomial_kernel(x2, x2)
        kernel_cross = self.polynomial_kernel(x1, x2)

        batch_size = x1.size(0)
        float_bs = torch.tensor(batch_size).float().to(self.device)
        mean_kernel_real = torch.sum(kernel_real * (1.0 - torch.eye(batch_size).to(self.device))) / (
                    float_bs * (float_bs - 1.0))
        mean_kernel_generated = torch.sum(kernel_generated * (1.0 - torch.eye(batch_size).to(self.device))) / (
                    float_bs * (float_bs - 1.0))
        mean_kernel_cross = torch.mean(kernel_cross)
        kid = mean_kernel_real + mean_kernel_generated - 2.0 * mean_kernel_cross

        return kid