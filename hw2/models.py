"""ResNet18 for 32x32 inputs, as resnet18_lowres in the authors' code (data_diet/models.py).

3x3 stem with stride 1 and no max-pool, stages [2, 2, 2, 2] of basic blocks with 64 * 2**i filters,
1x1 conv + BN projection when the residual shape changes, global average pooling, dense head.
Flax BatchNorm(momentum=0.9, epsilon=1e-5) equals PyTorch BatchNorm2d(momentum=0.1, eps=1e-5).
Weights use Flax's default lecun_normal initializer; biases start at zero.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# Standard deviation of a unit normal truncated to [-2, 2]; jax.nn.initializers.variance_scaling
# divides by it so that the truncated samples keep the requested variance.
TRUNC_NORMAL_STD = 0.87962566103423978


class BasicBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.proj = None
        if stride != 1 or in_ch != out_ch:
            self.proj = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride, bias=False), nn.BatchNorm2d(out_ch)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        residual = x if self.proj is None else self.proj(x)
        return F.relu(residual + y)


class ResNet18LowRes(nn.Module):
    def __init__(self, num_classes: int = 10, num_filters: int = 64):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, num_filters, 3, 1, 1, bias=False), nn.BatchNorm2d(num_filters), nn.ReLU()
        )
        blocks, in_ch = [], num_filters
        for i, size in enumerate([2, 2, 2, 2]):
            out_ch = num_filters * 2**i
            for j in range(size):
                stride = 2 if i > 0 and j == 0 else 1
                blocks.append(BasicBlock(in_ch, out_ch, stride))
                in_ch = out_ch
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Linear(in_ch, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.blocks(self.stem(x))
        return self.head(x.mean(dim=(2, 3)))


def lecun_normal_(weight: torch.Tensor, gen: torch.Generator) -> None:
    fan_in = weight[0].numel()
    std = math.sqrt(1.0 / fan_in) / TRUNC_NORMAL_STD
    with torch.no_grad():
        nn.init.trunc_normal_(weight, 0.0, std, -2 * std, 2 * std, generator=gen)


def resnet18_lowres(seed: int, num_classes: int = 10) -> ResNet18LowRes:
    model = ResNet18LowRes(num_classes)
    gen = torch.Generator().manual_seed(seed)
    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            lecun_normal_(module.weight, gen)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
    return model
