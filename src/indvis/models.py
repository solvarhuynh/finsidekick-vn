"""Binary PASS/FAIL classifiers.

Two families only, both producing a single logit per image:

* ``small_cnn`` — four convolutional blocks trained from scratch. Purpose: find
  out whether ImageNet transfer learning is actually needed on 1,981 images.
* ``resnet18`` — torchvision ResNet-18, optionally ImageNet-initialised, with the
  classifier replaced by a single-unit linear head.

``majority`` is not a neural network: the training entry point special-cases it
and emits constant scores, which is exactly the A0 floor from the experiment plan.
"""

from __future__ import annotations

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

SUPPORTED_MODELS = ("small_cnn", "resnet18", "majority")


def _conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(kernel_size=2),
    )


class SmallCNN(nn.Module):
    """Four-block CNN, ~1.2M parameters, 32x downsampling."""

    def __init__(self, in_channels: int = 3, dropout: float = 0.1) -> None:
        super().__init__()
        self.features = nn.Sequential(
            _conv_block(in_channels, 32),
            _conv_block(32, 64),
            _conv_block(64, 128),
            _conv_block(128, 256),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, 1),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        logits = self.head(self.features(images))
        return logits.squeeze(-1)


class BinaryResNet18(nn.Module):
    """ResNet-18 with a single-logit head, returning shape ``(B,)`` like SmallCNN."""

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.network = resnet18(weights=weights)
        self.network.fc = nn.Linear(self.network.fc.in_features, 1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.network(images).squeeze(-1)


def build_model(name: str, pretrained: bool = True, dropout: float = 0.0) -> nn.Module:
    """Instantiate a classifier by name with an actionable error for typos."""
    key = name.lower()
    if key == "small_cnn":
        return SmallCNN(dropout=dropout if dropout > 0 else 0.1)
    if key == "resnet18":
        return BinaryResNet18(pretrained=pretrained)
    raise ValueError(f"unknown model {name!r}; supported: {SUPPORTED_MODELS}")


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
