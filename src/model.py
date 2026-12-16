"""Model definitions: custom CNN, transfer-learning backbones, and FaceNet."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torchvision import models

from src.config import IMAGENET_MEAN, IMAGENET_STD, PROJECT_ROOT

MODEL_NAMES: tuple[str, ...] = ("custom", "resnet18", "mobilenet_v2", "facenet")


def _conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    """``Conv2d -> BatchNorm2d -> ReLU -> MaxPool2d``."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(kernel_size=2),
    )


class FaceCNN(nn.Module):
    """Custom CNN that classifies cropped faces into people.

    Stacked convolutional blocks followed by ``Dropout`` and ``Linear`` layers.
    Adaptive pooling keeps the classifier independent of the input resolution,
    so both 128x128 and 224x224 images work.
    """

    def __init__(
        self,
        num_classes: int,
        channels: Sequence[int] = (32, 64, 128, 256),
        hidden_units: int = 256,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        widths = (3, *channels)
        self.features = nn.Sequential(
            *(_conv_block(i, o) for i, o in zip(widths[:-1], widths[1:]))
        )
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(widths[-1] * 4 * 4, hidden_units),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_units, num_classes),
        )

    def forward(self, x: Tensor) -> Tensor:
        """Return raw class logits of shape ``(batch, num_classes)``."""
        return self.classifier(self.pool(self.features(x)))


class CosineClassifier(nn.Module):
    """L2-normalized cosine similarity head for face embeddings."""

    def __init__(
        self,
        in_features: int,
        num_classes: int,
        scale: float = 20.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.weight = nn.Parameter(torch.empty(num_classes, in_features))
        nn.init.xavier_uniform_(self.weight)
        self.scale = scale

    def forward(self, embeddings: Tensor) -> Tensor:
        feat_norm = F.normalize(self.dropout(embeddings), p=2, dim=1)
        weight_norm = F.normalize(self.weight, p=2, dim=1)
        return self.scale * F.linear(feat_norm, weight_norm)


class FaceNetClassifier(nn.Module):
    """FaceNet (InceptionResnetV1) backbone with a cosine prototype classifier."""

    def __init__(
        self,
        num_classes: int,
        pretrained: bool = True,
        freeze_backbone: bool = True,
        dropout: float = 0.2,
        scale: float = 20.0,
    ) -> None:
        super().__init__()
        if pretrained:
            os.environ.setdefault("TORCH_HOME", str(PROJECT_ROOT / ".torch_cache"))
        from facenet_pytorch import InceptionResnetV1

        self.backbone = InceptionResnetV1(
            pretrained="vggface2" if pretrained else None,
            classify=False,
        )
        # Drop unused VGGFace2 classification head so pretrained=True/False share identical keys.
        if hasattr(self.backbone, "logits"):
            del self.backbone.logits
        if pretrained and freeze_backbone:
            self.backbone.requires_grad_(False)

        self.register_buffer(
            "imagenet_mean",
            torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "imagenet_std",
            torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1),
        )
        self.classifier = CosineClassifier(
            in_features=512,
            num_classes=num_classes,
            scale=scale,
            dropout=dropout,
        )

    def forward(self, x: Tensor) -> Tensor:
        """Convert ImageNet-normalized inputs to ``[-1, 1]`` and classify embeddings."""
        rgb_unit = (x * self.imagenet_std + self.imagenet_mean).clamp(0.0, 1.0)
        facenet_in = rgb_unit * 2.0 - 1.0
        embeddings = self.backbone(facenet_in)
        return self.classifier(embeddings)


def create_model(
    name: str,
    num_classes: int,
    pretrained: bool = True,
    freeze_backbone: bool = True,
    dropout: float = 0.5,
) -> nn.Module:
    """Build a classifier by name.

    Args:
        name: One of :data:`MODEL_NAMES`.
        num_classes: Number of people to classify.
        pretrained: Load pretrained weights (ignored by the custom CNN).
        freeze_backbone: Train only the new head. Applies only when
            ``pretrained`` is True, as frozen random weights cannot learn.
        dropout: Dropout probability in the classification head.
    """
    if num_classes < 2:
        raise ValueError(f"num_classes must be >= 2, got {num_classes}.")

    key = name.lower().strip()
    if key == "custom":
        return FaceCNN(num_classes=num_classes, dropout=dropout)

    if key == "facenet":
        return FaceNetClassifier(
            num_classes=num_classes,
            pretrained=pretrained,
            freeze_backbone=freeze_backbone,
            dropout=min(dropout, 0.3),
        )

    if key == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
    elif key == "mobilenet_v2":
        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v2(weights=weights)
    else:
        raise ValueError(f"Unsupported model '{name}'. Choose from {MODEL_NAMES}.")

    if pretrained and freeze_backbone:
        model.requires_grad_(False)

    # The new head is created after freezing, so it stays trainable.
    if key == "resnet18":
        model.fc = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(model.fc.in_features, num_classes)
        )
    else:
        model.classifier = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(model.last_channel, num_classes)
        )
    return model


def set_training_mode(model: nn.Module) -> None:
    """Like ``model.train()``, but keep frozen BatchNorm statistics fixed."""
    model.train()
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d) and not module.weight.requires_grad:
            module.eval()


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Return ``(total, trainable)`` parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
