"""Tests for model construction, training, and checkpoint loading."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from src.config import PathConfig, PreprocessConfig, TrainConfig
from src.model import (
    MODEL_NAMES,
    FaceCNN,
    count_parameters,
    create_model,
    set_training_mode,
)
from src.preprocess import create_dataloaders
from src.train import format_comparison, load_checkpoint, train_model


@pytest.mark.parametrize("name", MODEL_NAMES)
@pytest.mark.parametrize("size", [128, 224])
def test_models_output_one_logit_per_class(name: str, size: int) -> None:
    model = create_model(name, num_classes=5, pretrained=False).eval()
    assert model(torch.randn(2, 3, size, size)).shape == (2, 5)


def test_custom_cnn_layer_order() -> None:
    block = FaceCNN(num_classes=3).features[0]
    assert [type(m).__name__ for m in block] == [
        "Conv2d", "BatchNorm2d", "ReLU", "MaxPool2d"
    ]


@pytest.mark.parametrize("name", ["resnet18", "mobilenet_v2", "facenet"])
def test_frozen_backbone_trains_head_only(name: str, monkeypatch) -> None:
    # Skip the weight download; only the freezing behavior is under test.
    import facenet_pytorch
    from torchvision import models

    for attr in ("resnet18", "mobilenet_v2"):
        original = getattr(models, attr)
        monkeypatch.setattr(models, attr, lambda weights, f=original: f(weights=None))
    orig_irv1 = facenet_pytorch.InceptionResnetV1
    monkeypatch.setattr(
        facenet_pytorch,
        "InceptionResnetV1",
        lambda pretrained=None, classify=False: orig_irv1(pretrained=None, classify=classify),
    )

    model = create_model(name, num_classes=4, pretrained=True)
    total, trainable = count_parameters(model)
    assert 0 < trainable < total * 0.01

    set_training_mode(model)
    frozen_bn = [
        m for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)
    ]
    assert frozen_bn and not any(m.training for m in frozen_bn)


def test_invalid_arguments() -> None:
    with pytest.raises(ValueError):
        create_model("vgg", num_classes=3)
    with pytest.raises(ValueError):
        create_model("custom", num_classes=1)


def test_train_save_and_reload(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    for split in ("train", "val", "test"):
        for person, level in (("a", 40), ("b", 210)):
            folder = tmp_path / split / person
            folder.mkdir(parents=True)
            for i in range(4):
                noise = rng.integers(-20, 20, size=(64, 64, 3))
                Image.fromarray((level + noise).astype(np.uint8)).save(
                    folder / f"{i}.jpg"
                )

    paths = PathConfig(
        train_dir=tmp_path / "train",
        val_dir=tmp_path / "val",
        test_dir=tmp_path / "test",
    )
    loaders, names = create_dataloaders(
        paths, PreprocessConfig(image_size=(64, 64), batch_size=4)
    )
    result = train_model(
        "custom", loaders, names, TrainConfig(epochs=2), (64, 64),
        tmp_path / "out", torch.device("cpu"),
    )
    model, loaded_names = load_checkpoint(Path(result["checkpoint"]))
    assert loaded_names == ["a", "b"]
    assert model(torch.randn(1, 3, 64, 64)).shape == (1, 2)
    assert "custom" in format_comparison([result])
