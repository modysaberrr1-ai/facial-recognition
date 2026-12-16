"""Unit tests for FacePredictor inference and threshold handling."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

import src.predict as predict_mod
from src.model import create_model
from src.predict import FacePredictor


class _StubDetector:
    """Deterministic stub detector returning one centered face box."""

    def detect_all_faces(self, rgb_image: np.ndarray) -> list[tuple[int, int, int, int]]:
        h, w = rgb_image.shape[:2]
        return [(w // 4, h // 4, w // 2, h // 2)]

    def detect_largest_face(self, rgb_image: np.ndarray) -> tuple[int, int, int, int] | None:
        return self.detect_all_faces(rgb_image)[0]


def test_predict_frame_and_threshold(tmp_path: Path, monkeypatch) -> None:
    ckpt_path = tmp_path / "custom_best.pt"
    model = create_model("custom", num_classes=3, pretrained=False)
    torch.save(
        {
            "model_name": "custom",
            "class_names": ["alice", "bob", "charlie"],
            "image_size": [128, 128],
            "state_dict": model.state_dict(),
        },
        ckpt_path,
    )

    monkeypatch.setattr(
        predict_mod,
        "create_face_detector",
        lambda *args, **kwargs: _StubDetector(),
    )

    img_path = tmp_path / "sample.jpg"
    bgr = np.full((120, 120, 3), 128, dtype=np.uint8)
    cv2.imwrite(str(img_path), bgr)

    predictor_strict = FacePredictor(threshold=0.9999, checkpoint_path=ckpt_path)
    results_strict, out_path = predictor_strict.predict_face(img_path)
    assert Path(out_path).exists()
    assert len(results_strict) == 1
    assert results_strict[0]["name"] == "Unknown"

    predictor_open = FacePredictor(threshold=0.0, checkpoint_path=ckpt_path)
    results_open, annotated = predictor_open.predict_frame(bgr)
    assert annotated.shape == bgr.shape
    assert len(results_open) == 1
    assert results_open[0]["name"] in {"alice", "bob", "charlie"}
    assert 0.0 <= float(results_open[0]["confidence"]) <= 1.0


def test_predict_face_raises_when_no_face(tmp_path: Path, monkeypatch) -> None:
    ckpt_path = tmp_path / "custom_best.pt"
    model = create_model("custom", num_classes=2, pretrained=False)
    torch.save(
        {
            "model_name": "custom",
            "class_names": ["a", "b"],
            "image_size": [128, 128],
            "state_dict": model.state_dict(),
        },
        ckpt_path,
    )

    class _EmptyDetector:
        def detect_all_faces(self, rgb_image: np.ndarray) -> list[tuple[int, int, int, int]]:
            return []

    monkeypatch.setattr(
        predict_mod,
        "create_face_detector",
        lambda *args, **kwargs: _EmptyDetector(),
    )

    img_path = tmp_path / "empty.jpg"
    cv2.imwrite(str(img_path), np.zeros((100, 100, 3), dtype=np.uint8))

    predictor = FacePredictor(checkpoint_path=ckpt_path)
    with pytest.raises(ValueError, match="No face detected"):
        predictor.predict_face(img_path)
