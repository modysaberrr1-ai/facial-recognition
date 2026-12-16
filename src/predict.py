"""Inference utilities for single-image and real-time webcam face recognition."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from src.config import PathConfig, PreprocessConfig
from src.evaluate import load_model_for_evaluation, resolve_checkpoint_path
from src.preprocess import _crop_with_margin, build_transforms, create_face_detector


class FacePredictor:
    """Detect faces using the training crop pipeline and classify them with the CNN."""

    def __init__(
        self,
        threshold: float = 0.70,
        checkpoint_path: Path | str | None = None,
        detector: str = "auto",
        face_margin: float = 0.15,
    ) -> None:
        self.threshold = float(threshold)
        self.face_margin = float(face_margin)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        paths = PathConfig()
        resolved_ckpt = resolve_checkpoint_path(
            Path(checkpoint_path) if checkpoint_path is not None else None,
            paths=paths,
        )
        self.checkpoint_path = resolved_ckpt
        self.model, self.class_names, image_size = load_model_for_evaluation(
            checkpoint_path=resolved_ckpt,
            device=self.device,
        )

        config = PreprocessConfig()
        _, self.transform = build_transforms(
            image_size=image_size,
            mean=config.mean,
            std=config.std,
        )
        resolved_detector = detector.lower().strip()
        if resolved_detector == "auto":
            try:
                self.detector = create_face_detector(
                    "mtcnn", min_face_size=config.min_face_size
                )
            except ImportError:
                self.detector = create_face_detector(
                    "haar", min_face_size=config.min_face_size
                )
        else:
            self.detector = create_face_detector(
                resolved_detector,
                min_face_size=config.min_face_size,
            )

    def predict_frame(
        self, bgr_image: np.ndarray
    ) -> tuple[list[dict[str, object]], np.ndarray]:
        """Detect and classify all faces in an in-memory BGR frame."""
        if bgr_image is None or bgr_image.size == 0:
            raise ValueError("Empty image provided")

        rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        boxes = self.detector.detect_all_faces(rgb_image)
        annotated = bgr_image.copy()
        results: list[dict[str, object]] = []

        for x, y, w, h in boxes:
            # Match the exact face_margin cropping used during training preprocessing.
            cropped_rgb = _crop_with_margin(rgb_image, (x, y, w, h), self.face_margin)
            if cropped_rgb.size == 0:
                continue

            tensor = self.transform(Image.fromarray(cropped_rgb)).unsqueeze(0).to(self.device)
            with torch.no_grad():
                logits = self.model(tensor)
                probabilities = torch.softmax(logits, dim=1)
                conf_t, pred_t = probabilities.max(dim=1)

            confidence = float(conf_t.item())
            predicted_name = self.class_names[int(pred_t.item())]
            display_name = predicted_name if confidence >= self.threshold else "Unknown"

            color = (0, 200, 0) if display_name != "Unknown" else (0, 140, 255)
            label = f"{display_name}: {confidence * 100:.1f}%"
            cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
            cv2.putText(
                annotated,
                label,
                (x, max(20, y - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2,
            )

            results.append(
                {
                    "name": display_name,
                    "raw_prediction": predicted_name,
                    "confidence": confidence,
                    "bbox": (x, y, w, h),
                }
            )

        return results, annotated

    def predict_face(
        self, image_path: str | Path
    ) -> tuple[list[dict[str, object]], str]:
        """Run face recognition on an image file and save an annotated copy."""
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Image not found: {image_path}")

        results, annotated = self.predict_frame(image)
        if not results:
            raise ValueError("No face detected")

        src_path = Path(image_path)
        output_path = src_path.with_name(f"{src_path.stem}_result.jpg")
        cv2.imwrite(str(output_path), annotated)
        return results, str(output_path)


def predict_face(
    image_path: str | Path,
    threshold: float = 0.70,
    checkpoint_path: Path | str | None = None,
    detector: str = "auto",
) -> tuple[list[dict[str, object]], str]:
    """Convenience helper to classify faces in ``image_path``."""
    predictor = FacePredictor(
        threshold=threshold,
        checkpoint_path=checkpoint_path,
        detector=detector,
    )
    return predictor.predict_face(image_path)


def main() -> None:
    """CLI entry point for single-image inference."""
    parser = argparse.ArgumentParser(description="Recognize faces in an image.")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--threshold", type=float, default=0.70)
    parser.add_argument(
        "--detector", choices=("auto", "mtcnn", "haar"), default="auto"
    )
    args = parser.parse_args()

    results, out_path = predict_face(
        args.image,
        threshold=args.threshold,
        checkpoint_path=args.checkpoint,
        detector=args.detector,
    )
    for item in results:
        print(f"{item['name']} ({item['confidence']:.2%})")
    print(f"Saved annotated output to {out_path}")


if __name__ == "__main__":
    main()
