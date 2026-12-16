"""Step 2: Face cropping, stratified dataset splitting, and PyTorch DataLoaders.

Pipeline stages:
1. Detect & crop faces from ``data/raw/<person>/`` using OpenCV Haar Cascade or MTCNN
   and save cropped faces to ``data/processed/cropped/<person>/``.
2. Perform a stratified 70% / 15% / 15% split into
   ``data/processed/train/``, ``data/processed/val/``, and ``data/processed/test/``.
3. Build PyTorch ``DataLoader`` objects with Resize, training Data Augmentation
   (RandomHorizontalFlip, RandomRotation, ColorJitter), and Normalization.
4. Run ``verify_dataloaders`` to print batch shapes, ``num_classes``, and split sizes.
"""

from __future__ import annotations

import argparse
import math
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from src.config import PathConfig, PreprocessConfig
from src.utils import (
    print_dataset_statistics,
    reset_directory,
    scan_person_directories,
    setup_logger,
)

logger = setup_logger(__name__)

BoundingBox = tuple[int, int, int, int]  # (x, y, width, height)


class FaceDetector(Protocol):
    """Protocol for single-primary-face detectors."""

    def detect_largest_face(self, rgb_image: np.ndarray) -> BoundingBox | None:
        """Return ``(x, y, w, h)`` of the largest detected face, or ``None``."""


class HaarFaceDetector:
    """OpenCV Haar Cascade frontal face detector."""

    def __init__(
        self,
        min_face_size: tuple[int, int] = (30, 30),
        min_neighbors: int = 4,
    ) -> None:
        cascade_path = (
            Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        )
        self._cascade = cv2.CascadeClassifier(str(cascade_path))
        if self._cascade.empty():
            raise RuntimeError(f"Failed to load Haar Cascade from {cascade_path}")
        self._min_face_size = min_face_size
        self._min_neighbors = min_neighbors

    def detect_all_faces(self, rgb_image: np.ndarray) -> list[BoundingBox]:
        """Return ``[(x, y, w, h), ...]`` for all detected faces sorted largest-first."""
        img_h, img_w = rgb_image.shape[:2]
        gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
        gray = cv2.equalizeHist(gray)

        # Pad borders so tightly framed faces (e.g., LFW) still match Haar features
        pad = max(16, int(round(0.20 * min(img_h, img_w))))
        padded = cv2.copyMakeBorder(gray, pad, pad, pad, pad, cv2.BORDER_REPLICATE)

        faces = self._cascade.detectMultiScale(
            padded,
            scaleFactor=1.05,
            minNeighbors=self._min_neighbors,
            minSize=self._min_face_size,
        )
        boxes: list[BoundingBox] = []
        for px, py, pw, ph in faces:
            x1 = max(0, int(px) - pad)
            y1 = max(0, int(py) - pad)
            x2 = min(img_w, int(px + pw) - pad)
            y2 = min(img_h, int(py + ph) - pad)
            w = x2 - x1
            h = y2 - y1
            if w > 0 and h > 0:
                boxes.append((x1, y1, w, h))
        boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
        return boxes

    def detect_largest_face(self, rgb_image: np.ndarray) -> BoundingBox | None:
        boxes = self.detect_all_faces(rgb_image)
        return boxes[0] if boxes else None


class MTCNNFaceDetector:
    """MTCNN face detector backed by ``facenet-pytorch``."""

    def __init__(self, min_face_size: int = 20) -> None:
        try:
            from facenet_pytorch import MTCNN
        except ImportError as exc:
            raise ImportError(
                "facenet-pytorch is required for '--detector mtcnn'. "
                "Install it with: pip install facenet-pytorch"
            ) from exc

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self._detector = MTCNN(
            keep_all=True,
            min_face_size=min_face_size,
            device=device,
        )

    def detect_all_faces(self, rgb_image: np.ndarray) -> list[BoundingBox]:
        """Return ``[(x, y, w, h), ...]`` for all detected faces sorted largest-first."""
        pil_img = Image.fromarray(rgb_image)
        boxes, _ = self._detector.detect(pil_img)
        if boxes is None or len(boxes) == 0:
            return []

        result: list[BoundingBox] = []
        img_h, img_w = rgb_image.shape[:2]
        for box in boxes:
            x1 = max(0, int(round(float(box[0]))))
            y1 = max(0, int(round(float(box[1]))))
            x2 = min(img_w, int(round(float(box[2]))))
            y2 = min(img_h, int(round(float(box[3]))))
            w = x2 - x1
            h = y2 - y1
            if w > 0 and h > 0:
                result.append((x1, y1, w, h))
        result.sort(key=lambda b: b[2] * b[3], reverse=True)
        return result

    def detect_largest_face(self, rgb_image: np.ndarray) -> BoundingBox | None:
        boxes = self.detect_all_faces(rgb_image)
        return boxes[0] if boxes else None


def create_face_detector(
    detector_name: str,
    min_face_size: tuple[int, int] = (30, 30),
) -> FaceDetector:
    """Instantiate the requested face detector backend."""
    key = detector_name.lower().strip()
    if key == "haar":
        return HaarFaceDetector(min_face_size=min_face_size)
    if key == "mtcnn":
        return MTCNNFaceDetector(min_face_size=min(min_face_size))
    raise ValueError(f"Unsupported detector '{detector_name}'. Choose 'haar' or 'mtcnn'.")


@dataclass(frozen=True)
class CropSummary:
    """Counters summarizing face detection and cropping across raw images."""

    total_images: int
    detected_faces: int
    fallback_crops: int
    skipped_images: int


def _crop_with_margin(
    rgb_image: np.ndarray,
    bbox: BoundingBox,
    margin: float,
) -> np.ndarray:
    """Crop ``bbox`` with symmetric ``margin`` clamped inside image bounds."""
    img_h, img_w = rgb_image.shape[:2]
    x, y, w, h = bbox
    pad_w = int(round(w * margin))
    pad_h = int(round(h * margin))

    x1 = max(0, x - pad_w)
    y1 = max(0, y - pad_h)
    x2 = min(img_w, x + w + pad_w)
    y2 = min(img_h, y + h + pad_h)
    return rgb_image[y1:y2, x1:x2]


def _center_square_crop(rgb_image: np.ndarray) -> np.ndarray:
    """Return a centered square crop as a fallback when no face is detected."""
    img_h, img_w = rgb_image.shape[:2]
    side = min(img_h, img_w)
    x1 = (img_w - side) // 2
    y1 = (img_h - side) // 2
    return rgb_image[y1 : y1 + side, x1 : x1 + side]


def crop_faces_dataset(
    raw_dir: Path,
    cropped_dir: Path,
    detector: FaceDetector,
    face_margin: float = 0.15,
    no_face_policy: str = "skip",
) -> CropSummary:
    """Detect and crop faces from ``raw_dir`` into ``cropped_dir``."""
    if no_face_policy not in {"skip", "center_crop", "keep_original"}:
        raise ValueError(
            "no_face_policy must be one of: 'skip', 'center_crop', 'keep_original'."
        )

    class_to_images = scan_person_directories(raw_dir)
    if not class_to_images:
        raise RuntimeError(f"No images found in raw directory: {raw_dir}")

    reset_directory(cropped_dir, preserve_gitkeep=False)

    total = 0
    detected = 0
    fallback = 0
    skipped = 0

    for person_name, image_paths in class_to_images.items():
        person_out_dir = cropped_dir / person_name
        person_out_dir.mkdir(parents=True, exist_ok=True)

        for idx, img_path in enumerate(image_paths, start=1):
            total += 1
            with Image.open(img_path) as pil_img:
                rgb_image = np.asarray(pil_img.convert("RGB"))

            bbox = detector.detect_largest_face(rgb_image)
            if bbox is not None:
                cropped = _crop_with_margin(rgb_image, bbox, margin=face_margin)
                detected += 1
            elif no_face_policy == "center_crop":
                cropped = _center_square_crop(rgb_image)
                fallback += 1
            elif no_face_policy == "keep_original":
                cropped = rgb_image
                fallback += 1
            else:
                skipped += 1
                continue

            if cropped.size == 0:
                skipped += 1
                continue

            out_path = person_out_dir / f"{person_name}_{idx:04d}.jpg"
            Image.fromarray(cropped).save(out_path, quality=95)

        # Remove empty person directory if all images were skipped
        if not any(person_out_dir.iterdir()):
            person_out_dir.rmdir()

    summary = CropSummary(
        total_images=total,
        detected_faces=detected,
        fallback_crops=fallback,
        skipped_images=skipped,
    )
    logger.info(
        "Face cropping finished | total=%d, detected=%d, fallback=%d, skipped=%d",
        summary.total_images,
        summary.detected_faces,
        summary.fallback_crops,
        summary.skipped_images,
    )
    return summary


def _per_class_stratified_split(
    class_to_images: dict[str, list[Path]],
    val_ratio: float,
    test_ratio: float,
    random_seed: int,
) -> tuple[
    list[tuple[Path, str]],
    list[tuple[Path, str]],
    list[tuple[Path, str]],
]:
    """Guarantee >= 1 sample per class in train, val, and test for small classes."""
    rng = np.random.default_rng(random_seed)
    train_items: list[tuple[Path, str]] = []
    val_items: list[tuple[Path, str]] = []
    test_items: list[tuple[Path, str]] = []

    for person_name, img_paths in sorted(class_to_images.items()):
        shuffled = list(img_paths)
        rng.shuffle(shuffled)
        n = len(shuffled)
        n_val = max(1, int(round(n * val_ratio)))
        n_test = max(1, int(round(n * test_ratio)))
        if n_val + n_test >= n:
            n_val = 1
            n_test = 1

        val_items.extend((p, person_name) for p in shuffled[:n_val])
        test_items.extend((p, person_name) for p in shuffled[n_val : n_val + n_test])
        train_items.extend((p, person_name) for p in shuffled[n_val + n_test :])

    return train_items, val_items, test_items


def stratified_split_dataset(
    cropped_dir: Path,
    paths: PathConfig,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42,
    drop_sparse_classes: bool = True,
) -> dict[str, dict[str, list[Path]]]:
    """Split cropped face images into stratified train/val/test folders."""
    total_ratio = train_ratio + val_ratio + test_ratio
    if not math.isclose(total_ratio, 1.0, rel_tol=1e-6):
        raise ValueError(
            f"Split ratios must sum to 1.0, got {total_ratio:.4f}."
        )

    class_to_images = scan_person_directories(cropped_dir)
    if not class_to_images:
        raise RuntimeError(f"No cropped images found in {cropped_dir}")

    too_small = {
        cls: len(imgs) for cls, imgs in class_to_images.items() if len(imgs) < 3
    }
    if too_small:
        if not drop_sparse_classes:
            raise ValueError(
                "Every class must have at least 3 cropped images for train/val/test split. "
                f"Too few samples in: {too_small}"
            )
        logger.warning(
            "Dropping %d classes with < 3 cropped images before splitting: %s",
            len(too_small),
            too_small,
        )
        class_to_images = {
            cls: imgs for cls, imgs in class_to_images.items() if len(imgs) >= 3
        }
        if not class_to_images:
            raise RuntimeError("No classes with >= 3 cropped images remain for splitting.")

    min_count = min(len(imgs) for imgs in class_to_images.values())
    if min_count >= 7:
        all_items: list[tuple[Path, str]] = [
            (img_path, person_name)
            for person_name, img_paths in sorted(class_to_images.items())
            for img_path in img_paths
        ]
        all_labels = [label for _, label in all_items]
        holdout_ratio = val_ratio + test_ratio
        train_items, temp_items = train_test_split(
            all_items,
            test_size=holdout_ratio,
            stratify=all_labels,
            random_state=random_seed,
        )
        temp_labels = [label for _, label in temp_items]
        val_items, test_items = train_test_split(
            temp_items,
            test_size=test_ratio / holdout_ratio,
            stratify=temp_labels,
            random_state=random_seed,
        )
    else:
        logger.warning(
            "Minimum class size is %d (< 7); using per-class stratified allocation "
            "to guarantee every class appears in train, val, and test.",
            min_count,
        )
        train_items, val_items, test_items = _per_class_stratified_split(
            class_to_images=class_to_images,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            random_seed=random_seed,
        )

    split_targets: dict[str, tuple[Path, list[tuple[Path, str]]]] = {
        "train": (paths.train_dir, train_items),
        "val": (paths.val_dir, val_items),
        "test": (paths.test_dir, test_items),
    }

    split_records: dict[str, dict[str, list[Path]]] = {}
    for split_name, (target_root, items) in split_targets.items():
        reset_directory(target_root, preserve_gitkeep=False)
        per_class: dict[str, list[Path]] = {}
        for src_path, person_name in items:
            dest_dir = target_root / person_name
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest_path = dest_dir / src_path.name
            shutil.copy2(src_path, dest_path)
            per_class.setdefault(person_name, []).append(dest_path)
        split_records[split_name] = per_class
        logger.info("Split %-5s: %d images across %d classes", split_name, len(items), len(per_class))

    return split_records


def build_transforms(
    image_size: tuple[int, int] = (128, 128),
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> tuple[transforms.Compose, transforms.Compose]:
    """Create training (augmented) and evaluation (deterministic) transforms."""
    train_transform = transforms.Compose(
        [
            transforms.Resize(image_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomAffine(
                degrees=15, translate=(0.06, 0.06), scale=(0.85, 1.15)
            ),
            transforms.ColorJitter(
                brightness=0.3, contrast=0.3, saturation=0.25, hue=0.05
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )

    eval_transform = transforms.Compose(
        [
            transforms.Resize(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    return train_transform, eval_transform


def create_dataloaders(
    paths: PathConfig = PathConfig(),
    config: PreprocessConfig = PreprocessConfig(),
) -> tuple[dict[str, DataLoader], list[str]]:
    """Build PyTorch DataLoaders for train, val, and test splits."""
    train_tf, eval_tf = build_transforms(
        image_size=config.image_size,
        mean=config.mean,
        std=config.std,
    )

    split_specs = [
        ("train", paths.train_dir, train_tf, True),
        ("val", paths.val_dir, eval_tf, False),
        ("test", paths.test_dir, eval_tf, False),
    ]

    pin_memory = torch.cuda.is_available()
    dataloaders: dict[str, DataLoader] = {}
    reference_classes: list[str] | None = None

    for split_name, split_dir, transform, shuffle in split_specs:
        if not split_dir.exists():
            raise FileNotFoundError(
                f"Split directory '{split_dir}' not found. Run preprocessing first."
            )
        dataset = datasets.ImageFolder(root=str(split_dir), transform=transform)
        if not dataset.classes:
            raise RuntimeError(f"Split '{split_name}' contains 0 classes.")

        if reference_classes is None:
            reference_classes = list(dataset.classes)
        elif dataset.classes != reference_classes:
            raise ValueError(
                f"Class mismatch in '{split_name}': {dataset.classes} != {reference_classes}"
            )

        dataloaders[split_name] = DataLoader(
            dataset,
            batch_size=config.batch_size,
            shuffle=shuffle,
            num_workers=config.num_workers,
            pin_memory=pin_memory,
        )

    assert reference_classes is not None
    return dataloaders, reference_classes


def verify_dataloaders(
    dataloaders: dict[str, DataLoader],
    class_names: list[str] | None = None,
) -> dict[str, tuple[int, ...]]:
    """Inspect one batch from each DataLoader and print shapes and class count."""
    first_loader = next(iter(dataloaders.values()))
    dataset_classes = getattr(first_loader.dataset, "classes", None)
    resolved_classes = class_names or dataset_classes or []
    num_classes = len(resolved_classes)

    batch_shapes: dict[str, tuple[int, ...]] = {}
    separator = "=" * 65
    print(f"\n{separator}")
    print(" PyTorch DataLoader Verification")
    print(separator)
    print(f" num_classes : {num_classes}")
    if resolved_classes:
        preview = ", ".join(resolved_classes[:8])
        suffix = "..." if num_classes > 8 else ""
        print(f" Classes     : [{preview}{suffix}]")
    print("-" * 65)

    for split_name, loader in dataloaders.items():
        images, labels = next(iter(loader))
        batch_shapes[split_name] = tuple(images.shape)

        assert images.ndim == 4, f"Expected 4D tensor (B, C, H, W), got {images.shape}"
        assert images.shape[1] == 3, f"Expected 3 RGB channels, got {images.shape[1]}"
        assert int(labels.max().item()) < num_classes, "Label index exceeds num_classes"

        print(
            f" {split_name:<5} | samples={len(loader.dataset):<5} | "
            f"batch_shape={tuple(images.shape)} | labels_shape={tuple(labels.shape)} | "
            f"dtype={images.dtype} | range=[{float(images.min()):.2f}, {float(images.max()):.2f}]"
        )

    print(f"{separator}\n")
    return batch_shapes


def run_preprocessing_pipeline(
    paths: PathConfig = PathConfig(),
    config: PreprocessConfig = PreprocessConfig(),
) -> tuple[dict[str, DataLoader], list[str]]:
    """Execute face cropping, stratified splitting, DataLoader setup, and verification."""
    detector = create_face_detector(
        detector_name=config.detector,
        min_face_size=config.min_face_size,
    )
    crop_faces_dataset(
        raw_dir=paths.raw_dir,
        cropped_dir=paths.cropped_dir,
        detector=detector,
        face_margin=config.face_margin,
        no_face_policy=config.no_face_policy,
    )

    cropped_classes = scan_person_directories(paths.cropped_dir)
    print_dataset_statistics(
        cropped_classes,
        title="Cropped Face Dataset Statistics",
    )

    stratified_split_dataset(
        cropped_dir=paths.cropped_dir,
        paths=paths,
        train_ratio=config.train_ratio,
        val_ratio=config.val_ratio,
        test_ratio=config.test_ratio,
        random_seed=config.random_seed,
    )

    dataloaders, class_names = create_dataloaders(paths=paths, config=config)
    verify_dataloaders(dataloaders, class_names=class_names)
    return dataloaders, class_names


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for preprocessing and DataLoader verification."""
    parser = argparse.ArgumentParser(
        description="Crop faces, split dataset (70/15/15), and build PyTorch DataLoaders."
    )
    parser.add_argument(
        "--detector",
        choices=("haar", "mtcnn"),
        default="haar",
        help="Face detector backend (default: haar).",
    )
    parser.add_argument(
        "--no-face-policy",
        choices=("skip", "center_crop", "keep_original"),
        default="skip",
        help="Action when no face is detected in an image (default: skip).",
    )
    parser.add_argument(
        "--face-margin",
        type=float,
        default=0.15,
        help="Relative margin added around detected face bounding box (default: 0.15).",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=128,
        help="Square resize dimension for PyTorch transforms, e.g. 128 or 224 (default: 128).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for DataLoaders (default: 32).",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="Number of DataLoader worker processes (default: 0).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for stratified splitting (default: 42).",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Skip cropping/splitting and only verify existing split DataLoaders.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    paths = PathConfig()
    config = PreprocessConfig(
        detector=args.detector,
        no_face_policy=args.no_face_policy,
        face_margin=args.face_margin,
        image_size=(args.image_size, args.image_size),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        random_seed=args.seed,
    )

    if args.verify_only:
        dataloaders, class_names = create_dataloaders(paths=paths, config=config)
        verify_dataloaders(dataloaders, class_names=class_names)
    else:
        run_preprocessing_pipeline(paths=paths, config=config)


if __name__ == "__main__":
    main()
