"""Step 4: Evaluate a trained CNN model on the test set and visualize errors.

Loads a checkpoint (e.g. ``models/best_cnn_model.pth`` or ``artifacts/*_best.pt``),
runs inference under ``model.eval()`` and ``torch.no_grad()``, prints Test Accuracy
and a full Classification Report, saves ``results/confusion_matrix.png``, and
renders misclassified face examples to ``results/misclassified_examples.png``.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch import nn
from torch.utils.data import DataLoader

from src.config import IMAGENET_MEAN, IMAGENET_STD, PathConfig, PreprocessConfig
from src.model import MODEL_NAMES, create_model
from src.preprocess import create_dataloaders
from src.tune import diagnose_fit, measure_split_accuracy
from src.utils import setup_logger

logger = setup_logger(__name__)


@dataclass(frozen=True)
class MisclassifiedSample:
    """Metadata and tensor for a single misclassified test image."""

    image: torch.Tensor
    true_idx: int
    pred_idx: int
    confidence: float
    source_path: str | None = None


def resolve_checkpoint_path(
    checkpoint: Path | None = None,
    paths: PathConfig = PathConfig(),
) -> Path:
    """Resolve an explicit checkpoint path or pick the first trained model found."""
    if checkpoint is not None:
        if not checkpoint.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
        return checkpoint

    candidates = (
        paths.models_dir / "best_cnn_model.pth",
        paths.artifacts_dir / "facenet_best.pt",
        paths.artifacts_dir / "resnet18_best.pt",
        paths.artifacts_dir / "mobilenet_v2_best.pt",
        paths.artifacts_dir / "custom_best.pt",
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate

    tuning_report = paths.results_dir / "tuning_comparison.json"
    if tuning_report.exists():
        try:
            payload = json.loads(tuning_report.read_text(encoding="utf-8"))
            best_ckpt = Path(payload["best_experiment"]["checkpoint"])
            if best_ckpt.exists():
                return best_ckpt
        except (KeyError, TypeError, ValueError):
            pass

    for tuning_ckpt in sorted((paths.artifacts_dir / "tuning").glob("*/*.pt")):
        if tuning_ckpt.exists():
            return tuning_ckpt

    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        f"No trained checkpoint found ({searched}). Train a model first with "
        "'python -m src.train --model custom'."
    )


def load_model_for_evaluation(
    checkpoint_path: Path,
    model_name: str | None = None,
    class_names: list[str] | None = None,
    device: str | torch.device = "cpu",
) -> tuple[nn.Module, list[str], tuple[int, int]]:
    """Load a checkpoint into ``model.eval()`` mode.

    Supports both dictionary checkpoints created by ``src.train`` and raw
    ``state_dict`` files (requiring ``class_names``).
    """
    payload = torch.load(checkpoint_path, map_location=device, weights_only=True)

    if isinstance(payload, dict) and "state_dict" in payload:
        resolved_name = str(payload.get("model_name") or model_name or "custom")
        resolved_classes = list(payload.get("class_names") or class_names or [])
        raw_size = payload.get("image_size", [128, 128])
        image_size = (int(raw_size[0]), int(raw_size[1]))
        state_dict = payload["state_dict"]
    elif isinstance(payload, dict):
        resolved_name = str(model_name or "custom")
        resolved_classes = list(class_names or [])
        image_size = (128, 128)
        state_dict = payload
    else:
        raise ValueError(f"Unsupported checkpoint format in {checkpoint_path}.")

    if not resolved_classes:
        raise ValueError(
            "class_names could not be determined from the checkpoint; pass "
            "class_names or a test DataLoader with class metadata."
        )

    model = create_model(
        resolved_name,
        num_classes=len(resolved_classes),
        pretrained=False,
    )
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, resolved_classes, image_size


def collect_predictions(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
) -> tuple[list[int], list[int], list[MisclassifiedSample]]:
    """Run inference over ``test_loader`` in ``eval()`` + ``no_grad()`` mode."""
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []
    misclassified: list[MisclassifiedSample] = []

    dataset_samples = getattr(test_loader.dataset, "samples", None)
    sample_offset = 0

    with torch.no_grad():
        for images, labels in test_loader:
            batch_size = images.size(0)
            images_dev = images.to(device)
            logits = model(images_dev)
            probs = torch.softmax(logits, dim=1)
            confs, preds = probs.max(dim=1)

            labels_list = labels.tolist()
            preds_list = preds.cpu().tolist()
            confs_list = confs.cpu().tolist()

            y_true.extend(labels_list)
            y_pred.extend(preds_list)

            for i, (true_idx, pred_idx, conf) in enumerate(
                zip(labels_list, preds_list, confs_list)
            ):
                if true_idx != pred_idx:
                    src_path: str | None = None
                    if dataset_samples is not None and (sample_offset + i) < len(dataset_samples):
                        src_path = str(dataset_samples[sample_offset + i][0])
                    misclassified.append(
                        MisclassifiedSample(
                            image=images[i].detach().cpu(),
                            true_idx=true_idx,
                            pred_idx=pred_idx,
                            confidence=float(conf),
                            source_path=src_path,
                        )
                    )
            sample_offset += batch_size

    return y_true, y_pred, misclassified


def plot_confusion_matrix(
    y_true: list[int],
    y_pred: list[int],
    class_names: list[str],
    output_path: Path,
    show: bool = False,
) -> Path:
    """Plot and save a confusion matrix heatmap using matplotlib and seaborn."""
    labels = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    fig_side = max(6.0, min(18.0, 0.75 * len(class_names) + 2.5))
    fig, ax = plt.subplots(figsize=(fig_side, fig_side * 0.85))
    sns.heatmap(
        cm,
        annot=len(class_names) <= 25,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=True,
        ax=ax,
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title("Confusion Matrix - CNN Facial Recognition")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return output_path


def _unnormalize_image(
    tensor: torch.Tensor,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
) -> np.ndarray:
    """Convert a normalized ``(C, H, W)`` tensor back to ``[0, 1]`` ``(H, W, C)``."""
    mean_t = torch.tensor(mean, dtype=tensor.dtype).view(3, 1, 1)
    std_t = torch.tensor(std, dtype=tensor.dtype).view(3, 1, 1)
    restored = (tensor * std_t + mean_t).clamp(0.0, 1.0)
    return restored.permute(1, 2, 0).numpy()


def plot_misclassified_examples(
    misclassified: list[MisclassifiedSample],
    class_names: list[str],
    output_path: Path,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
    max_examples: int = 16,
    show: bool = False,
) -> Path | None:
    """Save a grid of misclassified images showing true vs predicted labels."""
    if not misclassified:
        logger.info("No misclassified images found (100%% accuracy on test set).")
        return None

    samples = misclassified[:max_examples]
    cols = min(4, len(samples))
    rows = math.ceil(len(samples) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 3.6 * rows))
    axes_list = np.atleast_1d(axes).ravel()

    for ax, sample in zip(axes_list, samples):
        ax.imshow(_unnormalize_image(sample.image, mean=mean, std=std))
        true_name = class_names[sample.true_idx]
        pred_name = class_names[sample.pred_idx]
        ax.set_title(
            f"True: {true_name}\nPred: {pred_name} ({sample.confidence:.1%})",
            fontsize=9,
            color="crimson",
        )
        ax.axis("off")

    for ax in axes_list[len(samples) :]:
        ax.axis("off")

    fig.suptitle(
        f"Misclassified Test Examples (showing {len(samples)} of {len(misclassified)})",
        fontsize=12,
    )
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return output_path


def evaluate_model(
    model: nn.Module,
    test_loader: DataLoader,
    class_names: list[str],
    output_dir: Path = PathConfig().results_dir,
    device: torch.device | str = "cpu",
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
    max_misclassified: int = 16,
    show: bool = False,
) -> dict[str, object]:
    """Evaluate ``model`` on ``test_loader``, print metrics, and save plots."""
    dev = torch.device(device)
    model = model.to(dev)
    y_true, y_pred, misclassified = collect_predictions(model, test_loader, dev)

    if not y_true:
        raise RuntimeError("test_loader yielded 0 samples.")

    test_acc = float(accuracy_score(y_true, y_pred))
    labels = list(range(len(class_names)))
    report_text = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_names,
        zero_division=0,
    )
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    separator = "=" * 65
    print(f"\n{separator}")
    print(" Test Set Evaluation Results")
    print(separator)
    print(f" Test Samples   : {len(y_true)}")
    print(f" Test Accuracy  : {test_acc:.4f} ({test_acc:.2%})")
    print(f" Misclassified  : {len(misclassified)}")
    print(f"{separator}\n")
    print("Classification Report:\n")
    print(report_text)

    if misclassified:
        print(f"Misclassified Examples (up to {max_misclassified}):")
        for idx, sample in enumerate(misclassified[:max_misclassified], start=1):
            path_note = f" | file={sample.source_path}" if sample.source_path else ""
            print(
                f"  {idx:2d}. True={class_names[sample.true_idx]} | "
                f"Pred={class_names[sample.pred_idx]} ({sample.confidence:.2%}){path_note}"
            )
        print()

    output_dir.mkdir(parents=True, exist_ok=True)
    cm_path = plot_confusion_matrix(
        y_true,
        y_pred,
        class_names,
        output_path=output_dir / "confusion_matrix.png",
        show=show,
    )
    mis_path = plot_misclassified_examples(
        misclassified,
        class_names,
        output_path=output_dir / "misclassified_examples.png",
        mean=mean,
        std=std,
        max_examples=max_misclassified,
        show=show,
    )

    summary: dict[str, object] = {
        "num_samples": len(y_true),
        "test_accuracy": test_acc,
        "num_misclassified": len(misclassified),
        "confusion_matrix_path": str(cm_path),
        "misclassified_plot_path": str(mis_path) if mis_path else None,
        "classification_report": report_dict,
        "misclassified": [
            {
                "true_label": class_names[s.true_idx],
                "predicted_label": class_names[s.pred_idx],
                "confidence": round(s.confidence, 4),
                "source_path": s.source_path,
            }
            for s in misclassified
        ],
    }
    report_json = output_dir / "evaluation_report.json"
    report_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Confusion matrix saved to %s", cm_path)
    if mis_path is not None:
        logger.info("Misclassified examples plot saved to %s", mis_path)
    logger.info("Evaluation report saved to %s", report_json)
    return summary


def run_fit_diagnosis(
    model: nn.Module,
    paths: PathConfig,
    image_size: tuple[int, int],
    batch_size: int,
    device: str | torch.device,
    test_acc: float,
    num_workers: int = 0,
) -> dict[str, float]:
    """Measure train/val accuracy for ``model`` and print the fit diagnosis."""
    train_acc = measure_split_accuracy(
        model, paths.train_dir, image_size, batch_size, device, num_workers
    )
    val_acc = measure_split_accuracy(
        model, paths.val_dir, image_size, batch_size, device, num_workers
    )
    diagnosis = diagnose_fit(train_acc, val_acc, test_acc)
    print("=== Fit Diagnosis ===")
    print(f"Train Acc: {train_acc:.2%} | Val Acc: {val_acc:.2%} | Test Acc: {test_acc:.2%}")
    print(f"Status: {diagnosis.status} (train-val gap {diagnosis.train_val_gap:+.2%})")
    print("Recommendations:")
    for idx, rec in enumerate(diagnosis.recommendations, start=1):
        print(f"  {idx}. {rec}")
    print()
    return {"train": train_acc, "val": val_acc, "test": test_acc}


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for test-set evaluation."""
    paths = PathConfig()
    parser = argparse.ArgumentParser(
        description="Evaluate a trained CNN model on the test split."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Path to checkpoint (.pt/.pth). Defaults to models/best_cnn_model.pth or artifacts/*_best.pt.",
    )
    parser.add_argument(
        "--model-name",
        choices=MODEL_NAMES,
        default=None,
        help="Model architecture name if loading a raw state_dict checkpoint.",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-misclassified", type=int, default=16)
    parser.add_argument("--output-dir", type=Path, default=paths.results_dir)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--diagnose",
        action="store_true",
        help="Also measure train/val accuracy (no augmentation) and diagnose over/underfitting.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display matplotlib figures interactively in addition to saving them.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    paths = PathConfig()
    checkpoint_path = resolve_checkpoint_path(args.checkpoint, paths=paths)

    preliminary = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    ckpt_size = (
        tuple(preliminary["image_size"])
        if isinstance(preliminary, dict) and "image_size" in preliminary
        else (128, 128)
    )
    resolved_size = (
        (args.image_size, args.image_size) if args.image_size else (int(ckpt_size[0]), int(ckpt_size[1]))
    )

    data_config = PreprocessConfig(
        image_size=resolved_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    dataloaders, loader_classes = create_dataloaders(paths=paths, config=data_config)

    model, class_names, _ = load_model_for_evaluation(
        checkpoint_path=checkpoint_path,
        model_name=args.model_name,
        class_names=loader_classes,
        device=args.device,
    )
    if class_names != loader_classes:
        raise ValueError(
            f"Checkpoint classes {class_names} do not match test dataset classes {loader_classes}."
        )

    summary = evaluate_model(
        model=model,
        test_loader=dataloaders["test"],
        class_names=class_names,
        output_dir=args.output_dir,
        device=args.device,
        mean=data_config.mean,
        std=data_config.std,
        max_misclassified=args.max_misclassified,
        show=args.show,
    )

    if args.diagnose:
        run_fit_diagnosis(
            model, paths, resolved_size, args.batch_size, args.device,
            float(summary["test_accuracy"]), args.num_workers,
        )


if __name__ == "__main__":
    main()
