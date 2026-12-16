"""Step 5: Diagnose overfitting/underfitting, tune hyperparameters, and compare models.

Provides:
1. ``diagnose_fit(train_acc, val_acc, test_acc)`` to classify Overfitting vs
   Underfitting vs Good Fit and recommend concrete hyperparameter updates.
2. ``run_tuning_experiments(...)`` to benchmark 3 custom CNN hyperparameter
   configurations plus ``mobilenet_v2`` transfer learning, printing a ranked
   accuracy comparison table so the best model can be selected.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets

from src.config import PathConfig, PreprocessConfig, TrainConfig
from src.preprocess import build_transforms, create_dataloaders
from src.train import load_checkpoint, train_model
from src.utils import setup_logger

logger = setup_logger(__name__)


@dataclass(frozen=True)
class TuningExperiment:
    """Named hyperparameter and architecture configuration for tuning."""

    name: str
    model_name: str
    learning_rate: float
    dropout: float
    weight_decay: float
    batch_size: int
    freeze_backbone: bool = True


DEFAULT_EXPERIMENTS: tuple[TuningExperiment, ...] = (
    TuningExperiment(
        name="custom_baseline",
        model_name="custom",
        learning_rate=1e-3,
        dropout=0.5,
        weight_decay=1e-4,
        batch_size=32,
    ),
    TuningExperiment(
        name="custom_regularized",
        model_name="custom",
        learning_rate=5e-4,
        dropout=0.6,
        weight_decay=5e-4,
        batch_size=16,
    ),
    TuningExperiment(
        name="custom_low_reg",
        model_name="custom",
        learning_rate=2e-3,
        dropout=0.3,
        weight_decay=1e-5,
        batch_size=32,
    ),
    TuningExperiment(
        name="mobilenet_v2_tl",
        model_name="mobilenet_v2",
        learning_rate=1e-3,
        dropout=0.4,
        weight_decay=1e-4,
        batch_size=32,
        freeze_backbone=True,
    ),
    TuningExperiment(
        name="mobilenet_v2_finetuned",
        model_name="mobilenet_v2",
        learning_rate=1e-3,
        dropout=0.4,
        weight_decay=1e-4,
        batch_size=16,
        freeze_backbone=False,
    ),
    TuningExperiment(
        name="resnet18_finetuned",
        model_name="resnet18",
        learning_rate=1e-3,
        dropout=0.4,
        weight_decay=1e-4,
        batch_size=16,
        freeze_backbone=False,
    ),
    TuningExperiment(
        name="facenet_vggface2",
        model_name="facenet",
        learning_rate=1e-2,
        dropout=0.2,
        weight_decay=1e-4,
        batch_size=32,
        freeze_backbone=True,
    ),
)


@dataclass(frozen=True)
class FitDiagnosis:
    """Diagnosis summary and actionable hyperparameter recommendations."""

    status: str
    train_val_gap: float
    val_test_gap: float | None
    recommendations: tuple[str, ...]


def _normalize_ratio(value: float) -> float:
    """Accept either [0, 1] ratios or [0, 100] percentages."""
    return value / 100.0 if value > 1.0 else value


def diagnose_fit(
    train_acc: float,
    val_acc: float,
    test_acc: float | None = None,
) -> FitDiagnosis:
    """Diagnose Overfitting / Underfitting / Good Fit from split accuracies."""
    tr = _normalize_ratio(train_acc)
    va = _normalize_ratio(val_acc)
    te = _normalize_ratio(test_acc) if test_acc is not None else None

    train_val_gap = tr - va
    val_test_gap = (va - te) if te is not None else None

    if train_val_gap >= 0.10:
        status = "Overfitting"
        recs = [
            "Increase Dropout (e.g. 0.5 -> 0.6) to reduce co-adaptation.",
            "Increase Weight Decay (e.g. 1e-4 -> 5e-4 or 1e-3) in AdamW.",
            "Lower Learning Rate (e.g. 1e-3 -> 5e-4) and keep Early Stopping active.",
            "Strengthen Data Augmentation (higher ColorJitter/Rotation or more images per person).",
            "Try smaller Batch Size (32 -> 16) or MobileNetV2 Transfer Learning with frozen backbone.",
        ]
    elif tr < 0.70:
        status = "Underfitting"
        recs = [
            "Reduce Dropout (e.g. 0.5 -> 0.25 or 0.3) and Weight Decay (1e-4 -> 1e-5).",
            "Increase Learning Rate slightly (e.g. 1e-3 -> 2e-3) or train for more epochs.",
            "Use Transfer Learning (MobileNetV2 / ResNet18) with --unfreeze for deeper feature adaptation.",
            "Verify face cropping quality (--detector mtcnn or inspect data/processed/cropped/).",
        ]
    else:
        status = "Good Fit"
        recs = [
            "Generalization is balanced; compare Custom CNN against MobileNetV2/ResNet18.",
            "If further accuracy is needed, fine-tune MobileNetV2 with --unfreeze and lr=1e-4.",
        ]

    if val_test_gap is not None and abs(val_test_gap) >= 0.08:
        recs.append(
            f"Validation-to-Test gap is {val_test_gap:+.2%}; verify stratified split balance or increase test samples."
        )

    return FitDiagnosis(
        status=status,
        train_val_gap=round(train_val_gap, 4),
        val_test_gap=round(val_test_gap, 4) if val_test_gap is not None else None,
        recommendations=tuple(recs),
    )


@torch.no_grad()
def measure_split_accuracy(
    model: nn.Module,
    split_dir: Path,
    image_size: tuple[int, int],
    batch_size: int,
    device: str | torch.device,
    num_workers: int = 0,
) -> float:
    """Accuracy on a split with the deterministic eval transform.

    The training DataLoader applies random augmentation and shuffling, so
    measuring train accuracy through it understates the true value and can
    make the fit diagnosis report Underfitting by mistake.
    """
    _, eval_tf = build_transforms(image_size=image_size)
    dataset = datasets.ImageFolder(root=str(split_dir), transform=eval_tf)
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    dev = torch.device(device)
    model = model.to(dev).eval()
    y_true: list[int] = []
    y_pred: list[int] = []
    for images, labels in loader:
        y_pred.extend(model(images.to(dev)).argmax(dim=1).cpu().tolist())
        y_true.extend(labels.tolist())
    return float(accuracy_score(y_true, y_pred))


def format_tuning_table(rows: list[dict[str, object]]) -> str:
    """Format experiment results as a Markdown comparison table."""
    lines = [
        "| Rank | Experiment | Model | LR | Dropout | WD | Batch | Train Acc | Val Acc | Test Acc | Test Macro-F1 | Fit Status |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for rank, row in enumerate(rows, start=1):
        lines.append(
            f"| {rank} | {row['experiment']} | {row['model']} "
            f"| {row['learning_rate']:.0e} | {row['dropout']:.2f} "
            f"| {row['weight_decay']:.0e} | {row['batch_size']} "
            f"| {row['train_acc']:.4f} | {row['val_acc']:.4f} "
            f"| {row['test_acc']:.4f} | {row['test_macro_f1']:.4f} "
            f"| {row['fit_status']} |"
        )
    return "\n".join(lines)


def run_tuning_experiments(
    experiments: tuple[TuningExperiment, ...] = DEFAULT_EXPERIMENTS,
    paths: PathConfig = PathConfig(),
    epochs: int = 15,
    patience: int = 4,
    image_size: tuple[int, int] = (128, 128),
    pretrained: bool = True,
    num_workers: int = 0,
    seed: int = 42,
    output_dir: Path | None = None,
    device: str | torch.device = "cpu",
) -> dict[str, object]:
    """Run all tuning experiments and return ranked comparison results."""
    dev = torch.device(device)
    resolved_out = output_dir or paths.results_dir
    resolved_out.mkdir(parents=True, exist_ok=True)
    tuning_ckpt_root = paths.artifacts_dir / "tuning"

    loader_cache: dict[int, tuple[dict[str, object], list[str]]] = {}
    rows: list[dict[str, object]] = []

    for exp in experiments:
        if exp.batch_size not in loader_cache:
            data_cfg = PreprocessConfig(
                image_size=image_size,
                batch_size=exp.batch_size,
                num_workers=num_workers,
                random_seed=seed,
            )
            loader_cache[exp.batch_size] = create_dataloaders(paths=paths, config=data_cfg)
        dataloaders, class_names = loader_cache[exp.batch_size]

        train_cfg = TrainConfig(
            epochs=epochs,
            learning_rate=exp.learning_rate,
            weight_decay=exp.weight_decay,
            dropout=exp.dropout,
            patience=patience,
            pretrained=pretrained,
            freeze_backbone=exp.freeze_backbone,
            random_seed=seed,
        )
        exp_dir = tuning_ckpt_root / exp.name
        result = train_model(
            name=exp.model_name,
            dataloaders=dataloaders,
            class_names=class_names,
            config=train_cfg,
            image_size=image_size,
            output_dir=exp_dir,
            device=dev,
        )

        # Train accuracy on the restored best checkpoint, WITHOUT augmentation.
        best_model, _ = load_checkpoint(Path(result["checkpoint"]), device=str(dev))
        train_acc = measure_split_accuracy(
            best_model, paths.train_dir, image_size, exp.batch_size, dev, num_workers
        )
        val_acc = float(result["val"]["accuracy"])
        test_acc = float(result["test"]["accuracy"])
        diagnosis = diagnose_fit(train_acc, val_acc, test_acc)

        rows.append(
            {
                "experiment": exp.name,
                "model": exp.model_name,
                "learning_rate": exp.learning_rate,
                "dropout": exp.dropout,
                "weight_decay": exp.weight_decay,
                "batch_size": exp.batch_size,
                "train_acc": train_acc,
                "val_acc": val_acc,
                "val_loss": float(result["val"]["loss"]),
                "test_acc": test_acc,
                "test_macro_f1": float(result["test"]["macro_f1"]),
                "best_epoch": result["best_epoch"],
                "fit_status": diagnosis.status,
                "recommendations": list(diagnosis.recommendations),
                "checkpoint": result["checkpoint"],
            }
        )

    rows.sort(
        key=lambda r: (
            float(r["val_acc"]),
            -float(r.get("val_loss", 0.0)),
            float(r["test_acc"]),
        ),
        reverse=True,
    )
    best_row = rows[0]
    table_md = format_tuning_table(rows)

    print(f"\n{table_md}\n")
    print(
        f"Best Experiment: {best_row['experiment']} ({best_row['model']}) | "
        f"Val Acc={best_row['val_acc']:.4f} | Test Acc={best_row['test_acc']:.4f} | "
        f"Checkpoint={best_row['checkpoint']}\n"
    )

    payload: dict[str, object] = {
        "best_experiment": best_row,
        "experiments": rows,
        "table_markdown": table_md,
    }
    (resolved_out / "tuning_comparison.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    (resolved_out / "tuning_comparison.md").write_text(
        f"# Hyperparameter Tuning & Model Comparison\n\n{table_md}\n\n"
        f"**Best:** `{best_row['experiment']}` (`{best_row['checkpoint']}`)\n",
        encoding="utf-8",
    )
    logger.info("Tuning report saved to %s", resolved_out / "tuning_comparison.json")
    return payload


def _print_diagnosis(train_acc: float, val_acc: float, test_acc: float | None) -> None:
    diagnosis = diagnose_fit(train_acc, val_acc, test_acc)
    print("\n=== Fit Diagnosis ===")
    print(f"Status        : {diagnosis.status}")
    print(f"Train-Val Gap : {diagnosis.train_val_gap:+.2%}")
    if diagnosis.val_test_gap is not None:
        print(f"Val-Test Gap  : {diagnosis.val_test_gap:+.2%}")
    print("Recommendations:")
    for idx, rec in enumerate(diagnosis.recommendations, start=1):
        print(f"  {idx}. {rec}")
    print()


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for fit diagnosis or tuning experiments."""
    defaults = TrainConfig()
    parser = argparse.ArgumentParser(
        description="Diagnose overfitting/underfitting and compare CNN tuning configs."
    )
    parser.add_argument(
        "--diagnose",
        action="store_true",
        help="Only diagnose from --train-acc, --val-acc, and optional --test-acc.",
    )
    parser.add_argument("--train-acc", type=float, default=None)
    parser.add_argument("--val-acc", type=float, default=None)
    parser.add_argument("--test-acc", type=float, default=None)

    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=defaults.random_seed)
    parser.add_argument(
        "--custom-only",
        action="store_true",
        help="Run only the 3 Custom CNN configurations (skip MobileNetV2).",
    )
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=PathConfig().results_dir)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    if args.diagnose and (args.train_acc is None or args.val_acc is None):
        parser.error("--diagnose requires --train-acc and --val-acc")
    return args


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    if args.diagnose:
        _print_diagnosis(args.train_acc, args.val_acc, args.test_acc)
        return

    selected = tuple(
        exp
        for exp in DEFAULT_EXPERIMENTS
        if not (args.custom_only and exp.model_name != "custom")
    )
    run_tuning_experiments(
        experiments=selected,
        epochs=args.epochs,
        patience=args.patience,
        image_size=(args.image_size, args.image_size),
        pretrained=not args.no_pretrained,
        num_workers=args.num_workers,
        seed=args.seed,
        output_dir=args.output_dir,
        device=args.device,
    )


if __name__ == "__main__":
    main()
