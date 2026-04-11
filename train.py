from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from polypseg.config import load_config
from polypseg.data import KvasirSegDataset, build_transforms, create_or_load_split, discover_pairs
from polypseg.losses import BCEDiceLoss
from polypseg.metrics import compute_segmentation_metrics
from polypseg.models import build_model
from polypseg.utils import append_history_row, ensure_dir, remove_if_exists, save_json, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a polyp segmentation model.")
    parser.add_argument("--config", required=True, help="Path to the YAML config file.")
    return parser.parse_args()


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_function: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    amp: bool = False,
) -> dict[str, float]:
    """Run one full pass over a loader and return average loss/metrics."""
    is_training = optimizer is not None
    model.train(is_training)

    # AMP is only enabled on CUDA; on CPU this becomes a no-op.
    scaler = torch.amp.GradScaler(device="cuda", enabled=amp and device.type == "cuda")

    totals = {"loss": 0.0, "dice": 0.0, "iou": 0.0, "precision": 0.0, "recall": 0.0}
    sample_count = 0

    progress = tqdm(loader, leave=False)
    for batch in progress:
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)

        if is_training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_training):
            with torch.amp.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
                logits = model(images)
                loss = loss_function(logits, masks)

            if is_training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

        metrics = compute_segmentation_metrics(logits.detach(), masks.detach())
        batch_size = images.size(0)

        totals["loss"] += float(loss.item()) * batch_size
        for key, value in metrics.items():
            totals[key] += value * batch_size

        sample_count += batch_size
        progress.set_description(
            f"{'train' if is_training else 'val'} loss={loss.item():.4f} dice={metrics['dice']:.4f}"
        )

    return {key: value / sample_count for key, value in totals.items()}


def main() -> None:
    args = parse_args()
    config = load_config(args.config)

    dataset_cfg = config["dataset"]
    training_cfg = config["training"]
    loss_cfg = config["loss"]

    set_seed(dataset_cfg["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = ensure_dir(Path(training_cfg["output_dir"]) / config["experiment_name"])
    split_path = Path(dataset_cfg["split_path"])
    config["dataset"]["split_path"] = str(split_path)

    # Rerunning the same experiment name should not silently append stale metrics.
    history_path = run_dir / "history.csv"
    remove_if_exists(history_path)
    remove_if_exists(run_dir / "best.pt")
    remove_if_exists(run_dir / "training_summary.json")
    remove_if_exists(run_dir / "test_metrics.json")
    remove_if_exists(run_dir / "test_visualizations")
    save_json(run_dir / "resolved_config.json", config)

    pairs = discover_pairs(dataset_cfg["root"])
    # Every experiment reuses the same saved split so model comparisons stay fair.
    split = create_or_load_split(
        pairs=pairs,
        val_fraction=dataset_cfg["val_fraction"],
        test_fraction=dataset_cfg["test_fraction"],
        seed=dataset_cfg["seed"],
        split_path=split_path,
    )

    train_dataset = KvasirSegDataset(
        split["train"], transform=build_transforms(dataset_cfg["image_size"], training=True)
    )
    val_dataset = KvasirSegDataset(
        split["val"], transform=build_transforms(dataset_cfg["image_size"], training=False)
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=training_cfg["batch_size"],
        shuffle=True,
        num_workers=training_cfg["num_workers"],
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=training_cfg["batch_size"],
        shuffle=False,
        num_workers=training_cfg["num_workers"],
        pin_memory=device.type == "cuda",
    )

    model = build_model(config["model"]).to(device)
    loss_function = BCEDiceLoss(bce_weight=loss_cfg["bce_weight"])
    optimizer = AdamW(
        model.parameters(),
        lr=training_cfg["learning_rate"],
        weight_decay=training_cfg["weight_decay"],
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=training_cfg["epochs"])

    best_dice = -1.0

    print(f"Training on {device} with {len(split['train'])} train / {len(split['val'])} val samples.")

    for epoch in range(1, training_cfg["epochs"] + 1):
        train_metrics = run_epoch(
            model=model,
            loader=train_loader,
            loss_function=loss_function,
            device=device,
            optimizer=optimizer,
            amp=training_cfg["amp"],
        )
        val_metrics = run_epoch(
            model=model,
            loader=val_loader,
            loss_function=loss_function,
            device=device,
            optimizer=None,
            amp=training_cfg["amp"],
        )
        scheduler.step()

        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_dice": train_metrics["dice"],
            "train_iou": train_metrics["iou"],
            "val_loss": val_metrics["loss"],
            "val_dice": val_metrics["dice"],
            "val_iou": val_metrics["iou"],
            "val_precision": val_metrics["precision"],
            "val_recall": val_metrics["recall"],
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        append_history_row(history_path, row)

        print(
            f"Epoch {epoch:02d} | "
            f"train_dice={train_metrics['dice']:.4f} "
            f"val_dice={val_metrics['dice']:.4f} "
            f"val_iou={val_metrics['iou']:.4f}"
        )

        if val_metrics["dice"] > best_dice:
            best_dice = val_metrics["dice"]
            # We only keep the checkpoint that performed best on the validation split.
            checkpoint = {
                "epoch": epoch,
                "config": config,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_metrics": val_metrics,
            }
            torch.save(checkpoint, run_dir / "best.pt")

    save_json(
        run_dir / "training_summary.json",
        {
            "best_val_dice": best_dice,
            "run_dir": str(run_dir),
            "device": str(device),
        },
    )


if __name__ == "__main__":
    main()
