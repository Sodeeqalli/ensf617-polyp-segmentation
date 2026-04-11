from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from polypseg.config import load_config
from polypseg.data import (
    KvasirSegDataset,
    build_transforms,
    create_or_load_split,
    denormalize_image,
    discover_pairs,
)
from polypseg.losses import BCEDiceLoss
from polypseg.metrics import compute_segmentation_metrics
from polypseg.models import build_model
from polypseg.utils import ensure_dir, remove_if_exists, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a polyp segmentation model.")
    parser.add_argument("--config", required=True, help="Path to the YAML config file.")
    parser.add_argument("--checkpoint", required=True, help="Checkpoint produced by train.py.")
    parser.add_argument("--num-visualizations", type=int, default=8)
    return parser.parse_args()


def save_visualizations(
    images: torch.Tensor,
    masks: torch.Tensor,
    logits: torch.Tensor,
    image_ids: list[str],
    output_dir: Path,
) -> None:
    """Save side-by-side qualitative panels for a small subset of test images."""
    probabilities = torch.sigmoid(logits)
    predictions = (probabilities >= 0.5).float()

    for image_tensor, mask_tensor, prediction_tensor, image_id in zip(
        images, masks, predictions, image_ids
    ):
        image = denormalize_image(image_tensor)
        mask = mask_tensor.detach().cpu().squeeze(0).numpy()
        prediction = prediction_tensor.detach().cpu().squeeze(0).numpy()

        figure, axes = plt.subplots(1, 3, figsize=(12, 4))
        axes[0].imshow(image)
        axes[0].set_title("Image")
        axes[1].imshow(mask, cmap="gray")
        axes[1].set_title("Ground Truth")
        axes[2].imshow(image)
        axes[2].imshow(prediction, cmap="jet", alpha=0.45)
        axes[2].set_title("Prediction Overlay")

        for axis in axes:
            axis.axis("off")

        figure.tight_layout()
        figure.savefig(output_dir / f"{image_id}.png", dpi=150)
        plt.close(figure)


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    requested_config = load_config(args.config)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    # Prefer the config stored inside the checkpoint so evaluation matches training exactly.
    checkpoint_config = checkpoint.get("config", requested_config)
    checkpoint_config.setdefault("dataset", {})
    checkpoint_config["dataset"].setdefault("split_path", requested_config["dataset"]["split_path"])

    # Fail early if the user accidentally mixes a checkpoint with the wrong config file.
    if checkpoint_config["experiment_name"] != requested_config["experiment_name"]:
        raise ValueError("The checkpoint experiment name does not match the provided config.")
    if checkpoint_config["model"] != requested_config["model"]:
        raise ValueError("The checkpoint model settings do not match the provided config.")

    config = checkpoint_config
    dataset_cfg = config["dataset"]
    training_cfg = config["training"]
    run_dir = ensure_dir(Path(training_cfg["output_dir"]) / config["experiment_name"])
    visualization_dir = run_dir / "test_visualizations"
    remove_if_exists(visualization_dir)
    ensure_dir(visualization_dir)
    remove_if_exists(run_dir / "test_metrics.json")

    pairs = discover_pairs(dataset_cfg["root"])
    split = create_or_load_split(
        pairs=pairs,
        val_fraction=dataset_cfg["val_fraction"],
        test_fraction=dataset_cfg["test_fraction"],
        seed=dataset_cfg["seed"],
        split_path=dataset_cfg["split_path"],
    )

    test_dataset = KvasirSegDataset(
        split["test"], transform=build_transforms(dataset_cfg["image_size"], training=False)
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=training_cfg["batch_size"],
        shuffle=False,
        num_workers=training_cfg["num_workers"],
        pin_memory=device.type == "cuda",
    )

    model = build_model(config["model"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    loss_function = BCEDiceLoss(bce_weight=config["loss"]["bce_weight"])
    totals = {"loss": 0.0, "dice": 0.0, "iou": 0.0, "precision": 0.0, "recall": 0.0}
    sample_count = 0
    visualizations_remaining = args.num_visualizations

    with torch.no_grad():
        for batch in tqdm(test_loader):
            images = batch["image"].to(device)
            masks = batch["mask"].to(device)
            logits = model(images)
            loss = loss_function(logits, masks)
            metrics = compute_segmentation_metrics(logits, masks)

            batch_size = images.size(0)
            totals["loss"] += float(loss.item()) * batch_size
            for key, value in metrics.items():
                totals[key] += value * batch_size
            sample_count += batch_size

            if visualizations_remaining > 0:
                # Save only the first few examples to keep the report artifacts manageable.
                count = min(visualizations_remaining, batch_size)
                save_visualizations(
                    images=images[:count],
                    masks=masks[:count],
                    logits=logits[:count],
                    image_ids=list(batch["image_id"][:count]),
                    output_dir=visualization_dir,
                )
                visualizations_remaining -= count

    averaged = {key: value / sample_count for key, value in totals.items()}
    averaged["test_samples"] = sample_count
    save_json(run_dir / "test_metrics.json", averaged)

    print("Test metrics")
    for key, value in averaged.items():
        if isinstance(value, float) and not math.isnan(value):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")


if __name__ == "__main__":
    main()
