from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]


EXPERIMENTS = [
    ("unet_resnet34_scratch", "U-Net (scratch)"),
    ("unet_resnet34", "U-Net (pretrained)"),
    ("unetplusplus_resnet34", "U-Net++ (pretrained)"),
]

QUALITATIVE_EXAMPLES = [
    ("cju35k2fr3vc50988c85qkrwg", "main_comparison"),
    ("cju15jr8jz8sb0855ukmkswkz", "clearer_model_difference"),
    ("cju2t3ibkuecr0835o7si16zv", "success_case"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate tables and plots for the final report.")
    parser.add_argument(
        "--runs-root",
        default=str(PROJECT_ROOT / "runs"),
        help="Directory containing the experiment run folders.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "report" / "generated"),
        help="Directory where generated report artifacts should be written.",
    )
    return parser.parse_args()


def read_history(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_metrics(path: Path) -> dict[str, float]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_results_table(rows: list[dict[str, str | float]], output_dir: Path) -> None:
    """Write the final test metrics in both CSV and Markdown form."""
    csv_path = output_dir / "model_comparison.csv"
    md_path = output_dir / "model_comparison.md"

    fieldnames = ["model", "dice", "iou", "precision", "recall"]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    with md_path.open("w", encoding="utf-8") as handle:
        handle.write("| Model | Dice | IoU | Precision | Recall |\n")
        handle.write("|---|---:|---:|---:|---:|\n")
        for row in rows:
            handle.write(
                f"| {row['model']} | {row['dice']:.4f} | {row['iou']:.4f} | "
                f"{row['precision']:.4f} | {row['recall']:.4f} |\n"
            )


def plot_training_curves(histories: dict[str, list[dict[str, str]]], output_dir: Path) -> None:
    """Generate both wide and single-column versions for the report."""
    figure, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

    for experiment_name, label in EXPERIMENTS:
        rows = histories[experiment_name]
        epochs = [int(row["epoch"]) for row in rows]
        train_dice = [float(row["train_dice"]) for row in rows]
        val_dice = [float(row["val_dice"]) for row in rows]
        val_iou = [float(row["val_iou"]) for row in rows]

        axes[0].plot(epochs, train_dice, linestyle="--", linewidth=2.0, label=f"{label} train")
        axes[0].plot(epochs, val_dice, linewidth=2.4, label=f"{label} val")
        axes[1].plot(epochs, val_iou, linewidth=2.4, label=label)

    axes[0].set_title("Dice Across Epochs", fontsize=12)
    axes[0].set_xlabel("Epoch", fontsize=11)
    axes[0].set_ylabel("Dice", fontsize=11)
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    axes[0].tick_params(labelsize=9)

    axes[1].set_title("Validation IoU Across Epochs", fontsize=12)
    axes[1].set_xlabel("Epoch", fontsize=11)
    axes[1].set_ylabel("IoU", fontsize=11)
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)
    axes[1].tick_params(labelsize=9)

    figure.tight_layout()
    figure.savefig(output_dir / "training_curves.png", dpi=180)
    plt.close(figure)

    column_figure, column_axes = plt.subplots(2, 1, figsize=(6.2, 6.8))

    for experiment_name, label in EXPERIMENTS:
        rows = histories[experiment_name]
        epochs = [int(row["epoch"]) for row in rows]
        val_dice = [float(row["val_dice"]) for row in rows]
        val_iou = [float(row["val_iou"]) for row in rows]

        column_axes[0].plot(epochs, val_dice, linewidth=2.2, label=label)
        column_axes[1].plot(epochs, val_iou, linewidth=2.2, label=label)

    column_axes[0].set_title("Validation Dice", fontsize=11)
    column_axes[0].set_xlabel("Epoch", fontsize=10)
    column_axes[0].set_ylabel("Dice", fontsize=10)
    column_axes[0].grid(alpha=0.3)
    column_axes[0].legend(fontsize=7, loc="lower right")
    column_axes[0].tick_params(labelsize=8)

    column_axes[1].set_title("Validation IoU", fontsize=11)
    column_axes[1].set_xlabel("Epoch", fontsize=10)
    column_axes[1].set_ylabel("IoU", fontsize=10)
    column_axes[1].grid(alpha=0.3)
    column_axes[1].legend(fontsize=7, loc="lower right")
    column_axes[1].tick_params(labelsize=8)

    column_figure.tight_layout()
    column_figure.savefig(output_dir / "training_curves_column.png", dpi=180)
    plt.close(column_figure)


def crop_visualization_panel(image_path: Path, panel_index: int) -> np.ndarray:
    """Extract one panel from the saved 3-panel evaluation figure."""
    image = Image.open(image_path).convert("RGBA")
    panel_width = image.width // 3
    left = panel_index * panel_width
    crop = image.crop((left, 0, left + panel_width, image.height))
    return np.asarray(crop)


def build_qualitative_panels(runs_root: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    titles = [
        "Image",
        "Ground Truth",
        "U-Net (scratch)",
        "U-Net (pretrained)",
        "U-Net++ (pretrained)",
    ]

    overview_figure, overview_axes = plt.subplots(
        len(QUALITATIVE_EXAMPLES),
        len(titles),
        figsize=(16, 3.5 * len(QUALITATIVE_EXAMPLES)),
    )
    if len(QUALITATIVE_EXAMPLES) == 1:
        overview_axes = np.expand_dims(overview_axes, axis=0)

    for row_index, (image_id, label_slug) in enumerate(QUALITATIVE_EXAMPLES):
        source_paths = {
            experiment_name: runs_root / experiment_name / "test_visualizations" / f"{image_id}.png"
            for experiment_name, _ in EXPERIMENTS
        }
        for source_path in source_paths.values():
            if not source_path.exists():
                raise FileNotFoundError(f"Missing qualitative visualization: {source_path}")

        image_panel = crop_visualization_panel(source_paths["unet_resnet34_scratch"], panel_index=0)
        ground_truth_panel = crop_visualization_panel(
            source_paths["unet_resnet34_scratch"], panel_index=1
        )
        # The image and ground-truth panels are identical across runs, so one source is enough.
        prediction_panels = [
            crop_visualization_panel(source_paths[experiment_name], panel_index=2)
            for experiment_name, _ in EXPERIMENTS
        ]
        panels = [image_panel, ground_truth_panel, *prediction_panels]

        figure, axes = plt.subplots(1, len(titles), figsize=(16, 3.6))
        for column_index, (axis, title, panel) in enumerate(zip(axes, titles, panels)):
            axis.imshow(panel)
            axis.set_title(title, fontsize=12)
            axis.axis("off")
            overview_axes[row_index, column_index].imshow(panel)
            overview_axes[row_index, column_index].axis("off")
            if row_index == 0:
                overview_axes[row_index, column_index].set_title(title, fontsize=12)

        figure.tight_layout()
        figure.savefig(output_dir / f"qualitative_{label_slug}.png", dpi=180, bbox_inches="tight")
        plt.close(figure)

        overview_axes[row_index, 0].set_ylabel(
            label_slug.replace("_", " ").title(),
            rotation=90,
            fontsize=10,
            labelpad=15,
        )

    overview_figure.tight_layout()
    overview_figure.savefig(output_dir / "qualitative_overview.png", dpi=180, bbox_inches="tight")
    plt.close(overview_figure)

    selected_examples = QUALITATIVE_EXAMPLES[:2]
    combined_figure, combined_axes = plt.subplots(
        len(selected_examples),
        len(titles),
        figsize=(16, 7.0),
    )
    row_labels = ["Representative Case", "Clearer Model Difference"]
    for row_index, ((image_id, _), row_label) in enumerate(zip(selected_examples, row_labels)):
        source_paths = {
            experiment_name: runs_root / experiment_name / "test_visualizations" / f"{image_id}.png"
            for experiment_name, _ in EXPERIMENTS
        }
        image_panel = crop_visualization_panel(source_paths["unet_resnet34_scratch"], panel_index=0)
        ground_truth_panel = crop_visualization_panel(
            source_paths["unet_resnet34_scratch"], panel_index=1
        )
        prediction_panels = [
            crop_visualization_panel(source_paths[experiment_name], panel_index=2)
            for experiment_name, _ in EXPERIMENTS
        ]
        panels = [image_panel, ground_truth_panel, *prediction_panels]

        for column_index, (axis, title, panel) in enumerate(
            zip(combined_axes[row_index], titles, panels)
        ):
            axis.imshow(panel)
            axis.axis("off")
            if row_index == 0:
                axis.set_title(title, fontsize=12)
        combined_axes[row_index, 0].set_ylabel(row_label, fontsize=12, rotation=90, labelpad=18)

    combined_figure.tight_layout()
    combined_figure.savefig(
        output_dir / "qualitative_comparison_2row.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(combined_figure)


def main() -> None:
    args = parse_args()
    runs_root = Path(args.runs_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    histories: dict[str, list[dict[str, str]]] = {}
    results_rows: list[dict[str, str | float]] = []

    for experiment_name, label in EXPERIMENTS:
        run_dir = runs_root / experiment_name
        history_path = run_dir / "history.csv"
        metrics_path = run_dir / "test_metrics.json"

        if not history_path.exists():
            raise FileNotFoundError(f"Missing history file: {history_path}")
        if not metrics_path.exists():
            raise FileNotFoundError(f"Missing test metrics file: {metrics_path}")

        histories[experiment_name] = read_history(history_path)
        metrics = read_metrics(metrics_path)
        results_rows.append(
            {
                "model": label,
                "dice": float(metrics["dice"]),
                "iou": float(metrics["iou"]),
                "precision": float(metrics["precision"]),
                "recall": float(metrics["recall"]),
            }
        )

    write_results_table(results_rows, output_dir)
    plot_training_curves(histories, output_dir)
    build_qualitative_panels(runs_root, output_dir)
    print(f"Wrote report artifacts to {output_dir}")


if __name__ == "__main__":
    main()
