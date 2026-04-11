from __future__ import annotations

from typing import Any

import segmentation_models_pytorch as smp


def build_model(model_config: dict[str, Any]):
    """Create the segmentation model from the YAML config."""
    return smp.create_model(
        arch=model_config["arch"],
        encoder_name=model_config["encoder_name"],
        encoder_weights=model_config.get("encoder_weights"),
        in_channels=model_config.get("in_channels", 3),
        classes=model_config.get("classes", 1),
    )
