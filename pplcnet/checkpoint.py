"""Self-describing training checkpoints: weights plus the arguments to rebuild the model."""

import os
from typing import Tuple

import torch

from .model import PPLCNet


def save_checkpoint(path: str, checkpoint: dict) -> None:
    """Write atomically, so an interrupted save never destroys the previous checkpoint."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    torch.save(checkpoint, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: str) -> dict:
    """Load a checkpoint written by tools/train.py onto the CPU."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or not {"model", "model_config"} <= checkpoint.keys():
        raise ValueError(f"{path} is not a training checkpoint (no 'model' / 'model_config')")
    return checkpoint


def model_from_checkpoint(path: str) -> Tuple[PPLCNet, dict]:
    """Rebuild the trained model in eval mode. Returns (model, checkpoint)."""
    checkpoint = load_checkpoint(path)
    model = PPLCNet(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model"])
    return model.eval(), checkpoint
