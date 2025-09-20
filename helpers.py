"""
helper.py
Utility functions for checkpoint saving, accuracy calculation, and JSON logging.
"""

import os
import json
import torch


def save_checkpoint(state, is_best, out_dir, filename="checkpoint.pth"):
    """Save model checkpoint. If best, save as best_model.pth too."""
    ckpt_path = os.path.join(out_dir, filename)
    torch.save(state, ckpt_path)
    if is_best:
        best_path = os.path.join(out_dir, "best_model.pth")
        torch.save(state, best_path)


def load_checkpoint(path, model, optimizer=None):
    """Load checkpoint into model (and optimizer if provided)."""
    checkpoint = torch.load(path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state"])
    if optimizer and "optimizer_state" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state"])
    return checkpoint


def accuracy(outputs, targets):
    """Compute accuracy (%) for predictions."""
    _, preds = outputs.max(1)
    correct = preds.eq(targets).sum().item()
    return 100.0 * correct / targets.size(0)


def save_json(path, data):
    """Save dictionary as formatted JSON file."""
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
