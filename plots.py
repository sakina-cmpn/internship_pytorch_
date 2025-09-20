"""
plot.py
Functions to visualize training curves, confusion matrix, and prediction grids.
"""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix
import seaborn as sns


def plot_curves(history, out_path):
    """Plot training/validation curves for loss and accuracy."""
    epochs = range(1, len(history["train_loss"]) + 1)

    plt.figure(figsize=(12, 5))

    # Loss
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history["train_loss"], label="Train Loss")
    plt.plot(epochs, history["val_loss"], label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.title("Loss Curves")

    # Accuracy
    plt.subplot(1, 2, 2)
    plt.plot(epochs, history["train_acc"], label="Train Acc")
    plt.plot(epochs, history["val_acc"], label="Val Acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.legend()
    plt.title("Accuracy Curves")

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_confusion_matrix(y_true, y_pred, class_names, out_path):
    """Plot normalized confusion matrix as heatmap."""
    cm = confusion_matrix(y_true, y_pred, normalize="true")
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt=".2f", xticklabels=class_names, yticklabels=class_names, cmap="Blues")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix (Normalized)")
    plt.savefig(out_path)
    plt.close()


def plot_prediction_grid(images, labels, preds, class_names, out_path, correct=True, n=16):
    """Save a grid of correct or incorrect predictions."""
    mask = preds == labels if correct else preds != labels
    idxs = np.where(mask)[0][:n]

    plt.figure(figsize=(12, 12))
    for i, idx in enumerate(idxs):
        plt.subplot(4, 4, i + 1)
        img = images[idx].transpose(1, 2, 0)
        plt.imshow((img * 0.5 + 0.5))  # unnormalize
        color = "green" if preds[idx] == labels[idx] else "red"
        plt.title(f"GT: {class_names[labels[idx]]}\nPred: {class_names[preds[idx]]}", color=color)
        plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
