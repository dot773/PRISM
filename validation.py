"""Source-validation accuracy, used for monitoring during training only."""

import numpy as np
import torch
from sklearn.metrics import accuracy_score, average_precision_score


def validate(model, data_loader, device):
    model.eval()
    y_true, y_pred = [], []

    with torch.no_grad():
        for img, label in data_loader:
            in_tens = img.to(device, non_blocking=True)
            label = label.to(device, non_blocking=True)
            # Draw fresh class-flow samples for every batch, as at test time.
            model.context_prompting.zk_real = None
            model.context_prompting.zk_fake = None
            outputs, _ = model(in_tens, label, mode="test")
            probs = outputs[:, 1].detach().cpu().tolist()
            y_pred.extend(probs)
            y_true.extend(label.flatten().tolist())

    model.context_prompting.zk_real = None
    model.context_prompting.zk_fake = None
    y_true, y_pred = np.array(y_true), np.array(y_pred)

    if len(np.unique(y_true)) < 2:
        acc = accuracy_score(y_true, y_pred > 0.5)
        return acc, 0.0, 0.0, 0.0, y_true, y_pred

    r_acc = accuracy_score(y_true[y_true == 0], y_pred[y_true == 0] > 0.5) if (y_true == 0).any() else 0.0
    f_acc = accuracy_score(y_true[y_true == 1], y_pred[y_true == 1] > 0.5) if (y_true == 1).any() else 0.0
    acc = accuracy_score(y_true, y_pred > 0.5)

    try:
        ap = average_precision_score(y_true, y_pred)
    except (ValueError, IndexError):
        ap = 0.0

    return acc, ap, r_acc, f_acc, y_true, y_pred
