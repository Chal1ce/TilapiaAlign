"""Training and evaluation on frozen features. Scores are fractions in [0, 1]."""

from collections import Counter
from collections.abc import Sequence
from copy import deepcopy

import torch
from torch import Tensor
from torch.nn import functional as F

from .model import Output, TilapiaAlign


def training_weights(labels: Tensor, groups: Sequence[str]) -> Tensor:
    """Compute weights on training rows only, with equal total mass per class."""
    if len(labels) != len(groups) or len(labels) == 0:
        raise ValueError("Expected one group ID per training label")
    counts = Counter(groups)
    weights = torch.tensor(
        [counts[g] ** -0.5 for g in groups], device=labels.device, dtype=torch.float64
    )
    classes = labels.unique()
    for label in classes:
        rows = labels == label
        weights[rows] *= len(labels) / (len(classes) * weights[rows].sum())
    return weights.float()


def objective(output: Output, labels: Tensor, weights: Tensor) -> Tensor:
    """Shared-head classification, probability preservation and sparse region loss."""
    fused = F.cross_entropy(output.logits, labels, reduction="none")
    visual = F.cross_entropy(output.visual_logits, labels, reduction="none")
    drop = F.relu((-visual.detach()).exp() - (-fused).exp())
    costs = fused + 0.5 * visual + drop
    return (costs * weights).sum() / weights.sum() + 0.15 * output.region_loss


def metrics(labels: Tensor, predictions: Tensor, groups: Sequence[str], num_classes: int = 4):
    """Weight each visual group equally for macro F1 and each image equally for accuracy."""
    if (
        labels.ndim != 1
        or labels.shape != predictions.shape
        or len(groups) != len(labels)
        or not len(groups)
    ):
        raise ValueError("Expected matching nonempty label, prediction and group vectors")
    counts = Counter(groups)
    weights = torch.tensor([1 / counts[g] for g in groups], dtype=torch.float64)
    index = labels.cpu() * num_classes + predictions.cpu()
    matrix = torch.bincount(index, weights=weights, minlength=num_classes**2).reshape(
        num_classes, num_classes
    )
    f1 = 2 * matrix.diag() / (matrix.sum(0) + matrix.sum(1)).clamp_min(1e-9)
    return {
        "group_f1": f1.mean().item(),
        "accuracy": (labels == predictions).double().mean().item(),
    }


def _batch(features, indices):
    return {key: value[indices] for key, value in features.items()}


@torch.no_grad()
def evaluate(model: TilapiaAlign, split, batch_size: int = 64):
    features, labels, groups = split
    model.eval()
    logits = []
    for start in range(0, len(labels), batch_size):
        logits.append(model(_batch(features, slice(start, start + batch_size))).logits)
    scores = torch.cat(logits)
    if not torch.isfinite(scores).all():
        raise FloatingPointError("Non-finite logits")
    return metrics(labels, scores.argmax(-1), groups, scores.shape[1])


def fit(
    model: TilapiaAlign,
    train,
    validation,
    *,
    seed: int,
    epochs: int = 30,
    patience: int = 5,
    batch_size: int = 64,
):
    """Fine-tune in place, restore the best validation checkpoint and return its epoch and score.

    Each split is (batch_dictionary, labels, visual_group_ids). Seed torch before
    constructing the model. The test split is deliberately absent from this API.
    """
    if min(epochs, patience, batch_size) < 1:
        raise ValueError("epochs, patience and batch_size must be positive")
    features, labels, groups = train
    if set(groups).intersection(validation[2]):
        raise ValueError("Training and validation visual groups must be disjoint")
    weights = training_weights(labels, groups)
    generator = torch.Generator().manual_seed(seed)
    other = [param for name, param in model.named_parameters() if not name.startswith("mapper.")]
    optimizer = torch.optim.AdamW(
        [
            {"params": model.mapper.parameters(), "lr": 0.00015},
            {"params": other, "lr": 0.0005},
        ],
        weight_decay=0.01,
    )
    best, epoch_selected = -1.0, 0
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(labels), generator=generator).to(labels.device)
        for indices in order.split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            output = model(_batch(features, indices))
            loss = objective(output, labels[indices], weights[indices])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
            optimizer.step()
        score = evaluate(model, validation, batch_size)["group_f1"]
        if score > best + 1e-10:
            best, epoch_selected = score, epoch
            best_state = deepcopy(model.state_dict())
        if epoch - epoch_selected >= patience:
            break
    model.load_state_dict(best_state)
    return {"epoch": epoch_selected, "group_f1": best}
