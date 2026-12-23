"""Two stages of projector pretraining on paired embeddings."""

import torch
from torch import Tensor
from torch.nn import functional as F

from .model import REGION_FIELDS, TEMPERATURE, Projector


def contrastive_loss(mapper: Projector, text: Tensor, visual: Tensor) -> Tensor:
    """Symmetric contrastive loss with ambiguous off-diagonal pairs masked."""
    target = mapper.target(visual)
    scores = (mapper(text) @ target.T) / TEMPERATURE
    centred = mapper.center(text)
    ambiguous = (centred @ centred.T > 0.90) | (target @ target.T > 0.96)
    ambiguous.fill_diagonal_(False)
    scores = scores.masked_fill(ambiguous, -1e4)
    labels = torch.arange(len(text), device=text.device)
    return 0.5 * (F.cross_entropy(scores, labels) + F.cross_entropy(scores.T, labels))


def pretrain(
    mapper: Projector, general: dict[str, Tensor], fish: dict[str, Tensor], epochs: int = 5
):
    """Fit in place. General-pair centres remain fixed during domain adaptation."""
    if epochs < 1 or min(len(general["visual"]), len(fish["visual"])) < 2:
        raise ValueError("Each stage needs at least two pairs and one epoch")
    mapper.train()
    with torch.no_grad():
        mapper.language_center.copy_(general["language"].mean(0))
        mapper.visual_center.copy_(general["visual"].mean(0))
    for samples, size, lr, local in [(general, 256, 0.0005, False), (fish, 128, 0.00015, True)]:
        optimizer = torch.optim.AdamW(mapper.parameters(), lr=lr, weight_decay=0.01)
        visual = samples["visual"]
        for _ in range(epochs):
            order = torch.randperm(len(visual), device=visual.device)
            for indices in order.split(size):
                loss = contrastive_loss(mapper, samples["language"][indices], visual[indices])
                if local:
                    regions = samples["regions"][indices]
                    parts = samples["parts"][indices][:, REGION_FIELDS]
                    present = regions.ne(0).any(-1) & parts.ne(0).any(-1)
                    if present.sum() > 1:
                        loss = loss + 0.5 * contrastive_loss(
                            mapper, parts[present], regions[present]
                        )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mapper.parameters(), 5, error_if_nonfinite=True)
                optimizer.step()
