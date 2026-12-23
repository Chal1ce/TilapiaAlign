"""Local vision–language alignment over frozen image and text embeddings."""

from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

FIELDS = ("head", "eye", "cover", "filaments", "body", "fins", "marks")
REGION_FIELDS = (FIELDS.index("eye"), FIELDS.index("filaments"))
TEMPERATURE = 0.07


class Projector(nn.Module):
    """Map 2,048-dimensional text features into the visual patch space."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2048, 256), nn.Tanh(), nn.Linear(256, 1024))
        self.register_buffer("language_center", torch.zeros(2048))
        self.register_buffer("visual_center", torch.zeros(1024))

    def center(self, text: Tensor) -> Tensor:
        return F.normalize(text - self.language_center, dim=-1)

    def forward(self, text: Tensor) -> Tensor:
        return F.normalize(self.net(self.center(text) * 45.25), dim=-1)

    def target(self, visual: Tensor) -> Tensor:
        return F.normalize(visual.float() - self.visual_center, dim=-1)


def _project(width: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(width, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.25))


class GatedResidualFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(769, 64), nn.GELU(), nn.Linear(64, 1))
        self.delta = _project(512)

    def forward(self, image, text, local, match, mask):
        inputs = torch.cat((image[:, None].expand_as(text), text, local, match), dim=-1)
        gates = self.gate(inputs).sigmoid() * mask.unsqueeze(-1)
        updates = self.delta(torch.cat((text, local), dim=-1))
        residual = (gates * updates).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        return image + residual, gates.squeeze(-1)


class Output(NamedTuple):
    logits: Tensor
    visual_logits: Tensor
    attention: Tensor
    gates: Tensor
    region_loss: Tensor


class TilapiaAlign(nn.Module):
    """Classify a batch of precomputed features and return per-field patch weights."""

    def __init__(self, num_classes: int = 4):
        super().__init__()
        self.vision = _project(3072)
        self.head = nn.Linear(256, num_classes)
        self.mapper = Projector()
        self.text = _project(1024)
        self.position = nn.Parameter(torch.randn(len(FIELDS), 256) * 0.08)
        self.local = _project(1024)
        self.fusion = GatedResidualFusion()

    def forward(self, batch: dict[str, Tensor]) -> Output:
        summaries = torch.cat([batch[key] for key in ("full", "crop", "pooled")], dim=1)
        # Both branches see the same draw of the visual dropout mask.
        image = self.vision(summaries)
        mask, valid = batch["mask"], batch["valid"]
        if mask.dtype != torch.bool or valid.dtype != torch.bool:
            raise TypeError("mask and valid must be boolean tensors")
        if not valid.any(dim=1).all():
            raise ValueError("Each image needs at least one valid patch")

        query = self.mapper(batch["parts"])
        keys = self.mapper.target(batch["grid"])
        similarity = query @ keys.transpose(1, 2)
        scores = similarity.masked_fill(~valid[:, None], -1e4)
        attention = (scores / TEMPERATURE).softmax(dim=-1)
        match = (attention * similarity).sum(-1, keepdim=True)
        text = self.text(query * 32) + self.position
        local = self.local(F.normalize(attention @ keys, dim=-1) * 32)
        fused, gates = self.fusion(image, text, local, match, mask)

        penalty = image.new_zeros(())
        if self.training and any(key in batch for key in ("roi", "negative", "align")):
            # The two region slots refer to eye and exposed gill filaments.
            candidates = batch["negative"] & valid[:, None]
            eligible = batch["align"] & mask[:, REGION_FIELDS] & candidates.any(-1)
            positive = (query[:, REGION_FIELDS] * self.mapper.target(batch["roi"])).sum(-1)
            outside = similarity[:, REGION_FIELDS].masked_fill(~candidates, -1e4).amax(-1)
            penalty = (
                F.relu(0.1 + outside - positive) * eligible
            ).sum() / eligible.sum().clamp_min(1)

        return Output(
            self.head(fused), self.head(image), attention * mask[:, :, None], gates, penalty
        )
