"""Geometry for area pooling, nearby negatives and attention evaluation."""

import torch
from torch import Tensor


def box_masks(height: int, width: int, box: Tensor) -> tuple[Tensor, Tensor]:
    """Return patch coverage and nearby exterior masks in row-major order.

    One box per call, in normalized (x1, y1, x2, y2) coordinates from 0 to 1.
    Use the original grid dimensions before padding variable-sized grids.
    """
    box = torch.as_tensor(box, dtype=torch.float64)
    if height < 1 or width < 1 or box.shape != (4,):
        raise ValueError("Expected a positive grid size and a four-coordinate box")
    x1, y1, x2, y2 = box * box.new_tensor([width, height, width, height])
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError("Invalid normalized xyxy box")
    y = torch.arange(height, device=box.device, dtype=box.dtype)[:, None]
    x = torch.arange(width, device=box.device, dtype=box.dtype)[None, :]
    dx = (torch.minimum(x + 1, x2) - torch.maximum(x, x1)).clamp_min(0)
    dy = (torch.minimum(y + 1, y2) - torch.maximum(y, y1)).clamp_min(0)
    area = dy * dx
    nearby = (x + 1 > x1 - 3) & (x < x2 + 3) & (y + 1 > y1 - 3) & (y < y2 + 3)
    return area.flatten().float(), (nearby & (area == 0)).flatten()


def pool_region(patches: Tensor, area: Tensor) -> Tensor:
    """Pool an unpadded [H*W, 1024] grid with fractional patch coverage."""
    if area.shape != (len(patches),) or not area.sum() > 0:
        raise ValueError("Expected nonempty coverage matching the patch count")
    weights = area.to(patches.device, torch.float32)
    return (weights / weights.sum()) @ patches.float()


def score_region(attention: Tensor, height: int, width: int, box: Tensor) -> tuple[float, bool]:
    """Return attention mass inside the box and whether the peak centre falls inside."""
    if attention.shape != (height * width,):
        raise ValueError("Pass a single unpadded attention map")
    box = torch.as_tensor(box, dtype=torch.float64)
    area, _ = box_masks(height, width, box)
    row, col = divmod(int(attention.argmax()), width)
    x, y = (col + 0.5) / width, (row + 0.5) / height
    hit = bool(box[0] <= x <= box[2] and box[1] <= y <= box[3])
    return float(area.to(attention) @ attention), hit
