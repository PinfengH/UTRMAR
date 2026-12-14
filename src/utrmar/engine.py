from __future__ import annotations

from typing import Dict

import torch


def move_batch_to_device(batch: Dict[str, object], device: torch.device) -> Dict[str, object]:
    moved_batch: Dict[str, object] = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            moved_batch[key] = value.to(device, non_blocking=True)
        else:
            moved_batch[key] = value
    return moved_batch


def autocast_context(device: torch.device, enabled: bool):
    if not enabled:
        return torch.autocast(device_type=device.type, enabled=False)
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast(device_type=device.type, enabled=True)
    return torch.cuda.amp.autocast(enabled=True)
