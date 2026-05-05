"""P7 checkpoint save/load.

Saves p7_lora.pt + p7_modules.pt + optimizer.pt.

p7_modules.pt holds:
  - PRM encoder feat_proj
  - 6 ITA layers
  - graph_memory (silenced; saved for ckpt-format compatibility)
  - condition_encoder, semantic_resampler, plucker_mlp, etc. (inherited from P6.5)

Loading from a P6.5 v1 ckpt:
  load_checkpoint_p7_initialize_from_p65 reads p65_lora.pt + shared_modules.pt
  and seeds P7 model.  PRM and ITA layers stay at their __init__ values
  (zero-init out_proj for ITA, zero-init feat_proj for PRM).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from ray_wan.training.checkpoint import _lora_state_dict, _module_state_dict
from ray_wan.training.forward_ray import RayTrainingComponents


def save_checkpoint_p7(
    components: RayTrainingComponents,
    optimizer: torch.optim.Optimizer | None,
    step: int,
    output_dir: Path,
) -> Path:
    ckpt_dir = Path(output_dir) / f"step_{step:08d}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "step": int(step),
        "stage": "unified",
        "backbone": "wan2.1-vace-1.3b-or-14b",
        "checkpoint_format": "p7_ita_plucker_ray_memory",
    }
    (ckpt_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True))
    torch.save(_lora_state_dict(components.low_dit), ckpt_dir / "p7_lora.pt")
    torch.save(_module_state_dict(components.shared_modules), ckpt_dir / "p7_modules.pt")
    if optimizer is not None:
        torch.save(optimizer.state_dict(), ckpt_dir / "optimizer.pt")
    return ckpt_dir


def load_checkpoint_p7(checkpoint_dir: Path) -> dict[str, Any]:
    checkpoint_dir = Path(checkpoint_dir)
    metadata_path = checkpoint_dir / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"expected checkpoint metadata at {metadata_path}")
    payload: dict[str, Any] = {"metadata": json.loads(metadata_path.read_text())}
    for name in ("p7_lora", "p7_modules", "optimizer"):
        path = checkpoint_dir / f"{name}.pt"
        if path.exists():
            payload[name] = torch.load(path, map_location="cpu", weights_only=True)
    return payload


def load_checkpoint_p65_for_p7_init(checkpoint_dir: Path) -> dict[str, Any]:
    """Load a P6.5 v1 ckpt and return the dict for P7 initialization.
    P7 PRM + ITA layers are NOT in this ckpt — they keep their __init__ values.
    """
    checkpoint_dir = Path(checkpoint_dir)
    metadata_path = checkpoint_dir / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"expected checkpoint metadata at {metadata_path}")
    payload: dict[str, Any] = {"metadata": json.loads(metadata_path.read_text())}
    # P6.5 v1 ckpt has p65_lora.pt + shared_modules.pt
    for name_in_p65, name_in_p7 in [("p65_lora", "p7_lora"), ("shared_modules", "p7_modules")]:
        path = checkpoint_dir / f"{name_in_p65}.pt"
        if path.exists():
            payload[name_in_p7] = torch.load(path, map_location="cpu", weights_only=True)
        else:
            raise FileNotFoundError(f"expected {name_in_p65}.pt in P6.5 v1 ckpt: {checkpoint_dir}")
    return payload
