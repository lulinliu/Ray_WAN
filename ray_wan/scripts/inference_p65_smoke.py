"""P6.5 inference smoke (purely additive — does not touch P6.3 inference).

Loads a clip from the latent cache (which already contains z_all, K, E,
T_anchor_front via the P4 sidecar, and the visibility-max merged
warped_target_latents/visibility via RayLatentCacheDatasetP65), drives the
P6.5 diffusion loop, decodes 5 predicted target views + GT for comparison.

Why latent-only: the bundle on this cluster does not ship the by_uuid MP4
data root, so the RGB-based dataset used by P6.3 inference cannot run.
The latent cache has everything we need, including the front latent
(decode it for the comparison grid).
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import torch

from ray_wan.configs.stage_a41_p61_vace import (
    P61_CONDITION_ENCODER_LAYERS,
    P61_SEMANTIC_QUERIES,
    P61_SYNC_TEMPORAL_WINDOW,
)
from ray_wan.configs.stage_a41_p65_vace import (
    P65_GEO_HEAD_DIM,
    P65_GEO_PROJECTION_TEMPERATURE,
    P65_GRAPH_GATE_INIT_BIAS,
    STAGE_A41_P65_VACE_1P3B_CONFIG,
    STAGE_A41_P65_VACE_CONFIG,
)
from ray_wan.data.latent_cache_dataset import RayLatentCacheDataConfig
from ray_wan.data.p65_warp_dataset import RayLatentCacheDatasetP65
from ray_wan.data.text_emb_cache import load_text_embedding
from ray_wan.inference.teacher_p65 import RayWanP65InferenceBundle, inference_p65
from ray_wan.models.ray_wan_dit_p65_vace import RayWanDiTP65VACE
from ray_wan.models.wan21_vace_backbone import default_wan21_vace_dir, load_wan21_vace_expert
from ray_wan.models.wan21_vace_lora import inject_lora_into_wan21_vace_expert
from ray_wan.models.wan_vae import load_wan21_vae
from ray_wan.scripts.inference_p3_smoke import (
    CachedTextEncoder,
    _jsonable,
    _make_comparison_grid,
    _to_uint8,
    _write_mp4,
)
from ray_wan.scripts.inference_p61_smoke import TARGET_VIEWS
from ray_wan.training.checkpoint_p65 import load_checkpoint_p65
from ray_wan.training.schedulers import FlowMatchScheduler
from ray_wan.training.train_ray_p65 import ray_shared_modules_p65


CONFIGS = {
    "stage_a41_p65_vace": STAGE_A41_P65_VACE_CONFIG,
    "stage_a41_p65_vace_1p3b": STAGE_A41_P65_VACE_1P3B_CONFIG,
}


def _checkpoint_ready(checkpoint_dir: Path) -> bool:
    return checkpoint_dir.is_dir() and all(
        (checkpoint_dir / name).exists()
        for name in ("metadata.json", "p65_lora.pt", "shared_modules.pt")
    )


def _step_from_checkpoint_dir(checkpoint_dir: Path) -> int:
    prefix = "step_"
    if not checkpoint_dir.name.startswith(prefix):
        return -1
    try:
        return int(checkpoint_dir.name[len(prefix):])
    except ValueError:
        return -1


def _build_dit(
    config_name: str,
    device: torch.device,
    wan21_vace_dir: Path | None,
    checkpoint_dir: Path,
) -> tuple[RayWanDiTP65VACE, dict[str, Any]]:
    config = CONFIGS[config_name]
    expert = load_wan21_vace_expert(
        wan21_vace_dir or default_wan21_vace_dir(),
        dtype=torch.bfloat16, device=device,
    )
    inject_lora_into_wan21_vace_expert(expert, rank=config.model.lora_rank, alpha=config.model.lora_alpha)
    dit = RayWanDiTP65VACE(
        expert,
        dim_attn=config.model.cross_view_dim_attn,
        heads=config.model.cross_view_heads,
        cross_view_blocks=config.model.cross_view_blocks,
        sync_temporal_window=P61_SYNC_TEMPORAL_WINDOW,
        condition_encoder_layers=P61_CONDITION_ENCODER_LAYERS,
        semantic_queries=P61_SEMANTIC_QUERIES,
        graph_gate_init_bias=P65_GRAPH_GATE_INIT_BIAS,
        geo_head_dim=P65_GEO_HEAD_DIM,
        geo_projection_temperature=P65_GEO_PROJECTION_TEMPERATURE,
    ).to(device=device, dtype=torch.bfloat16)

    payload = load_checkpoint_p65(checkpoint_dir)
    if "p65_lora" not in payload:
        raise FileNotFoundError(f"expected p65_lora.pt in P6.5 checkpoint: {checkpoint_dir}")
    missing, unexpected = dit.load_state_dict(payload["p65_lora"], strict=False)
    shared_missing: list[str] = []
    shared_unexpected: list[str] = []
    if "shared_modules" in payload:
        shared_missing, shared_unexpected = ray_shared_modules_p65(dit).load_state_dict(
            payload["shared_modules"], strict=False,
        )
    dit.eval().requires_grad_(False)
    return dit, {
        "mode": "checkpoint",
        "checkpoint_dir": str(checkpoint_dir),
        "checkpoint_metadata": payload.get("metadata", {}),
        "has_p65_lora": True,
        "has_shared_modules": "shared_modules" in payload,
        "missing_p65_lora_keys": list(missing),
        "unexpected_p65_lora_keys": list(unexpected),
        "missing_shared_keys": list(shared_missing),
        "unexpected_shared_keys": list(shared_unexpected),
    }


def _build_dataset(latent_cache_root: Path, text_emb_cache_root: Path) -> RayLatentCacheDatasetP65:
    data_cfg = RayLatentCacheDataConfig(
        latent_cache_root=Path(latent_cache_root),
        text_emb_cache_root=Path(text_emb_cache_root),
        text_drop_prob=0.0,
    )
    return RayLatentCacheDatasetP65(
        data_cfg, require_p4_sidecar=True,
        restrict_to_existing_sidecars=True,
        require_p65adj_sidecar=True,
    )


def _pick_clip(dataset: RayLatentCacheDatasetP65, uuid: str | None) -> tuple[int, dict[str, Any]]:
    if uuid is not None:
        for idx, entry in enumerate(dataset.entries):
            if entry.get("uuid") == uuid:
                return idx, dataset[idx]
        raise FileNotFoundError(f"uuid {uuid} not found in latent cache")
    return 0, dataset[0]


def _ensure_no_requested_outputs(output_dir: Path) -> None:
    requested = [
        output_dir / "front_input.mp4",
        output_dir / "comparison_grid.mp4",
        output_dir / "config_used.json",
        output_dir / "summary.json",
        *[output_dir / f"gt_view_{view_id}.mp4" for view_id in TARGET_VIEWS],
        *[output_dir / f"pred_view_{view_id}.mp4" for view_id in TARGET_VIEWS],
    ]
    existing = [str(path) for path in requested if path.exists()]
    if existing:
        raise FileExistsError(
            "refusing to overwrite existing P6.5 smoke outputs: " + ", ".join(existing)
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=sorted(CONFIGS), default="stage_a41_p65_vace_1p3b")
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--wan21-vace-dir", type=Path, default=None)
    parser.add_argument("--latent-cache-root", type=Path, required=True)
    parser.add_argument("--text-emb-cache-root", type=Path, required=True)
    parser.add_argument("--uuid", type=str, default=None)
    parser.add_argument("--num-steps", type=int, default=10)
    parser.add_argument("--start-sigma", type=float, default=1.0)
    parser.add_argument("--guide-scale", type=float, default=3.5)
    parser.add_argument("--shared-noise-alpha", type=float, default=0.5)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=20260430)
    return parser.parse_args()


@torch.no_grad()
def _decode_one_video(vae: object, z_clip: torch.Tensor) -> torch.Tensor:
    """Decode a single (16, T, H, W) latent → (3, T_rgb, H_rgb, W_rgb)."""
    decoded = vae.decode([z_clip])
    return decoded[0]


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if not _checkpoint_ready(args.checkpoint_dir):
        raise FileNotFoundError(f"P6.5 checkpoint not ready: {args.checkpoint_dir}")

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    _ensure_no_requested_outputs(output_dir)

    device = torch.device(args.device)
    config = CONFIGS[args.config]

    dataset = _build_dataset(args.latent_cache_root, args.text_emb_cache_root)
    dataset_idx, sample = _pick_clip(dataset, args.uuid)
    uuid = sample["uuid"]
    z_all = sample["z_all"].to(device=device, dtype=torch.bfloat16)        # (6, 16, T, H, W)
    K_all = sample["K"].to(device=device)
    E_all = sample["E"].to(device=device)
    T_anchor_front = sample["T_anchor_front"].to(device=device)
    warped_per_view = sample["warped_target_latents"].to(device=device, dtype=torch.bfloat16)        # (5,16,T,H,W)
    visibility_per_view = sample["warped_target_visibility"].to(device=device, dtype=torch.bfloat16)  # (5,1,T,H,W)
    visibility_pixel_pct = sample["warped_target_visibility_pixel_pct"]    # (5,)
    text_emb = sample["text_emb"].to(device=device, dtype=torch.bfloat16)
    text_mask = sample["text_mask"].to(device=device)

    (output_dir / "config_used.json").write_text(
        json.dumps(
            {
                "args": _jsonable(vars(args)),
                "resolved_checkpoint_dir": str(args.checkpoint_dir),
                "config_name": args.config,
                "selected_dataset_idx": dataset_idx,
                "selected_uuid": uuid,
                "target_views": TARGET_VIEWS,
                "warped_visibility_pixel_pct": [float(v) for v in visibility_pixel_pct.tolist()],
                "warped_v0_visibility_pixel_pct": [
                    float(v) for v in sample.get(
                        "warped_target_v0_visibility_pixel_pct", visibility_pixel_pct
                    ).tolist()
                ],
                "warped_adj_visibility_pixel_pct": [
                    float(v) for v in sample.get(
                        "warped_target_adj_visibility_pixel_pct", torch.zeros(5)
                    ).tolist()
                ],
            },
            indent=2, sort_keys=True,
        )
    )

    dit, load_info = _build_dit(args.config, device, args.wan21_vace_dir, args.checkpoint_dir)
    vae = load_wan21_vae(config.checkpoints.vae_path, dtype=torch.bfloat16, device=device)
    null_emb, null_mask = load_text_embedding(args.text_emb_cache_root, "null")
    text_encoder = CachedTextEncoder(
        text_emb=text_emb.unsqueeze(0),
        text_mask=text_mask.unsqueeze(0),
        null_emb=null_emb.unsqueeze(0).to(device=device, dtype=torch.bfloat16),
        null_mask=null_mask.unsqueeze(0).to(device=device),
    )
    bundle = RayWanP65InferenceBundle(
        vae=vae, dit=dit, text_encoder=text_encoder,
        scheduler=FlowMatchScheduler(shift=config.model.sample_shift),
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.time()
    pred = inference_p65(
        z_all[0], K_all, E_all, T_anchor_front,
        uuid, bundle,
        warped_per_view, visibility_per_view,
        num_steps=args.num_steps,
        guide_scale=args.guide_scale,
        start_sigma=args.start_sigma,
        shared_noise_alpha=args.shared_noise_alpha,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_sec = time.time() - started
    peak_gb = torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else 0.0

    # Decode for visualization: front (z_all[0]) + GT targets (z_all[1..5]).
    front_decoded = _decode_one_video(vae, z_all[0])                   # (3, T_rgb, H, W)
    gt_decoded = torch.stack([_decode_one_video(vae, z_all[v]) for v in TARGET_VIEWS], dim=0)  # (5, 3, T, H, W)

    # pred shape from _decode_targets is (5, 3, T_rgb, H, W) — same convention.
    pred_decoded = pred.detach().to("cpu")
    front = front_decoded.detach().to("cpu").permute(1, 0, 2, 3).contiguous()    # (T, 3, H, W)
    gt_targets = gt_decoded.detach().to("cpu").permute(0, 2, 1, 3, 4).contiguous()  # (5, T, 3, H, W)
    pred_tchw = pred_decoded.permute(0, 2, 1, 3, 4).contiguous()                  # (5, T, 3, H, W)

    fps = config.data.target_fps
    video_outputs: dict[str, Any] = {
        "front_input": _write_mp4(output_dir / "front_input.mp4", front, fps),
        "gt": {},
        "pred": {},
    }
    for local_idx, view_id in enumerate(TARGET_VIEWS):
        video_outputs["gt"][str(view_id)] = _write_mp4(
            output_dir / f"gt_view_{view_id}.mp4", gt_targets[local_idx], fps,
        )
        video_outputs["pred"][str(view_id)] = _write_mp4(
            output_dir / f"pred_view_{view_id}.mp4", pred_tchw[local_idx], fps,
        )
    video_outputs["comparison_grid"] = _write_mp4(
        output_dir / "comparison_grid.mp4",
        _make_comparison_grid(front, gt_targets, pred_tchw, TARGET_VIEWS),
        fps,
    )

    summary = {
        "uuid": uuid,
        "dataset_idx": dataset_idx,
        "checkpoint_dir": str(args.checkpoint_dir),
        "checkpoint_step": _step_from_checkpoint_dir(args.checkpoint_dir),
        "config": args.config,
        "training_family": "p65_depth_warp_condition_vace_graph_autoregressive_single_target",
        "num_steps": args.num_steps,
        "start_sigma": args.start_sigma,
        "guide_scale": args.guide_scale,
        "shared_noise_alpha": args.shared_noise_alpha,
        "warped_visibility_pixel_pct": [float(v) for v in visibility_pixel_pct.tolist()],
        "condition_preserved": bundle.last_condition_preserved,
        "pred_shape": list(pred.shape),
        "elapsed_sec": elapsed_sec,
        "gpu_peak_memory_gb": peak_gb,
        "load_info": load_info,
        "outputs": video_outputs,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
