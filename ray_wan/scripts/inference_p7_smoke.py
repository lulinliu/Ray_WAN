"""P7 inference smoke (Stage 2 — rear views only).

Purely additive over P6.5 inference smoke.  Two cross-input modes:

  --cross-input-mode GT          → use GT cross_l, cross_r latents from cache
                                    (teacher-forcing: best-case Stage 2)
  --cross-input-mode generated   → run a P6.5 v1 ckpt to generate cross_l, cross_r
                                    (cascaded: real Stage 1 → Stage 2 pipeline)

Outputs (under --output-dir):
  front_input.mp4              — decoded front
  cross_l_used.mp4             — cross_l used as PRM input (GT or generated)
  cross_r_used.mp4             — cross_r used as PRM input
  gt_view_{3,4,5}.mp4          — GT rear views
  pred_view_{3,4,5}.mp4        — P7 generated rear views
  comparison_grid.mp4          — side-by-side: front + GT vs pred for each rear view
  config_used.json
  summary.json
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
)
from ray_wan.configs.stage_a41_p7_vace import (
    P7_GEO_HEAD_DIM,
    P7_GEO_PROJECTION_TEMPERATURE,
    P7_GRAPH_GATE_INIT_BIAS,
    P7_INPUT_VIEW_IDS,
    P7_ITA_NUM_HEADS,
    P7_ITA_SIGMA_IMPLICIT_INIT,
    P7_ITA_SIGMA_RECIP_INIT,
    P7_ITA_SIGMA_TIME_INIT,
    P7_ITA_TOP_K,
    P7_PRM_IN_DIM,
    P7_PRM_SPATIAL_POOL,
    STAGE_A41_P7_VACE_1P3B_CONFIG,
)
from ray_wan.data.latent_cache_dataset import RayLatentCacheDataConfig
from ray_wan.data.p65_warp_dataset import RayLatentCacheDatasetP65
from ray_wan.data.text_emb_cache import load_text_embedding
from ray_wan.inference.teacher_p65 import RayWanP65InferenceBundle, inference_p65_single_target
from ray_wan.inference.teacher_p7 import (
    P7_REAR_TARGET_VIEWS,
    RayWanP7InferenceBundle,
    inference_p7,
)
from ray_wan.models.ray_wan_dit_p65_vace import RayWanDiTP65VACE
from ray_wan.models.ray_wan_dit_p7_vace import RayWanDiTP7VACE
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
from ray_wan.training.checkpoint_p65 import load_checkpoint_p65
from ray_wan.training.checkpoint_p7 import load_checkpoint_p7
from ray_wan.training.schedulers import FlowMatchScheduler
from ray_wan.training.train_ray_p65 import ray_shared_modules_p65
from ray_wan.training.train_ray_p7 import ray_shared_modules_p7


P7_CONFIGS = {
    "stage_a41_p7_vace_1p3b": STAGE_A41_P7_VACE_1P3B_CONFIG,
}
P65_CONFIGS = {
    "stage_a41_p65_vace_1p3b": STAGE_A41_P65_VACE_1P3B_CONFIG,
}

# Cross-view IDs used as PRM inputs (in addition to front=0).
CROSS_VIEW_IDS = (1, 2)


def _p7_checkpoint_ready(checkpoint_dir: Path) -> bool:
    return checkpoint_dir.is_dir() and all(
        (checkpoint_dir / name).exists()
        for name in ("metadata.json", "p7_lora.pt", "p7_modules.pt")
    )


def _p65_checkpoint_ready(checkpoint_dir: Path) -> bool:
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


def _build_p7_dit(
    config_name: str,
    device: torch.device,
    wan21_vace_dir: Path | None,
    checkpoint_dir: Path,
) -> tuple[RayWanDiTP7VACE, dict[str, Any]]:
    config = P7_CONFIGS[config_name]
    expert = load_wan21_vace_expert(
        wan21_vace_dir or default_wan21_vace_dir(),
        dtype=torch.bfloat16, device=device,
    )
    inject_lora_into_wan21_vace_expert(expert, rank=config.model.lora_rank, alpha=config.model.lora_alpha)
    dit = RayWanDiTP7VACE(
        expert,
        dim_attn=config.model.cross_view_dim_attn,
        heads=config.model.cross_view_heads,
        cross_view_blocks=config.model.cross_view_blocks,
        sync_temporal_window=P61_SYNC_TEMPORAL_WINDOW,
        condition_encoder_layers=P61_CONDITION_ENCODER_LAYERS,
        semantic_queries=P61_SEMANTIC_QUERIES,
        graph_gate_init_bias=P7_GRAPH_GATE_INIT_BIAS,
        geo_head_dim=P7_GEO_HEAD_DIM,
        geo_projection_temperature=P7_GEO_PROJECTION_TEMPERATURE,
        ita_num_heads=P7_ITA_NUM_HEADS,
        ita_sigma_recip_init=P7_ITA_SIGMA_RECIP_INIT,
        ita_sigma_time_init=P7_ITA_SIGMA_TIME_INIT,
        ita_sigma_implicit_init=P7_ITA_SIGMA_IMPLICIT_INIT,
        ita_top_k=P7_ITA_TOP_K,
        prm_spatial_pool=P7_PRM_SPATIAL_POOL,
        prm_in_dim=P7_PRM_IN_DIM,
        input_view_ids=P7_INPUT_VIEW_IDS,
    ).to(device=device, dtype=torch.bfloat16)

    payload = load_checkpoint_p7(checkpoint_dir)
    if "p7_lora" not in payload:
        raise FileNotFoundError(f"expected p7_lora.pt in P7 checkpoint: {checkpoint_dir}")
    missing, unexpected = dit.load_state_dict(payload["p7_lora"], strict=False)
    shared_missing: list[str] = []
    shared_unexpected: list[str] = []
    if "p7_modules" in payload:
        shared_missing, shared_unexpected = ray_shared_modules_p7(dit).load_state_dict(
            payload["p7_modules"], strict=False,
        )

    # Re-silence graph_memory after ckpt load (parity with trainer).
    for gm in dit.graph_memory:
        with torch.no_grad():
            gm.gate.net[-1].bias.data.fill_(-10.0)
            gm.gate.net[-1].weight.data.zero_()
        for p in gm.gate.parameters():
            p.requires_grad_(False)

    dit.eval().requires_grad_(False)
    return dit, {
        "mode": "p7_checkpoint",
        "checkpoint_dir": str(checkpoint_dir),
        "checkpoint_metadata": payload.get("metadata", {}),
        "has_p7_lora": True,
        "has_p7_modules": "p7_modules" in payload,
        "missing_p7_lora_keys": list(missing),
        "unexpected_p7_lora_keys": list(unexpected),
        "missing_p7_modules_keys": list(shared_missing),
        "unexpected_p7_modules_keys": list(shared_unexpected),
        "graph_memory_silenced": dit.graph_memory_is_silenced(),
    }


def _build_p65_dit(
    device: torch.device,
    wan21_vace_dir: Path | None,
    checkpoint_dir: Path,
) -> tuple[RayWanDiTP65VACE, dict[str, Any]]:
    config = P65_CONFIGS["stage_a41_p65_vace_1p3b"]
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
        "mode": "p65_checkpoint",
        "checkpoint_dir": str(checkpoint_dir),
        "checkpoint_metadata": payload.get("metadata", {}),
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
        output_dir / "cross_l_used.mp4",
        output_dir / "cross_r_used.mp4",
        output_dir / "comparison_grid.mp4",
        output_dir / "config_used.json",
        output_dir / "summary.json",
        *[output_dir / f"gt_view_{view_id}.mp4" for view_id in P7_REAR_TARGET_VIEWS],
        *[output_dir / f"pred_view_{view_id}.mp4" for view_id in P7_REAR_TARGET_VIEWS],
    ]
    existing = [str(path) for path in requested if path.exists()]
    if existing:
        raise FileExistsError(
            "refusing to overwrite existing P7 smoke outputs: " + ", ".join(existing)
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=sorted(P7_CONFIGS), default="stage_a41_p7_vace_1p3b")
    parser.add_argument("--checkpoint-dir", type=Path, required=True,
                        help="P7 checkpoint dir (contains p7_lora.pt + p7_modules.pt)")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--wan21-vace-dir", type=Path, default=None)
    parser.add_argument("--latent-cache-root", type=Path, required=True)
    parser.add_argument("--text-emb-cache-root", type=Path, required=True)
    parser.add_argument("--uuid", type=str, default=None)
    parser.add_argument("--cross-input-mode", choices=["GT", "generated"], required=True,
                        help="GT: use GT cross_l/cross_r latents.  "
                             "generated: run --p65-checkpoint-dir to generate them (cascaded).")
    parser.add_argument("--p65-checkpoint-dir", type=Path, default=None,
                        help="Required when --cross-input-mode=generated.  P6.5 v1 ckpt for cross gen.")
    parser.add_argument("--num-steps", type=int, default=10)
    parser.add_argument("--start-sigma", type=float, default=1.0)
    parser.add_argument("--guide-scale", type=float, default=3.5)
    parser.add_argument("--shared-noise-alpha", type=float, default=0.5)
    parser.add_argument("--p65-num-steps", type=int, default=10,
                        help="Diffusion steps for Stage 1 cross gen (only used in --cross-input-mode=generated)")
    parser.add_argument("--pose-multiplier", type=float, default=1.0,
                        help="DIAGNOSTIC: scale relative_pose_features and target_pose_features by this factor.  "
                             "Use values like 3, 5, 7, 10 to test if rear views start showing camera offset "
                             "(weak pose conditioning hypothesis).")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=20260504)
    return parser.parse_args()


@torch.no_grad()
def _decode_one_video(vae: object, z_clip: torch.Tensor) -> torch.Tensor:
    decoded = vae.decode([z_clip])
    return decoded[0]


@torch.no_grad()
def _generate_cross_latents_via_p65(
    p65_dit: RayWanDiTP65VACE,
    vae: object,
    text_encoder: CachedTextEncoder,
    z_front: torch.Tensor,
    K_all: torch.Tensor,
    E_all: torch.Tensor,
    T_anchor_front: torch.Tensor,
    warped_per_view: torch.Tensor,
    visibility_per_view: torch.Tensor,
    flow_shift: float,
    num_steps: int,
    start_sigma: float,
    guide_scale: float,
    shared_noise_alpha: float,
    seed: int,
) -> dict[int, torch.Tensor]:
    """Run a P6.5 v1 single-target loop for each cross view (1, 2).  Autoregressive: cross_l
    is fed as a condition when generating cross_r (matches P6.5 cascading convention)."""
    bundle = RayWanP65InferenceBundle(
        vae=vae, dit=p65_dit, text_encoder=text_encoder,
        scheduler=FlowMatchScheduler(shift=flow_shift),
    )
    generator = torch.Generator(device=z_front.device).manual_seed(seed)
    batch_shape = z_front.unsqueeze(0).shape
    shared = torch.randn(batch_shape, device=z_front.device, dtype=z_front.dtype, generator=generator)
    alpha = float(shared_noise_alpha)
    private = {
        view_id: torch.randn(batch_shape, device=z_front.device, dtype=z_front.dtype, generator=generator)
        for view_id in CROSS_VIEW_IDS
    }
    target_noises = {
        view_id: alpha * shared + (max(0.0, 1.0 - alpha * alpha) ** 0.5) * noise
        for view_id, noise in private.items()
    }

    generated: dict[int, torch.Tensor] = {}
    for target_view in CROSS_VIEW_IDS:
        generated[target_view] = inference_p65_single_target(
            z_front, K_all, E_all, T_anchor_front,
            "", bundle, target_view,
            warped_per_view, visibility_per_view,
            condition_latents_by_view=generated,
            target_noise=target_noises[target_view],
            num_steps=num_steps,
            guide_scale=guide_scale,
            start_sigma=start_sigma,
            generator=generator,
            geometry_mode="correct",
        )
    return generated


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if not _p7_checkpoint_ready(args.checkpoint_dir):
        raise FileNotFoundError(f"P7 checkpoint not ready: {args.checkpoint_dir}")
    if args.cross_input_mode == "generated":
        if args.p65_checkpoint_dir is None:
            raise ValueError("--cross-input-mode=generated requires --p65-checkpoint-dir")
        if not _p65_checkpoint_ready(args.p65_checkpoint_dir):
            raise FileNotFoundError(f"P6.5 checkpoint not ready: {args.p65_checkpoint_dir}")

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    _ensure_no_requested_outputs(output_dir)

    device = torch.device(args.device)
    config = P7_CONFIGS[args.config]

    dataset = _build_dataset(args.latent_cache_root, args.text_emb_cache_root)
    dataset_idx, sample = _pick_clip(dataset, args.uuid)
    uuid = sample["uuid"]
    z_all = sample["z_all"].to(device=device, dtype=torch.bfloat16)        # (6, 16, T, H, W)
    K_all = sample["K"].to(device=device)                                  # (6, 3, 3)
    E_all = sample["E"].to(device=device)                                  # (6, 4, 4)
    T_anchor_front = sample["T_anchor_front"].to(device=device)
    warped_per_view = sample["warped_target_latents"].to(device=device, dtype=torch.bfloat16)
    visibility_per_view = sample["warped_target_visibility"].to(device=device, dtype=torch.bfloat16)
    visibility_pixel_pct = sample["warped_target_visibility_pixel_pct"]
    text_emb = sample["text_emb"].to(device=device, dtype=torch.bfloat16)
    text_mask = sample["text_mask"].to(device=device)

    null_emb, null_mask = load_text_embedding(args.text_emb_cache_root, "null")
    text_encoder = CachedTextEncoder(
        text_emb=text_emb.unsqueeze(0),
        text_mask=text_mask.unsqueeze(0),
        null_emb=null_emb.unsqueeze(0).to(device=device, dtype=torch.bfloat16),
        null_mask=null_mask.unsqueeze(0).to(device=device),
    )

    # ───────── Stage 1: get cross latents (GT or generated) ─────────
    vae = load_wan21_vae(config.checkpoints.vae_path, dtype=torch.bfloat16, device=device)
    if args.cross_input_mode == "GT":
        z_cross_l = z_all[1]
        z_cross_r = z_all[2]
        stage1_info: dict[str, Any] = {"mode": "GT", "p65_checkpoint_dir": None}
    else:
        p65_dit, p65_load_info = _build_p65_dit(device, args.wan21_vace_dir, args.p65_checkpoint_dir)
        cross_latents = _generate_cross_latents_via_p65(
            p65_dit, vae, text_encoder,
            z_all[0], K_all, E_all, T_anchor_front,
            warped_per_view, visibility_per_view,
            flow_shift=P65_CONFIGS["stage_a41_p65_vace_1p3b"].model.sample_shift,
            num_steps=args.p65_num_steps,
            start_sigma=args.start_sigma,
            guide_scale=args.guide_scale,
            shared_noise_alpha=args.shared_noise_alpha,
            seed=args.seed,
        )
        z_cross_l = cross_latents[1].to(dtype=torch.bfloat16)
        z_cross_r = cross_latents[2].to(dtype=torch.bfloat16)
        # Free P6.5 model memory before loading P7.
        del p65_dit
        torch.cuda.empty_cache()
        stage1_info = {
            "mode": "generated",
            "p65_checkpoint_dir": str(args.p65_checkpoint_dir),
            "p65_load_info": p65_load_info,
            "p65_num_steps": args.p65_num_steps,
        }

    # z_input_views for PRM: front + cross_l + cross_r
    z_input_views = torch.stack([z_all[0], z_cross_l, z_cross_r], dim=0)            # (3, 16, T, H, W)
    K_input_views = K_all[torch.tensor(P7_INPUT_VIEW_IDS, dtype=torch.long, device=device)]
    E_input_views = E_all[torch.tensor(P7_INPUT_VIEW_IDS, dtype=torch.long, device=device)]

    (output_dir / "config_used.json").write_text(
        json.dumps(
            {
                "args": _jsonable(vars(args)),
                "resolved_p7_checkpoint_dir": str(args.checkpoint_dir),
                "config_name": args.config,
                "selected_dataset_idx": dataset_idx,
                "selected_uuid": uuid,
                "rear_target_views": list(P7_REAR_TARGET_VIEWS),
                "input_view_ids": list(P7_INPUT_VIEW_IDS),
                "warped_visibility_pixel_pct": [float(v) for v in visibility_pixel_pct.tolist()],
                "stage1_info": stage1_info,
            },
            indent=2, sort_keys=True,
        )
    )

    # ───────── Stage 2: P7 rear generation ─────────
    p7_dit, p7_load_info = _build_p7_dit(args.config, device, args.wan21_vace_dir, args.checkpoint_dir)
    bundle = RayWanP7InferenceBundle(
        vae=vae, dit=p7_dit, text_encoder=text_encoder,
        scheduler=FlowMatchScheduler(shift=config.model.sample_shift),
    )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.time()
    pred, rear_latents = inference_p7(
        z_all[0], K_all, E_all, T_anchor_front,
        uuid, bundle,
        warped_per_view, visibility_per_view,
        z_input_views, K_input_views, E_input_views,
        cross_latents=None,            # Stage 2 does not feed cross into graph_memory bank
        num_steps=args.num_steps,
        guide_scale=args.guide_scale,
        start_sigma=args.start_sigma,
        shared_noise_alpha=args.shared_noise_alpha,
        pose_multiplier=args.pose_multiplier,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_sec = time.time() - started
    peak_gb = torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else 0.0

    # ───────── Decode for visualization ─────────
    front_decoded = _decode_one_video(vae, z_all[0])                          # (3, T_rgb, H, W)
    cross_l_decoded = _decode_one_video(vae, z_cross_l)
    cross_r_decoded = _decode_one_video(vae, z_cross_r)
    gt_decoded = torch.stack(
        [_decode_one_video(vae, z_all[v]) for v in P7_REAR_TARGET_VIEWS], dim=0,
    )                                                                          # (3, 3, T, H, W)

    pred_decoded = pred.detach().to("cpu")                                     # (3, 3, T, H, W)
    front = front_decoded.detach().to("cpu").permute(1, 0, 2, 3).contiguous()  # (T, 3, H, W)
    cross_l = cross_l_decoded.detach().to("cpu").permute(1, 0, 2, 3).contiguous()
    cross_r = cross_r_decoded.detach().to("cpu").permute(1, 0, 2, 3).contiguous()
    gt_targets = gt_decoded.detach().to("cpu").permute(0, 2, 1, 3, 4).contiguous()
    pred_tchw = pred_decoded.permute(0, 2, 1, 3, 4).contiguous()

    fps = config.data.target_fps
    video_outputs: dict[str, Any] = {
        "front_input": _write_mp4(output_dir / "front_input.mp4", front, fps),
        "cross_l_used": _write_mp4(output_dir / "cross_l_used.mp4", cross_l, fps),
        "cross_r_used": _write_mp4(output_dir / "cross_r_used.mp4", cross_r, fps),
        "gt": {},
        "pred": {},
    }
    for local_idx, view_id in enumerate(P7_REAR_TARGET_VIEWS):
        video_outputs["gt"][str(view_id)] = _write_mp4(
            output_dir / f"gt_view_{view_id}.mp4", gt_targets[local_idx], fps,
        )
        video_outputs["pred"][str(view_id)] = _write_mp4(
            output_dir / f"pred_view_{view_id}.mp4", pred_tchw[local_idx], fps,
        )
    video_outputs["comparison_grid"] = _write_mp4(
        output_dir / "comparison_grid.mp4",
        _make_comparison_grid(front, gt_targets, pred_tchw, list(P7_REAR_TARGET_VIEWS)),
        fps,
    )

    summary = {
        "uuid": uuid,
        "dataset_idx": dataset_idx,
        "p7_checkpoint_dir": str(args.checkpoint_dir),
        "p7_checkpoint_step": _step_from_checkpoint_dir(args.checkpoint_dir),
        "config": args.config,
        "training_family": "p7_ita_plucker_ray_memory_rear_only",
        "cross_input_mode": args.cross_input_mode,
        "stage1_info": stage1_info,
        "num_steps": args.num_steps,
        "start_sigma": args.start_sigma,
        "guide_scale": args.guide_scale,
        "shared_noise_alpha": args.shared_noise_alpha,
        "pose_multiplier": args.pose_multiplier,
        "rear_target_views": list(P7_REAR_TARGET_VIEWS),
        "warped_visibility_pixel_pct": [float(v) for v in visibility_pixel_pct.tolist()],
        "condition_preserved": bundle.last_condition_preserved,
        "pred_shape": list(pred.shape),
        "elapsed_sec": elapsed_sec,
        "gpu_peak_memory_gb": peak_gb,
        "p7_load_info": p7_load_info,
        "outputs": video_outputs,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
