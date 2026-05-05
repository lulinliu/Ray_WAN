"""P7 trainer.  Same skeleton as train_ray_p65 but:
  - Builds RayWanDiTP7VACE (inherits P6.5 v1)
  - Allows initializing from a P6.5 v1 ckpt via --init-from-p65
  - shared_modules dict includes prm_encoder + ita_layers (P7 NEW) plus inherited
  - target_view_sequence defaults to "3,4,5" (rear only)
  - Logs P7-specific metrics (σ values, ITA out_proj norm, graph_memory silenced)
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import torch
import torch.distributed as dist  # noqa: F401  (DDP barrier symmetry)
from torch.utils.data import DataLoader, DistributedSampler

from ray_wan.configs.default import TrainConfig
from ray_wan.configs.stage_a41_p61_vace import (
    P61_CONDITION_ENCODER_LAYERS,
    P61_FRONT_CONDITION_NOISE_MAX,
    P61_FRONT_CONDITION_NOISE_MIN,
    P61_FRONT_CONDITION_NOISE_PROB,
    P61_NEIGHBOR_CONDITION_NOISE_MAX,
    P61_NEIGHBOR_CONDITION_NOISE_MIN,
    P61_NEIGHBOR_CONDITION_NOISE_PROB,
    P61_SEMANTIC_QUERIES,
    P61_SYNC_TEMPORAL_WINDOW,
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
    STAGE_A41_P7_VACE_CONFIG,
)
from ray_wan.data.latent_cache_dataset import RayLatentCacheDataConfig
from ray_wan.data.p65_warp_dataset import RayLatentCacheDatasetP65, ray_latent_cache_collate_p65
from ray_wan.models.ray_wan_dit_p7_vace import RayWanDiTP7VACE
from ray_wan.models.wan21_vace_backbone import default_wan21_vace_dir, load_wan21_vace_expert_node_broadcast
from ray_wan.models.wan21_vace_lora import inject_lora_into_wan21_vace_expert
from ray_wan.training.checkpoint_p7 import (
    load_checkpoint_p65_for_p7_init,
    load_checkpoint_p7,
    save_checkpoint_p7,
)
from ray_wan.training.distributed import build_node_local_context, setup_distributed, wrap_ddp
from ray_wan.training.forward_ray import RayTrainingComponents
from ray_wan.training.forward_ray_p7 import P7_DEFAULT_TARGET_VIEWS, training_step_ray_p7
from ray_wan.training.schedulers import FlowMatchScheduler
from ray_wan.training.train_ray import (
    HybridLRScheduler,
    total_steps_for_stage,
    trainable_params,
    use_node_broadcast_load,
)
from ray_wan.training.train_ray_p3 import enable_p3_static_graph_for_ddp
from ray_wan.training.train_ray_p61 import P61HybridOptimizer, _mean_loss_for_logging_p61, parse_target_view_sequence


CONFIGS: dict[str, TrainConfig] = {
    "stage_a41_p7_vace": STAGE_A41_P7_VACE_CONFIG,
    "stage_a41_p7_vace_1p3b": STAGE_A41_P7_VACE_1P3B_CONFIG,
}


def _nonfinite_gradient_summary(module: torch.nn.Module, limit: int = 32) -> dict[str, object]:
    bad_params = []
    for n, p in module.named_parameters():
        if p.grad is None:
            continue
        g = p.grad.detach()
        if not torch.isfinite(g).all():
            bad_params.append({"name": n, "shape": list(g.shape), "max": float(g.abs().max().cpu().item())})
    return {"num_bad_params": len(bad_params), "bad_params": bad_params[:limit],
            "truncated": len(bad_params) > limit}


def ray_shared_modules_p7(dit: RayWanDiTP7VACE) -> torch.nn.ModuleDict:
    return torch.nn.ModuleDict({
        # Inherited from P6.5 v1
        "plucker_mlp": dit.plucker_mlp,
        "cam_id_embed": dit.cam_id_embed,
        "role_embed": dit.role_embed,
        "condition_type_embed": dit.condition_type_embed,
        "availability_embed": dit.availability_embed,
        "trajectory_mlp": dit.trajectory_mlp,
        "condition_encoder": dit.condition_encoder,
        "semantic_resampler": dit.semantic_resampler,
        "graph_memory": dit.graph_memory,                  # silenced but kept for ckpt-format
        "target_pose_mlp": dit.target_pose_mlp,
        "target_view_mod_embed": dit.target_view_mod_embed,
        # P7 NEW
        "prm_encoder": dit.prm_encoder,
        "ita_layers": dit.ita_layers,
    })


def initialize_p7_from_checkpoint(
    dit: RayWanDiTP7VACE,
    checkpoint_dir: Path,
    init_kind: str = "p7",                                 # "p7" or "p65"
) -> dict[str, list[str]]:
    """Load weights into a fresh P7 model.

    init_kind="p7": full P7 ckpt with p7_lora.pt + p7_modules.pt
    init_kind="p65": P6.5 v1 ckpt; P7's PRM + ITA stay at __init__ (zero-init)
    """
    info: dict[str, list[str]] = {
        "lora_missing": [], "lora_unexpected": [],
        "shared_missing": [], "shared_unexpected": [],
        "init_kind": init_kind,
    }
    if init_kind == "p7":
        payload = load_checkpoint_p7(checkpoint_dir)
        lora_key, mod_key = "p7_lora", "p7_modules"
    elif init_kind == "p65":
        payload = load_checkpoint_p65_for_p7_init(checkpoint_dir)
        lora_key, mod_key = "p7_lora", "p7_modules"   # the loader renames p65 → p7
    else:
        raise ValueError(f"unknown init_kind {init_kind!r}; use 'p7' or 'p65'")

    if lora_key in payload:
        m, u = dit.load_state_dict(payload[lora_key], strict=False)
        info["lora_missing"] = list(m); info["lora_unexpected"] = list(u)
    if mod_key in payload:
        m, u = ray_shared_modules_p7(dit).load_state_dict(payload[mod_key], strict=False)
        info["shared_missing"] = list(m); info["shared_unexpected"] = list(u)
    return info


def build_components_p7(
    config: TrainConfig,
    device: torch.device | str,
    init_from_p65: Path | None = None,
    init_from_p7: Path | None = None,
    wan21_vace_dir: Path | None = None,
    sync_temporal_window: int = P61_SYNC_TEMPORAL_WINDOW,
    condition_encoder_layers: int = P61_CONDITION_ENCODER_LAYERS,
    semantic_queries: int = P61_SEMANTIC_QUERIES,
    enable_motion_embedding: bool = True,
    graph_gate_init_bias: float = P7_GRAPH_GATE_INIT_BIAS,
    geo_head_dim: int = P7_GEO_HEAD_DIM,
    geo_projection_temperature: float = P7_GEO_PROJECTION_TEMPERATURE,
    ita_num_heads: int = P7_ITA_NUM_HEADS,
    ita_sigma_recip_init: float = P7_ITA_SIGMA_RECIP_INIT,
    ita_sigma_time_init: float = P7_ITA_SIGMA_TIME_INIT,
    ita_sigma_implicit_init: float = P7_ITA_SIGMA_IMPLICIT_INIT,
    ita_top_k: int = P7_ITA_TOP_K,
    prm_spatial_pool: int = P7_PRM_SPATIAL_POOL,
    prm_in_dim: int = P7_PRM_IN_DIM,
    input_view_ids: tuple[int, ...] = P7_INPUT_VIEW_IDS,
) -> RayTrainingComponents:
    from ray_wan.models.wan_vae import load_wan21_vae

    node_context = build_node_local_context() if use_node_broadcast_load() else None
    vae = load_wan21_vae(config.checkpoints.vae_path, dtype=torch.bfloat16, device=device)
    expert = load_wan21_vace_expert_node_broadcast(
        wan21_vace_dir or default_wan21_vace_dir(),
        dtype=torch.bfloat16, device=device, node_context=node_context,
    )
    inject_lora_into_wan21_vace_expert(expert, rank=config.model.lora_rank, alpha=config.model.lora_alpha)
    dit = RayWanDiTP7VACE(
        expert,
        dim_attn=config.model.cross_view_dim_attn,
        heads=config.model.cross_view_heads,
        cross_view_blocks=config.model.cross_view_blocks,
        sync_temporal_window=sync_temporal_window,
        condition_encoder_layers=condition_encoder_layers,
        semantic_queries=semantic_queries,
        enable_motion_embedding=enable_motion_embedding,
        graph_gate_init_bias=graph_gate_init_bias,
        geo_head_dim=geo_head_dim,
        geo_projection_temperature=geo_projection_temperature,
        ita_num_heads=ita_num_heads,
        ita_sigma_recip_init=ita_sigma_recip_init,
        ita_sigma_time_init=ita_sigma_time_init,
        ita_sigma_implicit_init=ita_sigma_implicit_init,
        ita_top_k=ita_top_k,
        prm_spatial_pool=prm_spatial_pool,
        prm_in_dim=prm_in_dim,
        input_view_ids=input_view_ids,
    ).to(device=device, dtype=torch.bfloat16)

    if init_from_p7 is not None:
        info = initialize_p7_from_checkpoint(dit, Path(init_from_p7), init_kind="p7")
        print(f"[P7] resumed from {init_from_p7}: missing/unexpected = {len(info['lora_missing'])}/"
              f"{len(info['lora_unexpected'])} (lora) | "
              f"{len(info['shared_missing'])}/{len(info['shared_unexpected'])} (shared)")
    elif init_from_p65 is not None:
        info = initialize_p7_from_checkpoint(dit, Path(init_from_p65), init_kind="p65")
        print(f"[P7] initialized from P6.5 v1 ckpt {init_from_p65}: "
              f"missing/unexpected = {len(info['lora_missing'])}/{len(info['lora_unexpected'])} (lora) | "
              f"{len(info['shared_missing'])}/{len(info['shared_unexpected'])} (shared)")

    # CRITICAL: re-silence graph_memory in case ckpt overwrote the bias.
    for gm in dit.graph_memory:
        with torch.no_grad():
            gm.gate.net[-1].bias.data.fill_(-10.0)
            gm.gate.net[-1].weight.data.zero_()
        for p in gm.gate.parameters():
            p.requires_grad_(False)
    if not dit.graph_memory_is_silenced():
        raise RuntimeError("graph_memory failed to silence after P7 init")

    dit.enable_gradient_checkpointing(use_reentrant=False)
    return RayTrainingComponents(vae=vae, low_dit=dit, shared_modules=ray_shared_modules_p7(dit))


def build_dataloader_p7(
    config: TrainConfig, dataset: RayLatentCacheDatasetP65,
    distributed: bool = False, num_replicas: int | None = None, rank: int | None = None,
) -> DataLoader:
    sampler = DistributedSampler(dataset, num_replicas=num_replicas, rank=rank) if distributed else None
    return DataLoader(
        dataset, batch_size=config.run.batch_size_per_gpu,
        sampler=sampler, shuffle=sampler is None,
        num_workers=config.data.num_workers,
        collate_fn=ray_latent_cache_collate_p65,
    )


def build_dataset_p7(
    config: TrainConfig,
    restrict_to_existing_sidecars: bool = False,
    require_p65adj_sidecar: bool = False,
) -> RayLatentCacheDatasetP65:
    if not config.latent_cache.use_latent_cache:
        raise ValueError("P7 requires latent_cache.use_latent_cache=True")
    if config.latent_cache.latent_cache_root is None:
        raise ValueError("P7 requires latent_cache_root to be set")
    data_cfg = RayLatentCacheDataConfig(
        latent_cache_root=config.latent_cache.latent_cache_root,
        text_emb_cache_root=config.data.text_emb_cache_root,
        cache_version=config.latent_cache.cache_version,
        text_drop_prob=config.data.text_drop_prob,
        max_items=config.data.max_items,
    )
    return RayLatentCacheDatasetP65(
        data_cfg, require_p4_sidecar=True,
        restrict_to_existing_sidecars=restrict_to_existing_sidecars,
        require_p65adj_sidecar=require_p65adj_sidecar,
    )


def run_training_p7(
    config: TrainConfig, output_dir: Path,
    init_from_p65: Path | None = None, init_from_p7: Path | None = None,
    num_steps: int | None = None, device: str | None = None,
    wan21_vace_dir: Path | None = None,
    front_condition_noise_prob: float = P61_FRONT_CONDITION_NOISE_PROB,
    front_condition_noise_min: float = P61_FRONT_CONDITION_NOISE_MIN,
    front_condition_noise_max: float = P61_FRONT_CONDITION_NOISE_MAX,
    neighbor_condition_noise_prob: float = P61_NEIGHBOR_CONDITION_NOISE_PROB,
    neighbor_condition_noise_min: float = P61_NEIGHBOR_CONDITION_NOISE_MIN,
    neighbor_condition_noise_max: float = P61_NEIGHBOR_CONDITION_NOISE_MAX,
    sync_temporal_window: int = P61_SYNC_TEMPORAL_WINDOW,
    condition_encoder_layers: int = P61_CONDITION_ENCODER_LAYERS,
    semantic_queries: int = P61_SEMANTIC_QUERIES,
    enable_motion_embedding: bool = True,
    target_view_sequence: tuple[int, ...] | None = None,
    graph_gate_init_bias: float = P7_GRAPH_GATE_INIT_BIAS,
    geo_head_dim: int = P7_GEO_HEAD_DIM,
    geo_projection_temperature: float = P7_GEO_PROJECTION_TEMPERATURE,
    ita_sigma_recip_init: float = P7_ITA_SIGMA_RECIP_INIT,
    ita_sigma_time_init: float = P7_ITA_SIGMA_TIME_INIT,
    ita_sigma_implicit_init: float = P7_ITA_SIGMA_IMPLICIT_INIT,
    ita_top_k: int = P7_ITA_TOP_K,
    rear_loss_weight: float = 1.0,
    restrict_to_existing_sidecars: bool = False,
    require_p65adj_sidecar: bool = False,
    input_view_ids: tuple[int, ...] = P7_INPUT_VIEW_IDS,
    cycle_weight: float = 0.0,
) -> None:
    context = setup_distributed(device)
    components = build_components_p7(
        config, context.device,
        init_from_p65=init_from_p65, init_from_p7=init_from_p7,
        wan21_vace_dir=wan21_vace_dir,
        sync_temporal_window=sync_temporal_window,
        condition_encoder_layers=condition_encoder_layers,
        semantic_queries=semantic_queries,
        enable_motion_embedding=enable_motion_embedding,
        graph_gate_init_bias=graph_gate_init_bias,
        geo_head_dim=geo_head_dim,
        geo_projection_temperature=geo_projection_temperature,
        ita_sigma_recip_init=ita_sigma_recip_init,
        ita_sigma_time_init=ita_sigma_time_init,
        ita_sigma_implicit_init=ita_sigma_implicit_init,
        ita_top_k=ita_top_k,
        input_view_ids=input_view_ids,
    )
    dataset = build_dataset_p7(
        config,
        restrict_to_existing_sidecars=restrict_to_existing_sidecars,
        require_p65adj_sidecar=require_p65adj_sidecar,
    )
    loader = build_dataloader_p7(
        config, dataset,
        distributed=context.is_distributed,
        num_replicas=context.world_size if context.is_distributed else None,
        rank=context.rank if context.is_distributed else None,
    )
    dit = components.low_dit
    new_params = trainable_params(components.shared_modules)
    lora_params = [p for n, p in dit.named_parameters() if "lora_" in n and p.requires_grad]
    optimizer = P61HybridOptimizer(new_params, lora_params, config)
    if context.is_distributed:
        ddp_dit = wrap_ddp(dit, context.local_rank)
        enable_p3_static_graph_for_ddp(ddp_dit)
        components.low_dit = ddp_dit

    total_steps = int(num_steps or total_steps_for_stage(config, "A.1"))
    lr_scheduler = HybridLRScheduler(optimizer, total_steps, config.optim.warmup_steps, config.optim.cosine_min_lr_ratio)
    flow_scheduler = FlowMatchScheduler(shift=config.model.sigma_shift)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / config.run.train_log_name
    iterator = iter(loader)

    target_view_choices = target_view_sequence if target_view_sequence else P7_DEFAULT_TARGET_VIEWS

    for step in range(1, total_steps + 1):
        step_start = time.perf_counter()
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader); batch = next(iterator)
        optimizer.zero_grad(set_to_none=True)

        # Sample target view from rear set on rank 0, broadcast.
        target_view = None
        if target_view_sequence is not None:
            target_view = target_view_sequence[(step - 1) % len(target_view_sequence)]

        result = training_step_ray_p7(
            batch, components, flow_scheduler, context.device, target_view=target_view,
            front_condition_noise_prob=front_condition_noise_prob,
            front_condition_noise_min=front_condition_noise_min,
            front_condition_noise_max=front_condition_noise_max,
            neighbor_condition_noise_prob=neighbor_condition_noise_prob,
            neighbor_condition_noise_min=neighbor_condition_noise_min,
            neighbor_condition_noise_max=neighbor_condition_noise_max,
            rear_loss_weight=rear_loss_weight,
            target_view_choices=target_view_choices,
            input_view_ids=input_view_ids,
            cycle_weight=cycle_weight,
        )
        if not torch.isfinite(result.loss.detach()).all():
            raise RuntimeError(f"P7 non-finite loss at step {step}: {result.loss.detach().float().item()}")
        result.loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params(dit), config.optim.grad_clip, error_if_nonfinite=False)
        if not torch.isfinite(grad_norm.detach()).all():
            summary = _nonfinite_gradient_summary(dit)
            summary.update({"step": step, "rank": context.rank,
                            "loss": float(result.loss.detach().float().item()),
                            "target_view": int(result.metrics["target_view"]),
                            "grad_norm": float(grad_norm.detach().float().item())})
            with (output_dir / f"nonfinite_grad_rank{context.rank}.jsonl").open("a") as h:
                h.write(json.dumps(summary, sort_keys=True) + "\n")
            first_bad = summary["bad_params"][0]["name"] if summary["bad_params"] else "<unknown>"
            raise RuntimeError(f"P7 non-finite gradients at step {step}; first_bad_param={first_bad}")
        optimizer.step(); lr_scheduler.step()
        loss_mean_all_ranks = _mean_loss_for_logging_p61(result.loss)
        if context.device.type == "cuda":
            torch.cuda.synchronize(context.device)
        step_time_sec = time.perf_counter() - step_start
        if context.rank == 0:
            with log_path.open("a") as h:
                ser = {k: (float(v.item()) if isinstance(v, torch.Tensor) else v) for k, v in result.metrics.items()}
                ser["loss_mean_all_ranks"] = loss_mean_all_ranks
                ser["grad_norm"] = float(grad_norm.detach().float().item())
                ser["flow_shift"] = float(flow_scheduler.shift)
                ser["new_module_optimizer"] = "torch.optim.AdamW"
                ser["step"] = step; ser["step_time_sec"] = step_time_sec
                h.write(json.dumps(ser, sort_keys=True) + "\n")
            if step % config.run.save_every == 0 or step == total_steps:
                save_checkpoint_p7(components, optimizer, step, output_dir)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", choices=sorted(CONFIGS), default="stage_a41_p7_vace_1p3b")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--init-from-p65", type=Path, default=None,
                   help="Initialize P7 from a P6.5 v1 ckpt.  P7's PRM + ITA stay at __init__.")
    p.add_argument("--init-from-p7", type=Path, default=None,
                   help="Resume from a P7 ckpt (full state).")
    p.add_argument("--num-steps", type=int, default=None)
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--warmup-steps", type=int, default=None)
    p.add_argument("--save-every", type=int, default=None)
    p.add_argument("--new-module-lr", type=float, default=None)
    p.add_argument("--lora-lr", type=float, default=None)
    p.add_argument("--grad-clip", type=float, default=None)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--latent-cache-root", type=Path, default=None)
    p.add_argument("--wan21-vace-dir", type=Path, default=None)
    p.add_argument("--front-condition-noise-prob", type=float, default=P61_FRONT_CONDITION_NOISE_PROB)
    p.add_argument("--front-condition-noise-min", type=float, default=P61_FRONT_CONDITION_NOISE_MIN)
    p.add_argument("--front-condition-noise-max", type=float, default=P61_FRONT_CONDITION_NOISE_MAX)
    p.add_argument("--neighbor-condition-noise-prob", type=float, default=P61_NEIGHBOR_CONDITION_NOISE_PROB)
    p.add_argument("--neighbor-condition-noise-min", type=float, default=P61_NEIGHBOR_CONDITION_NOISE_MIN)
    p.add_argument("--neighbor-condition-noise-max", type=float, default=P61_NEIGHBOR_CONDITION_NOISE_MAX)
    p.add_argument("--sync-temporal-window", type=int, default=P61_SYNC_TEMPORAL_WINDOW)
    p.add_argument("--condition-encoder-layers", type=int, default=P61_CONDITION_ENCODER_LAYERS)
    p.add_argument("--semantic-queries", type=int, default=P61_SEMANTIC_QUERIES)
    p.add_argument("--graph-gate-init-bias", type=float, default=P7_GRAPH_GATE_INIT_BIAS,
                   help="Init bias of P6.3 graph_memory gate (then silenced to -10 by P7 __init__).")
    p.add_argument("--geo-head-dim", type=int, default=P7_GEO_HEAD_DIM)
    p.add_argument("--geo-projection-temperature", type=float, default=P7_GEO_PROJECTION_TEMPERATURE)
    p.add_argument("--ita-sigma-recip-init", type=float, default=P7_ITA_SIGMA_RECIP_INIT)
    p.add_argument("--ita-sigma-time-init", type=float, default=P7_ITA_SIGMA_TIME_INIT)
    p.add_argument("--ita-sigma-implicit-init", type=float, default=P7_ITA_SIGMA_IMPLICIT_INIT)
    p.add_argument("--ita-top-k", type=int, default=P7_ITA_TOP_K)
    p.add_argument("--rear-loss-weight", type=float, default=1.0)
    p.add_argument("--cycle-weight", type=float, default=0.0,
                   help="Weight for P7 cycle loss (project implicit_point to front, compare to GT). "
                        "0 = disabled. Try 0.05-0.2.")
    p.add_argument("--target-view-sequence", type=str, default="3,4,5",
                   help="P7 target views (rear).  Default 3,4,5.")
    p.add_argument("--input-view-ids", type=str, default="0,1,2",
                   help="P7 input view IDs for PRM (front + cross_l + cross_r).")
    p.add_argument("--disable-motion-embedding", action="store_true")
    p.add_argument("--restrict-to-existing-sidecars", action="store_true")
    p.add_argument("--require-p65adj-sidecar", action="store_true")
    p.add_argument("--max-items", type=int, default=None)
    return p.parse_args()


def _parse_int_list(s: str) -> tuple[int, ...]:
    if s is None:
        return ()
    return tuple(int(x.strip()) for x in s.split(",") if x.strip())


def main() -> None:
    args = parse_args()
    config = CONFIGS[args.config]
    if args.num_workers is not None:
        config = replace(config, data=replace(config.data, num_workers=args.num_workers))
    if args.max_items is not None:
        config = replace(config, data=replace(config.data, max_items=int(args.max_items)))
    if args.warmup_steps is not None:
        config = replace(config, optim=replace(config.optim, warmup_steps=args.warmup_steps))
    if args.save_every is not None:
        config = replace(config, run=replace(config.run, save_every=args.save_every))
    if args.new_module_lr is not None or args.lora_lr is not None or args.grad_clip is not None:
        config = replace(config, optim=replace(config.optim,
            new_module_lr=config.optim.new_module_lr if args.new_module_lr is None else args.new_module_lr,
            lora_lr=config.optim.lora_lr if args.lora_lr is None else args.lora_lr,
            grad_clip=config.optim.grad_clip if args.grad_clip is None else args.grad_clip))
    if args.latent_cache_root is not None:
        config = replace(config, latent_cache=replace(config.latent_cache,
            use_latent_cache=True, latent_cache_root=args.latent_cache_root))

    target_view_seq = parse_target_view_sequence(args.target_view_sequence)
    input_view_ids = _parse_int_list(args.input_view_ids) or P7_INPUT_VIEW_IDS

    run_training_p7(
        config, args.output_dir,
        init_from_p65=args.init_from_p65, init_from_p7=args.init_from_p7,
        num_steps=args.num_steps, device=args.device, wan21_vace_dir=args.wan21_vace_dir,
        front_condition_noise_prob=args.front_condition_noise_prob,
        front_condition_noise_min=args.front_condition_noise_min,
        front_condition_noise_max=args.front_condition_noise_max,
        neighbor_condition_noise_prob=args.neighbor_condition_noise_prob,
        neighbor_condition_noise_min=args.neighbor_condition_noise_min,
        neighbor_condition_noise_max=args.neighbor_condition_noise_max,
        sync_temporal_window=args.sync_temporal_window,
        condition_encoder_layers=args.condition_encoder_layers,
        semantic_queries=args.semantic_queries,
        enable_motion_embedding=not args.disable_motion_embedding,
        target_view_sequence=target_view_seq,
        graph_gate_init_bias=args.graph_gate_init_bias,
        geo_head_dim=args.geo_head_dim,
        geo_projection_temperature=args.geo_projection_temperature,
        ita_sigma_recip_init=args.ita_sigma_recip_init,
        ita_sigma_time_init=args.ita_sigma_time_init,
        ita_sigma_implicit_init=args.ita_sigma_implicit_init,
        ita_top_k=args.ita_top_k,
        rear_loss_weight=args.rear_loss_weight,
        restrict_to_existing_sidecars=args.restrict_to_existing_sidecars,
        require_p65adj_sidecar=args.require_p65adj_sidecar,
        input_view_ids=input_view_ids,
        cycle_weight=args.cycle_weight,
    )


if __name__ == "__main__":
    main()
