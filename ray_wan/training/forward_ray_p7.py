"""P7 training step.  Same as P6.5 v1 except:
  - Loads z_input_views (front + cross_l + cross_r) from z_all (input view IDs from config)
  - Passes z_input_views + K + E to RayWanDiTP7VACE.forward (for PRM + ITA)
  - target_view defaults to {3, 4, 5} (rear only)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import torch

from ray_wan.configs.stage_a41_p7_vace import P7_INPUT_VIEW_IDS
from ray_wan.data.transforms import se3_log_rotation_angle
from ray_wan.models.ray_wan_dit_p61_vace import P61_TARGET_STREAM_INDEX
from ray_wan.models.ray_wan_dit_p7_vace import RayWanDiTP7VACE
from ray_wan.training.forward_ray import RayTrainingComponents
from ray_wan.training.forward_ray_p3 import _prepare_z_all_for_p3, _resolve_batch_device
from ray_wan.training.forward_ray_p5 import FRONT_IDX
from ray_wan.training.forward_ray_p61 import (
    P61_TARGET_VIEWS,
    build_p61_anchor_camera_transforms,
    build_p61_dynamic_plucker_streams,
    build_p61_streams_from_latents,
    canonical_p61_target_view,
    p61_graph_layout,
    resolve_p61_target_view,
)
from ray_wan.training.forward_ray_p62 import (
    build_p62_target_pose_features,
    build_p62_time_window_relative_pose_features,
)
from ray_wan.training.forward_ray_wan21 import sample_sigma_unified
from ray_wan.training.schedulers import FlowMatchScheduler


# P7 trains rear views only; cross views handled by P6.5 v1 in Stage 1.
P7_DEFAULT_TARGET_VIEWS = (3, 4, 5)

# Lookback offsets for cycle loss (from P6.5 v1 sidecar convention).
# Map target_view -> (input_view, K frames).  When projecting implicit_point back,
# look up front view at frame max(0, t_r - K).  Static-scene assumption.
P7_CYCLE_LOOKBACK_K = {1: 0, 2: 0, 3: 4, 4: 4, 5: 6}


def _compute_cycle_loss(
    implicit_point: torch.Tensor,           # (B, L_q=T*H_tok*W_tok, 3)
    z_target_clean: torch.Tensor,           # (B, 16, T, H_lat, W_lat)
    z_front: torch.Tensor,                  # (B, 16, T, H_lat, W_lat)
    K_front: torch.Tensor,                  # (B, 3, 3) RGB-resolution intrinsics
    T_anchor_front_per_t: torch.Tensor,     # (B, T, 4, 4) front cam in anchor at each frame
    target_view: int,
    rgb_h: int = 480, rgb_w: int = 832,
) -> tuple[torch.Tensor, float]:
    """For each rear-view query token, take its implicit_point, project back into
    the front camera at the lookback frame, bilinearly sample z_front there, and
    compare to z_target_clean at the rear pixel.

    Returns (loss_scalar, valid_token_fraction).
    """
    B = z_front.shape[0]
    T = z_front.shape[2]
    H_lat = z_front.shape[3]
    W_lat = z_front.shape[4]
    H_tok = z_target_clean.shape[3] // 2          # main DiT patch_embed 1x2x2 stride
    W_tok = z_target_clean.shape[4] // 2
    K_view = P7_CYCLE_LOOKBACK_K.get(int(target_view), 0)

    device = implicit_point.device
    dtype = implicit_point.dtype

    # Reshape implicit_point to (B, T, H_tok, W_tok, 3)
    L_q = implicit_point.shape[1]
    if L_q != T * H_tok * W_tok:
        raise ValueError(f"implicit_point L_q={L_q} != T*H_tok*W_tok={T*H_tok*W_tok}")
    P_world = implicit_point.view(B, T, H_tok, W_tok, 3)                    # (B, T, H_tok, W_tok, 3)

    # For each rear frame t_r, lookback to front at t_input = max(0, t_r - K_view)
    t_input_idx = torch.arange(T, device=device).clamp_min(K_view) - K_view  # (T,)  range [0, T-K]

    # Project P_world into front camera at t_input.  Need T_anchor_front_per_t indexed at t_input.
    T_front_at_t_input = T_anchor_front_per_t[:, t_input_idx]                # (B, T, 4, 4)
    R = T_front_at_t_input[..., :3, :3]                                       # (B, T, 3, 3)
    t = T_front_at_t_input[..., :3, 3:4]                                      # (B, T, 3, 1)

    # Inverse transform world → camera: P_cam = R^T (P_world - t)
    R_inv = R.transpose(-2, -1)
    P_world_minus_t = P_world - t.squeeze(-1).unsqueeze(2).unsqueeze(2)       # broadcast (B, T, H_tok, W_tok, 3)
    # Apply R_inv: (B, T, 3, 3) @ (B, T, H_tok*W_tok, 3) -> (B, T, H_tok*W_tok, 3)
    flat_PW = P_world_minus_t.view(B, T, H_tok * W_tok, 3)
    flat_PCam = torch.einsum("btij,btnj->btni", R_inv, flat_PW)               # (B, T, H_tok*W_tok, 3)
    P_cam = flat_PCam.view(B, T, H_tok, W_tok, 3)                              # (B, T, H_tok, W_tok, 3)

    z_cam = P_cam[..., 2]                                                       # (B, T, H_tok, W_tok)
    valid_z = z_cam > 0.1                                                       # in front of camera

    # Project to image: (u, v) = K @ (P_cam / z)
    P_norm = P_cam / z_cam.unsqueeze(-1).clamp_min(0.1)
    fx = K_front[:, 0, 0].view(B, 1, 1, 1)
    fy = K_front[:, 1, 1].view(B, 1, 1, 1)
    cx = K_front[:, 0, 2].view(B, 1, 1, 1)
    cy = K_front[:, 1, 2].view(B, 1, 1, 1)
    u = fx * P_norm[..., 0] + cx                                                # (B, T, H_tok, W_tok)
    v = fy * P_norm[..., 1] + cy

    valid_u = (u >= 0) & (u < rgb_w)
    valid_v = (v >= 0) & (v < rgb_h)
    valid = valid_z & valid_u & valid_v                                          # (B, T, H_tok, W_tok)

    # Convert RGB pixel → latent grid coordinates (latent is RGB / 8)
    # Then to grid_sample's normalized [-1, 1]
    u_latent = u / 8.0                                                           # (B, T, H_tok, W_tok)
    v_latent = v / 8.0
    grid_x = (u_latent / (W_lat - 1)) * 2.0 - 1.0
    grid_y = (v_latent / (H_lat - 1)) * 2.0 - 1.0
    # Clamp to keep grid_sample stable
    grid_x = grid_x.clamp(-1.5, 1.5)
    grid_y = grid_y.clamp(-1.5, 1.5)

    # Bilinear sample z_front at projected pixel.  z_front shape (B, 16, T, H_lat, W_lat).
    # We sample per-frame.  Use grid_sample 2D per-frame.
    # Build sampling grid (B*T, H_tok, W_tok, 2)
    grid = torch.stack([grid_x, grid_y], dim=-1).view(B * T, H_tok, W_tok, 2)
    # For each frame, gather z_front at lookback time t_input.
    # z_front_at_input: (B, T, 16, H_lat, W_lat) — take from t_input_idx
    z_front_per_t = z_front.permute(0, 2, 1, 3, 4)                              # (B, T, 16, H_lat, W_lat)
    z_front_at_input = z_front_per_t[:, t_input_idx]                            # (B, T, 16, H_lat, W_lat)
    z_front_flat = z_front_at_input.reshape(B * T, 16, H_lat, W_lat).to(dtype)
    # grid_sample requires (N, C, H, W) and (N, H_out, W_out, 2)
    sampled = torch.nn.functional.grid_sample(
        z_front_flat, grid.to(z_front_flat.dtype),
        mode="bilinear", padding_mode="zeros", align_corners=True,
    )                                                                           # (B*T, 16, H_tok, W_tok)
    sampled = sampled.view(B, T, 16, H_tok, W_tok)

    # GT rear pixel: z_target_clean is (B, 16, T, H_lat, W_lat).  We need it at the H_tok×W_tok grid.
    # Do the same 2x downsample: average pool 2x2 to match patchify.
    z_target_pool = torch.nn.functional.avg_pool3d(
        z_target_clean.to(dtype), kernel_size=(1, 2, 2), stride=(1, 2, 2),
    )                                                                           # (B, 16, T, H_tok, W_tok)
    z_target_pool = z_target_pool.permute(0, 2, 1, 3, 4)                        # (B, T, 16, H_tok, W_tok)

    # MSE over channels, only on valid tokens
    diff = (sampled - z_target_pool) ** 2                                       # (B, T, 16, H_tok, W_tok)
    diff_per_token = diff.mean(dim=2)                                            # (B, T, H_tok, W_tok)
    valid_f = valid.to(dtype)
    n_valid = valid_f.sum().clamp_min(1.0)
    loss = (diff_per_token * valid_f).sum() / n_valid
    valid_pct = float(valid_f.float().mean().item())
    return loss, valid_pct


@dataclass
class RayTrainingStepP7Output:
    loss: torch.Tensor
    metrics: dict[str, Any]
    sigma: torch.Tensor
    v_pred: torch.Tensor
    v_target: torch.Tensor


def resolve_p7_target_view(device: torch.device, target_views: Sequence[int] = P7_DEFAULT_TARGET_VIEWS) -> int:
    """Sample target view ∈ rear (3, 4, 5) on rank 0, broadcast to all ranks."""
    import torch.distributed as dist
    target_view_t = torch.zeros(1, dtype=torch.long, device=device)
    if not dist.is_available() or not dist.is_initialized() or dist.get_rank() == 0:
        idx = int(torch.randint(low=0, high=len(target_views), size=(1,)))
        target_view_t.fill_(int(target_views[idx]))
    if dist.is_available() and dist.is_initialized():
        dist.broadcast(target_view_t, src=0)
    return int(target_view_t.item())


def training_step_ray_p7(
    batch: dict[str, Any],
    components: RayTrainingComponents,
    scheduler: FlowMatchScheduler,
    device: torch.device | str | None = None,
    target_view: int | None = None,
    front_condition_noise_prob: float = 0.05,
    front_condition_noise_min: float = 0.005,
    front_condition_noise_max: float = 0.03,
    neighbor_condition_noise_prob: float = 0.30,
    neighbor_condition_noise_min: float = 0.02,
    neighbor_condition_noise_max: float = 0.15,
    rear_loss_weight: float = 1.0,
    target_view_choices: Sequence[int] = P7_DEFAULT_TARGET_VIEWS,
    input_view_ids: Sequence[int] = P7_INPUT_VIEW_IDS,
    cycle_weight: float = 0.0,
) -> RayTrainingStepP7Output:
    resolved_device = _resolve_batch_device(batch, device)
    if target_view is None:
        target = resolve_p7_target_view(resolved_device, target_view_choices)
    else:
        target = canonical_p61_target_view(target_view)

    layout = p61_graph_layout(target, device=resolved_device)
    needed_views = sorted({
        target,
        *(int(v) for v in input_view_ids),                             # P7 needs front + cross_l + cross_r
        *[
            int(view_id)
            for view_id, available in zip(
                layout.condition_view_ids.detach().cpu().tolist(),
                layout.condition_available_mask.detach().cpu().tolist(),
            )
            if bool(available) and int(view_id) != FRONT_IDX
        ],
    })
    z_all = _prepare_z_all_for_p3(batch, components, resolved_device, needed_views)
    sigma = sample_sigma_unified(z_all.shape[0], scheduler, resolved_device).to(dtype=z_all.dtype)
    streams = build_p61_streams_from_latents(
        z_all, sigma, target,
        front_condition_noise_prob=front_condition_noise_prob,
        front_condition_noise_min=front_condition_noise_min,
        front_condition_noise_max=front_condition_noise_max,
        neighbor_condition_noise_prob=neighbor_condition_noise_prob,
        neighbor_condition_noise_min=neighbor_condition_noise_min,
        neighbor_condition_noise_max=neighbor_condition_noise_max,
    )

    # P6.5 inheritance: warped sidecar still required.
    if "T_anchor_front" not in batch:
        raise KeyError("P7 training requires batch['T_anchor_front']")
    if "warped_target_latents" not in batch or "warped_target_visibility" not in batch:
        raise KeyError("P7 training requires batch['warped_target_latents'] and batch['warped_target_visibility']")

    K = batch["K"].to(device=resolved_device, dtype=torch.float32)         # (B, 6, 3, 3)
    E_rig = batch["E"].to(device=resolved_device, dtype=torch.float32)     # (B, 6, 4, 4)
    T_anchor_front = batch["T_anchor_front"].to(device=resolved_device, dtype=torch.float32)
    h_tok = z_all.shape[-2] // 2
    w_tok = z_all.shape[-1] // 2
    latent_frames = z_all.shape[3]
    with torch.no_grad():
        backbone_plucker = build_p61_dynamic_plucker_streams(
            K, E_rig, T_anchor_front, streams.layout.backbone_view_ids,
            latent_frames=latent_frames, h_tok=h_tok, w_tok=w_tok, dtype=z_all.dtype,
        )
        condition_plucker = build_p61_dynamic_plucker_streams(
            K, E_rig, T_anchor_front, streams.layout.condition_view_ids,
            latent_frames=latent_frames, h_tok=h_tok, w_tok=w_tok, dtype=z_all.dtype,
        )
        T_anchor_cam = build_p61_anchor_camera_transforms(E_rig, T_anchor_front)
        relative_pose_features = build_p62_time_window_relative_pose_features(
            T_anchor_cam, target, streams.layout.condition_view_ids, dtype=z_all.dtype,
        )
        target_pose_features = build_p62_target_pose_features(T_anchor_cam, target, dtype=z_all.dtype)

    # Slice warped sidecar (P6.5 inheritance)
    warped_all = batch["warped_target_latents"].to(device=resolved_device, dtype=z_all.dtype)
    vis_all = batch["warped_target_visibility"].to(device=resolved_device, dtype=z_all.dtype)
    if warped_all.shape[1] != 5 or vis_all.shape[1] != 5:
        raise ValueError(f"expected sidecar 5 target slots, got {tuple(warped_all.shape)}, {tuple(vis_all.shape)}")
    slot = int(target) - 1
    warped_target_latent = warped_all[:, slot]
    warped_target_visibility = vis_all[:, slot]

    # P7 NEW: extract z_input_views from z_all
    input_view_id_t = torch.tensor(list(input_view_ids), dtype=torch.long, device=resolved_device)
    z_input_views = z_all[:, input_view_id_t]            # (B, M, 16, T, H, W)

    dit = components.low_dit
    if dit is None:
        raise ValueError("P7 requires components.low_dit")

    v_pred = dit(
        streams.z_backbone,
        sigma,
        batch["text_emb"].to(resolved_device),
        batch["text_mask"].to(resolved_device),
        backbone_plucker,
        streams.layout.backbone_view_ids,
        streams.layout.backbone_role_ids,
        T_anchor_front,
        streams.condition_latents,
        condition_plucker,
        streams.layout.condition_view_ids,
        streams.layout.condition_type_ids,
        streams.layout.condition_available_mask,
        relative_pose_features,
        target_pose_features,
        warped_target_latent=warped_target_latent,
        warped_target_visibility=warped_target_visibility,
        z_input_views=z_input_views,
        K_all=K.to(z_all.dtype),
        E_all=E_rig.to(z_all.dtype),
    )

    pred_target = v_pred[:, P61_TARGET_STREAM_INDEX : P61_TARGET_STREAM_INDEX + 1]
    unweighted_loss = ((pred_target - streams.v_target) ** 2).mean()
    target_loss_weight = float(rear_loss_weight)         # P7 trains rear only, weight stays 1.0
    loss = unweighted_loss * target_loss_weight

    # ─── P7 cycle loss: project implicit_point back into front view and compare ───
    # The model's last-layer implicit_point should land at a 3D location whose front-view
    # projection has visual content matching what the rear view should see.  This trains
    # the implicit_point to be physically grounded.  Static-scene assumption (no scene flow yet).
    cycle_loss_val = torch.tensor(0.0, device=resolved_device, dtype=z_all.dtype)
    cycle_valid_pct = 0.0
    if float(cycle_weight) > 0:
        # Get implicit_point from model (DDP-aware)
        dit_inner = dit.module if hasattr(dit, "module") else dit
        last_implicit_point = getattr(dit_inner, "last_implicit_point", None)
        if last_implicit_point is not None:
            # Need z_target_clean = z_all[target_view]
            z_target_clean = z_all[:, int(target)]                            # (B, 16, T, H, W)
            cycle_loss_val, cycle_valid_pct = _compute_cycle_loss(
                implicit_point=last_implicit_point,                            # (B, L_q=T*Htok*Wtok, 3)
                z_target_clean=z_target_clean,
                z_front=z_all[:, 0],                                            # (B, 16, T, H, W)
                K_front=K[:, 0],                                                # (B, 3, 3)
                T_anchor_front_per_t=T_anchor_front,                            # (B, T, 4, 4)
                target_view=int(target),
            )
            loss = loss + cycle_weight * cycle_loss_val

    front_translation_norm = T_anchor_front[:, :latent_frames, :3, 3].norm(dim=-1)
    metrics: dict[str, Any] = {
        "loss": loss.detach(),
        "unweighted_loss": unweighted_loss.detach(),
        "target_loss_weight": target_loss_weight,
        "stage": "stage2_p7",
        "training_method": "p7_ita_plucker_ray_memory_rear_only",
        "target_view": int(target),
        "condition_view_ids": [int(v) for v in streams.layout.condition_view_ids.detach().cpu().tolist()],
        "condition_available_mask": [int(v) for v in streams.layout.condition_available_mask.detach().cpu().tolist()],
        "backbone_view_ids": [int(v) for v in streams.layout.backbone_view_ids.detach().cpu().tolist()],
        "input_view_ids": [int(v) for v in input_view_ids],
        "sigma_mean": sigma.detach().float().mean(),
        "sigma_min": sigma.detach().float().min(),
        "sigma_max": sigma.detach().float().max(),
        "front_condition_noise_sigma_mean": streams.front_condition_noise_sigma.detach().float().mean(),
        "front_condition_noise_sigma_max": streams.front_condition_noise_sigma.detach().float().max(),
        "neighbor_condition_noise_sigma_mean": streams.neighbor_condition_noise_sigma.detach().float().mean(),
        "neighbor_condition_noise_sigma_max": streams.neighbor_condition_noise_sigma.detach().float().max(),
        "front_translation_norm_mean": front_translation_norm.mean().detach(),
        "front_translation_norm_max": front_translation_norm.max().detach(),
        "front_rotation_angle_max": se3_log_rotation_angle(T_anchor_front[:, :latent_frames]).abs().max().detach(),
        "warp_visibility_mean": warped_target_visibility.float().mean().detach(),
        "p7_ita_active": 1,
        "cycle_loss": float(cycle_loss_val.detach().cpu().item()) if isinstance(cycle_loss_val, torch.Tensor) else float(cycle_loss_val),
        "cycle_valid_pct": float(cycle_valid_pct),
        "cycle_weight": float(cycle_weight),
    }
    # P7-specific: log σ values + ITA contribution norm
    if isinstance(dit, RayWanDiTP7VACE):
        metrics["graph_memory_silenced"] = int(dit.graph_memory_is_silenced())
        metrics["sigma_recip_layer0"] = float(dit.ita_layers[0].log_sigma_recip.exp().detach().cpu().item())
        metrics["sigma_time_layer0"] = float(dit.ita_layers[0].log_sigma_time.exp().detach().cpu().item())
        metrics["sigma_implicit_layer0"] = float(dit.ita_layers[0].log_sigma_implicit.exp().detach().cpu().item())
        # ITA out_proj weight norm — should grow > 0 as model uses ITA
        ita_outproj_norm = sum(
            float(layer.out_proj.weight.detach().abs().mean().cpu().item())
            for layer in dit.ita_layers
        ) / len(dit.ita_layers)
        metrics["ita_out_proj_weight_mean_abs"] = ita_outproj_norm

    metrics[f"flow_view_{target}"] = unweighted_loss.detach()
    metrics[f"weighted_flow_view_{target}"] = loss.detach()
    return RayTrainingStepP7Output(loss=loss, metrics=metrics, sigma=sigma.detach(), v_pred=v_pred, v_target=streams.v_target)
