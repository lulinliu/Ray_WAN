"""P7 model class — RayWanDiTP7VACE.

Inherits RayWanDiTP65VACE entirely.  Adds:
  - PluckerRayMemoryEncoder        (NEW)
  - 6 ITA layers                   (NEW, one per cross_view_block)
  - Silenced graph_memory          (gate.bias = -10, frozen)

Override forward() to inject ITA delta into target stream at each cross_view_block.
P6.5 v1's depth-warp condition (vace_context with warped_target_latent reactive +
visibility mask) is preserved and continues to operate.

Hard rules:
  - Never modifies P3-P6.5 source files (purely additive)
  - graph_memory is silenced not deleted (preserves shared_modules ckpt format)
  - All σ in ITA are log-space learnable (initial values from Phase 0.5 analysis)
  - Forward raises if z_input_views or target view rays missing
"""
from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from ray_wan.models.plucker_cross_attention import ITALayer, compute_target_view_rays
from ray_wan.models.plucker_geometry import build_anchor_camera_transforms
from ray_wan.models.plucker_ray_memory import PluckerRayMemoryEncoder
from ray_wan.models.ray_wan_dit_p5_vace import P5_VACE_CONTEXT_CHANNELS
from ray_wan.models.ray_wan_dit_p61_vace import P61_BACKBONE_STREAMS, P61_TARGET_STREAM_INDEX
from ray_wan.models.ray_wan_dit_p65_vace import RayWanDiTP65VACE


# Force-silence value for graph_memory gate's pre-sigmoid bias.  sigmoid(-10) ≈ 4.5e-5.
GRAPH_MEMORY_SILENCE_BIAS = -10.0

# Default input view IDs for PRM (front + cross_l + cross_r)
P7_DEFAULT_INPUT_VIEW_IDS = (0, 1, 2)


class RayWanDiTP7VACE(RayWanDiTP65VACE):
    """P7 = P6.5 v1 + (PRM + ITA + silenced graph_memory).

    P6.5 v1's depth-warp condition pathway via VACE branch is preserved.
    The 6 graph_memory modules from P6.3 are silenced (gate=-10, no grad).
    A new PRM Encoder builds a 12,870-token Plücker ray memory bank from
    3 input views (front + cross_l + cross_r).
    6 new ITA layers inject cross-view geometric information into the
    target stream at the same cross_view_block depths as graph_memory.
    """

    def __init__(
        self,
        expert: nn.Module,
        dim: int | None = None,
        dim_attn: int = 2048,
        heads: int = 16,
        cross_view_blocks: Sequence[int] = (5, 11, 17, 23, 29, 35),
        sync_temporal_window: int = 2,
        condition_encoder_layers: int = 2,
        semantic_queries: int = 64,
        enable_motion_embedding: bool = True,
        graph_gate_init_bias: float = -1.4,
        geo_head_dim: int = 16,
        geo_projection_temperature: float = 4.0,
        # P7-specific:
        ita_num_heads: int = 12,
        ita_sigma_recip_init: float = 0.5,
        ita_sigma_time_init: float = 2.0,
        ita_sigma_implicit_init: float = 0.5,
        ita_top_k: int = 8,
        prm_spatial_pool: int = 4,
        prm_in_dim: int = 16,
        input_view_ids: Sequence[int] = P7_DEFAULT_INPUT_VIEW_IDS,
    ) -> None:
        super().__init__(
            expert=expert,
            dim=dim,
            dim_attn=dim_attn,
            heads=heads,
            cross_view_blocks=cross_view_blocks,
            sync_temporal_window=sync_temporal_window,
            condition_encoder_layers=condition_encoder_layers,
            semantic_queries=semantic_queries,
            enable_motion_embedding=enable_motion_embedding,
            graph_gate_init_bias=graph_gate_init_bias,
            geo_head_dim=geo_head_dim,
            geo_projection_temperature=geo_projection_temperature,
        )
        self.input_view_ids = tuple(int(v) for v in input_view_ids)
        if len(self.input_view_ids) < 1:
            raise ValueError("Need at least 1 input view")

        # PRM encoder builds the memory bank from input view latents.
        self.prm_encoder = PluckerRayMemoryEncoder(
            in_dim=prm_in_dim,
            out_dim=self.dim,
            spatial_pool=prm_spatial_pool,
        )

        # 6 ITA layers, one per cross_view_block depth.
        self.ita_layers = nn.ModuleList([
            ITALayer(
                dim=self.dim,
                num_heads=ita_num_heads,
                sigma_recip_init=ita_sigma_recip_init,
                sigma_time_init=ita_sigma_time_init,
                sigma_implicit_init=ita_sigma_implicit_init,
                top_k_for_implicit_point=ita_top_k,
            )
            for _ in cross_view_blocks
        ])

        # Silence inherited graph_memory: set the final-layer bias of the sigmoid gate
        # MLP to -10 (sigmoid(-10) ≈ 4.5e-5) and freeze the entire gate module.
        # graph_memory module remains in shared_modules (ckpt-format compatibility).
        for gm in self.graph_memory:
            with torch.no_grad():
                # gate is nn.Sequential(Linear, SiLU, Linear); silence by clamping last Linear bias
                gm.gate.net[-1].bias.data.fill_(GRAPH_MEMORY_SILENCE_BIAS)
                gm.gate.net[-1].weight.data.zero_()    # output independent of sigma
            for p in gm.gate.parameters():
                p.requires_grad_(False)

    # ────────────────────────────────────────────────────────────────────
    #  Forward: copy P6.2 forward structure but inject ITA at cross_view_blocks.
    # ────────────────────────────────────────────────────────────────────

    def forward(
        self,
        z_backbone: torch.Tensor,
        sigma: torch.Tensor,
        text_emb: torch.Tensor,
        text_mask: torch.Tensor,
        backbone_plucker: torch.Tensor,
        backbone_view_ids: torch.Tensor,
        backbone_role_ids: torch.Tensor,
        T_anchor_front: torch.Tensor,
        condition_latents: torch.Tensor,
        condition_plucker: torch.Tensor,
        condition_view_ids: torch.Tensor,
        condition_type_ids: torch.Tensor,
        condition_available_mask: torch.Tensor,
        relative_pose_features: torch.Tensor,
        target_pose_features: torch.Tensor,
        warped_target_latent: torch.Tensor,
        warped_target_visibility: torch.Tensor,
        # P7-specific kwargs:
        z_input_views: torch.Tensor,        # (B, M, 16, T, H_lat, W_lat)
        K_all: torch.Tensor,                # (B, 6, 3, 3)  intrinsics for all 6 cameras
        E_all: torch.Tensor,                # (B, 6, 4, 4)  cam-to-rig
    ) -> torch.Tensor:
        """P7 forward.  Same as P6.5 v1 forward but:
          - vace_context built from P6.5 (warp-as-reactive, retained)
          - PRM memory built once from input view latents
          - At each cross_view_block, ITA delta added in addition to graph_memory delta.
        """
        del text_mask
        if z_backbone.ndim != 6 or z_backbone.shape[1] != P61_BACKBONE_STREAMS or z_backbone.shape[2] != 16:
            raise ValueError(f"expected z_backbone shape (B,2,16,T,H,W), got {tuple(z_backbone.shape)}")
        if warped_target_latent is None or warped_target_visibility is None:
            raise ValueError(
                "P7 inherits P6.5: warped_target_latent and warped_target_visibility are required"
            )
        if z_input_views is None:
            raise ValueError("P7 forward requires z_input_views (B, M, 16, T, H, W)")
        if K_all is None or E_all is None:
            raise ValueError("P7 forward requires K_all (B, 6, 3, 3) and E_all (B, 6, 4, 4)")
        batch = z_backbone.shape[0]
        if backbone_view_ids.shape != (P61_BACKBONE_STREAMS,):
            raise ValueError(f"expected backbone_view_ids shape (2,), got {tuple(backbone_view_ids.shape)}")

        # ─────── Build vace_context via P6.5 v1 mechanism (warp-as-reactive) ───────
        vace_context = self.build_vace_context_p65(z_backbone, warped_target_latent, warped_target_visibility)
        if vace_context.ndim != 6 or vace_context.shape[1] != P61_BACKBONE_STREAMS or vace_context.shape[2] != P5_VACE_CONTEXT_CHANNELS:
            raise ValueError(f"expected vace_context shape (B,2,96,T,H,W), got {tuple(vace_context.shape)}")

        # ─────── P7: Build PRM memory M from input views ───────
        # Compute T_anchor_cam (B, V=6, T, 4, 4) for ALL 6 cameras
        T_anchor_cam_all = build_anchor_camera_transforms(
            E_all.to(torch.float32),
            T_anchor_front.to(torch.float32),
        ).to(z_backbone.dtype)                               # (B, 6, T, 4, 4)

        # Slice for input views
        input_view_id_t = torch.tensor(self.input_view_ids, dtype=torch.long, device=z_backbone.device)
        K_inputs = K_all[:, input_view_id_t]                  # (B, M, 3, 3)
        T_anchor_input = T_anchor_cam_all[:, input_view_id_t] # (B, M, T, 4, 4)

        # E for input views (cam-to-rig).  PRM encoder doesn't use it directly (T_anchor_input
        # already includes it), but we pass for API parity.
        E_inputs = E_all[:, input_view_id_t]                  # (B, M, 4, 4)
        prm_memory = self.prm_encoder(
            z_input_views.to(z_backbone.device, z_backbone.dtype),
            K_inputs.to(z_backbone.device, z_backbone.dtype),
            E_inputs.to(z_backbone.device, z_backbone.dtype),
            T_anchor_input.to(z_backbone.device, z_backbone.dtype),
        )

        # ─────── P7: Build target view per-token rays ───────
        target_view_id = int(backbone_view_ids[P61_TARGET_STREAM_INDEX].item())
        K_target = K_all[:, target_view_id]                                  # (B, 3, 3)
        T_anchor_target = T_anchor_cam_all[:, target_view_id]                # (B, T, 4, 4)
        # Target token grid: 30 × 52 (after Wan VAE patch_embed 1×2×2 stride from 60×104)
        H_tok, W_tok = z_backbone.shape[-2] // 2, z_backbone.shape[-1] // 2
        target_origin, target_dir, target_time = compute_target_view_rays(
            K_target.to(torch.float32),
            T_anchor_target.to(torch.float32),
            h_lat=H_tok, w_lat=W_tok,
        )
        target_origin = target_origin.to(z_backbone.dtype)
        target_dir = target_dir.to(z_backbone.dtype)

        # ─────── Standard P6.5 v1 forward setup (mirrors P6.2 forward) ───────
        dense_memory, semantic_memory = self._condition_bank_memory(
            condition_latents,
            condition_plucker,
            condition_view_ids,
            condition_type_ids,
            condition_available_mask,
            T_anchor_front,
        )
        hidden, grid_sizes, seq_lens = self._patchify_base(z_backbone)
        cond_emb = self._backbone_embedding(
            backbone_plucker.to(hidden.device, hidden.dtype),
            backbone_view_ids.to(hidden.device),
            backbone_role_ids.to(hidden.device),
            T_anchor_front.to(hidden.device),
            batch,
        )
        hidden = hidden + cond_emb
        vace_hidden = self._patchify_vace_context(vace_context.to(hidden.device, hidden.dtype)) + cond_emb
        hidden = self._ensure_reentrant_checkpoint_input(hidden)
        seq_len = hidden.shape[1]
        e, e0 = self._prepare_time(sigma.to(hidden.device, hidden.dtype), batch, hidden.device)
        pose_mod = self._target_pose_modulation(
            target_pose_features,
            backbone_view_ids,
            batch,
            hidden.device,
            e0.dtype,
        )
        e0_view = e0.view(batch, P61_BACKBONE_STREAMS, 6, self.dim)
        e0_view[:, P61_TARGET_STREAM_INDEX] = e0_view[:, P61_TARGET_STREAM_INDEX] + pose_mod
        e0 = e0_view.reshape(batch * P61_BACKBONE_STREAMS, 6, self.dim)
        context = self._prepare_context(text_emb.to(hidden.device, hidden.dtype), batch)
        freqs = self.expert.freqs.to(hidden.device) if hasattr(self.expert, "freqs") else None
        autocast_enabled = hidden.device.type == "cuda"
        base_kwargs = {
            "e": e0,
            "seq_lens": seq_lens,
            "grid_sizes": grid_sizes,
            "freqs": freqs,
            "context": context,
            "context_lens": None,
        }
        with torch.amp.autocast(hidden.device.type, dtype=torch.bfloat16, enabled=autocast_enabled):
            hints = self._forward_vace_hints(vace_hidden, hidden, seq_len, base_kwargs)

        target_tokens_per_stream = hidden.shape[1]
        frames = backbone_plucker.shape[2]
        tokens_per_frame = target_tokens_per_stream // frames
        target_plucker = backbone_plucker[:, P61_TARGET_STREAM_INDEX]

        # ─────── P7: prepare target rays for ITA  (B, L_q=T*H_tok*W_tok, …) ───────
        # target_origin already has shape (B, T*H_tok*W_tok, 3); target_time too.
        # These match target_tokens_per_stream.

        # ─────── P7: store implicit_point across layers ───────
        prev_implicit_point: torch.Tensor | None = None

        # ─────── Main DiT loop with graph_memory + ITA injection at cross_view_blocks ───────
        cva_idx = 0
        for block_idx, block in enumerate(self.expert.blocks):
            kwargs = dict(base_kwargs)
            kwargs["hints"] = hints
            kwargs["context_scale"] = 1.0
            with torch.amp.autocast(hidden.device.type, dtype=torch.bfloat16, enabled=autocast_enabled):
                if self.gradient_checkpointing and self.training:
                    hidden = checkpoint(lambda x, b=block, kw=kwargs: b(x, **kw), hidden, use_reentrant=self.use_reentrant)
                else:
                    hidden = block(hidden, **kwargs)
            if block_idx in self.cross_view_blocks:
                target_hidden_view = hidden.view(
                    batch, P61_BACKBONE_STREAMS, target_tokens_per_stream, self.dim
                )[:, P61_TARGET_STREAM_INDEX]                                # (B, L_q, dim)
                target_frames = target_hidden_view.reshape(batch, frames, tokens_per_frame, self.dim)

                # ── graph_memory call (silenced via gate=-10, delta_gm ≈ 0) ──
                with torch.amp.autocast(hidden.device.type, dtype=torch.bfloat16, enabled=autocast_enabled):
                    delta_gm = self.graph_memory[cva_idx](
                        target_frames,
                        dense_memory.to(hidden.device, hidden.dtype),
                        semantic_memory.to(hidden.device, hidden.dtype),
                        target_plucker.to(hidden.device, hidden.dtype),
                        condition_plucker.to(hidden.device, hidden.dtype),
                        relative_pose_features.to(hidden.device, hidden.dtype),
                        condition_available_mask.to(hidden.device),
                        sigma.to(hidden.device),
                    )
                # delta_gm: (B, frames * tokens_per_frame, dim) ≈ 0

                # ── ITA layer (P7 NEW): cross-attend to PRM memory ──
                with torch.amp.autocast(hidden.device.type, dtype=torch.bfloat16, enabled=autocast_enabled):
                    # Detach prev_implicit_point so gradients from THIS layer's output don't
                    # flow back into earlier layers' implicit points (avoids gradient loop).
                    prev_ip_in = prev_implicit_point.detach() if prev_implicit_point is not None else None
                    if self.gradient_checkpointing and self.training:
                        prev_ip_arg = prev_ip_in if prev_ip_in is not None else \
                            torch.zeros(1, 1, 3, device=hidden.device, dtype=hidden.dtype)
                        prev_ip_used = prev_ip_in is not None
                        ita_module = self.ita_layers[cva_idx]
                        prm_mem_dev = prm_memory.to(device=hidden.device, dtype=hidden.dtype)

                        def _ita_wrapper(th, oo, dd, tt, pip, used=prev_ip_used,
                                          mod=ita_module, mem=prm_mem_dev):
                            return mod(
                                th, oo, dd, tt, mem,
                                prev_implicit_point=(pip if used else None),
                            )
                        delta_ita, prev_implicit_point = checkpoint(
                            _ita_wrapper,
                            target_hidden_view,
                            target_origin.to(hidden.device, hidden.dtype),
                            target_dir.to(hidden.device, hidden.dtype),
                            target_time.to(hidden.device),
                            prev_ip_arg,
                            use_reentrant=self.use_reentrant,
                        )
                    else:
                        delta_ita, prev_implicit_point = self.ita_layers[cva_idx](
                            target_hidden_view,
                            target_origin.to(hidden.device, hidden.dtype),
                            target_dir.to(hidden.device, hidden.dtype),
                            target_time.to(hidden.device),
                            prm_memory.to(device=hidden.device, dtype=hidden.dtype),
                            prev_implicit_point=prev_ip_in,
                        )
                # delta_ita: (B, L_q, dim)

                # ── Combine deltas + write back to target stream ──
                hidden_view = hidden.view(batch, P61_BACKBONE_STREAMS, target_tokens_per_stream, self.dim)
                front_stream = hidden_view[:, 0]
                target_stream = hidden_view[:, P61_TARGET_STREAM_INDEX] + delta_gm + delta_ita
                hidden = torch.stack([front_stream, target_stream], dim=1).reshape(
                    batch * P61_BACKBONE_STREAMS,
                    target_tokens_per_stream,
                    self.dim,
                )
                cva_idx += 1

        # ─────── Head + unpatchify (P6.2 standard) ───────
        with torch.amp.autocast(hidden.device.type, dtype=torch.bfloat16, enabled=autocast_enabled):
            hidden = self.expert.head(hidden, e)
        outputs = self.expert.unpatchify(hidden, grid_sizes)
        v_pred = torch.stack(outputs, dim=0).reshape(batch, P61_BACKBONE_STREAMS, *outputs[0].shape)

        # P7: cache the last layer's implicit 3D point estimate for cycle-loss usage
        # (B, L_q=T*H_tok*W_tok, 3).  Detached in ITA layer already.
        # Stored as attribute so trainer can access; DDP-aware code grabs from .module.
        self.last_implicit_point = prev_implicit_point
        return v_pred

    # ────────────────────────────────────────────────────────────────────
    #  Convenience: get/set silence flag for graph_memory (so we can verify
    #  silencing during tests).
    # ────────────────────────────────────────────────────────────────────
    def graph_memory_is_silenced(self) -> bool:
        """Return True if all graph_memory gates are forced near-zero output (sigmoid≈0)."""
        for gm in self.graph_memory:
            last_bias = gm.gate.net[-1].bias.detach().cpu()
            if float(last_bias.mean().item()) > GRAPH_MEMORY_SILENCE_BIAS + 0.5:
                return False
            for p in gm.gate.parameters():
                if p.requires_grad:
                    return False
        return True
