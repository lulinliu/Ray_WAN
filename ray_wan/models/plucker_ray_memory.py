"""P7 Plücker Ray Memory (PRM) encoder.

Builds a memory bank of ray-anchored tokens from M input views' latents.

Architecture (Phase 1, no scene flow):
  z_input_views (B, M, 16, T, H_lat, W_lat)
        │
        ▼ 4×4 spatial pool: (60, 104) → (15, 26)
  z_pool (B, M, 16, T, H_pool, W_pool)
        │
        ▼ Linear(16 → dim, zero-init)
  feat (B, N_memory, dim)        N_memory = M × T × H_pool × W_pool
        +
  Plücker rays (origin, direction, moment) from K, E, T_anchor
        +
  time index (which frame each token came from)
        │
        ▼
  Memory dataclass

For Phase 1 default: M=3 (front + cross_l + cross_r), T=11, H_pool×W_pool=15×26
  → N_memory = 3 × 11 × 15 × 26 = 12,870
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from ray_wan.models.plucker_geometry import (
    LATENT_RESOLUTION,
    build_anchor_camera_transforms,
    compute_plucker_grid,
)


@dataclass
class PluckerMemory:
    """A bundle of ray-anchored tokens.

    All tensors share batch dim B and token dim N.
      origin    : (B, N, 3)   camera origin in anchor frame
      direction : (B, N, 3)   unit ray direction in anchor frame
      moment    : (B, N, 3)   m = origin × direction
      time      : (B, N)      int   which frame this token came from
      feat      : (B, N, D)   visual feature (from VAE latent → dim)
      scene_flow: (B, N, 3)   per-token 3D motion vector (m / latent_frame).  Zero if disabled.
    """
    origin: torch.Tensor
    direction: torch.Tensor
    moment: torch.Tensor
    time: torch.Tensor
    feat: torch.Tensor
    scene_flow: torch.Tensor                                                # (B, N, 3)

    def to(self, device=None, dtype=None) -> "PluckerMemory":
        return PluckerMemory(
            origin=self.origin.to(device=device, dtype=dtype) if dtype else self.origin.to(device=device),
            direction=self.direction.to(device=device, dtype=dtype) if dtype else self.direction.to(device=device),
            moment=self.moment.to(device=device, dtype=dtype) if dtype else self.moment.to(device=device),
            time=self.time.to(device=device),
            feat=self.feat.to(device=device, dtype=dtype) if dtype else self.feat.to(device=device),
            scene_flow=self.scene_flow.to(device=device, dtype=dtype) if dtype else self.scene_flow.to(device=device),
        )


class PluckerRayMemoryEncoder(nn.Module):
    """Build PluckerMemory from input view latents + camera params.

    Args:
      in_dim:        VAE latent channels (typ. 16)
      out_dim:       memory feature dim (typ. 1536)
      spatial_pool:  spatial pooling factor (typ. 4 → 15×26 from 60×104)
      latent_h, latent_w: input latent resolution
    """
    def __init__(
        self,
        in_dim: int = 16,
        out_dim: int = 1536,
        spatial_pool: int = 4,
        latent_h: int = LATENT_RESOLUTION[0],
        latent_w: int = LATENT_RESOLUTION[1],
        enable_scene_flow: bool = True,
        scene_flow_hidden: int = 64,
    ):
        super().__init__()
        if latent_h % spatial_pool != 0 or latent_w % spatial_pool != 0:
            raise ValueError(
                f"latent ({latent_h}, {latent_w}) not divisible by spatial_pool {spatial_pool}"
            )
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.spatial_pool = int(spatial_pool)
        self.latent_h = int(latent_h)
        self.latent_w = int(latent_w)
        self.h_pool = latent_h // spatial_pool
        self.w_pool = latent_w // spatial_pool
        self.enable_scene_flow = bool(enable_scene_flow)

        # Feature projection (zero-init: train-time-zero contribution from PRM features)
        self.feat_proj = nn.Linear(in_dim, out_dim)
        nn.init.zeros_(self.feat_proj.weight)
        nn.init.zeros_(self.feat_proj.bias)

        # Scene-flow head: predicts a 3D motion vector per memory token (m / latent_frame).
        # Input = (feat (in_dim ch) + 1-hot frame index encoding).  Output = 3D vector.
        # Zero-init so initial output is 0 (static scene assumption at start of training).
        if self.enable_scene_flow:
            self.scene_flow_head = nn.Sequential(
                nn.Linear(in_dim + 1, scene_flow_hidden),
                nn.SiLU(),
                nn.Linear(scene_flow_hidden, 3),
            )
            nn.init.zeros_(self.scene_flow_head[-1].weight)
            nn.init.zeros_(self.scene_flow_head[-1].bias)
        else:
            self.scene_flow_head = None

    def forward(
        self,
        z_input_views: torch.Tensor,        # (B, M, 16, T, H_lat, W_lat)
        K: torch.Tensor,                    # (B, M, 3, 3)
        E_rig_input: torch.Tensor,          # (B, M, 4, 4)  cam-to-rig for each input view
        T_anchor_input: torch.Tensor,       # (B, M, T, 4, 4) — per-input-view per-frame world pose
    ) -> PluckerMemory:
        if z_input_views.ndim != 6:
            raise ValueError(
                f"z_input_views expected (B, M, 16, T, H, W), got {tuple(z_input_views.shape)}"
            )
        B, M, C_in, T, H, W = z_input_views.shape
        if C_in != self.in_dim:
            raise ValueError(f"channel dim {C_in} != in_dim {self.in_dim}")
        if H != self.latent_h or W != self.latent_w:
            raise ValueError(f"latent ({H}, {W}) != ({self.latent_h}, {self.latent_w})")

        # 1. Spatial pool: (B, M, C, T, H, W) → (B, M, C, T, H_pool, W_pool)
        # avg_pool3d treats first 3 spatial dims; reshape to use 2D pool per (b, m, c, t)
        z_flat = z_input_views.reshape(B * M * C_in * T, 1, H, W)
        z_pool = F.avg_pool2d(z_flat, kernel_size=self.spatial_pool, stride=self.spatial_pool)
        z_pool = z_pool.reshape(B, M, C_in, T, self.h_pool, self.w_pool)

        # 2. Compute Plücker rays at pool resolution.
        # Need T_anchor_cam (B, M, T, 4, 4).  T_anchor_input is already that shape.
        if T_anchor_input.shape != (B, M, T, 4, 4):
            raise ValueError(
                f"T_anchor_input expected ({B},{M},{T},4,4), got {tuple(T_anchor_input.shape)}"
            )
        origin, direction, moment = compute_plucker_grid(
            K, T_anchor_input, h_lat=self.h_pool, w_lat=self.w_pool,
        )
        # origin/direction/moment shape: (B, M, T, h_pool, w_pool, 3)

        # 3. Reshape rays to (B, N, 3) where N = M * T * h_pool * w_pool
        N = M * T * self.h_pool * self.w_pool
        origin_flat = origin.reshape(B, N, 3)
        direction_flat = direction.reshape(B, N, 3)
        moment_flat = moment.reshape(B, N, 3)

        # 4. Time index per token (B, N)
        time_grid = torch.arange(T, device=z_input_views.device).view(1, 1, T, 1, 1)
        time_grid = time_grid.expand(B, M, T, self.h_pool, self.w_pool).reshape(B, N).to(torch.long)

        # 5. Feature projection: (B, M, C, T, H_pool, W_pool) → (B, N, dim)
        # Reorder to (B, M, T, H_pool, W_pool, C) for projection
        z_pool_ord = z_pool.permute(0, 1, 3, 4, 5, 2).contiguous()  # (B, M, T, H_pool, W_pool, C)
        z_flat_n = z_pool_ord.reshape(B, N, C_in)
        feat = self.feat_proj(z_flat_n.to(self.feat_proj.weight.dtype))

        # 6. Scene flow per token (zero-init head, so initial = 0 for static scene)
        if self.enable_scene_flow and self.scene_flow_head is not None:
            # Input: feat_raw (B, N, in_dim) concat with normalized time index (B, N, 1)
            time_norm = (time_grid.float() / max(T - 1, 1)).unsqueeze(-1).to(self.scene_flow_head[0].weight.dtype)
            sf_input = torch.cat(
                [z_flat_n.to(self.scene_flow_head[0].weight.dtype), time_norm],
                dim=-1,
            )                                                                       # (B, N, in_dim+1)
            scene_flow = self.scene_flow_head(sf_input)                              # (B, N, 3)
        else:
            scene_flow = torch.zeros(B, N, 3, device=z_input_views.device,
                                      dtype=z_input_views.dtype)

        return PluckerMemory(
            origin=origin_flat.to(z_input_views.dtype),
            direction=direction_flat.to(z_input_views.dtype),
            moment=moment_flat.to(z_input_views.dtype),
            time=time_grid,
            feat=feat,
            scene_flow=scene_flow.to(z_input_views.dtype),
        )

    @property
    def num_memory_tokens_per_view(self) -> int:
        return self.h_pool * self.w_pool

    def num_memory_tokens(self, num_input_views: int, num_frames: int) -> int:
        return num_input_views * num_frames * self.h_pool * self.w_pool
