"""P7 Plücker geometry utilities.

Closed-form math for Implicit Triangulation via Attention (ITA).
All formulas validated by P7 Phase 0 sanity check (see
ray_wan/scripts/p7_phase0_geometry_sanity.py).

Conventions match ray_wan.models.plucker:
  - K (B, V, 3, 3) intrinsics at RGB resolution (480 × 832)
  - E (B, V, 4, 4) cam-to-rig
  - T_anchor_front (B, T, 4, 4) front-cam-to-anchor
  - Plücker ray (d, m) ∈ R^6 in anchor frame, d unit vector
"""
from __future__ import annotations

import torch


# Latent grid corresponds to RGB / 8.  Token center in RGB = (col + 0.5) * 8, etc.
RGB_RESOLUTION = (480, 832)
LATENT_RESOLUTION = (60, 104)
TOKEN_DOWNSAMPLE = 8


def normalize(v: torch.Tensor, dim: int = -1, eps: float = 1e-12) -> torch.Tensor:
    return v / (v.norm(dim=dim, keepdim=True) + eps)


def plucker_moment(origin: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
    """m = origin × direction.  Inputs broadcastable, last dim = 3."""
    return torch.cross(origin, direction, dim=-1)


def plucker_reciprocal_product(
    d1: torch.Tensor, m1: torch.Tensor,
    d2: torch.Tensor, m2: torch.Tensor,
) -> torch.Tensor:
    """Plücker side operator Ω = d1·m2 + d2·m1.
    Ω = 0 ⇔ rays L1 = (o1, d1) and L2 = (o2, d2) intersect (or are parallel).
    For non-intersecting rays, |Ω| / sin(θ) = perpendicular distance between them.
    """
    return (d1 * m2).sum(-1) + (d2 * m1).sum(-1)


def closest_approach(
    o1: torch.Tensor, d1: torch.Tensor,
    o2: torch.Tensor, d2: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """For rays L1 = (o1, d1), L2 = (o2, d2), compute midpoint of closest-approach segment.

    Returns (midpoint, t1, t2, denom_sin2).
      midpoint  : (..., 3)
      t1, t2    : (...,)  parameter values on each ray; closest points are o + t·d
      denom_sin2: (...,)  = sin²(θ) when d1, d2 are unit vectors; near-zero means rays parallel
    """
    w = o1 - o2
    a = (d1 * d1).sum(-1, keepdim=True)
    b = (d1 * d2).sum(-1, keepdim=True)
    c = (d2 * d2).sum(-1, keepdim=True)
    e1 = (d1 * w).sum(-1, keepdim=True)
    e2 = (d2 * w).sum(-1, keepdim=True)
    denom = a * c - b * b
    denom_safe = denom.clamp_min(1e-9)
    t1 = (b * e2 - c * e1) / denom_safe
    t2 = (a * e2 - b * e1) / denom_safe
    P1 = o1 + t1 * d1
    P2 = o2 + t2 * d2
    return (P1 + P2) * 0.5, t1.squeeze(-1), t2.squeeze(-1), denom.squeeze(-1)


def closest_approach_distance(
    omega: torch.Tensor, d1: torch.Tensor, d2: torch.Tensor,
    eps: float = 1e-3,
) -> torch.Tensor:
    """|Ω| / sin(θ).  Sign-invariant 3D distance between two skew rays.
    eps prevents division blow-up for near-parallel rays.
    """
    cos_dd = (d1 * d2).sum(-1)
    sin_theta = (1 - cos_dd ** 2).clamp_min(eps).sqrt()
    return omega.abs() / sin_theta


def point_to_ray_distance(
    point: torch.Tensor, ray_origin: torch.Tensor, ray_dir: torch.Tensor,
) -> torch.Tensor:
    """Perpendicular distance from a 3D point to a ray (line).
    Inputs broadcastable, last dim = 3.  ray_dir should be unit.
    """
    v = point - ray_origin
    v_dot_d = (v * ray_dir).sum(-1, keepdim=True)
    v_perp = v - v_dot_d * ray_dir
    return v_perp.norm(dim=-1)


def validity_mask(
    t1: torch.Tensor, t2: torch.Tensor, denom_sin2: torch.Tensor,
    eps_sin2: float = 1e-3, t_max: float = 200.0,
) -> torch.Tensor:
    """True where the closest-approach midpoint is geometrically meaningful:
       - rays not parallel (denom > eps)
       - midpoint in front of both cameras (t1 > 0 and t2 > 0)
       - midpoint not absurdly far (|t| < t_max ≈ 200 m for driving)
    """
    not_parallel = denom_sin2 > eps_sin2
    in_front = (t1 > 0) & (t2 > 0)
    not_too_far = (t1.abs() < t_max) & (t2.abs() < t_max)
    return not_parallel & in_front & not_too_far


def build_anchor_camera_transforms(E_rig: torch.Tensor, T_anchor_front: torch.Tensor) -> torch.Tensor:
    """Compute T_anchor_cam (B, V, T, 4, 4) — each camera's pose in anchor frame at each time.

    Convention (matches ray_wan.training.forward_ray_p61.build_p61_anchor_camera_transforms):
      E_rig (B, V, 4, 4) cam-to-rig
      T_anchor_front (B, T, 4, 4) front-cam-to-anchor (per frame)
      Output (B, V, T, 4, 4)
    """
    if E_rig.ndim != 4 or E_rig.shape[-2:] != (4, 4):
        raise ValueError(f"E_rig expected (B, V, 4, 4), got {tuple(E_rig.shape)}")
    if T_anchor_front.ndim != 4 or T_anchor_front.shape[-2:] != (4, 4):
        raise ValueError(f"T_anchor_front expected (B, T, 4, 4), got {tuple(T_anchor_front.shape)}")
    if E_rig.shape[0] != T_anchor_front.shape[0]:
        raise ValueError(f"batch mismatch: {E_rig.shape[0]} vs {T_anchor_front.shape[0]}")
    B, V = E_rig.shape[0], E_rig.shape[1]
    T = T_anchor_front.shape[1]
    # E_front (B, 1, 4, 4) cam-to-rig, front
    E_front = E_rig[:, 0:1].to(torch.float64)
    E_front_inv = torch.linalg.inv(E_front)
    # front-cam → cam-v: (B, V, 4, 4)
    front_to_v = (E_front_inv @ E_rig.to(torch.float64))
    # T_anchor_front (B, T, 4, 4) → (B, 1, T, 4, 4) for broadcasting
    T_af = T_anchor_front.to(torch.float64).unsqueeze(1)
    # T_anchor_cam[b, v, t] = T_anchor_front[b, t] @ front_to_v[b, v]
    # broadcast: (B, V, T, 4, 4) = (B, 1, T, 4, 4) @ (B, V, 1, 4, 4)
    out = T_af @ front_to_v.unsqueeze(2)
    return out.to(E_rig.dtype)


def compute_plucker_grid(
    K: torch.Tensor,                     # (B, V, 3, 3)  RGB-resolution intrinsics
    T_anchor_cam: torch.Tensor,          # (B, V, T, 4, 4)  cam-to-anchor
    h_lat: int, w_lat: int,
    rgb_h: int = RGB_RESOLUTION[0], rgb_w: int = RGB_RESOLUTION[1],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute Plücker rays for all latent-grid tokens.

    For each (batch, view, time, h_idx, w_idx), returns:
      origin    : (B, V, T, h_lat, w_lat, 3)  camera origin in anchor frame
      direction : (B, V, T, h_lat, w_lat, 3)  unit ray direction in anchor frame
      moment    : (B, V, T, h_lat, w_lat, 3)  m = o × d

    Pixel center per latent token = ((col + 0.5) * w_stride, (row + 0.5) * h_stride).
    """
    B, V = K.shape[0], K.shape[1]
    T = T_anchor_cam.shape[2]
    if T_anchor_cam.shape[:2] != (B, V):
        raise ValueError(f"T_anchor_cam (B,V,T,4,4) batch/view mismatch")
    device = K.device
    dtype = K.dtype

    s_x = rgb_w / w_lat
    s_y = rgb_h / h_lat
    grid_y = torch.arange(h_lat, device=device, dtype=dtype)
    grid_x = torch.arange(w_lat, device=device, dtype=dtype)
    yy, xx = torch.meshgrid(grid_y, grid_x, indexing="ij")
    pix_u = (xx + 0.5) * s_x
    pix_v = (yy + 0.5) * s_y
    pix_homog = torch.stack([pix_u, pix_v, torch.ones_like(pix_u)], dim=-1)  # (h_lat, w_lat, 3)
    pix_flat = pix_homog.reshape(-1, 3)                                       # (h_lat*w_lat, 3)

    K_inv = torch.linalg.inv(K.to(torch.float64))                              # (B, V, 3, 3)
    # d_cam (B, V, h*w, 3) = K_inv @ pixels^T
    d_cam = torch.einsum("bvij,nj->bvni", K_inv, pix_flat.to(torch.float64))
    d_cam = normalize(d_cam)                                                   # unit

    # Rotate to anchor: d_anchor = R @ d_cam, where R = T_anchor_cam[..., :3, :3]
    R = T_anchor_cam[..., :3, :3].to(torch.float64)                            # (B, V, T, 3, 3)
    # einsum across (B, V, T, h*w, 3)
    d_anchor = torch.einsum("bvtij,bvnj->bvtni", R, d_cam)                     # (B, V, T, h*w, 3)
    d_anchor = normalize(d_anchor)

    o_anchor = T_anchor_cam[..., :3, 3].to(torch.float64)                      # (B, V, T, 3)
    o_expand = o_anchor.unsqueeze(3).expand(B, V, T, h_lat * w_lat, 3)
    m_anchor = torch.cross(o_expand, d_anchor, dim=-1)                          # (B, V, T, h*w, 3)

    # Reshape to (B, V, T, h_lat, w_lat, 3)
    o_out = o_expand.reshape(B, V, T, h_lat, w_lat, 3).to(dtype)
    d_out = d_anchor.reshape(B, V, T, h_lat, w_lat, 3).to(dtype)
    m_out = m_anchor.reshape(B, V, T, h_lat, w_lat, 3).to(dtype)
    return o_out, d_out, m_out


def closest_approach_midpoint_batched(
    o_q: torch.Tensor, d_q: torch.Tensor,
    o_k: torch.Tensor, d_k: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized closest_approach for batched ray pairs.

    Args:
      o_q, d_q: (..., 3) query rays
      o_k, d_k: (..., 3) key rays — must broadcast against o_q
    Returns:
      midpoint, t_q, t_k, denom_sin2  — same shape as broadcast of inputs
    """
    return closest_approach(o_q, d_q, o_k, d_k)
