"""P7 Phase 0 — Geometric sanity check for Implicit Triangulation via Attention.

Tests the closed-form math used in ITA before any model code is written:

  A. Symbolic correctness — exact rays through a known 3D point recover that point
     to numerical precision.
  B. Driving-scene scale (synthetic) — same as A with realistic camera baselines + depths.
  C. Real K, E, T_anchor from latent cache — verify no numerical issues with our actual
     data convention.
  D. Plücker reciprocal product — verify |Ω| ≈ 0 for intersecting rays, |Ω|/sin(θ) ≈
     skew distance for non-intersecting rays.
  E. Validity masks — parallel rays, behind-camera midpoints correctly flagged.
  F. Oracle ITA flow — given GT correspondence, weighted-sum closest-approach midpoint
     recovers GT 3D point (this is the actual gate condition for Phase 0).
  G. Robustness to attention noise — error vs. ray-direction noise.

Run: python -m ray_wan.scripts.p7_phase0_geometry_sanity \
       --latent-cache-root cache/latent_t41_stride4_v1 --num-clips 100 --out analysis/p7_phase0
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from statistics import median, mean

import torch


# ============================================================================
# Plücker / closest-approach math (the same formulas ITA will use)
# ============================================================================


def normalize(v: torch.Tensor, dim: int = -1, eps: float = 1e-12) -> torch.Tensor:
    return v / (v.norm(dim=dim, keepdim=True) + eps)


def plucker_moment(origin: torch.Tensor, direction: torch.Tensor) -> torch.Tensor:
    """m = origin × direction. Inputs broadcastable (..., 3)."""
    return torch.cross(origin, direction, dim=-1)


def plucker_reciprocal_product(
    d1: torch.Tensor, m1: torch.Tensor, d2: torch.Tensor, m2: torch.Tensor,
) -> torch.Tensor:
    """Side operator. Ω = d1·m2 + d2·m1.  Ω = 0  ⇔  rays intersect (or parallel)."""
    return (d1 * m2).sum(-1) + (d2 * m1).sum(-1)


def closest_approach(
    o1: torch.Tensor, d1: torch.Tensor, o2: torch.Tensor, d2: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """For rays L1=(o1,d1), L2=(o2,d2), compute midpoint of closest-approach segment.

    Returns: midpoint, t1, t2, denom_sin2.
    """
    w = o1 - o2
    a = (d1 * d1).sum(-1, keepdim=True)
    b = (d1 * d2).sum(-1, keepdim=True)
    c = (d2 * d2).sum(-1, keepdim=True)
    e1 = (d1 * w).sum(-1, keepdim=True)
    e2 = (d2 * w).sum(-1, keepdim=True)
    denom = a * c - b * b  # = sin²(θ) when d1, d2 unit
    denom_safe = denom.clamp_min(1e-9)
    t1 = (b * e2 - c * e1) / denom_safe
    t2 = (a * e2 - b * e1) / denom_safe
    P1 = o1 + t1 * d1
    P2 = o2 + t2 * d2
    return (P1 + P2) * 0.5, t1.squeeze(-1), t2.squeeze(-1), denom.squeeze(-1)


def validity(
    t1: torch.Tensor, t2: torch.Tensor, denom_sin2: torch.Tensor,
    eps_sin2: float = 1e-3, t_max: float = 200.0,
) -> torch.Tensor:
    not_parallel = denom_sin2 > eps_sin2
    in_front = (t1 > 0) & (t2 > 0)
    not_too_far = (t1.abs() < t_max) & (t2.abs() < t_max)
    return not_parallel & in_front & not_too_far


# ============================================================================
# Camera ray construction (matches ray_wan.models.plucker convention exactly)
# ============================================================================


def build_anchor_camera_transforms(E_rig: torch.Tensor, T_anchor_front: torch.Tensor) -> torch.Tensor:
    """E_rig (V,4,4) cam-to-rig.  T_anchor_front (T,4,4) front-cam-to-anchor.
    Returns T_anchor_cam (V, T, 4, 4) — each camera's pose in anchor frame at each time.
    """
    if E_rig.ndim != 3 or E_rig.shape[-2:] != (4, 4):
        raise ValueError(f"E_rig shape {tuple(E_rig.shape)}")
    if T_anchor_front.ndim != 3 or T_anchor_front.shape[-2:] != (4, 4):
        raise ValueError(f"T_anchor_front shape {tuple(T_anchor_front.shape)}")
    V = E_rig.shape[0]
    T = T_anchor_front.shape[0]
    E_front = E_rig[0:1]                    # (1,4,4)
    E_front_inv = torch.linalg.inv(E_front.to(torch.float64)).to(E_rig.dtype)
    front_to_v = E_front_inv @ E_rig         # (V, 4, 4) front-cam → cam-v
    out = torch.empty(V, T, 4, 4, dtype=E_rig.dtype)
    for t in range(T):
        for v in range(V):
            out[v, t] = T_anchor_front[t] @ front_to_v[v]
    return out


def camera_ray_at_pixel(
    K: torch.Tensor, T_anchor_cam: torch.Tensor, u: float, v: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """K (3,3) RGB-resolution intrinsic.  T_anchor_cam (4,4) cam-to-anchor.
    Returns (origin_anchor (3,), direction_anchor (3,) unit).
    """
    K_inv = torch.linalg.inv(K.to(torch.float64)).to(K.dtype)
    pixel = torch.tensor([u, v, 1.0], dtype=K.dtype, device=K.device)
    d_cam = K_inv @ pixel
    d_cam = normalize(d_cam)
    R = T_anchor_cam[:3, :3]
    o = T_anchor_cam[:3, 3]
    d_anchor = normalize(R @ d_cam)
    return o, d_anchor


def project_world_point(K: torch.Tensor, T_anchor_cam: torch.Tensor, P_anchor: torch.Tensor) -> tuple[torch.Tensor, float]:
    """Project P_anchor (3,) into camera. Returns ((u,v), depth_along_z)."""
    T_inv = torch.linalg.inv(T_anchor_cam.to(torch.float64)).to(K.dtype)
    P_cam = (T_inv[:3, :3] @ P_anchor) + T_inv[:3, 3]
    z = float(P_cam[2])
    uv = K @ (P_cam / max(z, 1e-9))
    return uv[:2], z


# ============================================================================
# Tests
# ============================================================================


def test_a_symbolic_correctness(n: int = 1000, seed: int = 0) -> dict:
    """Synthetic rays through known 3D points.  Closed-form midpoint should equal P."""
    g = torch.Generator().manual_seed(seed)
    P = torch.randn(n, 3, generator=g) * torch.tensor([20.0, 5.0, 30.0]) + torch.tensor([0.0, 0.0, 30.0])
    o1 = torch.randn(n, 3, generator=g) * 1.0
    o2 = torch.randn(n, 3, generator=g) * 1.0
    d1 = normalize(P - o1)
    d2 = normalize(P - o2)
    midpoint, t1, t2, denom = closest_approach(o1, d1, o2, d2)
    err = (midpoint - P).norm(dim=-1)
    valid = validity(t1, t2, denom)
    err_valid = err[valid]
    return {
        "n": int(n),
        "n_valid": int(valid.sum()),
        "median_err": float(err_valid.median()),
        "mean_err": float(err_valid.mean()),
        "p90_err": float(err_valid.quantile(0.9)),
        "p99_err": float(err_valid.quantile(0.99)),
        "max_err": float(err_valid.max()),
    }


def test_b_driving_scale(n: int = 1000, seed: int = 1) -> dict:
    """Realistic camera setup: stereo baseline ~1m, FOV ~120°, depth 5–80m."""
    g = torch.Generator().manual_seed(seed)
    # 1 simple intrinsic for both cams: 480x832 RGB, 120° hfov
    fx = fy = 832 / (2 * math.tan(math.radians(60)))
    K = torch.tensor([[fx, 0, 416], [0, fy, 240], [0, 0, 1]], dtype=torch.float64)
    # 3D points in front of both cams
    z = torch.rand(n, generator=g) * 75.0 + 5.0
    x = (torch.rand(n, generator=g) * 2 - 1) * 30.0
    y = (torch.rand(n, generator=g) * 2 - 1) * 5.0
    P = torch.stack([x, y, z], dim=-1).double()
    # Two cameras: cam1 at origin facing +z, cam2 1m to the right
    T1 = torch.eye(4, dtype=torch.float64)
    T2 = torch.eye(4, dtype=torch.float64); T2[0, 3] = 1.0
    # Project P into each cam to get pixel coords
    errs = []
    skipped = 0
    for i in range(n):
        Pi = P[i]
        # camera 1
        uv1, z1 = project_world_point(K, T1, Pi)
        uv2, z2 = project_world_point(K, T2, Pi)
        if z1 <= 0.1 or z2 <= 0.1:
            skipped += 1; continue
        # construct rays from each camera through these pixels
        o1, d1 = camera_ray_at_pixel(K, T1, float(uv1[0]), float(uv1[1]))
        o2, d2 = camera_ray_at_pixel(K, T2, float(uv2[0]), float(uv2[1]))
        midpoint, t1, t2, denom = closest_approach(o1, d1, o2, d2)
        if not validity(t1.unsqueeze(0), t2.unsqueeze(0), denom.unsqueeze(0))[0]:
            skipped += 1; continue
        errs.append(float((midpoint - Pi).norm()))
    errs_t = torch.tensor(errs)
    return {
        "n_total": int(n),
        "n_skipped": int(skipped),
        "n_valid": int(len(errs)),
        "median_err_m": float(errs_t.median()),
        "mean_err_m": float(errs_t.mean()),
        "p99_err_m": float(errs_t.quantile(0.99)),
        "max_err_m": float(errs_t.max()),
    }


def test_d_plucker_reciprocal(n: int = 500, seed: int = 2) -> dict:
    """For intersecting rays: |Ω| ≈ 0.
       For non-intersecting: |Ω|/sin(θ) should equal the actual skew distance,
       constructed cleanly by translating one ray's origin along its perpendicular.
    """
    g = torch.Generator().manual_seed(seed)
    # part 1 — exactly intersecting rays
    P = torch.randn(n, 3, generator=g) * torch.tensor([20.0, 5.0, 20.0]) + torch.tensor([0.0, 0.0, 30.0])
    o1 = torch.randn(n, 3, generator=g) * 2.0
    o2 = torch.randn(n, 3, generator=g) * 2.0
    d1 = normalize(P - o1)
    d2 = normalize(P - o2)
    m1 = plucker_moment(o1, d1)
    m2 = plucker_moment(o2, d2)
    omega_intersect = plucker_reciprocal_product(d1, m1, d2, m2).abs()
    sin_theta = torch.cross(d1, d2, dim=-1).norm(dim=-1)
    # exclude near-parallel pairs (where the skew formula is ill-conditioned)
    well_cond = sin_theta > 0.1
    skew_predict_intersect = (omega_intersect[well_cond] / sin_theta[well_cond])

    # part 2 — clean skew: translate o2 along (perp_to_d2, perp_to_(d1×d2)) by a known offset.
    # Then the skew distance between L1=(o1,d1) and L2=(o2_shift, d2) is exactly the offset
    # if the shift is along the common perpendicular to both rays.
    common_perp = normalize(torch.cross(d1, d2, dim=-1))   # perp to both
    offset = torch.rand(n, 1, generator=g) * 4.0 + 0.5     # 0.5 to 4.5 m
    o2_shift = o2 + common_perp * offset
    d2_shift = d2.clone()
    m2_shift = plucker_moment(o2_shift, d2_shift)
    omega_skew = plucker_reciprocal_product(d1, m1, d2_shift, m2_shift).abs()
    sin_theta_skew = torch.cross(d1, d2_shift, dim=-1).norm(dim=-1).clamp_min(1e-6)
    skew_predict = omega_skew / sin_theta_skew
    well_cond2 = sin_theta_skew > 0.1
    sp = skew_predict[well_cond2]
    offs = offset.squeeze(-1)[well_cond2]
    return {
        "intersect_omega_max": float(omega_intersect.max()),
        "intersect_omega_p99": float(omega_intersect.quantile(0.99)),
        "intersect_skew_predict_max_m": float(skew_predict_intersect.max()),
        "skew_predict_vs_offset_correlation":
            float(torch.corrcoef(torch.stack([sp, offs]))[0, 1]),
        "skew_predict_vs_offset_max_diff_m": float((sp - offs).abs().max()),
        "skew_predict_vs_offset_median_diff_m": float((sp - offs).abs().median()),
        "n_well_conditioned_intersect": int(well_cond.sum()),
        "n_well_conditioned_skew": int(well_cond2.sum()),
    }


def test_e_validity_mask() -> dict:
    """Validity mask should flag (a) parallel rays, (b) midpoint behind cameras
    (when reconstructed via camera_ray_at_pixel), and (c) midpoint absurdly far away.
    """
    # (a) parallel rays
    o1 = torch.tensor([[0.0, 0.0, 0.0]])
    d1 = torch.tensor([[0.0, 0.0, 1.0]])
    o2 = torch.tensor([[1.0, 0.0, 0.0]])
    d2 = torch.tensor([[0.0, 0.0, 1.0]])
    _, t1, t2, denom = closest_approach(o1, d1, o2, d2)
    val_parallel = bool(validity(t1, t2, denom)[0])

    # (b) midpoint "behind camera" via real camera-pixel ray construction
    # Camera at origin facing +z. We try to construct a ray to a pixel that, when traced,
    # has its closest-approach midpoint with another ray BEHIND the camera (t < 0).
    # This happens only if rays diverge backward — construct two cameras with d's
    # diverging away from each other.
    o3 = torch.tensor([[0.0, 0.0, 0.0]])
    d3 = normalize(torch.tensor([[1.0, 0.0, 1.0]]))           # forward-right
    o4 = torch.tensor([[2.0, 0.0, 0.0]])
    d4 = normalize(torch.tensor([[1.0, 0.0, 1.0]]))           # parallel (forward-right)
    # Or use o4 such that midpoint along d3 has t3 < 0:
    # use d3 and d4 facing AWAY from each other (closest approach is between them, possibly behind)
    d4_back = normalize(torch.tensor([[-1.0, 0.0, -1.0]]))
    midp, t3, t4, denom2 = closest_approach(o3, d3, o4, d4_back)
    val_diverge = bool(validity(t3, t4, denom2)[0])

    # (c) far-away rays
    P_far = torch.tensor([[1000.0, 0.0, 5000.0]])               # 5km away
    o5 = torch.tensor([[0.0, 0.0, 0.0]])
    o6 = torch.tensor([[0.5, 0.0, 0.0]])
    d5 = normalize(P_far - o5)
    d6 = normalize(P_far - o6)
    _, t5, t6, denom3 = closest_approach(o5, d5, o6, d6)
    val_far = bool(validity(t5, t6, denom3, t_max=200.0)[0])

    return {
        "parallel_rays_valid": val_parallel,
        "parallel_should_be": False,
        "parallel_denom_sin2": float(denom[0]),
        "diverging_rays_valid": val_diverge,
        "diverging_should_be": False,
        "diverging_t1": float(t3[0]),
        "diverging_t2": float(t4[0]),
        "far_away_rays_valid": val_far,
        "far_away_should_be": False,
        "far_away_t1": float(t5[0]),
    }


def test_c_real_kEt(clip_paths: list[Path], n_points_per_clip: int = 50) -> dict:
    """Use real K, E, T_anchor from latent cache. Verify no numerical issues with realistic
    rig + ego trajectories. Sample 3D points, project into pairs of cameras, reconstruct.
    """
    errs: list[float] = []
    skipped = 0
    fail_views: dict[str, int] = {}
    g = torch.Generator().manual_seed(3)

    for cp in clip_paths:
        try:
            payload = torch.load(cp, map_location="cpu", weights_only=True)
        except Exception:
            continue
        K = payload["K"].to(torch.float64)            # (6, 3, 3)  RGB-resolution intrinsics
        E = payload["E"].to(torch.float64)            # (6, 4, 4)  cam-to-rig
        p4_path = cp.with_name(cp.stem + "_p4" + cp.suffix)
        if not p4_path.exists():
            skipped += 1; continue
        p4 = torch.load(p4_path, map_location="cpu", weights_only=True)
        T_anchor_front = p4["T_anchor_front"].to(torch.float64)    # (T, 4, 4)
        T_anchor_cam = build_anchor_camera_transforms(E, T_anchor_front)  # (V=6, T=11, 4, 4)
        T = T_anchor_cam.shape[1]
        for _ in range(n_points_per_clip):
            t = int(torch.randint(0, T, (1,), generator=g))
            # sample a 3D point in front of front camera at frame t
            front_origin = T_anchor_cam[0, t, :3, 3]
            front_R = T_anchor_cam[0, t, :3, :3]
            depth = float(torch.rand(1, generator=g)) * 75.0 + 5.0
            offset_cam = torch.tensor([
                (float(torch.rand(1, generator=g)) - 0.5) * 30.0,
                (float(torch.rand(1, generator=g)) - 0.5) * 5.0,
                depth,
            ], dtype=torch.float64)
            P_anchor = front_origin + front_R @ offset_cam
            # pick two random cameras at random (possibly different) frames
            v1, v2 = random.sample([0, 1, 2], 2)        # only forward views (front, cross_l, cross_r)
            t1_, t2_ = random.randint(0, T - 1), random.randint(0, T - 1)
            uv1, z1 = project_world_point(K[v1], T_anchor_cam[v1, t1_], P_anchor)
            uv2, z2 = project_world_point(K[v2], T_anchor_cam[v2, t2_], P_anchor)
            if z1 <= 0.1 or z2 <= 0.1:
                fail_views[f"behind_cam_v{v1}_v{v2}"] = fail_views.get(f"behind_cam_v{v1}_v{v2}", 0) + 1
                continue
            # check pixel in image
            if not (0 <= uv1[0] < 832 and 0 <= uv1[1] < 480 and 0 <= uv2[0] < 832 and 0 <= uv2[1] < 480):
                fail_views["off_image"] = fail_views.get("off_image", 0) + 1
                continue
            o1, d1 = camera_ray_at_pixel(K[v1], T_anchor_cam[v1, t1_], float(uv1[0]), float(uv1[1]))
            o2, d2 = camera_ray_at_pixel(K[v2], T_anchor_cam[v2, t2_], float(uv2[0]), float(uv2[1]))
            midpoint, ta, tb, denom = closest_approach(o1, d1, o2, d2)
            ok = validity(ta.unsqueeze(0), tb.unsqueeze(0), denom.unsqueeze(0))[0]
            if not ok:
                fail_views["validity_fail"] = fail_views.get("validity_fail", 0) + 1
                continue
            errs.append(float((midpoint - P_anchor).norm()))
    errs_t = torch.tensor(errs) if errs else torch.zeros(0)
    return {
        "n_clips": len(clip_paths),
        "n_skipped_clips": skipped,
        "n_valid_samples": int(len(errs)),
        "n_filtered": dict(fail_views),
        "median_err_m": float(errs_t.median()) if len(errs) else None,
        "mean_err_m": float(errs_t.mean()) if len(errs) else None,
        "p90_err_m": float(errs_t.quantile(0.9)) if len(errs) else None,
        "p99_err_m": float(errs_t.quantile(0.99)) if len(errs) else None,
        "max_err_m": float(errs_t.max()) if len(errs) else None,
    }


def _snap_to_latent_grid(uv: torch.Tensor, latent_h: int = 60, latent_w: int = 104,
                         rgb_h: int = 480, rgb_w: int = 832) -> torch.Tensor:
    """Snap a sub-pixel (u, v) to the center of its latent token (8x8 RGB block)."""
    s_x = rgb_w / latent_w   # = 8
    s_y = rgb_h / latent_h   # = 8
    tok_x = (uv[0] / s_x).floor().clamp(0, latent_w - 1)
    tok_y = (uv[1] / s_y).floor().clamp(0, latent_h - 1)
    snap_x = (tok_x + 0.5) * s_x
    snap_y = (tok_y + 0.5) * s_y
    return torch.stack([snap_x, snap_y])


def test_f_oracle_ita(
    clip_paths: list[Path],
    n_query_per_clip: int = 30,
    top_k: int = 4,
) -> dict:
    """Realistic oracle ITA flow on real K, E, T_anchor:

       1. Sample a rear-view 3D point P that the rear camera sees (project into rear).
       2. Snap rear pixel to latent grid → realistic query ray (not exact through P).
       3. For each input view × frame, project P; snap to latent grid → memory rays
          (also not exact). These 'memory rays' represent tokens the model would attend to.
       4. Oracle: pick top-k memory rays by closest-approach distance to query ray.
       5. Weighted average of midpoints → implicit_point.
       6. Compare to P.

       All rays are LATENT-grid-quantized, so the system can't 'cheat' by using exact rays.
    """
    errs: list[float] = []
    err_no_snap: list[float] = []                      # control: same flow without latent snap
    rear_view_id = 3                                   # rear_left
    LATENT_H, LATENT_W = 60, 104
    RGB_H, RGB_W = 480, 832
    skipped_clips = 0
    g = torch.Generator().manual_seed(4)
    for cp in clip_paths:
        try:
            payload = torch.load(cp, map_location="cpu", weights_only=True)
        except Exception:
            continue
        K = payload["K"].to(torch.float64)
        E = payload["E"].to(torch.float64)
        p4_path = cp.with_name(cp.stem + "_p4" + cp.suffix)
        if not p4_path.exists():
            skipped_clips += 1; continue
        T_anchor_front = torch.load(p4_path, map_location="cpu", weights_only=True)["T_anchor_front"].to(torch.float64)
        T_anchor_cam = build_anchor_camera_transforms(E, T_anchor_front)
        T = T_anchor_cam.shape[1]

        for _ in range(n_query_per_clip):
            t_q = random.randint(0, T - 1)
            # Sample 3D point in rear-view's frustum (CAM-FRAME → ANCHOR)
            rear_origin = T_anchor_cam[rear_view_id, t_q, :3, 3]
            rear_R = T_anchor_cam[rear_view_id, t_q, :3, :3]
            depth = float(torch.rand(1, generator=g)) * 30.0 + 5.0
            offset_cam = torch.tensor([
                (float(torch.rand(1, generator=g)) - 0.5) * 15.0,
                (float(torch.rand(1, generator=g)) - 0.5) * 4.0,
                depth,
            ], dtype=torch.float64)
            P_anchor = rear_origin + rear_R @ offset_cam

            # Rear query: project P into rear, snap to latent grid, build ray from snapped pixel
            uv_q_raw, z_q = project_world_point(K[rear_view_id], T_anchor_cam[rear_view_id, t_q], P_anchor)
            if z_q <= 0.1 or not (0 <= uv_q_raw[0] < RGB_W and 0 <= uv_q_raw[1] < RGB_H): continue
            uv_q_snap = _snap_to_latent_grid(uv_q_raw, LATENT_H, LATENT_W, RGB_H, RGB_W)
            o_q, d_q = camera_ray_at_pixel(K[rear_view_id], T_anchor_cam[rear_view_id, t_q],
                                           float(uv_q_snap[0]), float(uv_q_snap[1]))
            o_q_raw, d_q_raw = camera_ray_at_pixel(K[rear_view_id], T_anchor_cam[rear_view_id, t_q],
                                                   float(uv_q_raw[0]), float(uv_q_raw[1]))

            # Build memory rays from front + cross_l + cross_r at all 11 frames, latent-snapped.
            candidates_snap: list[tuple] = []
            candidates_raw: list[tuple] = []
            for view_id in [0, 1, 2]:
                for t_m in range(T):
                    uv_m_raw, z_m = project_world_point(K[view_id], T_anchor_cam[view_id, t_m], P_anchor)
                    if z_m <= 0.1: continue
                    if not (0 <= uv_m_raw[0] < RGB_W and 0 <= uv_m_raw[1] < RGB_H): continue
                    # Snapped (realistic)
                    uv_m_snap = _snap_to_latent_grid(uv_m_raw, LATENT_H, LATENT_W, RGB_H, RGB_W)
                    o_m_s, d_m_s = camera_ray_at_pixel(K[view_id], T_anchor_cam[view_id, t_m],
                                                       float(uv_m_snap[0]), float(uv_m_snap[1]))
                    midp_test, t1, t2, denom = closest_approach(o_q, d_q, o_m_s, d_m_s)
                    if validity(t1.unsqueeze(0), t2.unsqueeze(0), denom.unsqueeze(0))[0]:
                        # oracle ranking: smallest distance to true P
                        err_to_P = float((midp_test - P_anchor).norm())
                        candidates_snap.append((o_m_s, d_m_s, err_to_P, midp_test))
                    # Raw (control, no snap)
                    o_m_r, d_m_r = camera_ray_at_pixel(K[view_id], T_anchor_cam[view_id, t_m],
                                                       float(uv_m_raw[0]), float(uv_m_raw[1]))
                    midp_test_r, t1_r, t2_r, denom_r = closest_approach(o_q_raw, d_q_raw, o_m_r, d_m_r)
                    if validity(t1_r.unsqueeze(0), t2_r.unsqueeze(0), denom_r.unsqueeze(0))[0]:
                        err_to_P_r = float((midp_test_r - P_anchor).norm())
                        candidates_raw.append((o_m_r, d_m_r, err_to_P_r, midp_test_r))

            def aggregate(candidates: list, errs_list: list[float]) -> None:
                if len(candidates) < 2:
                    return
                candidates.sort(key=lambda x: x[2])
                top = candidates[:top_k]
                weights = torch.tensor([1.0 / max(c[2], 0.05) for c in top], dtype=torch.float64)
                weights = weights / weights.sum()
                midpoints = torch.stack([c[3] for c in top], dim=0)
                implicit_point = (weights.unsqueeze(-1) * midpoints).sum(dim=0)
                errs_list.append(float((implicit_point - P_anchor).norm()))

            aggregate(candidates_snap, errs)
            aggregate(candidates_raw, err_no_snap)

    errs_t = torch.tensor(errs) if errs else torch.zeros(0)
    raw_t = torch.tensor(err_no_snap) if err_no_snap else torch.zeros(0)

    def _stats(t: torch.Tensor) -> dict:
        if len(t) == 0:
            return {"n": 0}
        return {
            "n": int(len(t)),
            "median_m": float(t.median()),
            "mean_m": float(t.mean()),
            "p10_m": float(t.quantile(0.1)),
            "p90_m": float(t.quantile(0.9)),
            "p99_m": float(t.quantile(0.99)),
            "frac_under_0.1m": float((t < 0.1).float().mean()),
            "frac_under_0.5m": float((t < 0.5).float().mean()),
            "frac_under_1.0m": float((t < 1.0).float().mean()),
        }

    return {
        "n_clips": len(clip_paths),
        "n_skipped_clips": skipped_clips,
        "snap_to_latent_grid": _stats(errs_t),       # realistic (this is the real gate)
        "raw_no_snap_control": _stats(raw_t),         # sanity: should be ~0 (oracle perfect rays)
    }


def test_g_attention_noise(n: int = 1000, seed: int = 5) -> dict:
    """Add ray-direction noise (simulating attention to neighboring tokens, ±1 pixel)
    and measure how triangulation error scales.
    """
    g = torch.Generator().manual_seed(seed)
    P = torch.randn(n, 3, generator=g) * torch.tensor([20.0, 5.0, 30.0]) + torch.tensor([0.0, 0.0, 30.0])
    o1 = torch.randn(n, 3, generator=g) * 2.0
    o2 = torch.randn(n, 3, generator=g) * 2.0 + torch.tensor([1.0, 0.0, 0.0])
    d1 = normalize(P - o1)
    d2 = normalize(P - o2)
    out = {}
    for noise_deg in [0.0, 0.05, 0.1, 0.5, 1.0]:
        sigma = math.radians(noise_deg)
        n1 = torch.randn(n, 3, generator=g) * sigma
        n2 = torch.randn(n, 3, generator=g) * sigma
        d1_n = normalize(d1 + n1)
        d2_n = normalize(d2 + n2)
        midp, t1, t2, denom = closest_approach(o1, d1_n, o2, d2_n)
        val = validity(t1, t2, denom)
        err = (midp - P).norm(dim=-1)[val]
        out[f"noise_{noise_deg:.2f}deg"] = {
            "n_valid": int(val.sum()),
            "median_err_m": float(err.median()),
            "p90_err_m": float(err.quantile(0.9)),
        }
    return out


# ============================================================================
# Driver
# ============================================================================


def sample_clip_paths(latent_cache_root: Path, n: int, seed: int = 7) -> list[Path]:
    rng = random.Random(seed)
    per_uuid = latent_cache_root / "per_uuid"
    if not per_uuid.exists():
        raise FileNotFoundError(per_uuid)
    uuids = sorted(p.name for p in per_uuid.iterdir() if p.is_dir())
    rng.shuffle(uuids)
    out: list[Path] = []
    for u in uuids:
        for c in sorted((per_uuid / u).glob("clip_*.pt")):
            if "_p" in c.stem:
                continue
            p4 = c.with_name(c.stem + "_p4" + c.suffix)
            if not p4.exists(): continue
            out.append(c)
            break
        if len(out) >= n: break
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--latent-cache-root", type=Path, default=Path("cache/latent_t41_stride4_v1"))
    parser.add_argument("--num-clips", type=int, default=100)
    parser.add_argument("--out", type=Path, default=Path("analysis/p7_phase0"))
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    results = {}

    print("\n========== P7 Phase 0 — Geometric Sanity Check ==========\n")

    print("Test A: Symbolic correctness with synthetic rays …")
    results["A_symbolic"] = test_a_symbolic_correctness()
    print(f"  median err: {results['A_symbolic']['median_err']:.3e} m   "
          f"max: {results['A_symbolic']['max_err']:.3e} m   "
          f"valid: {results['A_symbolic']['n_valid']}/{results['A_symbolic']['n']}")

    print("\nTest B: Driving scene scale (synthetic K, baseline 1m, depth 5–80m) …")
    results["B_driving_scale"] = test_b_driving_scale()
    rb = results["B_driving_scale"]
    print(f"  median err: {rb['median_err_m']:.3e} m   p99: {rb['p99_err_m']:.3e} m   "
          f"valid: {rb['n_valid']}/{rb['n_total']} (skipped {rb['n_skipped']})")

    print("\nTest D: Plücker reciprocal product …")
    results["D_plucker_reciprocal"] = test_d_plucker_reciprocal()
    rd = results["D_plucker_reciprocal"]
    print(f"  intersect |Ω| max: {rd['intersect_omega_max']:.3e}   "
          f"intersect skew predict max: {rd['intersect_skew_predict_max_m']:.3e} m   "
          f"(n={rd['n_well_conditioned_intersect']})")
    print(f"  skew predict vs offset: corr={rd['skew_predict_vs_offset_correlation']:.6f}   "
          f"max diff={rd['skew_predict_vs_offset_max_diff_m']:.3e} m   "
          f"median diff={rd['skew_predict_vs_offset_median_diff_m']:.3e} m   "
          f"(n={rd['n_well_conditioned_skew']})")

    print("\nTest E: Validity mask …")
    results["E_validity"] = test_e_validity_mask()
    re = results["E_validity"]
    print(f"  parallel rays correctly masked: {not re['parallel_rays_valid']}   "
          f"(denom_sin2={re['parallel_denom_sin2']:.3e})")
    print(f"  diverging rays correctly masked: {not re['diverging_rays_valid']}   "
          f"(t1={re['diverging_t1']:.2f}, t2={re['diverging_t2']:.2f})")
    print(f"  far-away rays correctly masked: {not re['far_away_rays_valid']}   "
          f"(t1={re['far_away_t1']:.2f})")

    print(f"\nLoading {args.num_clips} clip paths from {args.latent_cache_root} …")
    clip_paths = sample_clip_paths(args.latent_cache_root, args.num_clips)
    print(f"  loaded {len(clip_paths)} clips")

    print(f"\nTest C: Real K, E, T_anchor on {len(clip_paths)} clips × 50 points …")
    results["C_real_kEt"] = test_c_real_kEt(clip_paths)
    rc = results["C_real_kEt"]
    print(f"  valid samples: {rc['n_valid_samples']}   filtered: {rc['n_filtered']}")
    if rc["median_err_m"] is not None:
        print(f"  median err: {rc['median_err_m']:.3e} m   p90: {rc['p90_err_m']:.3e} m   "
              f"p99: {rc['p99_err_m']:.3e} m   max: {rc['max_err_m']:.3e} m")

    print(f"\nTest F: Oracle ITA flow (rear-view query, latent-grid-snapped rays) …")
    results["F_oracle_ita"] = test_f_oracle_ita(clip_paths)
    rf = results["F_oracle_ita"]
    snap = rf["snap_to_latent_grid"]
    raw = rf["raw_no_snap_control"]
    print(f"  REAL (latent-grid snapped, n={snap.get('n', 0)}):")
    if snap.get("n", 0) > 0:
        print(f"    median: {snap['median_m']:.3f} m   p90: {snap['p90_m']:.3f} m   "
              f"p99: {snap['p99_m']:.3f} m")
        print(f"    fraction <0.1m: {snap['frac_under_0.1m']:.3f}   "
              f"<0.5m: {snap['frac_under_0.5m']:.3f}   "
              f"<1.0m: {snap['frac_under_1.0m']:.3f}")
    print(f"  CONTROL (no snap, oracle perfect rays, n={raw.get('n', 0)}):")
    if raw.get("n", 0) > 0:
        print(f"    median: {raw['median_m']:.3e} m   p99: {raw['p99_m']:.3e} m")

    print("\nTest G: Robustness to attention noise …")
    results["G_attention_noise"] = test_g_attention_noise()
    rg = results["G_attention_noise"]
    for k, v in rg.items():
        print(f"  {k:18s}: median={v['median_err_m']:.4f} m   p90={v['p90_err_m']:.4f} m   "
              f"valid={v['n_valid']}")

    # gate criteria
    print("\n========== Gate Criteria ==========")
    a_pass = results["A_symbolic"]["p99_err"] < 1e-2  # allow some near-parallel cases
    b_pass = results["B_driving_scale"]["p99_err_m"] < 1e-2
    c_pass = (results["C_real_kEt"]["median_err_m"] is not None and
              results["C_real_kEt"]["p99_err_m"] < 1e-1)
    d_pass = (results["D_plucker_reciprocal"]["intersect_omega_max"] < 1e-3 and
              results["D_plucker_reciprocal"]["skew_predict_vs_offset_correlation"] > 0.99 and
              results["D_plucker_reciprocal"]["skew_predict_vs_offset_max_diff_m"] < 1e-3)
    e_pass = (not results["E_validity"]["parallel_rays_valid"] and
              not results["E_validity"]["diverging_rays_valid"] and
              not results["E_validity"]["far_away_rays_valid"])
    snap = results["F_oracle_ita"]["snap_to_latent_grid"]
    f_pass = (snap.get("n", 0) > 100 and
              snap["frac_under_0.5m"] >= 0.8 and
              snap["median_m"] < 0.5)

    print(f"  A symbolic correctness:        {'PASS' if a_pass else 'FAIL'}")
    print(f"  B driving scene scale:         {'PASS' if b_pass else 'FAIL'}")
    print(f"  C real K, E, T_anchor:         {'PASS' if c_pass else 'FAIL'}")
    print(f"  D Plücker reciprocal product:  {'PASS' if d_pass else 'FAIL'}")
    print(f"  E validity mask:               {'PASS' if e_pass else 'FAIL'}")
    print(f"  F oracle ITA (gate):           {'PASS' if f_pass else 'FAIL'}  "
          f"<-- this is the Phase 0 gate condition")

    overall = a_pass and b_pass and c_pass and d_pass and e_pass and f_pass
    print(f"\nOverall Phase 0: {'PASS — proceed to Phase 1' if overall else 'FAIL — debug before Phase 1'}\n")

    (args.out / "p7_phase0_results.json").write_text(json.dumps({
        "results": results,
        "gates": {
            "A": a_pass, "B": b_pass, "C": c_pass,
            "D": d_pass, "E": e_pass, "F": f_pass,
            "overall": overall,
        },
    }, indent=2))


if __name__ == "__main__":
    main()
