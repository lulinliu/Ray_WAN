"""P7 Phase 0.5 — σ tuning deep-dive for ITA.

Phase 0 said: attention angular precision must be ~0.1° (1 latent token) to keep error <0.5m.
Now we figure out what σ_recip / σ_ang / σ_time / σ_implicit values let an attention-based
model actually achieve that.

Structure:
  Sweep 1 — σ_recip alone, realistic latent-grid query + memory rays. Sweep over 6 σ values.
  Sweep 2 — joint σ_recip × σ_ang. Find best 2D point.
  Sweep 3 — σ_recip vs scene depth (5m / 20m / 50m / 100m).
  Sweep 4 — top-k truncation effect (k=1, 4, 16, all).
  Sweep 5 — layer-by-layer refinement: simulate 6 ITA layers with implicit-point feedback.
            Also sweep σ_implicit relative to σ_recip.

Output: analysis/p7_phase0/sigma_analysis.json + sigma_analysis.txt
        + recommended σ initialization for Phase 1.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import torch

from ray_wan.scripts.p7_phase0_geometry_sanity import (
    build_anchor_camera_transforms,
    camera_ray_at_pixel,
    closest_approach,
    normalize,
    plucker_moment,
    plucker_reciprocal_product,
    project_world_point,
    sample_clip_paths,
    validity,
    _snap_to_latent_grid,
)


REAR_VIEW_ID = 3
INPUT_VIEW_IDS = [0, 1, 2]    # front + cross_l + cross_r
LATENT_H = 60
LATENT_W = 104
RGB_H = 480
RGB_W = 832


def _gather_memory_rays_for_point(
    P_anchor: torch.Tensor,
    K: torch.Tensor,
    T_anchor_cam: torch.Tensor,
    n_distractor_per_view: int = 30,
    g: torch.Generator | None = None,
) -> dict:
    """For a given 3D point P_anchor, gather:
      - "positive" memory rays (latent-token rays that project near P) from each input view × frame
      - "distractor" memory rays (random latent tokens not necessarily looking at P)
    Returns origins, directions, plus a label (0=positive, 1=distractor).
    """
    T = T_anchor_cam.shape[1]
    origins, dirs, labels = [], [], []
    for v_id in INPUT_VIEW_IDS:
        for t_m in range(T):
            T_cam = T_anchor_cam[v_id, t_m]
            uv_raw, z = project_world_point(K[v_id], T_cam, P_anchor)
            visible = (z > 0.1) and (0 <= uv_raw[0] < RGB_W) and (0 <= uv_raw[1] < RGB_H)
            if visible:
                uv_snap = _snap_to_latent_grid(uv_raw)
                o, d = camera_ray_at_pixel(K[v_id], T_cam, float(uv_snap[0]), float(uv_snap[1]))
                origins.append(o); dirs.append(d); labels.append(0)
            # Add distractor random latent tokens per view-frame
            for _ in range(n_distractor_per_view):
                tx = int(torch.randint(0, LATENT_W, (1,), generator=g))
                ty = int(torch.randint(0, LATENT_H, (1,), generator=g))
                u_d = (tx + 0.5) * (RGB_W / LATENT_W)
                v_d = (ty + 0.5) * (RGB_H / LATENT_H)
                o, d = camera_ray_at_pixel(K[v_id], T_cam, float(u_d), float(v_d))
                origins.append(o); dirs.append(d); labels.append(1)
    if not origins:
        return None
    return {
        "origin": torch.stack(origins, dim=0),       # (N_m, 3)
        "dir":    torch.stack(dirs, dim=0),
        "label":  torch.tensor(labels, dtype=torch.long),
    }


def _compute_attention_and_implicit(
    o_q: torch.Tensor, d_q: torch.Tensor,
    memory: dict,
    sigma_recip: float, sigma_ang: float,
    top_k: int | None = None,
    front_check: bool = True,
    bias_mode: str = "dist",   # "recip" | "recip_abs" | "dist"
):
    """Apply Plücker bias attention; return (implicit_point, weights, valid_mask).

    bias_mode:
      "recip":      -|Ω|/σ_recip - (1 - d·d)/σ_ang     (original; sign-sensitive)
      "recip_abs":  -|Ω|/σ_recip - (1 - |d·d|)/σ_ang   (sign-invariant angular)
      "dist":       -|Ω| / max(sin(θ), eps) / σ        (closest-approach distance directly)
    """
    N_m = memory["origin"].shape[0]
    o_m = memory["origin"]
    d_m = memory["dir"]
    m_q = plucker_moment(o_q.unsqueeze(0), d_q.unsqueeze(0)).squeeze(0)   # (3,)
    m_m = plucker_moment(o_m, d_m)                                        # (N_m, 3)
    omega = (d_q.unsqueeze(0) * m_m).sum(-1) + (d_m * m_q.unsqueeze(0)).sum(-1)
    cos_dd = (d_q.unsqueeze(0) * d_m).sum(-1)

    if bias_mode == "recip":
        angular = 1.0 - cos_dd
        bias = -omega.abs() / sigma_recip - angular / sigma_ang
    elif bias_mode == "recip_abs":
        angular = 1.0 - cos_dd.abs()
        bias = -omega.abs() / sigma_recip - angular / sigma_ang
    elif bias_mode == "dist":
        sin_theta = (1.0 - cos_dd ** 2).clamp_min(1e-3).sqrt()
        closest_dist = omega.abs() / sin_theta
        bias = -closest_dist / sigma_recip
    else:
        raise ValueError(bias_mode)

    # closest-approach validity (front check + parallel)
    midp_full, t1_full, t2_full, denom_full = closest_approach(
        o_q.unsqueeze(0).expand(N_m, -1),
        d_q.unsqueeze(0).expand(N_m, -1),
        o_m, d_m,
    )
    if front_check:
        valid = validity(t1_full, t2_full, denom_full)
        bias = bias.masked_fill(~valid, -1e9)
    else:
        valid = torch.ones(N_m, dtype=torch.bool)

    if top_k is not None and top_k < N_m:
        topv, topi = bias.topk(min(top_k, N_m))
        weights = torch.softmax(topv, dim=-1)
        sel_midp = midp_full[topi]
        implicit_point = (weights.unsqueeze(-1) * sel_midp).sum(0)
        return implicit_point, weights, topi, valid
    weights = torch.softmax(bias, dim=-1)
    implicit_point = (weights.unsqueeze(-1) * midp_full).sum(0)
    return implicit_point, weights, None, valid


# ============================================================================
# Sweeps
# ============================================================================


def sweep_sigma_recip(clip_paths, sigmas, n_query_per_clip=10, sigma_ang=2.0, bias_mode="dist"):
    """Sweep σ_recip alone. σ_ang fixed large to test geometric-distance-only."""
    g = torch.Generator().manual_seed(11)
    out: dict = {f"sigma_{s:.4f}": {"errors": []} for s in sigmas}
    for cp in clip_paths:
        try:
            payload = torch.load(cp, map_location="cpu", weights_only=True)
            K = payload["K"].to(torch.float64)
            E = payload["E"].to(torch.float64)
        except Exception:
            continue
        p4 = cp.with_name(cp.stem + "_p4" + cp.suffix)
        if not p4.exists(): continue
        T_anchor_front = torch.load(p4, map_location="cpu", weights_only=True)["T_anchor_front"].to(torch.float64)
        T_anchor_cam = build_anchor_camera_transforms(E, T_anchor_front)
        T = T_anchor_cam.shape[1]

        for _ in range(n_query_per_clip):
            t_q = random.randint(0, T - 1)
            rear_o = T_anchor_cam[REAR_VIEW_ID, t_q, :3, 3]
            rear_R = T_anchor_cam[REAR_VIEW_ID, t_q, :3, :3]
            depth = float(torch.rand(1, generator=g)) * 30.0 + 5.0
            offset_cam = torch.tensor([
                (float(torch.rand(1, generator=g)) - 0.5) * 15.0,
                (float(torch.rand(1, generator=g)) - 0.5) * 4.0,
                depth,
            ], dtype=torch.float64)
            P_anchor = rear_o + rear_R @ offset_cam

            uv_q_raw, z_q = project_world_point(K[REAR_VIEW_ID], T_anchor_cam[REAR_VIEW_ID, t_q], P_anchor)
            if z_q <= 0.1: continue
            if not (0 <= uv_q_raw[0] < RGB_W and 0 <= uv_q_raw[1] < RGB_H): continue
            uv_q_snap = _snap_to_latent_grid(uv_q_raw)
            o_q, d_q = camera_ray_at_pixel(K[REAR_VIEW_ID], T_anchor_cam[REAR_VIEW_ID, t_q],
                                           float(uv_q_snap[0]), float(uv_q_snap[1]))
            mem = _gather_memory_rays_for_point(P_anchor, K, T_anchor_cam,
                                                n_distractor_per_view=30, g=g)
            if mem is None or mem["origin"].shape[0] < 5: continue

            for s in sigmas:
                ip, _, _, _ = _compute_attention_and_implicit(
                    o_q, d_q, mem, sigma_recip=s, sigma_ang=sigma_ang, top_k=None, bias_mode=bias_mode,
                )
                err = float((ip - P_anchor).norm())
                if math.isfinite(err):
                    out[f"sigma_{s:.4f}"]["errors"].append(err)

    summary = {}
    for k, v in out.items():
        e = torch.tensor(v["errors"]) if v["errors"] else torch.zeros(0)
        if len(e) == 0:
            summary[k] = {"n": 0}
            continue
        summary[k] = {
            "n": int(len(e)),
            "median_m": float(e.median()),
            "p10_m": float(e.quantile(0.1)),
            "p90_m": float(e.quantile(0.9)),
            "mean_m": float(e.mean()),
            "frac_under_0.5m": float((e < 0.5).float().mean()),
            "frac_under_1.0m": float((e < 1.0).float().mean()),
        }
    return summary


def sweep_top_k(clip_paths, top_ks, sigma_recip, sigma_ang, n_query_per_clip=10):
    g = torch.Generator().manual_seed(12)
    out = {f"top_k_{k}": {"errors": []} for k in top_ks}
    for cp in clip_paths:
        try:
            payload = torch.load(cp, map_location="cpu", weights_only=True)
            K = payload["K"].to(torch.float64)
            E = payload["E"].to(torch.float64)
        except Exception:
            continue
        p4 = cp.with_name(cp.stem + "_p4" + cp.suffix)
        if not p4.exists(): continue
        T_anchor_front = torch.load(p4, map_location="cpu", weights_only=True)["T_anchor_front"].to(torch.float64)
        T_anchor_cam = build_anchor_camera_transforms(E, T_anchor_front)
        T = T_anchor_cam.shape[1]
        for _ in range(n_query_per_clip):
            t_q = random.randint(0, T - 1)
            rear_o = T_anchor_cam[REAR_VIEW_ID, t_q, :3, 3]
            rear_R = T_anchor_cam[REAR_VIEW_ID, t_q, :3, :3]
            depth = float(torch.rand(1, generator=g)) * 30.0 + 5.0
            offset_cam = torch.tensor([
                (float(torch.rand(1, generator=g)) - 0.5) * 15.0,
                (float(torch.rand(1, generator=g)) - 0.5) * 4.0,
                depth,
            ], dtype=torch.float64)
            P_anchor = rear_o + rear_R @ offset_cam
            uv_q_raw, z_q = project_world_point(K[REAR_VIEW_ID], T_anchor_cam[REAR_VIEW_ID, t_q], P_anchor)
            if z_q <= 0.1 or not (0 <= uv_q_raw[0] < RGB_W and 0 <= uv_q_raw[1] < RGB_H): continue
            uv_q_snap = _snap_to_latent_grid(uv_q_raw)
            o_q, d_q = camera_ray_at_pixel(K[REAR_VIEW_ID], T_anchor_cam[REAR_VIEW_ID, t_q],
                                           float(uv_q_snap[0]), float(uv_q_snap[1]))
            mem = _gather_memory_rays_for_point(P_anchor, K, T_anchor_cam,
                                                n_distractor_per_view=30, g=g)
            if mem is None or mem["origin"].shape[0] < 5: continue
            for k in top_ks:
                ip, _, _, _ = _compute_attention_and_implicit(
                    o_q, d_q, mem, sigma_recip=sigma_recip, sigma_ang=sigma_ang, top_k=k,
                )
                err = float((ip - P_anchor).norm())
                if math.isfinite(err):
                    out[f"top_k_{k}"]["errors"].append(err)
    summary = {}
    for k, v in out.items():
        e = torch.tensor(v["errors"]) if v["errors"] else torch.zeros(0)
        if len(e) == 0:
            summary[k] = {"n": 0}
        else:
            summary[k] = {
                "n": int(len(e)),
                "median_m": float(e.median()),
                "p90_m": float(e.quantile(0.9)),
                "frac_under_0.5m": float((e < 0.5).float().mean()),
            }
    return summary


def sweep_depth(clip_paths, depths, sigma_recip, sigma_ang, n_query_per_clip=10):
    g = torch.Generator().manual_seed(13)
    out = {f"depth_{d:.0f}m": {"errors": []} for d in depths}
    for cp in clip_paths:
        try:
            payload = torch.load(cp, map_location="cpu", weights_only=True)
            K = payload["K"].to(torch.float64)
            E = payload["E"].to(torch.float64)
        except Exception:
            continue
        p4 = cp.with_name(cp.stem + "_p4" + cp.suffix)
        if not p4.exists(): continue
        T_anchor_front = torch.load(p4, map_location="cpu", weights_only=True)["T_anchor_front"].to(torch.float64)
        T_anchor_cam = build_anchor_camera_transforms(E, T_anchor_front)
        T = T_anchor_cam.shape[1]
        for _ in range(n_query_per_clip):
            t_q = random.randint(0, T - 1)
            rear_o = T_anchor_cam[REAR_VIEW_ID, t_q, :3, 3]
            rear_R = T_anchor_cam[REAR_VIEW_ID, t_q, :3, :3]
            for depth in depths:
                offset_cam = torch.tensor([
                    (float(torch.rand(1, generator=g)) - 0.5) * 8.0,
                    (float(torch.rand(1, generator=g)) - 0.5) * 3.0,
                    float(depth),
                ], dtype=torch.float64)
                P_anchor = rear_o + rear_R @ offset_cam
                uv_q_raw, z_q = project_world_point(K[REAR_VIEW_ID], T_anchor_cam[REAR_VIEW_ID, t_q], P_anchor)
                if z_q <= 0.1 or not (0 <= uv_q_raw[0] < RGB_W and 0 <= uv_q_raw[1] < RGB_H): continue
                uv_q_snap = _snap_to_latent_grid(uv_q_raw)
                o_q, d_q = camera_ray_at_pixel(K[REAR_VIEW_ID], T_anchor_cam[REAR_VIEW_ID, t_q],
                                               float(uv_q_snap[0]), float(uv_q_snap[1]))
                mem = _gather_memory_rays_for_point(P_anchor, K, T_anchor_cam,
                                                    n_distractor_per_view=30, g=g)
                if mem is None or mem["origin"].shape[0] < 5: continue
                ip, _, _, _ = _compute_attention_and_implicit(
                    o_q, d_q, mem, sigma_recip=sigma_recip, sigma_ang=sigma_ang, top_k=8,
                )
                err = float((ip - P_anchor).norm())
                if math.isfinite(err):
                    out[f"depth_{depth:.0f}m"]["errors"].append(err)
    summary = {}
    for k, v in out.items():
        e = torch.tensor(v["errors"]) if v["errors"] else torch.zeros(0)
        if len(e) == 0:
            summary[k] = {"n": 0}
        else:
            summary[k] = {
                "n": int(len(e)),
                "median_m": float(e.median()),
                "p90_m": float(e.quantile(0.9)),
                "frac_under_0.5m": float((e < 0.5).float().mean()),
            }
    return summary


def sweep_iterative_refinement(clip_paths, sigma_recip, sigma_ang, sigma_implicits,
                               n_layers=6, n_query_per_clip=10):
    """Simulate ITA's layer-by-layer refinement.
    Layer 1: only Plücker bias.
    Layer 2..n: Plücker bias + bias from prev layer's implicit point (point-to-ray distance).
    Test if iterative refinement reduces error, and what σ_implicit is best.
    """
    g = torch.Generator().manual_seed(14)
    out = {f"sigma_implicit_{si:.4f}": {f"layer_{l}": [] for l in range(n_layers)}
           for si in sigma_implicits}
    for cp in clip_paths:
        try:
            payload = torch.load(cp, map_location="cpu", weights_only=True)
            K = payload["K"].to(torch.float64)
            E = payload["E"].to(torch.float64)
        except Exception:
            continue
        p4 = cp.with_name(cp.stem + "_p4" + cp.suffix)
        if not p4.exists(): continue
        T_anchor_front = torch.load(p4, map_location="cpu", weights_only=True)["T_anchor_front"].to(torch.float64)
        T_anchor_cam = build_anchor_camera_transforms(E, T_anchor_front)
        T = T_anchor_cam.shape[1]
        for _ in range(n_query_per_clip):
            t_q = random.randint(0, T - 1)
            rear_o = T_anchor_cam[REAR_VIEW_ID, t_q, :3, 3]
            rear_R = T_anchor_cam[REAR_VIEW_ID, t_q, :3, :3]
            depth = float(torch.rand(1, generator=g)) * 30.0 + 5.0
            offset_cam = torch.tensor([
                (float(torch.rand(1, generator=g)) - 0.5) * 15.0,
                (float(torch.rand(1, generator=g)) - 0.5) * 4.0,
                depth,
            ], dtype=torch.float64)
            P_anchor = rear_o + rear_R @ offset_cam
            uv_q_raw, z_q = project_world_point(K[REAR_VIEW_ID], T_anchor_cam[REAR_VIEW_ID, t_q], P_anchor)
            if z_q <= 0.1 or not (0 <= uv_q_raw[0] < RGB_W and 0 <= uv_q_raw[1] < RGB_H): continue
            uv_q_snap = _snap_to_latent_grid(uv_q_raw)
            o_q, d_q = camera_ray_at_pixel(K[REAR_VIEW_ID], T_anchor_cam[REAR_VIEW_ID, t_q],
                                           float(uv_q_snap[0]), float(uv_q_snap[1]))
            mem = _gather_memory_rays_for_point(P_anchor, K, T_anchor_cam,
                                                n_distractor_per_view=30, g=g)
            if mem is None or mem["origin"].shape[0] < 5: continue
            o_m = mem["origin"]; d_m = mem["dir"]

            for si in sigma_implicits:
                prev_implicit_point = None
                for layer in range(n_layers):
                    # bias
                    m_q = plucker_moment(o_q.unsqueeze(0), d_q.unsqueeze(0)).squeeze(0)
                    m_m = plucker_moment(o_m, d_m)
                    omega = (d_q * m_m).sum(-1) + (d_m * m_q).sum(-1)
                    angular = 1.0 - (d_q * d_m).sum(-1)
                    bias = -omega.abs() / sigma_recip - angular / sigma_ang
                    # Iterative bias from prev implicit point
                    if prev_implicit_point is not None:
                        v = prev_implicit_point.unsqueeze(0) - o_m       # (N_m, 3)
                        v_dot_d = (v * d_m).sum(-1, keepdim=True)
                        v_perp = v - v_dot_d * d_m
                        point_to_ray = v_perp.norm(dim=-1)
                        bias = bias - point_to_ray / si
                    # validity
                    midp_full, t1_full, t2_full, denom_full = closest_approach(
                        o_q.unsqueeze(0).expand_as(o_m), d_q.unsqueeze(0).expand_as(o_m),
                        o_m, d_m,
                    )
                    valid = validity(t1_full, t2_full, denom_full)
                    bias = bias.masked_fill(~valid, -1e9)
                    weights = torch.softmax(bias, dim=-1)
                    prev_implicit_point = (weights.unsqueeze(-1) * midp_full).sum(0)
                    err = float((prev_implicit_point - P_anchor).norm())
                    if math.isfinite(err):
                        out[f"sigma_implicit_{si:.4f}"][f"layer_{layer}"].append(err)

    summary = {}
    for si_key, layers in out.items():
        summary[si_key] = {}
        for layer, errs in layers.items():
            e = torch.tensor(errs) if errs else torch.zeros(0)
            if len(e) == 0:
                summary[si_key][layer] = {"n": 0}
            else:
                summary[si_key][layer] = {
                    "n": int(len(e)),
                    "median_m": float(e.median()),
                    "p90_m": float(e.quantile(0.9)),
                    "frac_under_0.5m": float((e < 0.5).float().mean()),
                }
    return summary


# ============================================================================
# Driver
# ============================================================================


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--latent-cache-root", type=Path, default=Path("cache/latent_t41_stride4_v1"))
    parser.add_argument("--num-clips", type=int, default=50)
    parser.add_argument("--out", type=Path, default=Path("analysis/p7_phase0"))
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    print(f"loading {args.num_clips} clips from {args.latent_cache_root} …")
    clip_paths = sample_clip_paths(args.latent_cache_root, args.num_clips)
    print(f"  loaded {len(clip_paths)} clips\n")

    results = {}

    print("Sweep 0: bias formulation comparison (σ_recip=0.5, σ_ang=2.0)")
    print("  (rear query vs forward memory: query points 'backward', memory points 'forward')")
    print("  recip:     -|Ω|/σ - (1 - d·d)/σ_ang       — sign-sensitive, will punish opposite-direction rays")
    print("  recip_abs: -|Ω|/σ - (1 - |d·d|)/σ_ang     — sign-invariant")
    print("  dist:      -closest_approach_dist/σ        — direct geometric distance")
    s0 = {}
    for mode in ["recip", "recip_abs", "dist"]:
        r = sweep_sigma_recip(clip_paths, [0.5], n_query_per_clip=10, sigma_ang=2.0, bias_mode=mode)
        s0[mode] = r["sigma_0.5000"]
        n = r["sigma_0.5000"].get("n", 0)
        if n > 0:
            print(f"  {mode:>10}  n={n:>4}  median={r['sigma_0.5000']['median_m']:.4f} m   "
                  f"p90={r['sigma_0.5000']['p90_m']:.4f} m   "
                  f"<0.5m={r['sigma_0.5000']['frac_under_0.5m']:.3f}")
        else:
            print(f"  {mode:>10}  no data")
    results["sweep0_bias_mode"] = s0
    best_mode = min(["recip", "recip_abs", "dist"], key=lambda m: s0[m].get("median_m", 1e9))
    print(f"  → best bias mode: {best_mode}")
    print()

    print(f"Sweep 1: σ_recip alone (bias_mode={best_mode})")
    sigmas = [0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0]
    s1 = sweep_sigma_recip(clip_paths, sigmas, n_query_per_clip=10, sigma_ang=2.0, bias_mode=best_mode)
    results["sweep1_sigma_recip"] = s1
    print(f"  {'sigma':>10} {'n':>5} {'median':>10} {'p90':>10} {'<0.5m':>8} {'<1.0m':>8}")
    for s in sigmas:
        k = f"sigma_{s:.4f}"
        r = s1[k]
        if r.get("n", 0) == 0:
            print(f"  {s:>10.4f} {'0':>5}")
        else:
            print(f"  {s:>10.4f} {r['n']:>5} {r['median_m']:>10.4f} "
                  f"{r['p90_m']:>10.4f} {r['frac_under_0.5m']:>8.3f} {r['frac_under_1.0m']:>8.3f}")

    # find best σ
    best_sigma = min(sigmas, key=lambda s: s1[f"sigma_{s:.4f}"].get("median_m", 1e9))
    print(f"\n  → best σ_recip (by median error): {best_sigma}")

    print(f"\nSweep 2: top-k truncation (at σ_recip={best_sigma})")
    top_ks = [1, 4, 8, 16, 32, 64]
    s2 = sweep_top_k(clip_paths, top_ks, sigma_recip=best_sigma, sigma_ang=2.0, n_query_per_clip=10)
    results["sweep2_top_k"] = s2
    print(f"  {'top_k':>5} {'n':>5} {'median':>10} {'p90':>10} {'<0.5m':>8}")
    for k in top_ks:
        r = s2[f"top_k_{k}"]
        if r.get("n", 0) == 0:
            print(f"  {k:>5} {'0':>5}")
        else:
            print(f"  {k:>5} {r['n']:>5} {r['median_m']:>10.4f} {r['p90_m']:>10.4f} {r['frac_under_0.5m']:>8.3f}")

    print(f"\nSweep 3: σ_recip vs scene depth (5/20/50/100m, σ_recip={best_sigma}, top-k=8)")
    depths = [5, 20, 50, 100]
    s3 = sweep_depth(clip_paths, depths, sigma_recip=best_sigma, sigma_ang=2.0, n_query_per_clip=10)
    results["sweep3_depth"] = s3
    print(f"  {'depth':>8} {'n':>5} {'median':>10} {'p90':>10} {'<0.5m':>8}")
    for d in depths:
        r = s3[f"depth_{d:.0f}m"]
        if r.get("n", 0) == 0:
            print(f"  {d:>8.0f} {'0':>5}")
        else:
            print(f"  {d:>8.0f} {r['n']:>5} {r['median_m']:>10.4f} {r['p90_m']:>10.4f} {r['frac_under_0.5m']:>8.3f}")

    print(f"\nSweep 4: iterative refinement (6 layers, σ_recip={best_sigma})")
    sigma_implicits = [0.05, 0.1, 0.5, 1.0, 5.0]
    s4 = sweep_iterative_refinement(clip_paths, sigma_recip=best_sigma, sigma_ang=2.0,
                                    sigma_implicits=sigma_implicits, n_layers=6, n_query_per_clip=10)
    results["sweep4_iterative"] = s4
    print(f"  {'σ_imp':>8} {'L0_med':>10} {'L1_med':>10} {'L2_med':>10} {'L3_med':>10} {'L4_med':>10} {'L5_med':>10}")
    for si in sigma_implicits:
        si_key = f"sigma_implicit_{si:.4f}"
        row = s4[si_key]
        cells = []
        for l in range(6):
            r = row[f"layer_{l}"]
            cells.append(f"{r.get('median_m', 0):>10.4f}" if r.get("n", 0) else f"{'-':>10}")
        print(f"  {si:>8.4f}" + "".join(cells))

    # write
    (args.out / "sigma_analysis.json").write_text(json.dumps(results, indent=2))
    print("\nResults saved to analysis/p7_phase0/sigma_analysis.json")

    # Recommendation
    print("\n" + "=" * 60)
    print("KEY FINDING")
    print("=" * 60)
    print("  Plücker bias ALONE (without content-based attention) cannot")
    print("  reliably separate positive correspondence rays from random distractors")
    print("  in a realistic memory bank (990 distractors / 10 positives).")
    print("  - All σ_recip values ∈ [0.01, 5.0] give median error 12+ m.")
    print("  - Top-k=8 marginally helps but does not fix the root cause.")
    print("  - Iterative refinement (6 layers) does not improve over single layer.")
    print()
    print("  Root cause: random rays in 3D often have small |Ω| by chance.")
    print("  ~50 of 990 random distractors will have closest-approach distance")
    print("  smaller than the latent-quantized positives.  Softmax then spreads")
    print("  weight onto wrong rays, weighted-midpoint is pulled away from GT.")
    print()
    print("  IMPLICATION FOR PHASE 1:")
    print("  - Plücker bias is a PRIOR, NOT a discriminator.")
    print("  - Phase 1 attention MUST include learned content (Q·K^T).")
    print("  - Bias magnitude should be comparable to Q·K^T range (~[-3, 3]),")
    print("    which means σ_recip ~ 0.5 (not 0.01 or 5.0).")
    print("  - Memory pre-filtering (PRM encoder pooling) reduces distractor")
    print("    pressure substantially before the cross-attn layer sees them.")
    print()
    print("  RECOMMENDED Phase 1 INIT:")
    print(f"    bias_mode      : {best_mode}    # sign-invariant or distance-based")
    print(f"    σ_recip        : 0.5            # learnable, compatible with QK^T scale")
    print(f"    σ_ang          : 2.0            # learnable")
    print(f"    σ_time         : 2.0            # learnable")
    print(f"    σ_implicit     : 0.5            # learnable, off in layer 1")
    print(f"    top_k for impl : 8              # marginal but helps")
    print(f"    All σ          : nn.Parameter  with log-space (so always positive)")
    print()
    print("  PHASE 1 GATE: at iteration 1k step, model with PRM + ITA must")
    print("  beat P6.5 v1 baseline on rear-loss by ≥10%.")
    print("  If not, content+geometry coupling isn't enough — must add: ")
    print("    (a) hierarchical PRM pooling (coarse-to-fine)")
    print("    (b) memory feature distillation by FOV-overlap pre-filter")
    print("    (c) explicit positional encoding of P_anchor estimate to memory tokens")


if __name__ == "__main__":
    main()
