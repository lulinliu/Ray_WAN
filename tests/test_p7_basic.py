"""P7 basic unit tests.  Runs without GPU; uses small mock inputs."""
from __future__ import annotations

import pytest
import torch

from ray_wan.models.plucker_geometry import (
    closest_approach,
    compute_plucker_grid,
    build_anchor_camera_transforms,
    plucker_moment,
    plucker_reciprocal_product,
    validity_mask,
)
from ray_wan.models.plucker_ray_memory import PluckerMemory, PluckerRayMemoryEncoder
from ray_wan.models.plucker_cross_attention import ITALayer, compute_target_view_rays


# ─────────── plucker_geometry sanity ───────────


def test_plucker_intersection_implies_zero_omega():
    """Two rays through known P should have Ω ≈ 0."""
    P = torch.tensor([[10.0, 0.0, 30.0]])
    o1 = torch.tensor([[0.0, 0.0, 0.0]])
    o2 = torch.tensor([[1.0, 0.0, 0.0]])
    d1 = (P - o1) / (P - o1).norm(dim=-1, keepdim=True)
    d2 = (P - o2) / (P - o2).norm(dim=-1, keepdim=True)
    m1 = plucker_moment(o1, d1)
    m2 = plucker_moment(o2, d2)
    omega = plucker_reciprocal_product(d1, m1, d2, m2)
    assert omega.abs().max() < 1e-5


def test_closest_approach_recovers_known_point():
    P = torch.tensor([[10.0, 0.0, 30.0]])
    o1 = torch.tensor([[0.0, 0.0, 0.0]])
    o2 = torch.tensor([[1.0, 0.0, 0.0]])
    d1 = (P - o1) / (P - o1).norm(dim=-1, keepdim=True)
    d2 = (P - o2) / (P - o2).norm(dim=-1, keepdim=True)
    midp, t1, t2, denom = closest_approach(o1, d1, o2, d2)
    # fp32 precision; ~4mm error at 30m depth is fine
    assert (midp - P).norm() < 1e-2


def test_validity_mask_flags_parallel():
    o1 = torch.tensor([[0.0, 0.0, 0.0]])
    d1 = torch.tensor([[0.0, 0.0, 1.0]])
    o2 = torch.tensor([[1.0, 0.0, 0.0]])
    d2 = torch.tensor([[0.0, 0.0, 1.0]])  # parallel
    _, t1, t2, denom = closest_approach(o1, d1, o2, d2)
    assert not validity_mask(t1, t2, denom)[0]


def test_compute_plucker_grid_shapes():
    K = torch.zeros(1, 6, 3, 3); K[..., 0, 0] = 400; K[..., 1, 1] = 400
    K[..., 0, 2] = 416; K[..., 1, 2] = 240; K[..., 2, 2] = 1
    E_rig = torch.eye(4).expand(1, 6, 4, 4).contiguous()
    T_anchor_front = torch.eye(4).expand(1, 11, 4, 4).contiguous()
    T_cam = build_anchor_camera_transforms(E_rig, T_anchor_front)
    o, d, m = compute_plucker_grid(K, T_cam, h_lat=15, w_lat=26)
    assert o.shape == (1, 6, 11, 15, 26, 3)
    assert d.shape == (1, 6, 11, 15, 26, 3)
    assert m.shape == (1, 6, 11, 15, 26, 3)
    # |d| ≈ 1
    assert torch.allclose(d.norm(dim=-1), torch.ones_like(d.norm(dim=-1)), atol=1e-4)


# ─────────── PRM encoder ───────────


def test_prm_encoder_zero_init():
    enc = PluckerRayMemoryEncoder().to(torch.float32)
    z_input = torch.randn(1, 3, 16, 11, 60, 104)
    K = torch.zeros(1, 3, 3, 3); K[..., 0, 0] = 400; K[..., 1, 1] = 400
    K[..., 0, 2] = 416; K[..., 1, 2] = 240; K[..., 2, 2] = 1
    E_rig = torch.eye(4).expand(1, 3, 4, 4).contiguous()
    T_anchor_front = torch.eye(4).expand(1, 11, 4, 4).contiguous()
    T_anchor_full = build_anchor_camera_transforms(
        torch.eye(4).expand(1, 6, 4, 4).contiguous(), T_anchor_front,
    )
    T_anchor_input = T_anchor_full[:, :3]
    M = enc(z_input, K, E_rig, T_anchor_input)
    assert M.feat.shape == (1, 12870, 1536)
    # Zero-init: all features should be 0 at init
    assert M.feat.abs().max() == 0


# ─────────── ITA layer ───────────


def test_ita_layer_zero_init_output():
    """Out_proj is zero-init → output is 0 at __init__."""
    ita = ITALayer().to(torch.float32)
    L_q, L_m, dim = 100, 200, 1536
    target_hidden = torch.randn(1, L_q, dim)
    o_q = torch.randn(1, L_q, 3)
    d_q = torch.nn.functional.normalize(torch.randn(1, L_q, 3), dim=-1)
    t_q = torch.zeros(1, L_q, dtype=torch.long)
    M = PluckerMemory(
        origin=torch.randn(1, L_m, 3),
        direction=torch.nn.functional.normalize(torch.randn(1, L_m, 3), dim=-1),
        moment=torch.randn(1, L_m, 3),
        time=torch.zeros(1, L_m, dtype=torch.long),
        feat=torch.randn(1, L_m, dim),
        scene_flow=torch.zeros(1, L_m, 3),
    )
    out, p = ita(target_hidden, o_q, d_q, t_q, M, prev_implicit_point=None)
    assert out.shape == (1, L_q, dim)
    assert p.shape == (1, L_q, 3)
    assert out.abs().max() == 0  # zero-init


def test_ita_layer_with_prev_implicit_point():
    """Accept prev_implicit_point and return new one."""
    ita = ITALayer().to(torch.float32)
    L_q, L_m, dim = 50, 100, 1536
    target_hidden = torch.randn(1, L_q, dim)
    o_q = torch.randn(1, L_q, 3)
    d_q = torch.nn.functional.normalize(torch.randn(1, L_q, 3), dim=-1)
    t_q = torch.zeros(1, L_q, dtype=torch.long)
    M = PluckerMemory(
        origin=torch.randn(1, L_m, 3),
        direction=torch.nn.functional.normalize(torch.randn(1, L_m, 3), dim=-1),
        moment=torch.randn(1, L_m, 3),
        time=torch.zeros(1, L_m, dtype=torch.long),
        feat=torch.randn(1, L_m, dim),
        scene_flow=torch.zeros(1, L_m, 3),
    )
    out, p = ita(target_hidden, o_q, d_q, t_q, M, prev_implicit_point=None)
    out2, p2 = ita(target_hidden, o_q, d_q, t_q, M, prev_implicit_point=p)
    assert p2.shape == p.shape


def test_ita_layer_backward():
    ita = ITALayer().to(torch.float32)
    L_q, L_m, dim = 30, 50, 1536
    target_hidden = torch.randn(1, L_q, dim, requires_grad=True)
    o_q = torch.randn(1, L_q, 3)
    d_q = torch.nn.functional.normalize(torch.randn(1, L_q, 3), dim=-1)
    t_q = torch.zeros(1, L_q, dtype=torch.long)
    M = PluckerMemory(
        origin=torch.randn(1, L_m, 3),
        direction=torch.nn.functional.normalize(torch.randn(1, L_m, 3), dim=-1),
        moment=torch.randn(1, L_m, 3),
        time=torch.zeros(1, L_m, dtype=torch.long),
        feat=torch.randn(1, L_m, dim),
        scene_flow=torch.zeros(1, L_m, 3),
    )
    out, _ = ita(target_hidden, o_q, d_q, t_q, M)
    loss = out.sum()
    loss.backward()
    # Even with zero-init out_proj, gradient should not error.  q_proj.grad is 0 because chain rule
    # through zero out_proj.  But out_proj's grad must be non-trivial wrt input.
    assert ita.out_proj.weight.grad is not None


# ─────────── Sigma clipping ───────────


def test_log_sigma_clipping():
    ita = ITALayer().to(torch.float32)
    # Manually set extreme values
    with torch.no_grad():
        ita.log_sigma_recip.fill_(-100.0)  # would map to ~0
        ita.log_sigma_time.fill_(100.0)    # would map to inf
    sr, st, si = ita._clipped_sigmas()
    # After clipping to [log(0.01), log(20)]
    assert sr.item() >= 0.005   # 0.01 minus epsilon
    assert st.item() <= 25.0    # 20 plus epsilon


# ─────────── compute_target_view_rays ───────────


def test_compute_target_view_rays_shapes():
    K = torch.zeros(1, 3, 3); K[..., 0, 0] = 400; K[..., 1, 1] = 400
    K[..., 0, 2] = 416; K[..., 1, 2] = 240; K[..., 2, 2] = 1
    T_anchor = torch.eye(4).expand(1, 11, 4, 4).contiguous()
    o, d, t = compute_target_view_rays(K, T_anchor, h_lat=30, w_lat=52)
    assert o.shape == (1, 11 * 30 * 52, 3)
    assert d.shape == (1, 11 * 30 * 52, 3)
    assert t.shape == (1, 11 * 30 * 52)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
