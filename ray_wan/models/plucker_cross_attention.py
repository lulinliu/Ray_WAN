"""P7 Implicit Triangulation via Attention (ITA) layer.

A cross-attention block where:
  Q     = target view's hidden tokens (rear stream after some main DiT layer)
  K, V  = PluckerMemory feat
  bias  = closest-approach distance (Plücker geometry) + temporal + (optionally)
          point-to-ray distance from the previous layer's implicit 3D point estimate

Each forward returns:
  out                 — delta tensor to be residual-added to target stream
  new_implicit_point  — (B, L_q, 3) emergent 3D point estimate for next layer's bias
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ray_wan.models.plucker_geometry import (
    closest_approach,
    plucker_moment,
    point_to_ray_distance,
    validity_mask,
)
from ray_wan.models.plucker_ray_memory import PluckerMemory


# Clip range for log_sigma (avoid runaway during training)
LOG_SIGMA_CLIP_MIN = math.log(0.01)
LOG_SIGMA_CLIP_MAX = math.log(20.0)


class ITALayer(nn.Module):
    """Implicit Triangulation via Attention.

    Bias terms (all in score space, additive to standard QK^T / sqrt(d_per_head)):
      bias_recip    = -|Ω(L_q, L_k)| / sin(θ) / σ_recip      # closest-approach distance
      bias_time     = -|t_q - t_k| / σ_time
      bias_implicit = -dist(prev_3D_point, ray_k) / σ_implicit  (only when prev_3D_point present)
    Plus front-of-camera + non-parallel + non-far-away validity mask.
    """
    def __init__(
        self,
        dim: int = 1536,
        num_heads: int = 12,
        sigma_recip_init: float = 0.5,
        sigma_time_init: float = 2.0,
        sigma_implicit_init: float = 0.5,
        top_k_for_implicit_point: int = 8,
        query_chunk_size: int = 2048,        # process Q in chunks to bound peak memory
    ):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim {dim} not divisible by num_heads {num_heads}")
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        self.top_k = int(top_k_for_implicit_point)

        self.query_chunk_size = int(query_chunk_size)
        self.q_proj = nn.Linear(dim, dim)
        self.kv_proj = nn.Linear(dim, 2 * dim)
        self.out_proj = nn.Linear(dim, dim)

        # log-space σ so we can train without sign worries.  Clipped each forward.
        self.log_sigma_recip = nn.Parameter(torch.tensor(math.log(sigma_recip_init)))
        self.log_sigma_time = nn.Parameter(torch.tensor(math.log(sigma_time_init)))
        self.log_sigma_implicit = nn.Parameter(torch.tensor(math.log(sigma_implicit_init)))

        # ControlNet-style zero init: train-time-zero contribution at step 0.
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def _clipped_sigmas(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sr = self.log_sigma_recip.clamp(LOG_SIGMA_CLIP_MIN, LOG_SIGMA_CLIP_MAX).exp()
        st = self.log_sigma_time.clamp(LOG_SIGMA_CLIP_MIN, LOG_SIGMA_CLIP_MAX).exp()
        si = self.log_sigma_implicit.clamp(LOG_SIGMA_CLIP_MIN, LOG_SIGMA_CLIP_MAX).exp()
        return sr, st, si

    @staticmethod
    def _ita_bias_chunk(
        d_q_c: torch.Tensor, o_q_c: torch.Tensor, t_q_c: torch.Tensor,
        d_k: torch.Tensor, o_k: torch.Tensor, m_k: torch.Tensor, t_k: torch.Tensor,
        ok_dot_dk: torch.Tensor,                            # (B, 1, L_m)  precomputed
        sigma_recip: torch.Tensor, sigma_time: torch.Tensor, sigma_implicit: torch.Tensor,
        prev_implicit_point_c: torch.Tensor | None,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute bias and validity for a chunk of queries (B, L_chunk, L_m)."""
        # m_q for chunk
        m_q_c = torch.cross(o_q_c, d_q_c, dim=-1)                                 # (B, L_chunk, 3)
        # omega
        omega = torch.bmm(d_q_c, m_k.transpose(1, 2)) + torch.bmm(m_q_c, d_k.transpose(1, 2))
        cos_dd = torch.bmm(d_q_c, d_k.transpose(1, 2))                            # (B, L_chunk, L_m)
        sin2 = (1 - cos_dd * cos_dd).clamp_min(1e-3)
        closest_dist = omega.abs() / sin2.sqrt()
        bias_geom = -closest_dist / sigma_recip
        # temporal
        delta_t = (t_q_c.unsqueeze(2) - t_k.unsqueeze(1)).abs().to(dtype)
        bias_time = -delta_t / sigma_time
        # implicit point bias
        if prev_implicit_point_c is not None:
            P = prev_implicit_point_c.to(dtype)                                   # (B, L_chunk, 3)
            P_dot_dk = torch.bmm(P, d_k.transpose(1, 2))
            v_dot_d = P_dot_dk - ok_dot_dk
            P_sq = (P * P).sum(-1, keepdim=True)
            ok_sq = (o_k * o_k).sum(-1, keepdim=True).transpose(1, 2)
            P_dot_ok = torch.bmm(P, o_k.transpose(1, 2))
            v_sq = P_sq - 2 * P_dot_ok + ok_sq
            v_perp_sq = (v_sq - v_dot_d * v_dot_d).clamp_min(0.0)
            ptr_dist = v_perp_sq.sqrt()
            bias_impl = -ptr_dist / sigma_implicit
        else:
            bias_impl = 0.0
        # validity: t_q, t_k
        oq_dot_dq = (o_q_c * d_q_c).sum(-1, keepdim=True)
        ok_dot_dq = torch.bmm(d_q_c, o_k.transpose(1, 2))
        e1 = oq_dot_dq - ok_dot_dq
        oq_dot_dk = torch.bmm(o_q_c, d_k.transpose(1, 2))
        e2 = oq_dot_dk - ok_dot_dk
        denom_safe = sin2.clamp_min(1e-6)
        t_q = (cos_dd * e2 - e1) / denom_safe
        t_k_param = (e2 - cos_dd * e1) / denom_safe
        valid = (sin2 > 1e-3) & (t_q > 0) & (t_k_param > 0) & \
                (t_q.abs() < 200.0) & (t_k_param.abs() < 200.0)
        bias = (bias_geom + bias_time + bias_impl).masked_fill(~valid, -1e4)
        # return bias and (t_q, t_k_param) for top-k midpoint computation
        return bias, t_q, t_k_param, valid

    def _attn_chunk(
        self,
        Q_chunk: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
        bias_chunk: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        score = (Q_chunk @ K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        score = score + bias_chunk.unsqueeze(1)
        attn = F.softmax(score, dim=-1)
        out = attn @ V
        attn_avg = attn.mean(dim=1)
        return out, attn_avg

    @staticmethod
    def _ita_bias_chunk_with_flow(
        d_q_c: torch.Tensor, o_q_c: torch.Tensor, t_q_c: torch.Tensor,
        d_k: torch.Tensor, o_k_orig: torch.Tensor, scene_flow: torch.Tensor, t_k: torch.Tensor,
        d_q_dot_m_k_eff: torch.Tensor,                                            # (B, L_c, L_m)
        ok_dot_dk_eff: torch.Tensor,                                              # (B, L_c, L_m)
        delta_t_c: torch.Tensor,                                                  # (B, L_c, L_m)
        sigma_recip: torch.Tensor, sigma_time: torch.Tensor, sigma_implicit: torch.Tensor,
        prev_implicit_point_c: torch.Tensor | None,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Bias + validity for a chunk of queries with scene-flow-aware closest-approach.
        The memory ray's effective origin is o_k_orig + delta_t * scene_flow.

        Returns (bias, t_q_pair, t_k_pair, valid).
        """
        # cos(θ) and sin² unchanged by translating o_k
        cos_dd = torch.bmm(d_q_c, d_k.transpose(1, 2))                            # (B, L_c, L_m)
        sin2 = (1 - cos_dd * cos_dd).clamp_min(1e-3)
        # Plücker reciprocal product with effective m_k:
        # omega_eff = d_q · m_k_eff + d_k · m_q
        m_q_c = torch.cross(o_q_c, d_q_c, dim=-1)                                 # (B, L_c, 3)
        d_k_dot_m_q = torch.bmm(m_q_c, d_k.transpose(1, 2))                       # (B, L_c, L_m)
        omega = d_q_dot_m_k_eff + d_k_dot_m_q                                      # (B, L_c, L_m)
        closest_dist = omega.abs() / sin2.sqrt()
        bias_geom = -closest_dist / sigma_recip
        # temporal bias
        bias_time = -delta_t_c.abs() / sigma_time
        # implicit point bias
        if prev_implicit_point_c is not None:
            P = prev_implicit_point_c.to(dtype)
            # Use ORIGINAL o_k for point-to-ray distance (sf correction would double-count).
            P_dot_dk = torch.bmm(P, d_k.transpose(1, 2))
            ok_dot_dk_orig = (o_k_orig * d_k).sum(-1, keepdim=True).transpose(1, 2)
            v_dot_d = P_dot_dk - ok_dot_dk_orig
            P_sq = (P * P).sum(-1, keepdim=True)
            ok_sq = (o_k_orig * o_k_orig).sum(-1, keepdim=True).transpose(1, 2)
            P_dot_ok = torch.bmm(P, o_k_orig.transpose(1, 2))
            v_sq = P_sq - 2 * P_dot_ok + ok_sq
            v_perp_sq = (v_sq - v_dot_d * v_dot_d).clamp_min(0.0)
            ptr_dist = v_perp_sq.sqrt()
            bias_impl = -ptr_dist / sigma_implicit
        else:
            bias_impl = 0.0

        # Validity: t_q, t_k_pair on the EFFECTIVE memory ray (origin o_k + dt*sf).
        # e1 = d_q · (o_q - o_k_eff) = d_q·o_q - d_q·(o_k + dt·sf)
        oq_dot_dq = (o_q_c * d_q_c).sum(-1, keepdim=True)
        ok_orig_dot_dq = torch.bmm(d_q_c, o_k_orig.transpose(1, 2))
        sf_dot_dq = torch.bmm(d_q_c, scene_flow.transpose(1, 2))                    # (B, L_c, L_m)
        e1 = oq_dot_dq - ok_orig_dot_dq - delta_t_c * sf_dot_dq
        # e2 = d_k · (o_q - o_k_eff) = d_k·o_q - ok_dot_dk_eff
        oq_dot_dk = torch.bmm(o_q_c, d_k.transpose(1, 2))
        e2 = oq_dot_dk - ok_dot_dk_eff
        denom_safe = sin2.clamp_min(1e-6)
        t_q = (cos_dd * e2 - e1) / denom_safe
        t_k_param = (e2 - cos_dd * e1) / denom_safe
        valid = (sin2 > 1e-3) & (t_q > 0) & (t_k_param > 0) & \
                (t_q.abs() < 200.0) & (t_k_param.abs() < 200.0)
        bias = (bias_geom + bias_time + bias_impl).masked_fill(~valid, -1e4)
        return bias, t_q, t_k_param, valid

    def forward(
        self,
        target_hidden: torch.Tensor,    # (B, L_q, dim)  rear target stream tokens
        target_origin: torch.Tensor,    # (B, L_q, 3)
        target_dir: torch.Tensor,       # (B, L_q, 3)  unit
        target_time: torch.Tensor,      # (B, L_q)  long
        memory: PluckerMemory,          # PRM bank
        prev_implicit_point: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward.

        Chunked-Q attention: process Q in slices of `query_chunk_size` to bound peak memory.
        Within a chunk, full attention matrix is (B, H, L_chunk, L_m); softmax + value happen
        chunk-by-chunk, so peak memory ∝ L_chunk · L_m × heads, not L_q · L_m × heads.
        """
        B, L_q, D = target_hidden.shape
        L_m = memory.feat.shape[1]
        device = target_hidden.device
        dtype = target_hidden.dtype

        # Project Q, K, V
        Q = self.q_proj(target_hidden).view(B, L_q, self.num_heads, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(memory.feat.to(dtype)).view(B, L_m, 2, self.num_heads, self.head_dim)
        K = kv[:, :, 0].transpose(1, 2)
        V = kv[:, :, 1].transpose(1, 2)
        # Q, K, V: (B, num_heads, L, head_dim)

        # ─── Plücker rays (memory side, full) ───
        d_q_full = target_dir.to(dtype)                                                # (B, L_q, 3)
        o_q_full = target_origin.to(dtype)                                             # (B, L_q, 3)
        d_k = memory.direction.to(device=device, dtype=dtype)                          # (B, L_m, 3)
        m_k_orig = memory.moment.to(device=device, dtype=dtype)                        # (B, L_m, 3)
        o_k_orig = memory.origin.to(device=device, dtype=dtype)                        # (B, L_m, 3)
        scene_flow = memory.scene_flow.to(device=device, dtype=dtype)                  # (B, L_m, 3)
        sigma_recip, sigma_time, sigma_implicit = self._clipped_sigmas()
        t_k_mem = memory.time.to(device=device)                                        # (B, L_m)
        t_q_mem = target_time.to(device=device)                                        # (B, L_q)

        # ─── Chunked: compute bias + attention + per-chunk top-k midpoints ───
        chunk = max(1, self.query_chunk_size)
        out_chunks: list[torch.Tensor] = []
        midp_chunks: list[torch.Tensor] = []
        for q_start in range(0, L_q, chunk):
            q_end = min(q_start + chunk, L_q)
            d_q_c = d_q_full[:, q_start:q_end]                                          # (B, L_c, 3)
            o_q_c = o_q_full[:, q_start:q_end]
            t_q_c = t_q_mem[:, q_start:q_end]
            L_c = q_end - q_start

            # Apply scene flow: for each (query at t_q, memory at t_k), the memory's
            # effective origin shifts by (t_q - t_k) * scene_flow.  This makes the
            # closest-approach computation aware of dynamic objects.
            #   delta_t shape: (B, L_c, L_m).  scene_flow: (B, L_m, 3).
            #   o_k_effective: (B, L_c, L_m, 3) — but that's what we want to AVOID.
            # Trick: compute the bmm-able quantities WITHOUT forming (L_c, L_m, 3).
            # For closest_approach with shifted o_k, we need:
            #   ok_eff = o_k + (t_q - t_k) * scene_flow
            # Since (t_q - t_k) is per-pair scalar, we need 4D tensor or per-(L_c, L_m) chunked compute.
            # Compromise: compute per-pair correction terms efficiently.
            delta_t_c = (t_q_c.unsqueeze(2) - t_k_mem.unsqueeze(1)).to(dtype)            # (B, L_c, L_m)
            # ok_dot_dk_eff = ok·dk + (t_q-t_k) * (sf · dk)
            sf_dot_dk = (scene_flow * d_k).sum(-1, keepdim=True).transpose(1, 2)         # (B, 1, L_m)
            ok_dot_dk_eff = (o_k_orig * d_k).sum(-1, keepdim=True).transpose(1, 2) \
                            + delta_t_c * sf_dot_dk                                      # (B, L_c, L_m)
            # m_k_eff = (o_k + dt * sf) × d_k = o_k × d_k + dt * (sf × d_k)
            sf_cross_dk = torch.cross(scene_flow, d_k, dim=-1)                            # (B, L_m, 3)
            # Build "pair-conditional moment dot d_q":  d_q · m_k_eff
            # = d_q · m_k_orig + dt * (d_q · (sf × d_k))
            d_q_dot_m_k_orig = torch.bmm(d_q_c, m_k_orig.transpose(1, 2))                # (B, L_c, L_m)
            d_q_dot_sf_cross_dk = torch.bmm(d_q_c, sf_cross_dk.transpose(1, 2))          # (B, L_c, L_m)
            d_q_dot_m_k_eff = d_q_dot_m_k_orig + delta_t_c * d_q_dot_sf_cross_dk

            prev_ip_c = None if prev_implicit_point is None else prev_implicit_point[:, q_start:q_end]

            bias_c, t_q_pair, t_k_pair, valid_c = self._ita_bias_chunk_with_flow(
                d_q_c, o_q_c, t_q_c, d_k, o_k_orig, scene_flow, t_k_mem,
                d_q_dot_m_k_eff=d_q_dot_m_k_eff,
                ok_dot_dk_eff=ok_dot_dk_eff,
                delta_t_c=delta_t_c,
                sigma_recip=sigma_recip, sigma_time=sigma_time, sigma_implicit=sigma_implicit,
                prev_implicit_point_c=prev_ip_c, dtype=dtype,
            )
            # attention chunk
            Q_chunk = Q[:, :, q_start:q_end, :]
            out_c, attn_c = self._attn_chunk(Q_chunk, K, V, bias_c)
            out_chunks.append(out_c)

            # ─── compute implicit-point midpoint for this chunk via top-k ───
            top_w, top_idx = attn_c.topk(min(self.top_k, attn_c.shape[-1]), dim=-1)     # (B, L_c, k)
            idx_e = top_idx.unsqueeze(-1).expand(-1, -1, -1, 3)
            d_k_e = d_k.unsqueeze(1).expand(-1, L_c, -1, -1)
            o_k_e = o_k_orig.unsqueeze(1).expand(-1, L_c, -1, -1)
            sf_e = scene_flow.unsqueeze(1).expand(-1, L_c, -1, -1)
            d_k_top = torch.gather(d_k_e, dim=2, index=idx_e)                            # (B, L_c, k, 3)
            o_k_top = torch.gather(o_k_e, dim=2, index=idx_e)
            sf_top = torch.gather(sf_e, dim=2, index=idx_e)
            dt_top = torch.gather(delta_t_c, dim=2, index=top_idx)                       # (B, L_c, k)
            o_k_eff_top = o_k_top + dt_top.unsqueeze(-1) * sf_top                        # apply scene flow
            t_q_top = torch.gather(t_q_pair, dim=2, index=top_idx)
            t_k_top = torch.gather(t_k_pair, dim=2, index=top_idx)
            v_top = torch.gather(valid_c, dim=2, index=top_idx)
            P_q_c = o_q_c.unsqueeze(2) + t_q_top.unsqueeze(-1) * d_q_c.unsqueeze(2)
            P_k_c = o_k_eff_top + t_k_top.unsqueeze(-1) * d_k_top
            midp_c = (P_q_c + P_k_c) * 0.5
            weights_c = top_w * v_top.to(top_w.dtype)
            weights_c = weights_c / weights_c.sum(-1, keepdim=True).clamp_min(1e-6)
            implicit_pts_c = (weights_c.unsqueeze(-1) * midp_c).sum(-2)                  # (B, L_c, 3)
            midp_chunks.append(implicit_pts_c)
            del bias_c, t_q_pair, t_k_pair, valid_c, attn_c, top_w, top_idx
            del d_k_e, o_k_e, sf_e, d_k_top, o_k_top, sf_top, P_q_c, P_k_c, midp_c
            del delta_t_c, ok_dot_dk_eff, d_q_dot_m_k_eff, d_q_dot_m_k_orig, d_q_dot_sf_cross_dk

        out = torch.cat(out_chunks, dim=2)                                              # (B, H, L_q, D_h)
        out = out.transpose(1, 2).reshape(B, L_q, D)
        out = self.out_proj(out)                                                        # zero-init
        new_implicit_point = torch.cat(midp_chunks, dim=1)                              # (B, L_q, 3)
        # Return un-detached: caller decides whether to detach for next-layer feedback
        # or keep the gradient path for downstream cycle loss.
        return out, new_implicit_point


def compute_target_view_rays(
    K_target: torch.Tensor,             # (B, 3, 3)
    T_anchor_target: torch.Tensor,      # (B, T, 4, 4)  target cam-to-anchor per frame
    h_lat: int, w_lat: int,
    rgb_h: int = 480, rgb_w: int = 832,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute Plücker rays for a single target view's per-token positions.

    Returns origin, direction, time_idx — each shape:
      origin    : (B, T*h_lat*w_lat, 3)
      direction : (B, T*h_lat*w_lat, 3)
      time_idx  : (B, T*h_lat*w_lat)  long
    """
    from ray_wan.models.plucker_geometry import compute_plucker_grid as _grid
    # Repurpose compute_plucker_grid by faking V=1
    K_e = K_target.unsqueeze(1)                                  # (B, 1, 3, 3)
    T_e = T_anchor_target.unsqueeze(1)                           # (B, 1, T, 4, 4)
    o, d, _m = _grid(K_e, T_e, h_lat=h_lat, w_lat=w_lat, rgb_h=rgb_h, rgb_w=rgb_w)
    # o, d: (B, 1, T, h_lat, w_lat, 3)
    B, _, T, H, W, _ = o.shape
    N = T * H * W
    o_flat = o.reshape(B, N, 3)
    d_flat = d.reshape(B, N, 3)
    time_grid = torch.arange(T, device=o.device).view(1, T, 1, 1).expand(B, T, H, W).reshape(B, N).to(torch.long)
    return o_flat, d_flat, time_grid
