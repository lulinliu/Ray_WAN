"""P7 stage configuration.  Inherits everything from P6.5 v1, adds P7-specific defaults.

P7 is purely additive over P6.5 v1.  Hyperparameters that should NOT be changed
from P6.5 v1 (LR, grad_clip, flow_shift) are inherited.
"""
from __future__ import annotations

from dataclasses import replace

from ray_wan.configs.stage_a41_p65_vace import (
    P65_GEO_HEAD_DIM,
    P65_GEO_PROJECTION_TEMPERATURE,
    P65_GRAPH_GATE_INIT_BIAS,
    STAGE_A41_P65_VACE_1P3B_CONFIG,
    STAGE_A41_P65_VACE_CONFIG,
)


# Inherit P6.5 v1 defaults — only train_log_name changes.
STAGE_A41_P7_VACE_CONFIG = replace(
    STAGE_A41_P65_VACE_CONFIG,
    run=replace(STAGE_A41_P65_VACE_CONFIG.run, train_log_name="train_log_p7.jsonl"),
)

STAGE_A41_P7_VACE_1P3B_CONFIG = replace(
    STAGE_A41_P65_VACE_1P3B_CONFIG,
    run=replace(STAGE_A41_P65_VACE_1P3B_CONFIG.run, train_log_name="train_log_p7_1p3b.jsonl"),
)

# Inherit P6.5 graph_memory init constants (used by inherited graph_memory module,
# which we then silence in P7 model __init__).
P7_GRAPH_GATE_INIT_BIAS = P65_GRAPH_GATE_INIT_BIAS
P7_GEO_HEAD_DIM = P65_GEO_HEAD_DIM
P7_GEO_PROJECTION_TEMPERATURE = P65_GEO_PROJECTION_TEMPERATURE

# P7-specific defaults (Phase 0.5 σ analysis recommended values).
P7_ITA_SIGMA_RECIP_INIT = 0.5
P7_ITA_SIGMA_TIME_INIT = 2.0
P7_ITA_SIGMA_IMPLICIT_INIT = 0.5
P7_ITA_TOP_K = 8
# 60 = 4×15, 104 = 4×26 — spatial_pool must divide both; max is 4.
P7_PRM_SPATIAL_POOL = 4           # → 15×26 per view-frame; N_m = 3 × 11 × 15 × 26 = 12,870
# attn matrix = (B, H, L_q=17160, L_m=12870) bf16 = 0.44 GB × H
# H=2 → 0.88 GB, manageable. (Default Wan dim_head=128, so H=2 means head_dim=768.)
P7_ITA_NUM_HEADS = 1              # single head; head_dim=1536. attn matrix 442 MB per layer
P7_PRM_IN_DIM = 16

# Default input view IDs for PRM (front + cross_left + cross_right)
P7_INPUT_VIEW_IDS = (0, 1, 2)

# P7 trainer defaults
P7_DEFAULT_TARGET_VIEW_SEQUENCE = "3,4,5"        # rear views only
P7_DEFAULT_REAR_LOSS_WEIGHT = 1.0                 # no down-weight; cross not in this trainer
