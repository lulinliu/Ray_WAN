# P7: Stage 2 — Rear-View Generation via Implicit Triangulation Attention

P7 is a **Stage 2** model that builds on top of P6.5 v1.  It generates the
three rear views (`rear_left`, `rear_right`, `rear_tele`) from
`(front, cross_left, cross_right)`.

```
P6.5 v1                       P7
─────────                     ──
front  ──► cross_l, cross_r   front + cross_l + cross_r ──► rear_l, rear_r, rear_tele
        (Stage 1)                                          (Stage 2)
```

The two stages can be run **cascaded** at inference (P6.5 v1 generates
cross views, P7 consumes them) or **teacher-forced** (P7 sees GT cross
views — useful for training and ablation).

## Why a separate stage?

- Rear views have ~10× less front overlap than cross views.  The depth-
  warp signal that drives P6.5 v1 is mostly empty for rear views
  (≤0.2% pixel visibility).
- Cross views provide a **wider triangulation baseline** for any 3D
  point that's behind the car: front sees most things; cross views
  provide a different angle on the same point.

## Architecture

P7 = P6.5 v1 backbone + 3 new modules:

1. **PRM Encoder** (`plucker_ray_memory.py`) — builds a memory bank of
   ray-anchored tokens from the M=3 input views' VAE latents.  Each
   token carries: `(origin, direction, moment, time, feat, scene_flow)`.
   For default settings (60×104 latent, 4× spatial pool, 11 frames):
   `N_memory = 3 × 11 × 15 × 26 = 12,870 tokens`.

2. **ITA Layer** (`plucker_cross_attention.py`) — Implicit Triangulation
   via Attention.  At each of the 6 cross-view block depths, the rear
   target stream cross-attends into the PRM bank using a closed-form
   geometric prior:

       attn_bias(q, m) = − Ω(q, m)² / σ_recip²                   # ray-ray distance
                         − (t_q − t_m)² / σ_time²                # temporal proximity
                         − ‖p_implicit − closest_approach‖² / σ_implicit²

   `Ω` is the Plücker reciprocal product (zero when rays intersect).
   The **implicit point** `p_implicit` propagates through layers and
   represents the model's running 3D-point estimate.

3. **Silenced graph_memory** — P6.5 v1's `graph_memory` modules are
   inherited but *gate-clamped to ≈ 0* (sigmoid(−10) ≈ 4.5e-5) and
   frozen.  This keeps checkpoint format compatibility while letting
   ITA take over the cross-view information path.

## Training

```bash
python -m ray_wan.training.train_ray_p7 \
  --config stage_a41_p7_vace_1p3b \
  --output-dir outputs/p7_phase1 \
  --init-from-p65 path/to/p65_v1_step_NNNNN \
  --num-steps 20000 \
  --warmup-steps 500 \
  --new-module-lr 1e-5 \
  --lora-lr 1e-5 \
  --grad-clip 0.5 \
  --cycle-weight 0.1
```

**Cycle loss**:  for each rear token whose ray closest-approach point
projects back into the front view, we sample `z_front` at the projected
pixel and supervise the rear prediction against `z_target_clean` at the
same token.  This is a soft 3D-grounding signal — `cycle_valid_pct`
typically settles at 80% (the rays whose closest approach is in front
of the front camera, not behind).

**Initialization**:
- `--init-from-p65 PATH` — start fresh P7 from a P6.5 v1 ckpt.  PRM
  feat_proj and ITA out_proj stay at their zero init.
- `--init-from-p7 PATH` — resume from a P7 ckpt (full state).

## Inference

Two modes via `inference_p7_smoke.py`:

```bash
# Mode A — teacher-forcing (uses GT cross from latent cache)
python -m ray_wan.scripts.inference_p7_smoke \
  --config stage_a41_p7_vace_1p3b \
  --checkpoint-dir outputs/p7_phase1/step_00001000 \
  --output-dir /tmp/p7_eval_modeA \
  --latent-cache-root cache/latent_t41_stride4_v1 \
  --text-emb-cache-root path/to/text_cache \
  --wan21-vace-dir checkpoints/Wan2.1-VACE-1.3B \
  --cross-input-mode GT

# Mode B — cascaded (P6.5 v1 first, then P7)
python -m ray_wan.scripts.inference_p7_smoke \
  --config stage_a41_p7_vace_1p3b \
  --checkpoint-dir outputs/p7_phase1/step_00001000 \
  --p65-checkpoint-dir outputs/p65_v1_prod/step_00012000 \
  --output-dir /tmp/p7_eval_modeB \
  --latent-cache-root cache/latent_t41_stride4_v1 \
  --text-emb-cache-root path/to/text_cache \
  --wan21-vace-dir checkpoints/Wan2.1-VACE-1.3B \
  --cross-input-mode generated
```

Outputs include `pred_view_{3,4,5}.mp4`, `gt_view_{3,4,5}.mp4`, and a
`comparison_grid.mp4` side-by-side.

### Pose-multiplier diagnostic

If P7 outputs look "front-like" (the model isn't using camera pose to
synthesize a different viewpoint), try the pose-multiplier diagnostic:

```bash
python -m ray_wan.scripts.inference_p7_smoke \
  ... \
  --pose-multiplier 5.0
```

If the rear views suddenly become viewpoint-correct at high multipliers,
the bottleneck is **pose-conditioning weight** (consider adding pose
classifier-free guidance, raising the new-module learning rate, etc.).

## Phase 0 / 0.5 sanity scripts

- `p7_phase0_geometry_sanity.py` — verifies Plücker math, validity
  mask, and ITA flow on synthetic data.  Latent-grid quantization gives
  ≈ 7 cm median 3D-point error at 30 m depth (acceptable).
- `p7_phase0_5_sigma_analysis.py` — sweeps σ_recip values to find a
  range where the geometric bias is in the same magnitude as the
  content QK^T (~[−3, 3]).  Recommended init: `σ_recip = 0.5`.

## Tests

`tests/test_p7_basic.py` covers Plücker math, PRM encoder zero-init
contract, ITA forward/backward, σ clipping, and target-view ray shapes.
Runs on CPU.

## Design tradeoffs / known limitations

- **Zero-init out_proj** is necessary for stability but means the
  network needs ~10k steps before ITA contributions become visible.
  Watch for *Mode A == Mode B*: it's the diagnostic that ITA is still
  ≈ 0.
- **Static PRM rays**: PRM tokens are anchored to the input view's ray
  geometry, but the *content* on those rays comes from a single
  latent frame.  Dynamic objects can violate the static-ray
  assumption.  `scene_flow` (zero-init) is the placeholder for a
  per-token motion vector to address this in a future phase.
- **Cycle-loss valid_pct ≈ 80%**: the 20% of rays whose closest-approach
  point is *behind* the front camera (e.g., things off to the side of
  the car) get no cycle supervision.  This is geometrically correct
  — those points genuinely aren't visible from the front — but it
  means the hardest rear regions get the weakest supervision.
