"""Compare visual quality across multiple P7 inference outputs.

P7 only generates rear views 3, 4, 5 (Stage 2).  Each output dir has
pred_view_{3,4,5}.mp4 and gt_view_{3,4,5}.mp4.  We also have
cross_l_used.mp4 / cross_r_used.mp4 to inspect the Stage 1 input
(GT in mode A, P6.5-generated in mode B).

For each output dir:
  - per-view L1, MSE, PSNR vs GT for views 3, 4, 5
  - anchor_ratio = L1(pred,gt) / L1(pred,front)  (>1 means pred drifts from front)
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch


VIEW_LABELS = {3: "rear_left", 4: "rear_right", 5: "rear_tele"}
REAR_VIEWS = (3, 4, 5)


def _read_mp4_uint8(path: Path) -> torch.Tensor:
    import imageio.v2 as imageio
    frames = []
    reader = imageio.get_reader(path)
    for frame in reader:
        frames.append(torch.from_numpy(frame.copy()))
    reader.close()
    if not frames:
        raise RuntimeError(f"empty mp4: {path}")
    return torch.stack(frames, dim=0).permute(0, 3, 1, 2).contiguous().float()


def _per_view_metrics(pred: torch.Tensor, gt: torch.Tensor) -> dict:
    diff = (pred - gt).abs()
    l1 = float(diff.mean().item())
    mse = float(((pred - gt) ** 2).mean().item())
    psnr = 20.0 * math.log10(255.0 / math.sqrt(mse + 1e-12))
    return {"l1": l1, "mse": mse, "psnr_db": psnr}


def _compare_one(infer_dir: Path) -> dict:
    summary = json.loads((infer_dir / "summary.json").read_text())
    front = _read_mp4_uint8(infer_dir / "front_input.mp4")
    out: dict = {
        "infer_dir": str(infer_dir),
        "p7_checkpoint_dir": summary.get("p7_checkpoint_dir", ""),
        "p7_checkpoint_step": summary.get("p7_checkpoint_step", -1),
        "uuid": summary.get("uuid", "unknown"),
        "cross_input_mode": summary.get("cross_input_mode", "?"),
        "num_steps": summary.get("num_steps", -1),
        "elapsed_sec": summary.get("elapsed_sec", -1),
        "warped_visibility_pixel_pct": summary.get("warped_visibility_pixel_pct", []),
        "per_view": {},
    }
    for view_id in REAR_VIEWS:
        pred = _read_mp4_uint8(infer_dir / f"pred_view_{view_id}.mp4")
        gt = _read_mp4_uint8(infer_dir / f"gt_view_{view_id}.mp4")
        if pred.shape != gt.shape:
            raise RuntimeError(f"shape mismatch view {view_id}: pred {pred.shape} vs gt {gt.shape}")
        m = _per_view_metrics(pred, gt)
        m_front = _per_view_metrics(pred, front[: pred.shape[0]])
        out["per_view"][view_id] = {
            "l1_pred_vs_gt": m["l1"],
            "mse_pred_vs_gt": m["mse"],
            "psnr_pred_vs_gt": m["psnr_db"],
            "l1_pred_vs_front": m_front["l1"],
            "anchor_ratio": m["l1"] / max(m_front["l1"], 1e-6),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("infer_dirs", nargs="+", type=Path)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    rows = []
    for d in args.infer_dirs:
        try:
            rows.append(_compare_one(d))
        except Exception as e:
            rows.append({"infer_dir": str(d), "error": str(e)})

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(rows, indent=2, sort_keys=True))

    print("\n========== P7 INFERENCE VISUAL COMPARISON (rear views) ==========\n")
    print("%-32s %6s %10s %5s %5s" % ("label", "step", "mode", "uuid", "vis%"))
    print("-" * 100)
    for r in rows:
        if "error" in r:
            print("ERROR  %s  %s" % (r["infer_dir"], r["error"]))
            continue
        label = Path(r["infer_dir"]).name[:32]
        vis = "[" + ", ".join(f"{v:.1f}" for v in r["warped_visibility_pixel_pct"][2:5]) + "]"
        print("%-32s %6d %10s %s  %s" % (
            label, r["p7_checkpoint_step"], r["cross_input_mode"], r["uuid"][:8], vis,
        ))

    print("\n--- L1 vs GT (lower = better) ---")
    print("%-32s %12s %12s %12s" % ("label", "v3=rear_l", "v4=rear_r", "v5=rear_te"))
    print("-" * 100)
    for r in rows:
        if "error" in r:
            continue
        label = Path(r["infer_dir"]).name[:32]
        cells = [f"{r['per_view'][v]['l1_pred_vs_gt']:>10.2f}" for v in REAR_VIEWS]
        print("%-32s %12s %12s %12s" % (label, *cells))

    print("\n--- PSNR (dB) vs GT (higher = better) ---")
    print("%-32s %12s %12s %12s" % ("label", "v3=rear_l", "v4=rear_r", "v5=rear_te"))
    print("-" * 100)
    for r in rows:
        if "error" in r:
            continue
        label = Path(r["infer_dir"]).name[:32]
        cells = [f"{r['per_view'][v]['psnr_pred_vs_gt']:>10.2f}" for v in REAR_VIEWS]
        print("%-32s %12s %12s %12s" % (label, *cells))

    print("\n--- anchor_ratio = L1(pred,gt) / L1(pred,front)  (>1 → pred drifts AWAY from front) ---")
    print("%-32s %12s %12s %12s" % ("label", "v3=rear_l", "v4=rear_r", "v5=rear_te"))
    print("-" * 100)
    for r in rows:
        if "error" in r:
            continue
        label = Path(r["infer_dir"]).name[:32]
        cells = [f"{r['per_view'][v]['anchor_ratio']:>10.3f}" for v in REAR_VIEWS]
        print("%-32s %12s %12s %12s" % (label, *cells))


if __name__ == "__main__":
    main()
