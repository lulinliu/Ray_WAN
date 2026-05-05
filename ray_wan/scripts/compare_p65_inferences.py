"""Compare visual quality across multiple P6.5 inference outputs.

Given a list of inference output dirs (each has pred_view_{1..5}.mp4 and
gt_view_{1..5}.mp4), compute per-view L1, MSE, PSNR vs GT and print a
comparison table.

Also reports warp_visibility_pixel_pct (from summary.json) so we can see
how much of each view's warp signal was non-zero — relevant for
interpreting why rear views (3,4,5) tend to be harder.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch


VIEW_LABELS = {
    1: "cross_left",
    2: "cross_right",
    3: "rear_left",
    4: "rear_right",
    5: "rear_tele",
}


def _read_mp4_uint8(path: Path) -> torch.Tensor:
    """Read mp4 → (T, H, W, 3) uint8 → (T, 3, H, W) float."""
    import imageio.v2 as imageio
    frames = []
    reader = imageio.get_reader(path)
    for frame in reader:
        frames.append(torch.from_numpy(frame.copy()))
    reader.close()
    if not frames:
        raise RuntimeError(f"empty mp4: {path}")
    video = torch.stack(frames, dim=0).permute(0, 3, 1, 2).contiguous()  # (T, 3, H, W)
    return video.float()


def _per_view_metrics(pred: torch.Tensor, gt: torch.Tensor) -> dict:
    diff = (pred - gt).abs()
    l1 = float(diff.mean().item())
    mse = float(((pred - gt) ** 2).mean().item())
    psnr = 20.0 * math.log10(255.0 / math.sqrt(mse + 1e-12))
    return {"l1": l1, "mse": mse, "psnr_db": psnr}


def _compare_one(infer_dir: Path) -> dict:
    summary = json.loads((infer_dir / "summary.json").read_text())
    front_path = infer_dir / "front_input.mp4"
    out: dict = {
        "infer_dir": str(infer_dir),
        "checkpoint_dir": summary["checkpoint_dir"],
        "checkpoint_step": summary.get("checkpoint_step", -1),
        "uuid": summary.get("uuid", "unknown"),
        "num_steps": summary.get("num_steps", -1),
        "elapsed_sec": summary.get("elapsed_sec", -1),
        "warped_visibility_pixel_pct": summary.get("warped_visibility_pixel_pct", []),
        "per_view": {},
    }
    front = _read_mp4_uint8(front_path)
    for view_id in range(1, 6):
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
    parser.add_argument("--label-prefix", type=str, default="")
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

    print("\n========== P6.5 INFERENCE VISUAL COMPARISON ==========\n")
    print(f"{'#':>2}  {'label':<32} {'step':>6}  {'denoise':>7}  {'uuid':<10}  {'visibility%':<28}")
    print("-" * 110)
    for i, r in enumerate(rows):
        if "error" in r:
            print(f"{i:>2}  ERROR  {r['infer_dir']}  {r['error']}")
            continue
        label = Path(r["infer_dir"]).name[:32]
        vis = "[" + ", ".join(f"{v:>4.1f}" for v in r["warped_visibility_pixel_pct"][:5]) + "]"
        print(f"{i:>2}  {label:<32} {r['checkpoint_step']:>6}  {r['num_steps']:>7}  {r['uuid'][:8]:<10}  {vis}")

    print("\n--- per-view L1 vs GT (lower = better, 0=identical, 255=fully wrong) ---")
    print(f"{'#':>2}  {'label':<32} " + "  ".join(f"v{v}={VIEW_LABELS[v][:9]:<9}" for v in range(1, 6)))
    print("-" * 110)
    for i, r in enumerate(rows):
        if "error" in r:
            continue
        label = Path(r["infer_dir"]).name[:32]
        cells = []
        for v in range(1, 6):
            pv = r["per_view"][v]
            cells.append(f"{pv['l1_pred_vs_gt']:>6.2f}    ")
        print(f"{i:>2}  {label:<32} " + "  ".join(cells))

    print("\n--- per-view PSNR (dB) vs GT (higher = better) ---")
    print(f"{'#':>2}  {'label':<32} " + "  ".join(f"v{v}={VIEW_LABELS[v][:9]:<9}" for v in range(1, 6)))
    print("-" * 110)
    for i, r in enumerate(rows):
        if "error" in r:
            continue
        label = Path(r["infer_dir"]).name[:32]
        cells = []
        for v in range(1, 6):
            pv = r["per_view"][v]
            cells.append(f"{pv['psnr_pred_vs_gt']:>6.2f}    ")
        print(f"{i:>2}  {label:<32} " + "  ".join(cells))

    print("\n--- anchor ratio L1(pred,gt) / L1(pred,front)  (>1 = pred drifts AWAY from front; <1 = pred sticks closer to front) ---")
    print(f"{'#':>2}  {'label':<32} " + "  ".join(f"v{v}={VIEW_LABELS[v][:9]:<9}" for v in range(1, 6)))
    print("-" * 110)
    for i, r in enumerate(rows):
        if "error" in r:
            continue
        label = Path(r["infer_dir"]).name[:32]
        cells = []
        for v in range(1, 6):
            pv = r["per_view"][v]
            cells.append(f"{pv['anchor_ratio']:>6.3f}   ")
        print(f"{i:>2}  {label:<32} " + "  ".join(cells))


if __name__ == "__main__":
    main()
