"""Run fair, reproducible benchmarks across clean, degraded, and raw-grayscale regimes."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import time

import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import imageio.v2 as imageio

from src.baselines import ActiveContourTracker, LucasKanadeTracker, extract_contour_points
from src.metrics import evaluate_contour_frame
from src.phantom import generate_cardiac_phantom_sequence
from src.tracker import FloatingBallConfig, FloatingBallTracker, RadialGradientEdgeTracker


def _grad_magnitude(frame: np.ndarray) -> np.ndarray:
    blur = cv2.GaussianBlur(frame.astype(np.float32), (5, 5), 1.2)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def _summarize(records: list[dict[str, float]], fps: float) -> dict[str, float]:
    def mean_finite(key: str) -> float:
        vals = [r[key] for r in records if np.isfinite(r[key])]
        return float(np.mean(vals)) if vals else float("nan")

    return {
        "dice": mean_finite("dice"),
        "iou": mean_finite("iou"),
        "hd95_px": mean_finite("hd95_px"),
        "assd_px": mean_finite("assd_px"),
        "cle_px": mean_finite("cle_px"),
        "fps": fps,
    }


def run_suite(
    frames: np.ndarray,
    gt_masks: np.ndarray,
    noisy_masks: np.ndarray,
    out_dir: Path,
) -> dict[str, dict[str, float]]:
    t_count = len(frames)
    init_pts = extract_contour_points(gt_masks[0], num_points=24)

    summary: dict[str, dict[str, float]] = {}
    trajectories: dict[str, list[np.ndarray]] = {}

    # 1. Clean-mask baseline: cv2.findContours
    t0 = time.perf_counter()
    recs, traj = [], []
    for t in range(t_count):
        pts = extract_contour_points(gt_masks[t], num_points=24)
        traj.append(pts)
        recs.append(evaluate_contour_frame(pts, gt_masks[t]))
    fps = t_count / max(time.perf_counter() - t0, 1e-6)
    summary["findContours (clean mask)"] = _summarize(recs, fps)
    trajectories["findContours (clean mask)"] = traj

    # 2. Degraded-mask baseline: cv2.findContours
    t0 = time.perf_counter()
    recs, traj = [], []
    for t in range(t_count):
        pts = extract_contour_points(noisy_masks[t], num_points=24)
        traj.append(pts)
        recs.append(evaluate_contour_frame(pts, gt_masks[t]))
    fps = t_count / max(time.perf_counter() - t0, 1e-6)
    summary["findContours (noisy/occluded mask)"] = _summarize(recs, fps)
    trajectories["findContours (noisy/occluded mask)"] = traj

    # 3. Floating-Ball (clean mask, original mode, no EMA)
    fb_cfg = FloatingBallConfig(num_balls=24, ball_radius=8.0, ring_resolution=36, ema_alpha=1.0)
    fb = FloatingBallTracker(fb_cfg)
    t0 = time.perf_counter()
    recs, traj = [], []
    for t in range(t_count):
        pts = fb.initialize(gt_masks[t]) if t == 0 else fb.step(gt_masks[t], use_ema=False)
        traj.append(pts)
        recs.append(evaluate_contour_frame(pts, gt_masks[t]))
    fps = t_count / max(time.perf_counter() - t0, 1e-6)
    summary["FloatingBall (clean mask)"] = _summarize(recs, fps)
    trajectories["FloatingBall (clean mask)"] = traj

    # 4. Floating-Ball + EMA (degraded/occluded mask)
    fb_occ = FloatingBallTracker(FloatingBallConfig(num_balls=24, ball_radius=8.0, ring_resolution=36, ema_alpha=0.6))
    t0 = time.perf_counter()
    recs, traj = [], []
    for t in range(t_count):
        pts = fb_occ.initialize(noisy_masks[t]) if t == 0 else fb_occ.step(noisy_masks[t], use_ema=True)
        traj.append(pts)
        recs.append(evaluate_contour_frame(pts, gt_masks[t]))
    fps = t_count / max(time.perf_counter() - t0, 1e-6)
    summary["FloatingBall+EMA (noisy/occluded mask)"] = _summarize(recs, fps)
    trajectories["FloatingBall+EMA (noisy/occluded mask)"] = traj

    # 5. Raw-grayscale Radial Gradient Edge Tracker (no mask after frame 0)
    rad = RadialGradientEdgeTracker(num_balls=24, search_radius=12, ema_alpha=0.6)
    t0 = time.perf_counter()
    recs, traj = [], []
    for t in range(t_count):
        pts = rad.initialize(init_pts) if t == 0 else rad.step(_grad_magnitude(frames[t]))
        traj.append(pts)
        recs.append(evaluate_contour_frame(pts, gt_masks[t]))
    fps = t_count / max(time.perf_counter() - t0, 1e-6)
    summary["RadialGradientBall (raw grayscale)"] = _summarize(recs, fps)
    trajectories["RadialGradientBall (raw grayscale)"] = traj

    # 6. Raw-grayscale Active Contours / Snakes baseline
    snk = ActiveContourTracker()
    t0 = time.perf_counter()
    recs, traj = [], []
    for t in range(t_count):
        pts = snk.initialize(init_pts) if t == 0 else snk.step(frames[t])
        traj.append(pts)
        recs.append(evaluate_contour_frame(pts, gt_masks[t]))
    fps = t_count / max(time.perf_counter() - t0, 1e-6)
    summary["ActiveContour / Snakes (raw grayscale)"] = _summarize(recs, fps)
    trajectories["ActiveContour / Snakes (raw grayscale)"] = traj

    # 7. Raw-grayscale Lucas-Kanade Optical Flow baseline
    lk = LucasKanadeTracker(win_size=(21, 21), max_level=3)
    t0 = time.perf_counter()
    recs, traj = [], []
    for t in range(t_count):
        pts = lk.initialize(frames[0], init_pts) if t == 0 else lk.step(frames[t])
        traj.append(pts)
        recs.append(evaluate_contour_frame(pts, gt_masks[t]))
    fps = t_count / max(time.perf_counter() - t0, 1e-6)
    summary["Lucas-Kanade Flow (raw grayscale)"] = _summarize(recs, fps)
    trajectories["Lucas-Kanade Flow (raw grayscale)"] = traj

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "benchmark_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "dice", "iou", "hd95_px", "assd_px", "cle_px", "fps"])
        writer.writeheader()
        for method, vals in summary.items():
            writer.writerow({"method": method, **{k: round(v, 4) for k, v in vals.items()}})

    fig_dir = out_dir.parent / "docs" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    _save_gif(frames, gt_masks, noisy_masks, trajectories, fig_dir / "phantom_tracking_demo.gif")
    _save_summary_plot(summary, fig_dir / "benchmark_comparison.png")
    return summary


def _draw_closed(ax: plt.Axes, pts: np.ndarray, color: str, label: str, ls: str = "-", lw: float = 1.6) -> None:
    closed = np.vstack([pts, pts[0]])
    ax.plot(closed[:, 0], closed[:, 1], color=color, linestyle=ls, linewidth=lw, label=label)


def _save_gif(
    frames: np.ndarray,
    gt_masks: np.ndarray,
    noisy_masks: np.ndarray,
    trajectories: dict[str, list[np.ndarray]],
    out_path: Path,
) -> None:
    gif_frames = []
    step = 2
    for t in range(0, len(frames), step):
        fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.4), dpi=100)
        titles = [
            f"Degraded Mask (t={t})",
            "FloatingBall+EMA (mask)",
            "Raw Grayscale Trackers",
        ]
        # Panel 1: Degraded mask vs GT
        axes[0].imshow(noisy_masks[t], cmap="gray", vmin=0, vmax=1)
        gt_pts = extract_contour_points(gt_masks[t], num_points=48)
        _draw_closed(axes[0], gt_pts, "#22c55e", "GT", ls="--", lw=1.2)
        # Panel 2: FloatingBall+EMA on degraded mask
        axes[1].imshow(frames[t], cmap="gray", vmin=0, vmax=1)
        _draw_closed(axes[1], gt_pts, "#22c55e", "GT", ls="--", lw=1.2)
        _draw_closed(axes[1], trajectories["FloatingBall+EMA (noisy/occluded mask)"][t], "#38bdf8", "FB+EMA")
        # Panel 3: Raw-grayscale trackers
        axes[2].imshow(frames[t], cmap="gray", vmin=0, vmax=1)
        _draw_closed(axes[2], gt_pts, "#22c55e", "GT", ls="--", lw=1.2)
        _draw_closed(axes[2], trajectories["RadialGradientBall (raw grayscale)"][t], "#f59e0b", "RadialBall")
        _draw_closed(axes[2], trajectories["Lucas-Kanade Flow (raw grayscale)"][t], "#f43f5e", "LK Flow", lw=1.2)

        for ax, ttl in zip(axes, titles):
            ax.set_title(ttl, fontsize=9)
            ax.axis("off")
        axes[2].legend(loc="lower right", fontsize=6.5, framealpha=0.6)
        plt.tight_layout(pad=0.6)
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
        gif_frames.append(buf)
        plt.close(fig)

    imageio.mimsave(out_path, gif_frames, duration=0.14, loop=0)


def _save_summary_plot(summary: dict[str, dict[str, float]], out_path: Path) -> None:
    methods = list(summary.keys())
    dice = [summary[m]["dice"] for m in methods]
    hd95 = [summary[m]["hd95_px"] for m in methods]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=140)
    y = np.arange(len(methods))
    axes[0].barh(y, dice, color="#2563eb")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(methods, fontsize=8)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0.0, 1.05)
    axes[0].set_xlabel("Dice Score (higher is better)")
    axes[0].set_title("Boundary Overlap (Dice)")

    axes[1].barh(y, hd95, color="#ea580c")
    axes[1].set_yticks(y)
    axes[1].set_yticklabels([""] * len(methods))
    axes[1].invert_yaxis()
    axes[1].set_xlabel("HD95 (px, lower is better)")
    axes[1].set_title("95th Percentile Hausdorff Distance")

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run cardiac edge-tracking benchmark.")
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--out", type=str, default="results")
    args = parser.parse_args()

    frames, gt_masks, noisy_masks = generate_cardiac_phantom_sequence(num_frames=args.frames)
    summary = run_suite(frames, gt_masks, noisy_masks, Path(args.out))

    print("\n| Method | Dice | IoU | HD95 (px) | ASSD (px) | CLE (px) | CPU FPS |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for m, v in summary.items():
        print(
            f"| {m} | {v['dice']:.3f} | {v['iou']:.3f} | {v['hd95_px']:.2f} | "
            f"{v['assd_px']:.2f} | {v['cle_px']:.2f} | {v['fps']:.1f} |"
        )


if __name__ == "__main__":
    main()
