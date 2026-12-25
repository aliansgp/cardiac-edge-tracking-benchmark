"""Run cardiac edge-tracking benchmark on real open-access CAMUS sequences (CC BY-NC-SA 4.0).

Citation:
    Leclerc et al., "Deep Learning for Segmentation Using an Open Large-Scale
    Dataset in 2D Echocardiography," IEEE Transactions on Medical Imaging, 2019.
"""

from __future__ import annotations

import csv
import glob
from pathlib import Path
import time

import cv2
import hdf5plugin  # noqa: F401  (registers HDF5 compression plugins for zeahub/camus)
import h5py
import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.baselines import ActiveContourTracker, LucasKanadeTracker, extract_contour_points
from src.metrics import evaluate_contour_frame
from src.tracker import FloatingBallConfig, FloatingBallTracker, RadialGradientEdgeTracker


def _normalize(vol: np.ndarray) -> np.ndarray:
    arr = vol.astype(np.float32)
    mn, mx = float(arr.min()), float(arr.max())
    if mx - mn > 1e-6:
        arr = (arr - mn) / (mx - mn)
    return arr


def _grad_magnitude(frame: np.ndarray) -> np.ndarray:
    blur = cv2.GaussianBlur(frame.astype(np.float32), (5, 5), 1.2)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def _degrade_masks(gt_masks: np.ndarray, seed: int = 42) -> np.ndarray:
    """Inject realistic acoustic shadowing + small speckle dropouts into masks."""
    rng = np.random.default_rng(seed)
    t_count, h, w = gt_masks.shape
    out = gt_masks.copy()
    for t in range(t_count):
        if t == t_count // 2:
            # One mid-cycle partial lateral acoustic shadow
            ys, xs = np.nonzero(gt_masks[t])
            if xs.size > 0:
                x_mid = int(xs.mean())
                out[t, :, max(0, x_mid - 25) : min(w, x_mid + 5)] = False
        specks = rng.random((h, w)) < 0.0005
        out[t] = out[t] | specks
    return out


def _eval_sequence(
    frames: np.ndarray,
    gt_masks: np.ndarray,
    noisy_masks: np.ndarray,
) -> tuple[dict[str, dict[str, float]], dict[str, list[np.ndarray]]]:
    """Track blindly across all real echo frames; score end-of-cycle (frame T-1) vs expert GT.

    In CAMUS half-sequences, only frame 0 and frame T-1 (ED/ES) carry expert masks.
    Raw-echo trackers receive ONLY frame-0 initialization and must track across all
    intermediate unannotated beating-heart frames before being scored on frame T-1.
    """
    t_count = len(frames)
    end_idx = t_count - 1
    init_pts = extract_contour_points(gt_masks[0], num_points=24)
    results: dict[str, dict[str, float]] = {}
    trajectories: dict[str, list[np.ndarray]] = {}

    def run_raw_tracker(name: str, step_fn) -> None:
        t0 = time.perf_counter()
        traj = [step_fn(t) for t in range(t_count)]
        fps = t_count / max(time.perf_counter() - t0, 1e-6)
        m = evaluate_contour_frame(traj[end_idx], gt_masks[end_idx])
        results[name] = {**m, "fps": fps}
        trajectories[name] = traj

    def run_keyframe_mask_method(name: str, fn) -> None:
        t0 = time.perf_counter()
        p0 = fn(0, gt_masks[0])
        p_end = fn(end_idx, gt_masks[end_idx])
        fps = 2.0 / max(time.perf_counter() - t0, 1e-6)
        m = evaluate_contour_frame(p_end, gt_masks[end_idx])
        results[name] = {**m, "fps": fps}
        trajectories[name] = [p0] + [p_end] * (t_count - 1)

    # Upper-bound mask-extraction reference (given expert GT mask on frame T-1)
    run_keyframe_mask_method(
        "findContours (oracle GT mask)",
        lambda t, mask: extract_contour_points(mask, num_points=24),
    )

    fb = FloatingBallTracker(FloatingBallConfig(num_balls=24, ball_radius=10.0, ring_resolution=36, ema_alpha=1.0))
    run_keyframe_mask_method(
        "FloatingBall (oracle GT mask)",
        lambda t, mask: fb.initialize(mask) if t == 0 else fb.step(mask, use_ema=False),
    )

    # Blind raw-echo trackers (NO mask after frame 0 — real ED -> ES tracking!)
    rad = RadialGradientEdgeTracker(num_balls=24, search_radius=12, ema_alpha=0.6)
    run_raw_tracker(
        "RadialGradientBall (raw echo, blind)",
        lambda t: rad.initialize(init_pts) if t == 0 else rad.step(_grad_magnitude(frames[t])),
    )

    snk = ActiveContourTracker()
    run_raw_tracker(
        "ActiveContour / Snakes (raw echo, blind)",
        lambda t: snk.initialize(init_pts) if t == 0 else snk.step(frames[t]),
    )

    lk = LucasKanadeTracker(win_size=(25, 25), max_level=3)
    run_raw_tracker(
        "Lucas-Kanade Flow (raw echo, blind)",
        lambda t: lk.initialize(frames[0], init_pts) if t == 0 else lk.step(frames[t]),
    )

    return results, trajectories


def _draw_closed(ax: plt.Axes, pts: np.ndarray, color: str, label: str, ls: str = "-", lw: float = 1.6) -> None:
    closed = np.vstack([pts, pts[0]])
    ax.plot(closed[:, 0], closed[:, 1], color=color, linestyle=ls, linewidth=lw, label=label)


def _save_camus_gif(
    frames: np.ndarray,
    gt_masks: np.ndarray,
    trajectories: dict[str, list[np.ndarray]],
    out_path: Path,
) -> None:
    gif_frames = []
    for t in range(len(frames)):
        fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.6), dpi=100)
        is_keyframe = gt_masks[t].any()
        gt_pts = extract_contour_points(gt_masks[t], num_points=48) if is_keyframe else None

        axes[0].imshow(frames[t], cmap="gray", vmin=0, vmax=1)
        if gt_pts is not None:
            _draw_closed(axes[0], gt_pts, "#22c55e", "GT LV_endo", ls="--", lw=1.3)
        axes[0].set_title(f"CAMUS 4CH Real Echo (t={t}{' GT' if is_keyframe else ''})", fontsize=9)

        axes[1].imshow(frames[t], cmap="gray", vmin=0, vmax=1)
        if gt_pts is not None:
            _draw_closed(axes[1], gt_pts, "#22c55e", "GT", ls="--", lw=1.2)
        _draw_closed(axes[1], trajectories["RadialGradientBall (raw echo, blind)"][t], "#f59e0b", "RadialBall")
        axes[1].set_title("RadialGradientBall (blind)", fontsize=9)

        axes[2].imshow(frames[t], cmap="gray", vmin=0, vmax=1)
        if gt_pts is not None:
            _draw_closed(axes[2], gt_pts, "#22c55e", "GT", ls="--", lw=1.2)
        _draw_closed(axes[2], trajectories["Lucas-Kanade Flow (raw echo, blind)"][t], "#f43f5e", "LK Flow", lw=1.4)
        axes[2].set_title("Lucas-Kanade Flow (blind)", fontsize=9)

        for ax in axes:
            ax.axis("off")
        plt.tight_layout(pad=0.5)
        fig.canvas.draw()
        gif_frames.append(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())
        plt.close(fig)

    # Ping-pong loop (ED -> ES -> ED) for smooth cardiac-cycle visualization
    loop_frames = gif_frames + gif_frames[-2:0:-1]
    imageio.mimsave(out_path, loop_frames, duration=0.11, loop=0)


def _save_camus_excursion(
    gt_masks: np.ndarray,
    trajectories: dict[str, list[np.ndarray]],
    out_path: Path,
    patient_id: str,
) -> None:
    pts_rad = np.array(trajectories["RadialGradientBall (raw echo, blind)"])
    pts_lk = np.array(trajectories["Lucas-Kanade Flow (raw echo, blind)"])
    pts_snk = np.array(trajectories["ActiveContour / Snakes (raw echo, blind)"])

    center = pts_rad[0].mean(axis=0)
    d_rad = np.linalg.norm(pts_rad - center[None, None, :], axis=2)
    d_lk = np.linalg.norm(pts_lk - center[None, None, :], axis=2)
    d_snk = np.linalg.norm(pts_snk - center[None, None, :], axis=2)

    d_rad -= d_rad[0:1]
    d_lk -= d_lk[0:1]
    d_snk -= d_snk[0:1]

    probe_idx = [0, 8, 16]
    names = ["Probe A (Lateral Wall)", "Probe B (Apex Region)", "Probe C (Septal Wall)"]
    ts = np.arange(len(gt_masks))

    fig, axes = plt.subplots(3, 1, figsize=(9.2, 6.2), dpi=140, sharex=True)
    for ax, idx, title in zip(axes, probe_idx, names):
        ax.plot(ts, d_rad[:, idx], color="#f59e0b", linewidth=1.6, label="RadialGradientBall (blind)")
        ax.plot(ts, d_lk[:, idx], color="#e11d48", linewidth=1.4, label="Lucas-Kanade Flow (blind)")
        ax.plot(ts, d_snk[:, idx], color="#6366f1", linestyle=":", linewidth=1.4, label="ActiveContour / Snakes (blind)")
        ax.set_ylabel("Disp. (px)", fontsize=8.5)
        ax.set_title(f"{patient_id} — {title} (Real ED→ES Excursion)", fontsize=9.5)
        ax.grid(alpha=0.25)
    axes[0].legend(loc="upper right", fontsize=7.5, ncol=3)
    axes[-1].set_xlabel("Frame Index (Real CAMUS 4CH Half-Sequence)")
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _save_comparison_plot(summary: dict[str, dict[str, float]], out_path: Path, n_patients: int) -> None:
    methods = list(summary.keys())
    dice_m = [summary[m]["dice_mean"] for m in methods]
    dice_s = [summary[m]["dice_std"] for m in methods]
    hd_m = [summary[m]["hd95_px_mean"] for m in methods]
    hd_s = [summary[m]["hd95_px_std"] for m in methods]

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), dpi=140)
    y = np.arange(len(methods))
    axes[0].barh(y, dice_m, xerr=dice_s, color="#2563eb", capsize=3, alpha=0.9)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(methods, fontsize=8)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0.0, 1.05)
    axes[0].set_xlabel("Dice Score (mean ± std)")
    axes[0].set_title(f"Real CAMUS 4CH ({n_patients} patients) — Dice")

    axes[1].barh(y, hd_m, xerr=hd_s, color="#ea580c", capsize=3, alpha=0.9)
    axes[1].set_yticks(y)
    axes[1].set_yticklabels([""] * len(methods))
    axes[1].invert_yaxis()
    axes[1].set_xlabel("HD95 (px, mean ± std, lower is better)")
    axes[1].set_title(f"Real CAMUS 4CH ({n_patients} patients) — HD95")

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    files = sorted(glob.glob("data/camus/train/patient*/*.hdf5"))
    if not files:
        raise FileNotFoundError("No CAMUS HDF5 files found in data/camus/train/")

    per_patient: list[dict[str, dict[str, float]]] = []
    first_bundle = None
    total_frames = 0

    for i, path in enumerate(files):
        pid = Path(path).parent.name
        with h5py.File(path, "r") as h:
            frames = _normalize(h["tracks/track_0/data/image/values"][:])
            seg = h["tracks/track_0/data/segmentation/values"][:]  # (T, H, W, 4)
            gt_masks = seg[:, :, :, 1].astype(bool)  # LV_endo
            rep = h["metadata/text_report"][()].decode()

        total_frames += len(frames)
        noisy_masks = _degrade_masks(gt_masks, seed=100 + i)
        res, traj = _eval_sequence(frames, gt_masks, noisy_masks)
        per_patient.append(res)
        print(f"Done {pid} ({len(frames)} frames, {rep})")
        if i == 0:
            first_bundle = (pid, frames, gt_masks, traj)

    methods = list(per_patient[0].keys())
    summary: dict[str, dict[str, float]] = {}
    for m in methods:
        summary[m] = {}
        for k in ["dice", "iou", "hd95_px", "assd_px", "cle_px", "fps"]:
            vals = [p[m][k] for p in per_patient]
            summary[m][f"{k}_mean"] = float(np.nanmean(vals))
            summary[m][f"{k}_std"] = float(np.nanstd(vals))

    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "camus_real_results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method", "dice_mean", "dice_std", "iou_mean", "hd95_mean", "hd95_std", "assd_mean", "cle_mean", "fps_mean"])
        for m, v in summary.items():
            w.writerow([
                m,
                round(v["dice_mean"], 4), round(v["dice_std"], 4),
                round(v["iou_mean"], 4),
                round(v["hd95_px_mean"], 2), round(v["hd95_px_std"], 2),
                round(v["assd_px_mean"], 2),
                round(v["cle_px_mean"], 2),
                round(v["fps_mean"], 1),
            ])

    fig_dir = Path("docs/figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    _save_comparison_plot(summary, fig_dir / "camus_real_comparison.png", len(per_patient))
    if first_bundle is not None:
        pid, fr, gm, tr = first_bundle
        _save_camus_gif(fr, gm, tr, fig_dir / "camus_real_tracking_demo.gif")
        _save_camus_excursion(gm, tr, fig_dir / "camus_wall_excursion.png", pid)

    print(f"\n=== Real CAMUS 4CH Results ({len(per_patient)} patients, {total_frames} frames) ===")
    print("| Method | Dice | IoU | HD95 (px) | ASSD (px) | CLE (px) | CPU FPS |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for m, v in summary.items():
        print(
            f"| {m} | {v['dice_mean']:.3f} ± {v['dice_std']:.3f} | {v['iou_mean']:.3f} | "
            f"{v['hd95_px_mean']:.2f} ± {v['hd95_px_std']:.2f} | {v['assd_px_mean']:.2f} | "
            f"{v['cle_px_mean']:.2f} | {v['fps_mean']:.1f} |"
        )


if __name__ == "__main__":
    main()
