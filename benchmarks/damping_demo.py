"""Simulate regional cardiac wall-excursion damping (pericardial rupture scenario).

Demonstrates the actual clinical motivation of this project:
- Multiple boundary probes ("floating balls") are selected along the heart wall.
- During a normal baseline period, each probe oscillates at a steady amplitude
  (e.g., peak-to-peak excursion ~22-26 px).
- After a simulated pericardial-rupture / loss-of-vacuum event, regional wall
  excursion drops suddenly (~30%) with NO change in heart rate (cycle period),
  triggering an amplitude-drop alert across the selected wall probes.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.tracker import FloatingBallConfig, FloatingBallTracker, RadialGradientEdgeTracker
from src.baselines import extract_contour_points


def generate_damping_sequence(
    num_frames: int = 120,
    event_frame: int = 60,
    damping_factor: float = 0.65,
    size: tuple[int, int] = (256, 256),
    cycle_frames: int = 20,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate `(frames, gt_masks, radial_gt_amp)` with constant HR and sudden wall damping."""
    rng = np.random.default_rng(seed)
    h, w = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    frames = np.zeros((num_frames, h, w), dtype=np.float32)
    gt_masks = np.zeros((num_frames, h, w), dtype=bool)
    amp_schedule = np.ones(num_frames, dtype=np.float64)
    amp_schedule[event_frame:] = damping_factor

    cx, cy = w / 2.0, h / 2.0
    for t in range(num_frames):
        phase = 2.0 * np.pi * t / cycle_frames  # constant heart rate!
        a = amp_schedule[t]
        rx = 46.0 + (12.0 * a) * np.cos(phase)
        ry = 60.0 + (14.0 * a) * np.cos(phase)
        dx = (xx - cx) / rx
        dy = (yy - cy) / ry
        taper = 1.0 + 0.12 * np.clip(dy, -1.0, 1.0)
        dist = (dx / taper) ** 2 + dy ** 2
        gt = dist <= 1.0

        wall = (dist > 0.92) & (dist <= 1.38)
        img = np.full((h, w), 0.18, dtype=np.float64)
        img[gt] = 0.12
        img[wall] = 0.72
        img *= 1.0 + rng.normal(0.0, 0.06, size=(h, w))
        frames[t] = np.clip(img, 0.0, 1.0).astype(np.float32)
        gt_masks[t] = gt

    return frames, gt_masks, amp_schedule


def _grad_magnitude(frame: np.ndarray) -> np.ndarray:
    blur = cv2.GaussianBlur(frame.astype(np.float32), (5, 5), 1.2)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def run_damping_demo(out_path: str | Path = "docs/figures/wall_oscillation_alert.png") -> dict[str, float]:
    event_frame = 60
    cycle_frames = 20
    frames, gt_masks, _ = generate_damping_sequence(
        num_frames=120,
        event_frame=event_frame,
        damping_factor=0.65,
        cycle_frames=cycle_frames,
    )

    # Track 16 selected wall probes using mask-free RadialGradientEdgeTracker
    init_pts = extract_contour_points(gt_masks[0], num_points=16)
    tracker = RadialGradientEdgeTracker(num_balls=16, search_radius=12, ema_alpha=0.7)
    positions = np.zeros((len(frames), 16, 2), dtype=np.float64)
    for t in range(len(frames)):
        positions[t] = (
            tracker.initialize(init_pts)
            if t == 0
            else tracker.step(_grad_magnitude(frames[t]))
        )

    # Compute signed radial displacement relative to each probe's baseline mean
    center = positions[:event_frame].mean(axis=(0, 1))
    radii = np.linalg.norm(positions - center[None, None, :], axis=2)  # (T, N)
    disp = radii - radii[:event_frame].mean(axis=0, keepdims=True)  # centered oscillation (px)

    # Select 3 representative wall probes (spaced evenly around the contour)
    probe_idx = [0, 5, 11]
    labels = ["Probe A (Lateral Wall)", "Probe B (Inferior / Apex)", "Probe C (Septal Wall)"]
    colors = ["#2563eb", "#ea580c", "#16a34a"]

    # Rolling peak-to-peak excursion over 1 cardiac cycle (20 frames)
    mean_disp = disp[:, probe_idx].mean(axis=1)
    ptp = np.full(len(frames), np.nan)
    for t in range(cycle_frames - 1, len(frames)):
        win = mean_disp[t - cycle_frames + 1 : t + 1]
        ptp[t] = win.max() - win.min()

    pre_ptp = float(np.nanmean(ptp[cycle_frames:event_frame]))
    post_ptp = float(np.nanmean(ptp[event_frame + cycle_frames :]))
    drop_pct = (1.0 - post_ptp / pre_ptp) * 100.0 if pre_ptp > 1e-6 else 0.0
    threshold = 0.80 * pre_ptp  # 20% amplitude-drop alert threshold

    fig, axes = plt.subplots(2, 1, figsize=(10.0, 5.6), dpi=140, sharex=True)
    ts = np.arange(len(frames))

    # Top panel: individual probe oscillation waveforms
    for idx, lbl, col in zip(probe_idx, labels, colors):
        axes[0].plot(ts, disp[:, idx], color=col, linewidth=1.35, label=lbl, alpha=0.9)
    axes[0].axvline(event_frame, color="#dc2626", linestyle="--", linewidth=1.4, label="Simulated Rupture (t=60)")
    axes[0].axvspan(event_frame, len(frames) - 1, color="#fee2e2", alpha=0.35)
    axes[0].set_ylabel("Radial Displacement (px)")
    axes[0].set_title(
        "Selected Cardiac Wall Probe Waveforms (Constant Heart Rate, Sudden Amplitude Drop)"
    )
    axes[0].legend(loc="upper right", fontsize=8, ncol=2)
    axes[0].grid(alpha=0.25)

    # Bottom panel: rolling peak-to-peak amplitude + alert threshold
    axes[1].plot(ts, ptp, color="#1e293b", linewidth=1.8, label="Rolling Peak-to-Peak Excursion (20-frame window)")
    axes[1].axhline(threshold, color="#dc2626", linestyle=":", linewidth=1.4, label=f"Alert Threshold (−20% = {threshold:.1f} px)")
    axes[1].axvline(event_frame, color="#dc2626", linestyle="--", linewidth=1.4)
    alert_mask = np.isfinite(ptp) & (ptp < threshold)
    axes[1].fill_between(ts, 0, ptp, where=alert_mask, color="#ef4444", alpha=0.25, label="Amplitude-Drop Alert")
    axes[1].set_xlabel("Frame Index (Constant Cardiac Cycle = 20 frames)")
    axes[1].set_ylabel("Peak-to-Peak (px)")
    axes[1].set_title(
        f"Mean Excursion: {pre_ptp:.1f} px (baseline) → {post_ptp:.1f} px (post-event)  |  Drop: −{drop_pct:.1f}%"
    )
    axes[1].legend(loc="lower left", fontsize=8)
    axes[1].grid(alpha=0.25)

    plt.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out, bbox_inches="tight")
    plt.close(fig)

    return {"pre_ptp_px": pre_ptp, "post_ptp_px": post_ptp, "drop_pct": drop_pct}


if __name__ == "__main__":
    res = run_damping_demo()
    print(
        f"Wall excursion: {res['pre_ptp_px']:.2f} px -> {res['post_ptp_px']:.2f} px "
        f"(drop: -{res['drop_pct']:.1f}%)"
    )
