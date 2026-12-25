"""Generate an intuitive visual GIF explaining how a single Floating Ball tracks a moving edge."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import imageio.v2 as imageio


def run_mechanism_demo(
    out_path: str | Path = "docs/figures/floating_ball_mechanism.gif",
    num_frames: int = 48,
) -> Path:
    h, w = 180, 260
    r = 28.0
    ring_res = 36
    angles = np.linspace(0.0, 2.0 * np.pi, ring_res, endpoint=False)
    cos_a, sin_a = np.cos(angles), np.sin(angles)

    # Oscillating vertical edge: x(t) = 130 + 38 * sin(2*pi*t/24)
    ts = np.arange(num_frames)
    edge_xs = 130.0 + 38.0 * np.sin(2.0 * np.pi * ts / 24.0)

    ball_x, ball_y = 130.0, 90.0
    history_x = []
    gif_frames = []

    for t in range(num_frames):
        edge_x = edge_xs[t]
        mask = np.zeros((h, w), dtype=bool)
        mask[:, : int(round(edge_x))] = True  # Left side = inside heart (1), Right = outside (0)

        # Sample ring points around current ball center
        rx = np.clip(np.rint(ball_x + r * cos_a).astype(int), 0, w - 1)
        ry = np.clip(np.rint(ball_y + r * sin_a).astype(int), 0, h - 1)
        inside = mask[ry, rx]

        transitions = np.flatnonzero(inside != np.roll(inside, -1))
        if transitions.size >= 2:
            tx, ty = rx[transitions].mean(), ry[transitions].mean()
            state = "on_edge"
        elif inside.sum() == 0:
            tx, ty = ball_x - r * 0.7, ball_y
            state = "outside → pull in"
        else:
            tx, ty = ball_x + r * 0.7, ball_y
            state = "inside → push out"

        fig = plt.figure(figsize=(7.6, 4.4), dpi=105)
        gs = fig.add_gridspec(2, 1, height_ratios=[2.2, 1.0], hspace=0.35)
        ax1 = fig.add_subplot(gs[0])
        ax2 = fig.add_subplot(gs[1])

        # Top panel: binary region + moving edge + single floating ball ring
        ax1.imshow(mask.astype(float), cmap="slate" if False else "Blues", vmin=-0.35, vmax=1.8, extent=[0, w, h, 0])
        ax1.axvline(edge_x, color="#0f172a", linewidth=2.0, linestyle="--", label="Moving Edge")
        ax1.scatter(rx[inside], ry[inside], s=20, color="#16a34a", zorder=4, label="Inside (1)")
        ax1.scatter(rx[~inside], ry[~inside], s=20, color="#dc2626", zorder=4, label="Outside (0)")
        if transitions.size >= 2:
            ax1.scatter(rx[transitions], ry[transitions], s=65, marker="D", color="#f59e0b", edgecolor="black", linewidth=0.6, zorder=5, label="Transitions")
        ax1.scatter([ball_x], [ball_y], s=55, color="#0ea5e9", edgecolor="white", linewidth=1.2, zorder=6, label="Ball Center")
        ax1.annotate(
            "",
            xy=(tx, ty),
            xytext=(ball_x, ball_y),
            arrowprops=dict(arrowstyle="->", color="#0284c7", lw=2.2),
            zorder=7,
        )
        ax1.set_xlim(35, 225)
        ax1.set_ylim(165, 15)
        ax1.set_title(f"Single Floating-Ball Mechanism  |  t={t:02d}  |  state: {state}", fontsize=10, fontweight="bold")
        ax1.legend(loc="upper right", fontsize=7.0, ncol=2, framealpha=0.88)
        ax1.set_xticks([])
        ax1.set_yticks([])

        # Bottom panel: tracked edge waveform x(t)
        history_x.append(ball_x)
        ax2.plot(ts[: t + 1], edge_xs[: t + 1] - 130.0, color="#0f172a", linestyle="--", linewidth=1.3, label="True Edge x(t)")
        ax2.plot(ts[: t + 1], np.array(history_x) - 130.0, color="#0284c7", linewidth=2.0, label="Tracked Ball x(t)")
        ax2.set_xlim(0, num_frames - 1)
        ax2.set_ylim(-50, 50)
        ax2.set_ylabel("Offset (px)", fontsize=8.5)
        ax2.set_xlabel("Frame Index", fontsize=8.5)
        ax2.grid(alpha=0.25)
        ax2.legend(loc="upper right", fontsize=7.5, ncol=2)

        fig.canvas.draw()
        gif_frames.append(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())
        plt.close(fig)

        # Update ball center toward midpoint of angular transitions (smooth step)
        ball_x = 0.75 * tx + 0.25 * ball_x
        ball_y = 0.75 * ty + 0.25 * ball_y

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(out, gif_frames, duration=0.38, loop=0)
    return out


if __name__ == "__main__":
    p = run_mechanism_demo()
    print(f"Saved {p} ({p.stat().st_size / 1024:.1f} KB)")
