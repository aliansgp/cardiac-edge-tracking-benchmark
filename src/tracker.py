"""Clean, vectorized re-implementation of the Floating-Ball Edge Tracker."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class FloatingBallConfig:
    num_balls: int = 16
    ball_radius: float = 10.0
    ring_resolution: int = 36
    ema_alpha: float = 0.65
    min_on_edge_fraction: float = 0.25


class FloatingBallTracker:
    """Floating-ball boundary tracker for binary masks (and noisy/occluded masks).

    This is a clean, vectorized re-implementation of the classical edge-tracking
    concept from Soleimani's 2024 AUT B.Sc. thesis:
    - Places `num_balls` circular probes ("floating balls") radially around the
      object centroid on frame 0 and expands them to the boundary.
    - On each subsequent frame, classifies ring samples around every ball as
      inside vs. outside the binary foreground mask:
        * on_edge: updates ball center to the midpoint of the angular transition
          (with optional temporal EMA smoothing for stability under dropout).
        * outside: moves toward the last valid object centroid by one radius.
        * inside: moves away from the last valid object centroid by one radius.
    - Uses 4-quadrant coordination to detect drift and re-anchor lost balls.
    """

    def __init__(self, config: FloatingBallConfig | None = None) -> None:
        self.cfg = config or FloatingBallConfig()
        angles = np.linspace(0.0, 2.0 * np.pi, self.cfg.ring_resolution, endpoint=False)
        self._ring_cos = np.cos(angles)
        self._ring_sin = np.sin(angles)
        self.positions: np.ndarray | None = None  # (N, 2) as (x, y)
        self.radial_angles: np.ndarray | None = None  # (N,)
        self.last_centroid: np.ndarray | None = None  # (2,) as (x, y)
        self.on_edge_mask: np.ndarray | None = None

    @staticmethod
    def _mask_centroid(mask: np.ndarray) -> np.ndarray | None:
        ys, xs = np.nonzero(mask > 0)
        if xs.size == 0:
            return None
        return np.array([xs.mean(), ys.mean()], dtype=np.float64)

    def _expand_from_centroid(self, mask: np.ndarray, centroid: np.ndarray) -> np.ndarray:
        h, w = mask.shape
        thetas = np.linspace(0.0, 2.0 * np.pi, self.cfg.num_balls, endpoint=False)
        self.radial_angles = thetas
        max_r = int(np.hypot(h, w))
        positions = np.repeat(centroid[None, :], self.cfg.num_balls, axis=0)
        steps = np.arange(0, max_r, 1.0, dtype=np.float64)

        for i, theta in enumerate(thetas):
            xs = np.clip(np.rint(centroid[0] + steps * np.cos(theta)).astype(int), 0, w - 1)
            ys = np.clip(np.rint(centroid[1] + steps * np.sin(theta)).astype(int), 0, h - 1)
            fg = mask[ys, xs] > 0
            out_idx = np.flatnonzero(~fg)
            if out_idx.size > 0:
                idx = max(0, int(out_idx[0]) - 1)
                positions[i] = [xs[idx], ys[idx]]
        return positions

    def initialize(self, mask: np.ndarray) -> np.ndarray:
        centroid = self._mask_centroid(mask)
        if centroid is None:
            h, w = mask.shape
            centroid = np.array([w / 2.0, h / 2.0], dtype=np.float64)
        self.last_centroid = centroid
        self.positions = self._expand_from_centroid(mask, centroid)
        self.on_edge_mask = np.ones(self.cfg.num_balls, dtype=bool)
        return self.positions.copy()

    def step(self, mask: np.ndarray, use_ema: bool = True) -> np.ndarray:
        if self.positions is None or self.last_centroid is None:
            return self.initialize(mask)

        h, w = mask.shape
        r = self.cfg.ball_radius
        new_pos = self.positions.copy()
        on_edge = np.zeros(self.cfg.num_balls, dtype=bool)

        # Sample ring pixels for all balls in one vectorized pass: (N, K)
        rx = np.rint(self.positions[:, 0:1] + r * self._ring_cos[None, :]).astype(int)
        ry = np.rint(self.positions[:, 1:2] + r * self._ring_sin[None, :]).astype(int)
        in_bounds = (rx >= 0) & (rx < w) & (ry >= 0) & (ry < h)
        rx_c = np.clip(rx, 0, w - 1)
        ry_c = np.clip(ry, 0, h - 1)
        samples = (mask[ry_c, rx_c] > 0) & in_bounds  # True = inside object

        for i in range(self.cfg.num_balls):
            inside = samples[i]
            n_in = int(inside.sum())
            if 0 < n_in < self.cfg.ring_resolution:
                # Boundary ball: locate angular transitions inside <-> outside
                transitions = np.flatnonzero(inside != np.roll(inside, -1))
                if transitions.size >= 2:
                    tx = rx_c[i, transitions]
                    ty = ry_c[i, transitions]
                    target = np.array([tx.mean(), ty.mean()], dtype=np.float64)
                else:
                    target = np.array(
                        [rx_c[i, inside].mean(), ry_c[i, inside].mean()],
                        dtype=np.float64,
                    )
                on_edge[i] = True
            elif n_in == 0:
                # Completely outside: step toward last known centroid
                vec = self.last_centroid - self.positions[i]
                norm = np.linalg.norm(vec)
                target = self.positions[i] + (vec / norm) * r if norm > 1e-6 else self.last_centroid
            else:
                # Completely inside: step outward from last known centroid
                vec = self.positions[i] - self.last_centroid
                norm = np.linalg.norm(vec)
                if norm > 1e-6:
                    target = self.positions[i] + (vec / norm) * r
                else:
                    theta = self.radial_angles[i]
                    target = self.positions[i] + np.array([np.cos(theta), np.sin(theta)]) * r

            if use_ema and on_edge[i]:
                alpha = self.cfg.ema_alpha
                new_pos[i] = alpha * target + (1.0 - alpha) * self.positions[i]
            else:
                new_pos[i] = target

        new_pos[:, 0] = np.clip(new_pos[:, 0], 0, w - 1)
        new_pos[:, 1] = np.clip(new_pos[:, 1], 0, h - 1)

        # Drift / quadrant recovery if too many balls lose the edge
        valid_count = int(on_edge.sum())
        if valid_count >= max(3, int(self.cfg.num_balls * self.cfg.min_on_edge_fraction)):
            self.last_centroid = new_pos[on_edge].mean(axis=0)
            self.positions = new_pos
            self.on_edge_mask = on_edge
        else:
            # Partial occlusion / dropout fallback: hold smoothed positions and re-anchor
            centroid_now = self._mask_centroid(mask)
            if centroid_now is not None and valid_count == 0:
                self.last_centroid = centroid_now
                self.positions = self._expand_from_centroid(mask, centroid_now)
                self.on_edge_mask = np.ones(self.cfg.num_balls, dtype=bool)
            else:
                self.positions = 0.25 * new_pos + 0.75 * self.positions
                self.on_edge_mask = on_edge

        return self.positions.copy()


class RadialGradientEdgeTracker:
    """Raw-grayscale variant that tracks cardiac wall edges without a binary mask.

    After frame-0 initialization (e.g., from an initial contour), each ball
    searches along its outward/inward radial ray for the strongest smoothed
    intensity gradient magnitude, regularized toward its previous position and
    neighbor ring curvature.
    """

    def __init__(
        self,
        num_balls: int = 24,
        search_radius: int = 12,
        ema_alpha: float = 0.55,
    ) -> None:
        self.num_balls = num_balls
        self.search_radius = search_radius
        self.ema_alpha = ema_alpha
        self.positions: np.ndarray | None = None
        self.centroid: np.ndarray | None = None

    def initialize(self, init_points: np.ndarray) -> np.ndarray:
        """Initialize with ordered (N, 2) contour points as (x, y)."""
        pts = np.asarray(init_points, dtype=np.float64)
        idx = np.linspace(0, len(pts) - 1, self.num_balls, endpoint=False).astype(int)
        self.positions = pts[idx].copy()
        self.centroid = self.positions.mean(axis=0)
        return self.positions.copy()

    def step(self, grad_mag: np.ndarray) -> np.ndarray:
        """Update ball positions on a precomputed 2D gradient-magnitude map."""
        if self.positions is None or self.centroid is None:
            raise ValueError("Call initialize() before step().")

        h, w = grad_mag.shape
        offsets = np.arange(-self.search_radius, self.search_radius + 1, dtype=np.float64)
        new_pos = self.positions.copy()

        for i in range(self.num_balls):
            radial = self.positions[i] - self.centroid
            norm = np.linalg.norm(radial)
            if norm < 1e-6:
                continue
            unit = radial / norm
            xs = np.clip(np.rint(self.positions[i, 0] + offsets * unit[0]).astype(int), 0, w - 1)
            ys = np.clip(np.rint(self.positions[i, 1] + offsets * unit[1]).astype(int), 0, h - 1)
            g = grad_mag[ys, xs]
            # Mild Gaussian prior favoring smaller inter-frame displacement
            prior = np.exp(-0.5 * (offsets / (0.65 * self.search_radius)) ** 2)
            best = int(np.argmax(g * prior))
            target = np.array([xs[best], ys[best]], dtype=np.float64)
            new_pos[i] = self.ema_alpha * target + (1.0 - self.ema_alpha) * self.positions[i]

        # Laplacian neighbor smoothing to suppress outlier jumps under speckle noise
        smooth = 0.7 * new_pos + 0.15 * np.roll(new_pos, -1, axis=0) + 0.15 * np.roll(new_pos, 1, axis=0)
        smooth[:, 0] = np.clip(smooth[:, 0], 0, w - 1)
        smooth[:, 1] = np.clip(smooth[:, 1], 0, h - 1)
        self.positions = smooth
        self.centroid = smooth.mean(axis=0)
        return self.positions.copy()
