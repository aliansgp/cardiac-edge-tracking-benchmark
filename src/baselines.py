"""Fair classical baselines for cardiac contour / edge tracking."""

from __future__ import annotations

import numpy as np
import cv2
from skimage.filters import gaussian
from skimage.segmentation import active_contour


def extract_contour_points(mask: np.ndarray, num_points: int = 24) -> np.ndarray:
    """Direct OpenCV Suzuki-Abe contour baseline on a binary mask."""
    m = (mask > 0).astype(np.uint8) * 255
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        h, w = mask.shape
        return np.array([[w / 2.0, h / 2.0]] * num_points, dtype=np.float64)
    largest = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
    if len(largest) < num_points:
        idx = np.linspace(0, len(largest) - 1, num_points).astype(int)
    else:
        idx = np.linspace(0, len(largest) - 1, num_points, endpoint=False).astype(int)
    return largest[idx]


class ActiveContourTracker:
    """Active Contours / Snakes baseline (`skimage.segmentation.active_contour`)."""

    def __init__(
        self,
        alpha: float = 0.01,
        beta: float = 0.5,
        gamma: float = 0.01,
        w_line: float = 0.0,
        w_edge: float = 5.0,
        max_num_iter: int = 40,
        sigma: float = 1.5,
    ) -> None:
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.w_line = w_line
        self.w_edge = w_edge
        self.max_num_iter = max_num_iter
        self.sigma = sigma
        self.snake_rc: np.ndarray | None = None  # (N, 2) as (row, col)

    def initialize(self, init_points_xy: np.ndarray) -> np.ndarray:
        pts = np.asarray(init_points_xy, dtype=np.float64)
        self.snake_rc = pts[:, ::-1].copy()  # (x, y) -> (y, x)
        return pts.copy()

    def step(self, image: np.ndarray) -> np.ndarray:
        if self.snake_rc is None:
            raise ValueError("Call initialize() before step().")
        arr = image.astype(np.float64)
        if arr.max() <= 1.0:
            arr = arr * 255.0
        smooth = gaussian(arr, sigma=self.sigma, preserve_range=True)
        self.snake_rc = active_contour(
            smooth,
            self.snake_rc,
            boundary_condition="periodic",
            alpha=self.alpha,
            beta=self.beta,
            gamma=self.gamma,
            w_line=self.w_line,
            w_edge=self.w_edge,
            max_num_iter=self.max_num_iter,
        )
        return self.snake_rc[:, ::-1].copy()  # (y, x) -> (x, y)


class LucasKanadeTracker:
    """Pyramidal Lucas-Kanade optical flow baseline (`cv2.calcOpticalFlowPyrLK`)."""

    def __init__(
        self,
        win_size: tuple[int, int] = (21, 21),
        max_level: int = 3,
    ) -> None:
        self.lk_params = dict(
            winSize=win_size,
            maxLevel=max_level,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
        )
        self.prev_gray: np.ndarray | None = None
        self.points: np.ndarray | None = None  # (N, 1, 2) float32

    @staticmethod
    def _to_uint8(image: np.ndarray) -> np.ndarray:
        arr = image.astype(np.float64)
        mn, mx = arr.min(), arr.max()
        if mx - mn < 1e-6:
            return np.zeros_like(arr, dtype=np.uint8)
        return np.clip((arr - mn) / (mx - mn) * 255.0, 0, 255).astype(np.uint8)

    def initialize(self, first_frame: np.ndarray, init_points_xy: np.ndarray) -> np.ndarray:
        self.prev_gray = self._to_uint8(first_frame)
        pts = np.asarray(init_points_xy, dtype=np.float32)
        self.points = pts.reshape(-1, 1, 2)
        return pts.astype(np.float64)

    def step(self, frame: np.ndarray) -> np.ndarray:
        if self.prev_gray is None or self.points is None:
            raise ValueError("Call initialize() before step().")
        curr_gray = self._to_uint8(frame)
        next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            self.prev_gray, curr_gray, self.points, None, **self.lk_params
        )
        if next_pts is not None and status is not None:
            ok = status.reshape(-1) == 1
            updated = self.points.copy()
            updated[ok] = next_pts[ok]
            self.points = updated
        self.prev_gray = curr_gray
        return self.points.reshape(-1, 2).astype(np.float64)
