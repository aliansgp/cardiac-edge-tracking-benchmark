"""Standard cardiac segmentation and boundary-tracking evaluation metrics."""

from __future__ import annotations

import numpy as np
import cv2
from scipy.spatial.distance import cdist


def polygon_to_mask(points_xy: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Rasterize ordered (N, 2) (x, y) contour points into a binary mask."""
    h, w = shape
    mask = np.zeros((h, w), dtype=np.uint8)
    pts = np.rint(points_xy).astype(np.int32).reshape(-1, 1, 2)
    if len(pts) >= 3:
        cv2.fillPoly(mask, [pts], 1)
    return mask.astype(bool)


def dice_score(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    p = pred_mask.astype(bool)
    g = gt_mask.astype(bool)
    denom = p.sum() + g.sum()
    if denom == 0:
        return 1.0
    return float(2.0 * np.logical_and(p, g).sum() / denom)


def iou_score(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    p = pred_mask.astype(bool)
    g = gt_mask.astype(bool)
    union = np.logical_or(p, g).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(p, g).sum() / union)


def center_location_error(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    py, px = np.nonzero(pred_mask > 0)
    gy, gx = np.nonzero(gt_mask > 0)
    if px.size == 0 or gx.size == 0:
        return float("nan")
    return float(np.hypot(px.mean() - gx.mean(), py.mean() - gy.mean()))


def _boundary_points(mask: np.ndarray) -> np.ndarray:
    m = (mask > 0).astype(np.uint8) * 255
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return np.empty((0, 2), dtype=np.float64)
    return np.vstack([c.reshape(-1, 2) for c in contours]).astype(np.float64)


def boundary_distances(pred_mask: np.ndarray, gt_mask: np.ndarray) -> tuple[float, float]:
    """Return symmetric (HD95, ASSD) in pixels."""
    bp = _boundary_points(pred_mask)
    bg = _boundary_points(gt_mask)
    if bp.size == 0 or bg.size == 0:
        return float("nan"), float("nan")
    dist = cdist(bp, bg, metric="euclidean")
    d_p2g = dist.min(axis=1)
    d_g2p = dist.min(axis=0)
    both = np.concatenate([d_p2g, d_g2p])
    hd95 = float(np.percentile(both, 95))
    assd = float(both.mean())
    return hd95, assd


def evaluate_contour_frame(
    pred_points_xy: np.ndarray,
    gt_mask: np.ndarray,
) -> dict[str, float]:
    """Compute Dice, IoU, HD95 (px), ASSD (px), and CLE (px) for one frame."""
    pred_mask = polygon_to_mask(pred_points_xy, gt_mask.shape)
    hd95, assd = boundary_distances(pred_mask, gt_mask)
    return {
        "dice": dice_score(pred_mask, gt_mask),
        "iou": iou_score(pred_mask, gt_mask),
        "hd95_px": hd95,
        "assd_px": assd,
        "cle_px": center_location_error(pred_mask, gt_mask),
    }
