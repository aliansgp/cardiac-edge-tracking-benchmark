"""Synthetic beating-heart phantom generator for unit tests & ethics-free demos."""

from __future__ import annotations

import numpy as np


def generate_cardiac_phantom_sequence(
    num_frames: int = 60,
    size: tuple[int, int] = (256, 256),
    seed: int = 42,
    speckle_std: float = 0.08,
    dropout_frames: tuple[int, ...] = (22, 23, 24),
    occlude_side: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate `(frames, gt_masks, noisy_masks)` simulating a beating left ventricle.

    Returns:
        frames: float32 array (T, H, W) in [0, 1] with realistic speckle/blur.
        gt_masks: bool array (T, H, W) ground-truth cavity mask.
        noisy_masks: bool array (T, H, W) degraded mask simulating acoustic
            shadowing/partial occlusion and salt-and-pepper boundary noise.
    """
    rng = np.random.default_rng(seed)
    h, w = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)

    frames = np.zeros((num_frames, h, w), dtype=np.float32)
    gt_masks = np.zeros((num_frames, h, w), dtype=bool)
    noisy_masks = np.zeros((num_frames, h, w), dtype=bool)

    for t in range(num_frames):
        phase = 2.0 * np.pi * t / 30.0  # ~2 cardiac cycles
        rx = 46.0 + 10.0 * np.cos(phase)
        ry = 62.0 + 13.0 * np.cos(phase)
        cx = w / 2.0 + 6.0 * np.sin(phase * 0.5)
        cy = h / 2.0 + 4.0 * np.sin(phase)

        # Slightly asymmetric pear-like cardiac cavity
        dx = (xx - cx) / rx
        dy = (yy - cy) / ry
        taper = 1.0 + 0.14 * np.clip(dy, -1.0, 1.0)
        dist = (dx / taper) ** 2 + dy ** 2
        gt = dist <= 1.0

        # Synthetic echocardiogram-like grayscale intensity
        wall = (dist > 0.92) & (dist <= 1.38)
        img = np.full((h, w), 0.18, dtype=np.float64)
        img[gt] = 0.12
        img[wall] = 0.72
        # Soft multiplicative speckle noise
        img *= 1.0 + rng.normal(0.0, speckle_std, size=(h, w))
        img = np.clip(img, 0.0, 1.0)

        # Degraded mask: random boundary specks + optional occlusion band
        nm = gt.copy()
        if t in dropout_frames:
            # Severe partial frame dropout (50% missing mask)
            nm[:, w // 2 :] = False
        elif occlude_side and 36 <= t <= 42:
            # Acoustic shadow strip occluding left lateral wall
            nm[:, int(cx - 0.95 * rx) : int(cx - 0.25 * rx)] = False

        # Small random noise specks simulating imperfect segmentation
        specks = rng.random((h, w)) < 0.0015
        nm = nm | specks

        frames[t] = img.astype(np.float32)
        gt_masks[t] = gt
        noisy_masks[t] = nm

    return frames, gt_masks, noisy_masks
