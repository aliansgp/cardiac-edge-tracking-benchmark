"""Pytest smoke tests for trackers, baselines, and metrics."""

import numpy as np

from src.baselines import extract_contour_points
from src.metrics import evaluate_contour_frame
from src.phantom import generate_cardiac_phantom_sequence
from src.tracker import FloatingBallConfig, FloatingBallTracker, RadialGradientEdgeTracker


def test_floating_ball_tracks_clean_phantom() -> None:
    frames, gt_masks, _ = generate_cardiac_phantom_sequence(num_frames=12, size=(128, 128))
    tracker = FloatingBallTracker(FloatingBallConfig(num_balls=20, ball_radius=6.0))
    pts0 = tracker.initialize(gt_masks[0])
    assert pts0.shape == (20, 2)
    scores = []
    for t in range(1, len(frames)):
        pts = tracker.step(gt_masks[t])
        m = evaluate_contour_frame(pts, gt_masks[t])
        scores.append(m["dice"])
    assert np.mean(scores) > 0.80


def test_radial_gradient_tracker_runs_on_raw_grayscale() -> None:
    frames, gt_masks, _ = generate_cardiac_phantom_sequence(num_frames=8, size=(128, 128))
    init = extract_contour_points(gt_masks[0], num_points=20)
    tracker = RadialGradientEdgeTracker(num_balls=20, search_radius=8)
    tracker.initialize(init)
    pts = tracker.step(np.gradient(frames[1])[0] ** 2 + np.gradient(frames[1])[1] ** 2)
    assert pts.shape == (20, 2)
    assert np.isfinite(pts).all()
