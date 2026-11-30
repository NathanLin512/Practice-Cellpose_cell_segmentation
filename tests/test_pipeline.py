"""Smoke tests that do not require GPU/Cellpose."""

import numpy as np

from src.stability import analyze_and_filter_stable_masks
from src.consensus import generate_unified_consensus_mask
from src.io_utils import preview_frame_indices, normalize_to_zyx


def test_stability_filters_unstable():
    masks = np.zeros((4, 8, 8), dtype=np.uint16)
    # label 1: stable (same location all frames)
    masks[:, 2:5, 2:5] = 1
    # label 2: appears only one frame -> filtered
    masks[0, 6:8, 6:8] = 2
    # label 3: moves drastically -> filtered
    masks[0, 0:2, 0:2] = 3
    masks[1, 6:8, 6:8] = 3

    filtered, df = analyze_and_filter_stable_masks(masks, change_rate_threshold=0.35)
    assert 1 in filtered
    assert 2 not in filtered
    assert 3 not in filtered
    assert (filtered == 1).sum() > 0


def test_consensus_intersection():
    masks = np.zeros((3, 6, 6), dtype=np.uint16)
    masks[:, 1:4, 1:4] = 1
    out = generate_unified_consensus_mask(masks)
    assert np.array_equal(out[1:4, 1:4], np.ones((3,3), dtype=np.uint16))
    assert out.sum() == 9


def test_preview_indices():
    assert preview_frame_indices(10, max_frames=4) == [0, 3, 6, 9]
    assert preview_frame_indices(2, max_frames=4) == [0, 1]


def test_normalize_zyx():
    arr = np.zeros((4, 5, 6))
    out = normalize_to_zyx(arr, z_axis=2)
    assert out.shape == (6, 4, 5)