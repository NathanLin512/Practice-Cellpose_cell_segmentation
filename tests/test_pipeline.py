"""Smoke tests that do not require GPU/Cellpose."""

import numpy as np

from src.measurements import analyze_clusters, compute_variation_matrix
from src.consensus import generate_unified_consensus_mask
from src.io_utils import preview_frame_indices, normalize_to_zyx


def test_analyze_clusters_filters_unstable():
    masks = np.zeros((4, 8, 8), dtype=np.uint16)
    masks[:, 2:5, 2:5] = 1
    masks[0, 6:8, 6:8] = 2
    masks[0, 0:2, 0:2] = 3
    masks[1, 6:8, 6:8] = 3

    filtered, summary, variation, ids, matrix = analyze_clusters(masks, change_rate_threshold=0.35)
    assert 1 in filtered
    assert 2 not in filtered
    assert 3 not in filtered
    row = summary[summary["label_id"] == 1].iloc[0]
    assert row["status"] == "Retained"


def test_consensus_intersection():
    masks = np.zeros((3, 6, 6), dtype=np.uint16)
    masks[:, 1:4, 1:4] = 1
    out = generate_unified_consensus_mask(masks)
    assert np.array_equal(out[1:4, 1:4], np.ones((3, 3), dtype=np.uint16))
    assert out.sum() == 9


def test_preview_indices():
    assert preview_frame_indices(10, max_frames=4) == [0, 3, 6, 9]
    assert preview_frame_indices(2, max_frames=4) == [0, 1]


def test_normalize_zyx():
    arr = np.zeros((4, 5, 6))
    out = normalize_to_zyx(arr, z_axis=2)
    assert out.shape == (6, 4, 5)


def test_variation_matrix_shape():
    masks = np.zeros((4, 8, 8), dtype=np.uint16)
    masks[:, 2:5, 2:5] = 1
    ids, matrix, present = compute_variation_matrix(masks)
    assert matrix.shape == (1, 3)
    assert ids.tolist() == [1]
