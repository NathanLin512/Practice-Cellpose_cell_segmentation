"""Build a single 2D 'golden' consensus mask from stable 3D masks."""


import numpy as np


def generate_unified_consensus_mask(filtered_masks):
    """Pixel-wise intersection of each stable label across all frames.

    Returns a 2D uint16 mask where each surviving label keeps its id.
    """
    num_frames, height, width = filtered_masks.shape
    unique_labels = np.unique(filtered_masks)
    unique_labels = unique_labels[unique_labels != 0]

    unified_2d_mask = np.zeros((height, width), dtype=np.uint16)

    for label in unique_labels:
        label_intersection = None
        for f in range(num_frames):
            mask_layer = filtered_masks[f] == label
            if not np.any(mask_layer):
                continue
            if label_intersection is None:
                label_intersection = mask_layer.copy()
            else:
                label_intersection = np.logical_and(label_intersection, mask_layer)

        if label_intersection is not None and np.any(label_intersection):
            unified_2d_mask[label_intersection] = int(label)

    return unified_2d_mask