"""Cross-frame stability analysis and filtering of 3D masks."""

import numpy as np
import pandas as pd


def analyze_and_filter_stable_masks(masks, change_rate_threshold=0.35):
    """Filter labels whose adjacent-frame IoU change rate is too high.

    Returns (filtered_masks, info_df). ``info_df`` has columns:
    label_id, frames, change_rate, status.
    """
    num_frames = masks.shape[0]
    unique_labels = np.unique(masks)
    unique_labels = unique_labels[unique_labels != 0]

    stable_labels = []
    label_info_list = []

    for label in unique_labels:
        frames_present = [f for f in range(num_frames) if np.any(masks[f] == label)]

        if len(frames_present) < 2:
            label_info_list.append(
                {"label_id": int(label), "frames": frames_present, "change_rate": 1.0, "status": "Filtered"}
            )
            continue

        ious = []
        for i in range(len(frames_present) - 1):
            f1 = frames_present[i]
            f2 = frames_present[i + 1]
            mask1 = masks[f1] == label
            mask2 = masks[f2] == label
            intersection = np.logical_and(mask1, mask2).sum()
            union = np.logical_or(mask1, mask2).sum()
            iou = intersection / union if union > 0 else 0.0
            ious.append(iou)

        avg_iou = float(np.mean(ious)) if ious else 0.0
        change_rate = 1.0 - avg_iou
        is_stable = change_rate <= change_rate_threshold
        status = "Retained" if is_stable else "Filtered"

        label_info_list.append(
            {
                "label_id": int(label),
                "frames": frames_present,
                "change_rate": round(change_rate, 4),
                "status": status,
            }
        )
        if is_stable:
            stable_labels.append(int(label))

    filtered_masks = np.zeros_like(masks)
    for label in stable_labels:
        filtered_masks[masks == label] = label

    info_df = pd.DataFrame(label_info_list)
    return filtered_masks, info_df