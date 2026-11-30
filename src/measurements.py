"""Per-cluster variation analysis for 3D masks."""

import numpy as np
import pandas as pd


def compute_variation_matrix(masks):
    """Return (label_ids, variation_matrix, frames_present_map).

    variation_matrix has shape (n_labels, n_frames-1). Each entry is the
    change rate (1 - IoU) between adjacent frames. If a cluster is absent
    from one of the two frames, the value is 1.0 (maximal change). If it is
    absent from both, the value is NaN.
    """
    num_frames = masks.shape[0]
    labels = [int(x) for x in np.unique(masks) if x != 0]
    n_trans = max(num_frames - 1, 1)
    matrix = np.full((len(labels), n_trans), np.nan, dtype=float)
    frames_present_map = {}

    for i, label in enumerate(labels):
        present = [f for f in range(num_frames) if np.any(masks[f] == label)]
        frames_present_map[label] = present
        for t in range(n_trans):
            f1, f2 = t, t + 1
            in1 = f1 in present
            in2 = f2 in present
            if in1 and in2:
                m1 = masks[f1] == label
                m2 = masks[f2] == label
                inter = np.logical_and(m1, m2).sum()
                union = np.logical_or(m1, m2).sum()
                iou = inter / union if union > 0 else 0.0
                matrix[i, t] = 1.0 - iou
            elif in1 or in2:
                matrix[i, t] = 1.0

    return np.array(labels, dtype=int), matrix, frames_present_map


def overall_change_rate_from_present(masks, label):
    """Original metric: mean(1 - IoU) over consecutive present frames."""
    num_frames = masks.shape[0]
    present = [f for f in range(num_frames) if np.any(masks[f] == label)]
    if len(present) < 2:
        return 1.0
    rates = []
    for i in range(len(present) - 1):
        m1 = masks[present[i]] == label
        m2 = masks[present[i + 1]] == label
        inter = np.logical_and(m1, m2).sum()
        union = np.logical_or(m1, m2).sum()
        iou = inter / union if union > 0 else 0.0
        rates.append(1.0 - iou)
    return float(np.mean(rates)) if rates else 1.0


def analyze_clusters(masks, change_rate_threshold=0.35):
    """Filter clusters by overall change rate.

    Returns (filtered_masks, summary_df, variation_df, label_ids, variation_matrix).
    """
    labels, variation_matrix, frames_present_map = compute_variation_matrix(masks)

    rows = []
    stable = []
    for idx, label in enumerate(labels):
        rate = overall_change_rate_from_present(masks, int(label))
        status = "Retained" if rate <= change_rate_threshold else "Filtered"
        if status == "Retained":
            stable.append(int(label))
        pixel_count = int(np.sum(masks == label))
        coords = np.argwhere(masks == label)
        if len(coords) > 0:
            cy = float(np.mean(coords[:, 1]))
            cx = float(np.mean(coords[:, 2]))
        else:
            cy, cx = float("nan"), float("nan")
        rows.append({
            "label_id": int(label),
            "frames": frames_present_map[int(label)],
            "pixel_count": pixel_count,
            "centroid_y": round(cy, 2),
            "centroid_x": round(cx, 2),
            "overall_change_rate": round(rate, 4),
            "status": status,
        })

    filtered_masks = np.zeros_like(masks)
    for label in stable:
        filtered_masks[masks == label] = label

    summary_df = pd.DataFrame(rows)

    # variation_df: one row per (label, transition)
    var_rows = []
    n_trans = variation_matrix.shape[1]
    for idx, label in enumerate(labels):
        for t in range(n_trans):
            val = variation_matrix[idx, t]
            var_rows.append({
                "label_id": int(label),
                "transition": f"{t}->{t+1}",
                "change_rate": None if (val != val) else round(float(val), 4),
            })
    variation_df = pd.DataFrame(var_rows)

    return filtered_masks, summary_df, variation_df, labels, variation_matrix
