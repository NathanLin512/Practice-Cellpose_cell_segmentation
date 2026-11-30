"""High-level pipeline: image -> masks -> stable masks -> consensus mask."""

from pathlib import Path

import numpy as np
import pandas as pd

from .config import DEFAULTS
from .io_utils import normalize_to_zyx, read_tif, save_tif
from .segmentation import run_segmentation
from .stability import analyze_and_filter_stable_masks
from .consensus import generate_unified_consensus_mask
from .visualize import save_preview


def merge_params(user_params=None):
    params = dict(DEFAULTS)
    if user_params:
        for k, v in user_params.items():
            if v is not None:
                params[k] = v
    return params


def run_pipeline(input_path, output_dir, params=None, z_axis=0, generate_preview=True):
    """Process one image and write all artifacts into output_dir.

    Returns a dict with paths and summary.
    """
    params = merge_params(params)
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    img_raw = read_tif(input_path)
    img = normalize_to_zyx(img_raw, z_axis=z_axis)

    masks, flows, styles = run_segmentation(
        img,
        diameter=params["diameter"],
        z_axis=0,
        do_3D=False,
        stitch_threshold=params["stitch_threshold"],
        flow_threshold=params["flow_threshold"],
        cellprob_threshold=params["cellprob_threshold"],
        min_size=params["min_size"],
    )

    filtered_masks, info_df = analyze_and_filter_stable_masks(
        masks, change_rate_threshold=params["change_rate_threshold"]
    )
    unified_mask = generate_unified_consensus_mask(filtered_masks)

    masks_path = save_tif(output_dir / "chloroplast_masks.tif", masks, dtype=np.uint16)
    filtered_path = save_tif(output_dir / "filtered_masks.tif", filtered_masks, dtype=np.uint16)
    unified_path = save_tif(output_dir / "unified_consensus_mask.tif", unified_mask, dtype=np.uint16)

    info_path = output_dir / "label_info.csv"
    info_df.to_csv(info_path, index=False)

    preview_path = None
    if generate_preview:
        preview_path = save_preview(img, filtered_masks, unified_mask,
                                   params["change_rate_threshold"],
                                   output_dir / "preview.png")

    summary = {
        "input_shape_raw": list(img_raw.shape),
        "input_shape_zyx": list(img.shape),
        "num_labels_raw": int(masks.max()),
        "num_labels_stable": int(len(np.unique(filtered_masks)) - 1),
        "num_labels_consensus": int(len(np.unique(unified_mask)) - 1),
        "params": params,
    }
    return {
        "output_dir": str(output_dir),
        "files": {
            "masks": str(masks_path),
            "filtered_masks": str(filtered_path),
            "unified_mask": str(unified_path),
            "info_csv": str(info_path),
            "preview": str(preview_path) if preview_path else None,
        },
        "summary": summary,
        "info_df": info_df,
    }