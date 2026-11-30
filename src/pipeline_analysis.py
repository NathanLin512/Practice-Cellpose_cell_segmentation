"""Analysis pipeline: segmentation + per-cluster variation + filtering + consensus."""

from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio

from .config import DEFAULTS
from .io_utils import normalize_to_zyx, read_tif, save_tif, preview_frame_indices
from .segmentation import run_segmentation
from .measurements import analyze_clusters
from .consensus import generate_unified_consensus_mask
from .visualize import save_preview, plot_variation


def merge_params(user_params=None):
    params = dict(DEFAULTS)
    if user_params:
        for k, v in user_params.items():
            if v is not None:
                params[k] = v
    return params


def run_analysis(input_path, output_dir, params=None, z_axis=0, preview_frames=None):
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

    filtered_masks, summary_df, variation_df, label_ids, variation_matrix = analyze_clusters(
        masks, change_rate_threshold=params["change_rate_threshold"]
    )
    consensus_mask = generate_unified_consensus_mask(filtered_masks)

    # save arrays
    masks_path = save_tif(output_dir / "masks.tif", masks, dtype=np.uint16)
    filtered_path = save_tif(output_dir / "filtered_masks.tif", filtered_masks, dtype=np.uint16)
    consensus_path = save_tif(output_dir / "consensus_mask.tif", consensus_mask, dtype=np.uint16)

    info_path = output_dir / "label_info.csv"
    summary_df.to_csv(info_path, index=False)

    variation_path = output_dir / "variation.csv"
    variation_df.to_csv(variation_path, index=False)

    # previews
    preview_seg = save_preview(img, masks, output_dir / "preview_segmentation.png",
                               title_prefix="Cellpose masks", max_frames=4)
    preview_filt = save_preview(img, filtered_masks, output_dir / "preview_filtered.png",
                                title_prefix="Stable masks", max_frames=4)
    preview_cons = save_preview(img, np.broadcast_to(consensus_mask[np.newaxis, ...], img.shape),
                                output_dir / "preview_consensus.png",
                                title_prefix="Consensus mask", max_frames=4)

    status_map = {int(r["label_id"]): r["status"] for _, r in summary_df.iterrows()}
    variation_plot = plot_variation(label_ids, variation_matrix, status_map,
                                    params["change_rate_threshold"],
                                    output_dir / "variation.png")

    # .mat (mask + cluster info)
    retained_ids = [int(x) for x in summary_df.loc[summary_df["status"] == "Retained", "label_id"]]
    mat_path = output_dir / "result.mat"
    sio.savemat(str(mat_path), {
        "filtered_masks_3d": filtered_masks,
        "consensus_mask_2d": consensus_mask,
        "original_image": img,
        "cluster_ids": np.array(retained_ids, dtype=int),
        "all_cluster_ids": np.array(label_ids, dtype=int),
    })

    summary = {
        "input_shape_raw": list(img_raw.shape),
        "input_shape_zyx": list(img.shape),
        "num_labels_raw": int(masks.max()),
        "num_labels_retained": int(len(retained_ids)),
        "num_labels_filtered": int(len(label_ids) - len(retained_ids)),
        "params": params,
    }
    return {
        "output_dir": str(output_dir),
        "files": {
            "masks": str(masks_path),
            "filtered_masks": str(filtered_path),
            "consensus_mask": str(consensus_path),
            "label_info_csv": str(info_path),
            "variation_csv": str(variation_path),
            "preview_segmentation": str(preview_seg) if preview_seg else None,
            "preview_filtered": str(preview_filt) if preview_filt else None,
            "preview_consensus": str(preview_cons) if preview_cons else None,
            "variation_plot": str(variation_plot) if variation_plot else None,
            "mat": str(mat_path),
        },
        "summary": summary,
        "summary_df": summary_df,
        "variation_df": variation_df,
        "label_ids": label_ids,
        "variation_matrix": variation_matrix,
        "img": img,
        "masks": masks,
        "filtered_masks": filtered_masks,
        "consensus_mask": consensus_mask,
    }
