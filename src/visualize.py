"""Preview image and variation plot generation."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .io_utils import preview_frame_indices


def save_preview(img, mask, out_path, title_prefix="Masks", max_frames=4, cmap="prism"):
    """Save a grid of original vs. overlay previews. Returns out_path."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    frames = preview_frame_indices(img.shape[0], max_frames=max_frames)
    if not frames:
        return None

    fig, axes = plt.subplots(len(frames), 2, figsize=(12, 5 * len(frames)))
    if len(frames) == 1:
        axes = [axes]

    for idx, f in enumerate(frames):
        raw = img[f].astype(float)
        norm = (raw - raw.min()) / (raw.max() - raw.min() + 1e-5)

        axes[idx][0].imshow(norm, cmap="gray")
        axes[idx][0].set_title(f"Frame {f} - Original")
        axes[idx][0].axis("off")

        axes[idx][1].imshow(norm, cmap="gray")
        m = mask[f].astype(float)
        m_masked = np.ma.masked_where(m == 0, m)
        axes[idx][1].imshow(m_masked, cmap=cmap, alpha=0.5)
        axes[idx][1].set_title(f"Frame {f} - {title_prefix}")
        axes[idx][1].axis("off")

    plt.tight_layout()
    fig.savefig(str(out_path), dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_variation(label_ids, variation_matrix, status_map, threshold, out_path):
    """Line plot of per-cluster change rate across frame transitions."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_trans = variation_matrix.shape[1]
    x = list(range(n_trans))

    fig, ax = plt.subplots(figsize=(10, 6))
    for i, lid in enumerate(label_ids):
        row = variation_matrix[i]
        color = "#2ca02c" if status_map.get(int(lid)) == "Retained" else "#d62728"
        ax.plot(x, row, marker="o", color=color, alpha=0.7, linewidth=1.5)
    ax.axhline(threshold, color="gray", linestyle="--", linewidth=1, label=f"threshold={threshold}")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{t}->{t+1}" for t in x], rotation=45)
    ax.set_xlabel("Frame transition")
    ax.set_ylabel("Change rate (1 - IoU)")
    ax.set_title("Per-cluster variation across frames")
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)
    # legend for status colors
    from matplotlib.lines import Line2D

    legend_items = [
        Line2D([0], [0], color="#2ca02c", lw=2, label="Retained"),
        Line2D([0], [0], color="#d62728", lw=2, label="Filtered"),
        Line2D([0], [0], color="gray", lw=1, linestyle="--", label=f"threshold={threshold}"),
    ]
    ax.legend(handles=legend_items, loc="best")
    plt.tight_layout()
    fig.savefig(str(out_path), dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out_path


def make_thumbnail_base64(path, max_width=512):
    try:
        from PIL import Image
        import base64
        import io

        with Image.open(path) as im:
            if im.width > max_width:
                ratio = max_width / im.width
                im = im.resize((max_width, int(im.height * ratio)))
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            return base64.b64encode(buf.getvalue()).decode("ascii")
    except Exception:
        return None