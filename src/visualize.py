"""Preview image generation (matplotlib, non-interactive backend)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .io_utils import preview_frame_indices


def save_preview(img, filtered_masks, unified_mask, threshold, out_path, max_frames=4):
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
        m = filtered_masks[f].astype(float)
        m_masked = np.ma.masked_where(m == 0, m)
        axes[idx][1].imshow(m_masked, cmap="prism", alpha=0.5)
        axes[idx][1].set_title(f"Frame {f} - Stable Masks (thr={threshold})")
        axes[idx][1].axis("off")

    plt.tight_layout()
    fig.savefig(str(out_path), dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out_path


def make_thumbnail_base64(path, max_width=512):
    """Return a base64-encoded PNG thumbnail (or None on failure)."""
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