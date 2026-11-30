"""Configuration defaults and environment-driven paths."""

from pathlib import Path
import os

# Cellpose / pipeline defaults (aligned with the original notebook).
DEFAULTS = {
    "diameter": 30,
    "change_rate_threshold": 0.35,
    "min_size": 15,
    "flow_threshold": 0.4,
    "stitch_threshold": 0.5,
    "cellprob_threshold": 0.0,
}

# Result / upload directories. In Colab these are pointed at Google Drive
# (or /content) through environment variables set by the bootstrap notebook.
RESULTS_DIR = Path(os.environ.get("CELLPOSE_RESULTS_DIR", "/content/cellpose_results"))
UPLOADS_DIR = Path(os.environ.get("CELLPOSE_UPLOADS_DIR", "/content/cellpose_uploads"))

# Maximum number of slices shown in a preview image.
PREVIEW_MAX_FRAMES = 4