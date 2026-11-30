"""Image I/O helpers for tif stacks."""

from pathlib import Path
import zipfile

import numpy as np
import tifffile


def read_tif(path):
    """Read a tif file and return (array, original_shape)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"找不到檔案：{path}")
    img = tifffile.imread(str(path))
    if img.ndim != 3:
        raise ValueError(f"僅支援 3D 影像 (Z, Y, X)，目前 ndim={img.ndim}")
    return img


def normalize_to_zyx(img, z_axis=0):
    """Move the user-declared Z axis to axis 0, returning (Z, Y, X)."""
    if img.ndim != 3:
        raise ValueError(f"僅支援 3D 影像，目前 ndim={img.ndim}")
    z_axis = int(z_axis)
    if z_axis < 0 or z_axis > 2:
        raise ValueError("z_axis 必須為 0、1 或 2")
    if z_axis != 0:
        img = np.moveaxis(img, z_axis, 0)
    return np.ascontiguousarray(img)


def save_tif(path, array, dtype=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if dtype is not None:
        array = array.astype(dtype)
    tifffile.imwrite(str(path), array)
    return path


def make_zip(zip_path, files):
    """Zip a list of (arcname, filesystem_path) pairs."""
    zip_path = Path(zip_path)
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for arcname, fpath in files:
            fpath = Path(fpath)
            if fpath.exists():
                zf.write(fpath, arcname=arcname)
    return zip_path


def preview_frame_indices(n_frames, max_frames=4):
    """Pick up to ``max_frames`` evenly spaced frame indices."""
    if n_frames <= 0:
        return []
    if n_frames <= max_frames:
        return list(range(n_frames))
    idx = [int(round(i * (n_frames - 1) / (max_frames - 1))) for i in range(max_frames)]
    # de-duplicate while preserving order
    out = []
    for v in idx:
        if not out or v != out[-1]:
            out.append(v)
    return out