"""Cellpose model loading and inference."""

_MODEL_CACHE = {}


def get_device(prefer_gpu=True):
    """Return the best available torch device (CUDA, MPS, or CPU)."""
    try:
        import torch
    except Exception:
        return None
    if not prefer_gpu:
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _import_cellpose():
    from cellpose import models

    return models


def get_model(model_type="cyto3", gpu=True, device=None):
    """Return a cached CellposeModel."""
    if device is None:
        device = get_device(prefer_gpu=gpu)
    key = (model_type, str(device))
    if key not in _MODEL_CACHE:
        models = _import_cellpose()
        _MODEL_CACHE[key] = models.CellposeModel(model_type=model_type, device=device)
    return _MODEL_CACHE[key]


def run_segmentation(img, diameter=30, z_axis=0, do_3D=False,
                     stitch_threshold=0.5, flow_threshold=0.4,
                     cellprob_threshold=0.0, min_size=15, model_type="cyto3",
                     gpu=True, device=None):
    """Run Cellpose and return (masks, flows, styles)."""
    model = get_model(model_type=model_type, gpu=gpu, device=device)
    masks, flows, styles = model.eval(
        img,
        diameter=diameter,
        z_axis=z_axis,
        do_3D=do_3D,
        stitch_threshold=stitch_threshold,
        flow_threshold=flow_threshold,
        cellprob_threshold=cellprob_threshold,
        min_size=min_size,
    )
    return masks, flows, styles