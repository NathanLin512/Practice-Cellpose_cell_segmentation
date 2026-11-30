# Cellpose 葉綠體分析（本地端，Apple Silicon）

本專案在 macOS（Apple Silicon）上以本地方式執行 Cellpose 葉綠體分割與變動量分析。環境使用 `uv` 管理，推論使用 PyTorch 的 MPS（Metal）後端。

## 需求

- macOS 12.3 以上，Apple Silicon（arm64）
- Python 3.11
- `uv`（套件與虛擬環境管理）

安裝 `uv`：

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

## 建立環境

```bash
git clone https://github.com/NathanLin512/Practice-Cellpose_cell_segmentation.git
cd Practice-Cellpose_cell_segmentation

uv python install 3.11
uv sync
```

`uv sync` 會依 `pyproject.toml` 建立 `.venv` 並安裝依賴。

## 執行分析

```bash
uv run run-analysis \
  --input /path/to/your.tif \
  --output ./results/run_01 \
  --diameter 30 \
  --change-rate-threshold 0.35
```

強制使用 CPU：

```bash
uv run run-analysis --input /path/to/your.tif --output ./results/run_01 --cpu
```

也可以使用 Python：

```bash
uv run python -c "
import sys; sys.path.insert(0, '.')
from src.pipeline_analysis import run_analysis
r = run_analysis('/path/to/your.tif', './results/run_01', params={'diameter': 30})
print(r['summary'])
"
```

## 輸出

輸出目錄包含：

- `masks.tif`
- `filtered_masks.tif`
- `consensus_mask.tif`
- `label_info.csv`
- `variation.csv`
- `preview_segmentation.png`
- `preview_filtered.png`
- `preview_consensus.png`
- `variation.png`
- `result.mat`（`mask` 為 (Y, X)，`cluster_ids` 為保留的 cluster）

## Apple Metal（MPS）說明

程式會依序檢查 CUDA、MPS、CPU。在 Apple Silicon 上會使用 `torch.device("mps")`。若某個運算在 MPS 不支援，可加上 `--cpu` 改用 CPU。

## 專案結構

```
src/
  config.py
  io_utils.py
  segmentation.py
  measurements.py
  consensus.py
  visualize.py
  pipeline_analysis.py
scripts/
  run_analysis.py
pyproject.toml
```

## 本地檢查

```bash
uv run python -m compileall -q src
uv run python -c "import sys; sys.path.insert(0,'.'); import tests.test_pipeline as t; t.test_analyze_clusters_filters_unstable(); t.test_consensus_intersection(); t.test_preview_indices(); t.test_normalize_zyx(); t.test_variation_matrix_shape(); print('ok')"
```

## 技術引用

- Cellpose: Stringer, C., Wang, T., Michaelos, M., & Pachitariu, M. (2021). Cellpose: a generalist algorithm for cellular segmentation. *Nature Methods*, 18(1), 100-106. https://doi.org/10.1038/s41592-020-01018-x
- PyTorch MPS backend: PyTorch. *Accelerated PyTorch training on Mac*. https://pytorch.org/blog/introducing-accelerated-pytorch-training-on-mac/
- uv: Astral. *uv documentation*. https://docs.astral.sh/uv/
- NumPy: Harris, C. R., et al. (2020). Array programming with NumPy. *Nature*, 585, 357-362. https://doi.org/10.1038/s41586-020-2649-2
- pandas: McKinney, W. (2010). Data structures for statistical computing in Python. *Proceedings of the 9th Python in Science Conference*, 56-61.
- SciPy: Virtanen, P., et al. (2020). SciPy 1.0: fundamental algorithms for scientific computing in Python. *Nature Methods*, 17, 261-272. https://doi.org/10.1038/s41592-019-0686-2
- Matplotlib: Hunter, J. D. (2007). Matplotlib: A 2D graphics environment. *Computing in Science & Engineering*, 9(3), 90-95. https://doi.org/10.1109/MCSE.2007.55
- tifffile: Gohlke, C. *tifffile*. https://github.com/cgohlke/tifffile
- Pillow: Clark, A., et al. *Pillow*. https://python-pillow.org/

## 計畫文件

詳細的本地化計畫見 `PLAN_LOCAL.md`。