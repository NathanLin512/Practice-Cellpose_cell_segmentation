# Cellpose 葉綠體變動量分析（Colab）

本專案將原本的 Colab notebook 重構為可重用的 Python 套件，專注於：

- 讀取 3D（Z-stack）`.tif` 影像
- 使用 Cellpose `cyto3` 進行 2D 逐層分割與跨層拼接
- 計算每個 cluster 的 per-frame 變動量（1 - IoU）
- 保留整體變動量低的 cluster
- 生成共識 2D mask（跨 Frame 像素交集）
- 輸出預覽圖、統計表、變動量圖與 `.mat`

全程在 Google Colab 執行，不使用 API 或 tunnel。

## 架構概覽

```
src/
  config.py            # 預設參數
  io_utils.py          # tif 讀寫、軸向校正、zip
  segmentation.py      # Cellpose 模型載入與推論
  measurements.py      # per-cluster 變動量分析與篩選
  consensus.py         # 跨 Frame 交集 → 共識 Mask
  visualize.py         # 預覽圖與變動量圖
  pipeline_analysis.py # 串接完整分析流程

notebooks/
  colab_analysis.ipynb # Colab 入口

tests/
  test_pipeline.py     # 不需 GPU 的 smoke tests
```

資料流：`讀 tif → 正規化 → Cellpose 分割 → 變動量分析 → 篩選 → 共識 mask → 預覽/圖表/.mat → 存 Drive`

## 快速開始（Colab）

1. 開啟 https://colab.research.google.com
2. File → Open notebook → GitHub → `NathanLin512/Practice-Cellpose_cell_segmentation`
3. 選擇 `notebooks/colab_analysis.ipynb`
4. Runtime → Change runtime type → T4 GPU
5. 依序執行各格，並在第 4 格設定 `INPUT_TIF`

## 預設參數

- `diameter=30`
- `change_rate_threshold=0.35`
- `min_size=15`
- `flow_threshold=0.4`
- `stitch_threshold=0.5`
- `cellprob_threshold=0.0`

## 輸出（Google Drive：`MyDrive/cellpose_analysis/run_01/`）

- `masks.tif`：Cellpose 原始分割結果
- `filtered_masks.tif`：保留的低變動 cluster
- `consensus_mask.tif`：跨 Frame 交集的共識 2D mask
- `label_info.csv`：cluster 摘要（frames、pixel_count、centroid、overall_change_rate、status）
- `variation.csv`：每 cluster 每段變動率
- `preview_segmentation.png`
- `preview_filtered.png`
- `preview_consensus.png`
- `variation.png`：變動量變化圖
- `result.mat`：僅含 `mask` (Y, X) 與 `cluster_ids`

## .mat 使用

```matlab
data = load('result.mat');
mask = data.mask;        % (Y, X)
ids  = data.cluster_ids; % 保留的 cluster ids
cluster_mask = (mask == ids(1));
```

## 本地檢查

```bash
python -m compileall -q src
python -c "import sys; sys.path.insert(0,'.'); import tests.test_pipeline as t; t.test_analyze_clusters_filters_unstable(); t.test_consensus_intersection(); t.test_preview_indices(); t.test_normalize_zyx(); t.test_variation_matrix_shape(); print('ok')"
```

## Git

```bash
git clone https://github.com/NathanLin512/Practice-Cellpose_cell_segmentation.git
```