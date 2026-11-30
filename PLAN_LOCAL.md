# 本地端 Apple Metal 執行計畫

## 1. 目標

將現有的 cellpose 分析流程改為在 macOS（Apple Silicon）本地執行，使用 PyTorch MPS 後端加速 Cellpose 推論，並以 `uv` 管理 Python 環境與依賴。

## 2. 範圍

包含：
- 環境建置與依賴管理
- Apple Metal（MPS）裝置選擇與備援
- 移除 Colab 專屬程式碼（Google Drive 掛載、IPython 顯示、tunnel）
- 命令列執行入口
- 本地輸出與驗證

不包含：
- Web API 與 tunnel
- Colab notebook 部署

## 3. 環境需求

- macOS 12.3 以上
- Apple Silicon（arm64）
- Python 3.11
- uv

## 4. 專案結構調整

```
src/segmentation.py      # 新增 MPS 裝置選擇
scripts/run_analysis.py  # 本地命令列入口
pyproject.toml           # uv 專案定義
README_LOCAL.md          # 本地使用說明
```

## 5. Apple Metal 適配

`src/segmentation.py` 的 `get_device()` 依序檢查：

1. CUDA（若有 NVIDIA GPU）
2. MPS（Apple Metal）
3. CPU

Cellpose 的 `CellposeModel` 透過 `device` 參數指定裝置。若 MPS 不支援某個運算，使用者可使用 `--cpu` 強制 CPU。

## 6. 移除 Colab 依賴

- 刪除 Google Drive 掛載，改用本地路徑
- 移除 IPython inline 顯示，改為儲存 PNG 檔
- 移除 ngrok / cloudflared
- 結果寫入使用者指定的 `--output` 目錄

## 7. 環境建置步驟

```bash
uv python install 3.11
uv sync
```

## 8. 執行步驟

```bash
uv run run-analysis --input /path/to/image.tif --output ./results/run_01
```

## 9. 驗證步驟

```bash
uv run python -m compileall -q src
uv run python -c "import sys; sys.path.insert(0,'.'); import tests.test_pipeline as t; t.test_analyze_clusters_filters_unstable(); t.test_consensus_intersection(); t.test_preview_indices(); t.test_normalize_zyx(); t.test_variation_matrix_shape(); print('ok')"
```

## 10. 風險與備援

- MPS 可能不支援部分 PyTorch 運算：使用 `--cpu`
- Cellpose 模型下載需要網路
- 大型影像可能記憶體不足：降低影像尺寸或使用 CPU

## 11. 里程碑

1. 建立 `pyproject.toml` 與 `uv` 環境
2. 完成 MPS 裝置選擇
3. 完成命令列入口
4. 完成 README 與引用
5. 本地測試通過