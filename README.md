# Cellpose 葉綠體分割服務（Colab + API）

本專案將原本的 Colab notebook `Cellpose_on_Chroloplasts.ipynb` 重構為可重用的 Python 套件與 FastAPI 服務，優先在 Google Colab 上執行，並可透過 HTTP API 呼叫。

## 專案目的

- 對 3D（Z-stack）影像中的葉綠體進行 2D 逐層分割與跨層拼接。
- 計算每個葉綠體群落在相鄰 Frame 間的 IoU 變動率，篩掉不穩定群落。
- 對保留群落取跨所有 Frame 的像素交集，生成單一「共識 2D Mask」。
- 輸出 masks、filtered masks、共識 mask、標籤資訊 CSV 與預覽圖，並打包成 zip 下載。

## 架構概覽

```
src/                 # 核心邏輯，不依賴 Web 框架
  config.py          # 預設參數與路徑
  io_utils.py        # tif 讀寫、軸向校正、zip 打包
  segmentation.py    # Cellpose 模型載入與推論（快取）
  stability.py       # 變動率計算與篩選
  consensus.py       # 跨 Frame 交集 → 共識 Mask
  measurements.py    # per-cluster 變動量分析
  visualize.py       # 預覽圖產生
  pipeline.py        # 串接上述步驟的高階函式

api/                 # FastAPI 層
  app.py             # 路由與健康檢查
  jobs.py            # 串行工作佇列（單 GPU）
  schemas.py         # 請求/回應模型

notebooks/
  colab_analysis.ipynb # Colab 分析流程：分割、變動量、篩選、.mat 輸出

tests/
  test_pipeline.py   # 不需 GPU 的 smoke tests
```

資料流：`上傳 tif → io_utils 正規化 → segmentation → stability → consensus → visualize → 寫入結果目錄 → zip 下載`

## 快速開始（Colab）

1. 開啟 `notebooks/colab_deploy.ipynb`。
2. 依指示安裝套件、掛載 Google Drive。
3. （免 token）本專案使用 Cloudflare Tunnel，無需設定 secret。
4. 執行最後一格，取得公開 URL。

## API 端點

| 方法 | 路徑 | 說明 |
|---|---|---|
| GET | `/health` | 健康檢查、GPU 與模型狀態 |
| POST | `/jobs` | 上傳 `.tif` 並建立工作 |
| GET | `/jobs/{job_id}` | 查詢狀態與結果摘要 |
| GET | `/jobs/{job_id}/result` | 下載結果 zip |
| GET | `/jobs/{job_id}/files/{name}` | 下載單一檔案 |

### POST /jobs 參數（multipart/form-data）

- `file`：`.tif` 檔案（必填）
- `diameter`、`change_rate_threshold`、`min_size`、`flow_threshold`、`stitch_threshold`、`cellprob_threshold`：可選，未填使用預設
- `z_axis`：Z 軸位置（0/1/2），預設 0

## 預設參數

- `diameter=30`
- `change_rate_threshold=0.35`
- `min_size=15`
- `flow_threshold=0.4`
- `stitch_threshold=0.5`
- `cellprob_threshold=0.0`

## 結果目錄

Colab 上結果存於 Google Drive：`MyDrive/cellpose_results/{job_id}/`，包含：

- `chloroplast_masks.tif`
- `filtered_masks.tif`
- `unified_consensus_mask.tif`
- `label_info.csv`
- `preview.png`

## 本地語法檢查

本專案不在本地部署服務；本地僅做語法/測試檢查：

```bash
python -m pytest -q
```

## Git

本專案使用 git 版本控制。請在 GitHub 建立空倉庫後推送：

```bash
git init
git add .
git commit -m "Initial commit"
git remote add origin https://github.com/<your-username>/Practice-Cellpose_cell_segmentation.git
git push -u origin main
```