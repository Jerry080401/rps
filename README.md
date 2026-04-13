# PyTorch Image Classification Workspaces

模組化的 PyTorch 圖像分類專案。每個作業/任務有獨立的 workspace，共用 `core/` 基礎設施（訓練迴圈、指標視覺化、資料收集等）。

## 專案結構

```text
core/                          ← 共用函式庫（安裝為 Python package）
  training.py                    訓練迴圈、seed、device 管理
  metrics.py                     學習曲線、混淆矩陣、CSV 匯出
  capture.py                     webcam 錄影 session
  exporters.py                   NPZ + Sony NNC 格式匯出

workspaces/                    ← 每個作業一個資料夾
  hand_gesture/                  猜拳手勢辨識（影片資料集 + 手部偵測推論）
    config.py                    任務設定
    models.py                    MiniAlexNet, TinyCNN
    data.py                      影片 frame 擷取
    train.py                     訓練腳本
    infer.py                     即時推論（含 cvzone 手部偵測）
    collect.py                   webcam 錄影收集資料

tools/
  create_workspace.py          ← 建立新 workspace

templates/workspace/           ← workspace 模板（圖片分類）
```

## 安裝

```bash
uv sync
```

## 快速開始：使用現有 workspace

以 `hand_gesture` 為例，所有指令從**專案根目錄**執行：

```bash
# 收集訓練資料（按 s/r/p/n 錄影，q 離開）
uv run python workspaces/hand_gesture/collect.py

# 訓練
uv run python workspaces/hand_gesture/train.py

# 即時辨識
uv run python workspaces/hand_gesture/infer.py
```

## 建立新 workspace

```bash
# 從模板產生新的工作區
uv run python tools/create_workspace.py \
  --name hw2_flowers \
  --classes rose,tulip,sunflower \
  --img-size 128
```

產生結構：

```text
workspaces/hw2_flowers/
  config.py     ← 任務設定（類別、圖片大小、超參數）
  models.py     ← 模型定義（可自由新增/修改）
  data.py       ← 資料載入（圖片分類）
  train.py      ← 訓練腳本
  infer.py      ← 推論腳本
  README.md
```

使用：

```bash
# 放入資料
# workspaces/hw2_flowers/data/rose/*.jpg
# workspaces/hw2_flowers/data/tulip/*.jpg
# workspaces/hw2_flowers/data/sunflower/*.jpg

# 訓練
uv run python workspaces/hw2_flowers/train.py

# 推論
uv run python workspaces/hw2_flowers/infer.py --source camera
```

## 自訂模型

每個 workspace 的 `models.py` 有獨立的模型定義，可自由新增：

```python
class MyResNet(nn.Module):
    def __init__(self, num_classes, ...):
        ...

MODEL_REGISTRY["my_resnet"] = MyResNet
```

訓練時指定：

```bash
uv run python workspaces/hw2_flowers/train.py --model-name my_resnet
```

## Workspace 共用的 core/ 功能

| 模組 | 功能 |
|------|------|
| `core.training` | `set_seed()`, `resolve_device()`, `train_epoch()`, `eval_epoch()`, `open_file()` |
| `core.metrics` | `plot_curve()`, `plot_confusion_matrix()`, `compute_confusion_matrix()`, CSV 匯出 |
| `core.capture` | `run_capture_session()` — webcam 錄影，按鍵切換類別 |
| `core.exporters` | `save_npz_dataset()`, `export_nnc_dataset()` — 資料集匯出 |

Workspace 的 `train.py` 只需 `from core import set_seed, train_epoch, ...` 即可使用。

## 各 workspace 常用參數

### 訓練

| 參數 | 說明 |
|------|------|
| `--model-name` | 模型架構 |
| `--epochs` | 訓練輪數 |
| `--batch-size` | 批次大小 |
| `--lr` | 學習率 |
| `--device` | `auto` / `cpu` / `cuda` |
| `--dropout` | Dropout 比率 |
| `--base-channels` | 基礎通道數 |
| `--no-open` | 不自動開啟輸出圖片 |

### hand_gesture 特有

| 參數 | 說明 |
|------|------|
| `--data-dir` | 資料集路徑 |
| `--frame-stride` | 每 N 幀取 1 幀 |
| `--split-strategy` | `frame` 或 `video` |
| `--confidence-threshold` | 辨識信心閾值 |
| `--margin-threshold` | Top-1 與 Top-2 差距閾值 |
| `--disable-hand-detector` | 停用手部偵測 |
