# Hand Gesture Homework (RPS + NG)

本專案對應老師要求：
- 類別：`scissors`、`rock`、`paper`、`ng`
- 影片來源：手機錄影（每類至少 1 支，1~2 分鐘）
- 預處理：讀影片 -> RGB -> Resize 到 `32x32` -> 張量 `3x32x32`
- 模型：`MiniAlexNet`（PyTorch 版，可對照 Sony NNC 的 MiniAlexNet）
- 輸出：
  - 學習曲線圖（cost / training error / validation error）
  - 轉換後資料集 `.npz`
  - Sony NNC 可匯入的 `train.csv` / `validation.csv`

## 1) 資料夾格式

請把手機影片放進以下結構：

```text
dataset/
  scissors/
    clip1.mp4
  rock/
    clip1.mp4
  paper/
    clip1.mp4
  ng/
    clip1.mp4
```

可放多支影片，副檔名支援：`.mp4 .avi .mov .mkv`

## 2) 訓練指令

先錄資料：

```bash
# 訓練資料
uv run python hand.py

# 測試資料（專用腳本，輸出到 dataset_test/）
uv run python capture_test.py
```

再執行訓練：

```bash
uv run python train.py --epochs 25 --batch-size 128 --frame-stride 5
```

## 3) 產出檔案

訓練完成後會產生：
- `mini_alexnet_rpsng.pth`：模型權重
- `learning_curve.png`：學習曲線
- `training_metrics.csv`：每個 epoch 的 cost / train_acc / val_acc / error / 是否達 70%
- `dataset_3x32x32.npz`：轉換後資料集（`x` shape = `N,3,32,32`）
- `nnc_dataset/train.csv`、`nnc_dataset/validation.csv`：Sony NNC 匯入用
- `nnc_dataset/label_map.txt`：標籤對應

## 4) Sony NNC 使用方式（作業需求）

1. 在 Sony Neural Network Console 建立分類專案。
2. 匯入 `nnc_dataset/train.csv` 當 Training、`nnc_dataset/validation.csv` 當 Validation。
3. 選擇/修改 MiniAlexNet 架構，輸入維度設為 `3x32x32`，輸出類別數 `4`。
4. 訓練並確認 Accuracy > 70%。

## 5) 小提醒

- 若驗證準確率不到 70%，先增加資料量與多樣性（光線、背景、距離、角度）。
- `ng` 類請放「非剪刀石頭布」手勢，避免和前三類太像。
