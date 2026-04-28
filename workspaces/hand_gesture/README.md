# Hand Gesture Recognition

手勢計數辨識（nothing / one / two / three）。使用 webcam 錄製影片作為訓練資料，透過 CNN 模型訓練後進行即時辨識。

## 使用流程

所有指令從**專案根目錄**執行：

```bash
# 1. 收集訓練資料（按 n/o/t/h 開始錄影，再按一次停止，q 離開）
uv run python workspaces/hand_gesture/collect.py

# 收集測試資料
uv run python workspaces/hand_gesture/collect.py --mode test

# 2. 訓練模型
uv run python workspaces/hand_gesture/train.py

# 自訂參數
uv run python workspaces/hand_gesture/train.py \
  --model-name tiny_cnn \
  --dropout 0.3 \
  --base-channels 48 \
  --split-strategy video \
  --epochs 80

# 3. 即時辨識（自動錄製 mp4，按 s 截圖，按 q 離開）
uv run python workspaces/hand_gesture/infer.py

# 不錄製 mp4
uv run python workspaces/hand_gesture/infer.py --no-record

# 調整辨識參數
uv run python workspaces/hand_gesture/infer.py \
  --confidence-threshold 0.75 \
  --margin-threshold 0.20
```

## 資料集結構

```text
workspaces/hand_gesture/
  data/              ← 訓練集（collect.py 預設位置）
    nothing/
    one/
    two/
    three/
  data_test/         ← 測試集（collect.py --mode test）
    nothing/
    one/
    two/
    three/
```

預設影像尺寸為 `3x64x64`，對應作業要求。

預設快捷鍵與標籤對應：

- `n -> nothing`
- `o -> one`
- `t -> two`
- `h -> three`

## 可用模型

| 模型 | 預設 dropout | 預設 base_channels |
|------|-------------|-------------------|
| `mini_alexnet` | 0.5 | 64 |
| `tiny_cnn` | 0.25 | 32 |

## 訓練產出

所有輸出存放在 `workspaces/hand_gesture/outputs/`：

- `mini_alexnet.pth` — 模型權重 + metadata
- `learning_curve.png` — 學習曲線（Slide 2）
- `confusion_matrix.png` / `.csv` — 混淆矩陣（Slide 3）
- `training_metrics.csv` — 每 epoch 指標
- `dataset_3x64x64.npz` — 壓縮資料集
- `nnc_dataset/` — Sony NNC 格式
- `infer_results/inference_output.mp4` — 即時辨識錄影（Slide 4）
- `infer_results/test_*.jpg` — 按 s 儲存的截圖（Slide 5）
