# Hand Gesture Homework

## Dataset layout

```text
dataset/
  scissors/
  rock/
  paper/
  ng/
```

## Capture videos

```bash
uv run python hand_collect.py
uv run python capture_test.py
```

## Real-time recognition

```bash
uv run python hand.py
```

## Train

```bash
uv run python train.py --epochs 25 --batch-size 128 --frame-stride 5
uv run python train.py --epochs 80 --batch-size 32 --lr 1.5e-4 --frame-stride 2 --max-frames-per-video 1200
```

## Outputs

- `mini_alexnet_rpsng.pth`
- `learning_curve.png`
- `confusion_matrix.png`
- `confusion_matrix.csv`
- `training_metrics.csv`
- `dataset_3x32x32.npz`
- `nnc_dataset/train.csv`
- `nnc_dataset/validation.csv`
- `nnc_dataset/label_map.txt`
