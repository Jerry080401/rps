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
uv run python hand.py
uv run python capture_test.py
```

## Train

```bash
uv run python train.py --epochs 25 --batch-size 128 --frame-stride 5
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
