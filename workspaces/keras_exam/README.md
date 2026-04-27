# keras_exam — MNIST CNN (Keras)

Homework: classify MNIST handwritten digits with a Keras CNN, reaching ~0.99 test
accuracy. Reference: <https://www.kaggle.com/code/elcaiseri/mnist-simple-cnn-keras-accuracy-0-99-top-1>.

## Dataset

Two equivalent options:

1. **Kaggle CSV** (per the assignment). Download from
   <https://www.kaggle.com/datasets/oddrationale/mnist-in-csv> and place the
   files in this folder:

   ```
   workspaces/keras_exam/data/
     mnist_train.csv   # 60000 rows × 785 cols (label + 784 pixels)
     mnist_test.csv    # 10000 rows × 785 cols
   ```

2. **Auto-download** via Keras. If the CSVs are missing, the script falls back
   to `keras.datasets.mnist.load_data()`, which fetches the same data.

## Run

From the project root:

```bash
uv run python workspaces/keras_exam/train.py
```

## Outputs

Saved to `workspaces/keras_exam/outputs/`:

- `learning_curve.png` — train/val loss & accuracy per epoch
- `confusion_matrix.png` — 10×10 heatmap of test predictions
- `confusion_matrix.csv`
- `training_metrics.csv`
- `mnist_cnn.keras` — trained model

The script also prints test loss, test accuracy, and the confusion matrix to
the terminal.

## Model

Sequential CNN (`build_model` in `train.py`):

- 2× `Conv2D(32, 3×3, relu)` → `MaxPool 2×2` → `Dropout 0.25`
- 2× `Conv2D(64, 3×3, relu)` → `MaxPool 2×2` → `Dropout 0.25`
- `Flatten` → `Dense(256, relu)` → `Dropout 0.5` → `Dense(10, softmax)`
- Optimizer Adam (lr=1e-3), loss `categorical_crossentropy`.

Default hyperparameters: `BATCH_SIZE=128`, `EPOCHS=10`, `VAL_SPLIT=0.1`.
