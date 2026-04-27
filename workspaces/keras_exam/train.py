"""MNIST CNN classifier (Keras).

Workflow:
1. Load MNIST. Prefer Kaggle CSVs at ``data/mnist_train.csv`` and
   ``data/mnist_test.csv``; fall back to ``keras.datasets.mnist`` if missing.
2. Preprocess to ``(N, 28, 28, 1)`` float32 in ``[0, 1]`` with one-hot labels.
3. Train a CNN, monitoring train/val accuracy and loss each epoch.
4. Evaluate on the test set, print accuracy/loss/confusion matrix.
5. Save loss & accuracy curves and confusion-matrix plot to ``outputs/``.

Run from the project root:
    uv run python workspaces/keras_exam/train.py
"""
from __future__ import annotations

import csv
import os
import sys
from pathlib import Path

# Quiet TF logs before importing keras (must be set before tensorflow loads).
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import matplotlib.pyplot as plt

import keras
from keras import layers


WORKSPACE_DIR = Path(__file__).resolve().parent
DATA_DIR = WORKSPACE_DIR / "data"
OUTPUT_DIR = WORKSPACE_DIR / "outputs"

NUM_CLASSES = 10
IMG_ROWS, IMG_COLS = 28, 28
INPUT_SHAPE = (IMG_ROWS, IMG_COLS, 1)

BATCH_SIZE = 128
EPOCHS = 10
VAL_SPLIT = 0.1
SEED = 42


def load_mnist_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load a Kaggle ``mnist_*.csv`` file. Returns (images, labels)."""
    with path.open("r", newline="") as f:
        reader = csv.reader(f)
        next(reader)  # discard header (label,1x1,1x2,...,28x28)
        data = np.array([row for row in reader], dtype=np.uint8)
    labels = data[:, 0]
    images = data[:, 1:].reshape(-1, IMG_ROWS, IMG_COLS)
    return images, labels


def load_dataset() -> tuple[
    tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]
]:
    """Load MNIST. Prefer local Kaggle CSVs, fall back to keras.datasets."""
    train_csv = DATA_DIR / "mnist_train.csv"
    test_csv = DATA_DIR / "mnist_test.csv"

    if train_csv.exists() and test_csv.exists():
        print(f"Loading CSVs from {DATA_DIR}")
        x_train, y_train = load_mnist_csv(train_csv)
        x_test, y_test = load_mnist_csv(test_csv)
    else:
        print(
            f"CSVs not found in {DATA_DIR} — falling back to keras.datasets.mnist."
        )
        (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

    return (x_train, y_train), (x_test, y_test)


def preprocess(
    x: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Reshape to (N, 28, 28, 1) float32 in [0, 1] and one-hot encode labels."""
    x = x.reshape(-1, IMG_ROWS, IMG_COLS, 1).astype("float32") / 255.0
    y = keras.utils.to_categorical(y, NUM_CLASSES)
    return x, y


def build_model() -> keras.Model:
    """CNN inspired by the Kaggle reference (0.99+ test accuracy on MNIST)."""
    model = keras.Sequential(
        [
            layers.Input(shape=INPUT_SHAPE),
            layers.Conv2D(32, kernel_size=3, activation="relu", padding="same"),
            layers.Conv2D(32, kernel_size=3, activation="relu"),
            layers.MaxPooling2D(pool_size=2),
            layers.Dropout(0.25),
            layers.Conv2D(64, kernel_size=3, activation="relu", padding="same"),
            layers.Conv2D(64, kernel_size=3, activation="relu"),
            layers.MaxPooling2D(pool_size=2),
            layers.Dropout(0.25),
            layers.Flatten(),
            layers.Dense(256, activation="relu"),
            layers.Dropout(0.5),
            layers.Dense(NUM_CLASSES, activation="softmax"),
        ],
        name="mnist_cnn",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    """Plain numpy confusion matrix; rows=true, cols=predicted."""
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def plot_history(history: keras.callbacks.History, path: Path) -> None:
    h = history.history
    epochs = range(1, len(h["loss"]) + 1)

    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(12, 4))

    ax_loss.plot(epochs, h["loss"], "o-", label="train")
    if "val_loss" in h:
        ax_loss.plot(epochs, h["val_loss"], "s-", label="val")
    ax_loss.set_title("Loss")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.grid(True, alpha=0.3)
    ax_loss.legend()

    ax_acc.plot(epochs, h["accuracy"], "o-", label="train")
    if "val_accuracy" in h:
        ax_acc.plot(epochs, h["val_accuracy"], "s-", label="val")
    ax_acc.set_title("Accuracy")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy")
    ax_acc.grid(True, alpha=0.3)
    ax_acc.legend()

    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_title("MNIST Test Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_xticks(range(NUM_CLASSES))
    ax.set_yticks(range(NUM_CLASSES))
    fig.colorbar(im, ax=ax)

    threshold = cm.max() / 2
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            ax.text(
                j, i, str(cm[i, j]),
                ha="center", va="center",
                color="white" if cm[i, j] > threshold else "black",
                fontsize=8,
            )

    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    keras.utils.set_random_seed(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Keras {keras.__version__} | backend: {keras.backend.backend()}")

    (x_train_raw, y_train_raw), (x_test_raw, y_test_raw) = load_dataset()
    print(f"Raw train: {x_train_raw.shape}, test: {x_test_raw.shape}")

    x_train, y_train = preprocess(x_train_raw, y_train_raw)
    x_test, y_test = preprocess(x_test_raw, y_test_raw)
    print(f"Preprocessed train: {x_train.shape}, test: {x_test.shape}")

    model = build_model()
    model.summary()

    history = model.fit(
        x_train,
        y_train,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_split=VAL_SPLIT,
        verbose=2,
    )

    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"\nTest loss:     {test_loss:.4f}")
    print(f"Test accuracy: {test_acc * 100:.2f}%")

    y_pred_probs = model.predict(x_test, batch_size=BATCH_SIZE, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = np.argmax(y_test, axis=1)
    cm = confusion_matrix(y_true, y_pred, NUM_CLASSES)

    print("\nConfusion matrix (rows=true, cols=predicted):")
    header = "      " + " ".join(f"{j:>5d}" for j in range(NUM_CLASSES))
    print(header)
    for i, row in enumerate(cm):
        print(f"  {i}:  " + " ".join(f"{v:>5d}" for v in row))

    curve_path = OUTPUT_DIR / "learning_curve.png"
    cm_path = OUTPUT_DIR / "confusion_matrix.png"
    cm_csv = OUTPUT_DIR / "confusion_matrix.csv"
    metrics_csv = OUTPUT_DIR / "training_metrics.csv"
    model_path = OUTPUT_DIR / "mnist_cnn.keras"

    plot_history(history, curve_path)
    plot_confusion_matrix(cm, cm_path)

    np.savetxt(cm_csv, cm, fmt="%d", delimiter=",")

    h = history.history
    with metrics_csv.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "loss", "accuracy", "val_loss", "val_accuracy"])
        for i in range(len(h["loss"])):
            writer.writerow([
                i + 1,
                h["loss"][i],
                h["accuracy"][i],
                h.get("val_loss", [""] * len(h["loss"]))[i],
                h.get("val_accuracy", [""] * len(h["loss"]))[i],
            ])

    model.save(model_path)

    print(f"\nLearning curve:   {curve_path}")
    print(f"Confusion matrix: {cm_path}")
    print(f"Metrics CSV:      {metrics_csv}")
    print(f"Confusion CSV:    {cm_csv}")
    print(f"Saved model:      {model_path}")


if __name__ == "__main__":
    sys.exit(main())
