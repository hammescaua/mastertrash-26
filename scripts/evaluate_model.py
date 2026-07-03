"""
scripts/evaluate_model.py

Avalia o modelo treinado no conjunto de teste.
Gera:
Accuracy
Loss
Classification Report
Confusion Matrix
"""

from pathlib import Path

import keras
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

# =====================================================
# CONFIGURAÇÕES
# =====================================================

CLASSES = [
    "metal",
    "organic",
    "paper",
    "plastic",
]

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 8

ROOT = Path(__file__).resolve().parent.parent

TEST_DIR = ROOT / "dataset" / "test"

MODEL_PATH = ROOT / "models" / "model.keras"

PLOTS_DIR = ROOT / "plots"

# =====================================================
# MAIN
# =====================================================


def main():

    print("=" * 50)
    print("MASTER TRASH - MODEL EVALUATION")
    print("=" * 50)

    print("\nCarregando modelo...")

    model = keras.models.load_model(MODEL_PATH)

    print("OK\n")

    test_ds = keras.utils.image_dataset_from_directory(

        TEST_DIR,

        image_size=IMAGE_SIZE,

        batch_size=BATCH_SIZE,

        label_mode="categorical",

        class_names=CLASSES,

        shuffle=False

    ).prefetch(1)

    print("\nCalculando Accuracy...")

    loss, accuracy = model.evaluate(
        test_ds,
        verbose=1
    )

    print(f"\nLoss     : {loss:.4f}")
    print(f"Accuracy : {accuracy*100:.2f}%")

    y_true = []
    y_pred = []

    print("\nExecutando inferência...")

    for images, labels in test_ds:

        preds = model.predict(images, verbose=0)

        y_true.extend(
            np.argmax(labels.numpy(), axis=1)
        )

        y_pred.extend(
            np.argmax(preds, axis=1)
        )

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    print("\nClassification Report\n")

    print(

        classification_report(

            y_true,

            y_pred,

            target_names=CLASSES,

            digits=4

        )

    )

    cm = confusion_matrix(
        y_true,
        y_pred
    )

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=CLASSES
    )

    fig, ax = plt.subplots(figsize=(7,6))

    disp.plot(
        ax=ax,
        cmap="Blues",
        colorbar=False
    )

    plt.title("Confusion Matrix")

    plt.tight_layout()

    PLOTS_DIR.mkdir(exist_ok=True)

    plt.savefig(
        PLOTS_DIR / "confusion_matrix.png",
        dpi=300
    )

    plt.close()

    print("\nMatriz salva em:")

    print(PLOTS_DIR / "confusion_matrix.png")

    errors = cm.sum(axis=1) - np.diag(cm)

    print("\nErros por classe:")

    for c, e in zip(CLASSES, errors):

        print(f"{c:<10}: {e}")

    print("\nFim.")


if __name__ == "__main__":

    main()