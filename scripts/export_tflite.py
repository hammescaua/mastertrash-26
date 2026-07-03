"""
scripts/export_tflite.py

Master Trash 2026

Exporta o modelo Keras para TensorFlow Lite.

Gera:
    - model_fp32.tflite
    - model_fp16.tflite
    - labels.txt
    - export_info.json

Compatível com:
TensorFlow 2.21
Keras 3
Raspberry Pi 5
"""

from pathlib import Path
import json
import tensorflow as tf
import keras

# ============================================================
# CONFIGURAÇÕES
# ============================================================

CLASSES = [
    "metal",
    "organic",
    "paper",
    "plastic",
]

IMAGE_SIZE = (224, 224)

ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "models" / "model.keras"

OUTPUT_DIR = ROOT / "models"

FP32_MODEL = OUTPUT_DIR / "model_fp32.tflite"
FP16_MODEL = OUTPUT_DIR / "model_fp16.tflite"

LABELS = OUTPUT_DIR / "labels.txt"

INFO = OUTPUT_DIR / "export_info.json"

# ============================================================
# UTILIDADES
# ============================================================


def save_labels():

    LABELS.write_text(
        "\n".join(CLASSES) + "\n",
        encoding="utf-8"
    )

    print("✓ labels.txt salvo")


def validate_model(model_path: Path):

    print(f"Validando {model_path.name}...")

    interpreter = tf.lite.Interpreter(
        model_path=str(model_path)
    )

    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    print("   OK")

    print(
        f"   Entrada : {input_details[0]['shape']}"
    )

    print(
        f"   Saída   : {output_details[0]['shape']}"
    )


def export_fp32(model):

    print("\nExportando FP32...")

    converter = tf.lite.TFLiteConverter.from_keras_model(
        model
    )

    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS
    ]

    tflite_model = converter.convert()

    FP32_MODEL.write_bytes(tflite_model)

    print("✓ model_fp32.tflite criado")


def export_fp16(model):

    print("\nExportando FP16...")

    converter = tf.lite.TFLiteConverter.from_keras_model(
        model
    )

    converter.optimizations = [
        tf.lite.Optimize.DEFAULT
    ]

    converter.target_spec.supported_types = [
        tf.float16
    ]

    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS
    ]

    tflite_model = converter.convert()

    FP16_MODEL.write_bytes(tflite_model)

    print("✓ model_fp16.tflite criado")


def save_info():

    info = {

        "tensorflow": tf.__version__,

        "keras": keras.__version__,

        "classes": CLASSES,

        "image_size": IMAGE_SIZE,

        "models": [

            FP32_MODEL.name,

            FP16_MODEL.name

        ]

    }

    INFO.write_text(

        json.dumps(info, indent=4),

        encoding="utf-8"

    )

    print("✓ export_info.json salvo")


# ============================================================
# MAIN
# ============================================================


def main():

    print("=" * 60)
    print("MASTER TRASH - EXPORT TFLITE")
    print("=" * 60)

    if not MODEL_PATH.exists():

        print("Modelo não encontrado:")

        print(MODEL_PATH)

        return

    OUTPUT_DIR.mkdir(exist_ok=True)

    print("\nCarregando modelo Keras...")

    model = keras.models.load_model(MODEL_PATH)

    print("✓ Modelo carregado")

    print("\nResumo:")

    model.summary()

    export_fp32(model)

    validate_model(FP32_MODEL)

    export_fp16(model)

    validate_model(FP16_MODEL)

    save_labels()

    save_info()

    print("\n" + "=" * 60)

    print("EXPORTAÇÃO CONCLUÍDA")

    print("=" * 60)

    print()

    print("Arquivos gerados:")

    print(f"  • {FP32_MODEL.name}")

    print(f"  • {FP16_MODEL.name}")

    print(f"  • {LABELS.name}")

    print(f"  • {INFO.name}")

    print()


if __name__ == "__main__":

    main()