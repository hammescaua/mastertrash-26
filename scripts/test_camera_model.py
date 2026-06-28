"""
scripts/test_camera_model.py

Teste em tempo real: captura com rpicam-vid e executa inferência TFLite.
Exibe predição, confiança e FPS. Pressione Q para sair.

Execute de qualquer diretório:
    python scripts/test_camera_model.py
"""

import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from tflite_runtime.interpreter import Interpreter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH   = PROJECT_ROOT / "models" / "model.tflite"
LABELS_PATH  = PROJECT_ROOT / "models" / "labels.txt"

PREVIEW_W, PREVIEW_H = 1280, 960
FULL_SENSOR_MODE = "4656:3496"
FULL_SENSOR_ROI = "0,0,1,1"
AUTOFOCUS_SPEED = "fast"
FRAME_SIZE = PREVIEW_W * PREVIEW_H + (PREVIEW_W * PREVIEW_H // 2)
MODEL_SIZE   = (224, 224)     # entrada do TFLite
DISPLAY_SIZE = (640, 480)     # janela de exibição (resize em software)

COLOR_OK   = (0, 255, 0)
COLOR_WARN = (0, 100, 255)
COLOR_INFO = (255, 255, 255)

CONFIDENCE_THRESHOLD = 0.70


def load_labels(path: Path) -> list:
    with open(path, "r") as f:
        return [line.strip() for line in f.readlines()]


def load_interpreter(model_path: Path) -> Interpreter:
    interp = Interpreter(model_path=str(model_path))
    interp.allocate_tensors()
    return interp


def predict(interpreter: Interpreter, image_rgb: np.ndarray):
    input_details  = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    img = image_rgb.astype(np.float32) / 255.0
    img = np.expand_dims(img, axis=0)
    interpreter.set_tensor(input_details[0]["index"], img)
    interpreter.invoke()
    scores = interpreter.get_tensor(output_details[0]["index"])[0]
    top    = int(np.argmax(scores))
    return top, float(scores[top])


def build_rpicam_vid_cmd() -> list[str]:
    return [
        "rpicam-vid",
        "-t", "0",
        "--width", str(PREVIEW_W),
        "--height", str(PREVIEW_H),
        "--codec", "yuv420",
        "--nopreview",
        "--autofocus-mode", "continuous",
        "--autofocus-speed", AUTOFOCUS_SPEED,
        "--mode", FULL_SENSOR_MODE,
        "--roi", FULL_SENSOR_ROI,
        "-o", "-",
    ]


def init_camera() -> subprocess.Popen:
    pipe = subprocess.Popen(
        build_rpicam_vid_cmd(),
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        bufsize=10**6,
    )

    print("Aguardando camera estabilizar...")
    time.sleep(1)
    print("Câmera pronta.\n")

    return pipe


def capture_bgr_and_rgb(pipe: subprocess.Popen):
    """
    Retorna (bgr_display, rgb_model) a partir de um frame YUV420 do rpicam-vid.
    YUV420 -> BGR para display e RGB redimensionado para o modelo.
    """
    if not pipe.stdout:
        raise RuntimeError("stdout da câmera não está disponível.")

    raw_image = pipe.stdout.read(FRAME_SIZE)
    if len(raw_image) != FRAME_SIZE:
        raise RuntimeError("Frame incompleto recebido da câmera.")

    yuv = np.frombuffer(raw_image, dtype=np.uint8).reshape(
        (PREVIEW_H + PREVIEW_H // 2, PREVIEW_W)
    )
    bgr = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_I420)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    bgr_display = cv2.resize(bgr, DISPLAY_SIZE)
    rgb_model   = cv2.resize(rgb, MODEL_SIZE)

    return bgr_display, rgb_model


def draw_hud(display, label, confidence, fps):
    h     = display.shape[0]
    color = COLOR_OK if confidence >= CONFIDENCE_THRESHOLD else COLOR_WARN

    cv2.putText(display, f"Prediction:  {label.upper()}",
                (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.85, color, 2)
    cv2.putText(display, f"Confidence:  {confidence * 100:.1f}%",
                (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.85, color, 2)
    cv2.putText(display, f"FPS:         {fps:.1f}",
                (10, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.75, COLOR_INFO, 2)

    if confidence < CONFIDENCE_THRESHOLD:
        cv2.putText(display, "BAIXA CONFIANCA — reposicione o objeto",
                    (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_WARN, 2)


def main():
    if not MODEL_PATH.exists() or not LABELS_PATH.exists():
        print("Modelo ou labels nao encontrado.")
        print(f"  Esperado: {MODEL_PATH}")
        print("  Execute scripts/export_tflite.py primeiro.")
        return

    labels      = load_labels(LABELS_PATH)
    interpreter = load_interpreter(MODEL_PATH)
    print(f"Modelo carregado. Classes: {labels}")

    pipe      = init_camera()
    prev_time = time.time()
    print("Pressione Q para sair.")

    try:
        while True:
            bgr_display, rgb_model = capture_bgr_and_rgb(pipe)

            top_index, confidence = predict(interpreter, rgb_model)
            label = labels[top_index]

            now       = time.time()
            fps       = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now

            draw_hud(bgr_display, label, confidence, fps)
            cv2.imshow("Master Trash - Teste em Tempo Real", bgr_display)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        pipe.terminate()
        try:
            pipe.wait(timeout=2)
        except subprocess.TimeoutExpired:
            pipe.kill()
            pipe.wait()
        cv2.destroyAllWindows()
        print("Encerrado.")


if __name__ == "__main__":
    main()
