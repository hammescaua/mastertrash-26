"""
Master Trash 2026

Real-time inference using Raspberry Pi Camera + TensorFlow Lite

Compatible with:
    Raspberry Pi 5
    MobileNetV2
    FP32
    FP16
    INT8

Author:
    Master Trash Team
"""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
from ai_edge_litert.interpreter import Interpreter

# ==========================================================
# PROJECT
# ==========================================================

ROOT = Path(__file__).resolve().parent.parent

MODELS_DIR = ROOT / "models"

LABELS_PATH = MODELS_DIR / "labels.txt"

# ==========================================================
# CAMERA
# ==========================================================

PREVIEW_WIDTH = 1280
PREVIEW_HEIGHT = 960

# Mesmo modo de sensor cheio (full-sensor) usado em scripts/collect_images.py,
# senão o rpicam-vid escolhe um crop diferente do sensor pro campo de visão.
FULL_SENSOR_MODE = "4656:3496"
FULL_SENSOR_ROI = "0,0,1,1"

DISPLAY_WIDTH = 640
DISPLAY_HEIGHT = 480

MODEL_SIZE = (224, 224)

FRAME_SIZE = (
    PREVIEW_WIDTH
    * PREVIEW_HEIGHT
    * 3
    // 2
)

# ==========================================================
# AI
# ==========================================================

CONFIDENCE_THRESHOLD = 0.70

# Foco manual fixo (dioptrias) — mesmo valor de LENS_POSITION usado em
# scripts/collect_images.py para montar o dataset. Autofoco contínuo focaria
# numa distância diferente da que o modelo foi treinado.
LENS_POSITION = 10.0

# ==========================================================
# SERIAL (Arduino) - opcional, só para debug manual
# ==========================================================

ENABLE_SERIAL = False

SERIAL_PORT = "/dev/ttyACM0"

BAUDRATE = 9600

# ==========================================================
# COLORS
# ==========================================================

GREEN = (0,255,0)
ORANGE = (0,140,255)
WHITE = (255,255,255)
RED = (0,0,255)

# ==========================================================
# LABELS
# ==========================================================

def load_labels(path: Path) -> list[str]:

    if not path.exists():
        raise FileNotFoundError(path)

    return [

        x.strip()

        for x in path.read_text().splitlines()

        if x.strip()

    ]

# ==========================================================
# MODEL DISCOVERY
# ==========================================================

def discover_model() -> Path:

    candidates = [

        MODELS_DIR / "model_fp16.tflite",

        MODELS_DIR / "model_fp32.tflite",

        MODELS_DIR / "model_int8.tflite",

        MODELS_DIR / "model.tflite",

    ]

    for model in candidates:

        if model.exists():

            print(f"Modelo encontrado: {model.name}")

            return model

    raise FileNotFoundError(
        "Nenhum modelo TFLite encontrado em " + str(MODELS_DIR)
    )

# ==========================================================
# CAMERA CLASS
# ==========================================================

class RaspberryCamera:

    def __init__(self):

        self.pipe = None

    def command(self):

        return [

            "rpicam-vid",

            "-t","0",

            "--nopreview",

            "--codec","yuv420",

            "--width",str(PREVIEW_WIDTH),

            "--height",str(PREVIEW_HEIGHT),

            "--autofocus-mode","manual",

            "--lens-position",f"{LENS_POSITION:.2f}",

            "--mode",FULL_SENSOR_MODE,

            "--roi",FULL_SENSOR_ROI,

            "-o","-"

        ]

    def start(self):

        print("Inicializando câmera...")

        self.pipe = subprocess.Popen(

            self.command(),

            stdout=subprocess.PIPE,

            stderr=subprocess.DEVNULL,

            bufsize=10**7

        )

        time.sleep(1)

        print("✓ Câmera pronta.")

    def read(self):

        if self.pipe is None:

            raise RuntimeError("Camera não iniciada.")

        raw = self.pipe.stdout.read(FRAME_SIZE)

        if len(raw) != FRAME_SIZE:

            raise RuntimeError("Frame inválido.")

        yuv = np.frombuffer(

            raw,

            dtype=np.uint8

        ).reshape(

            (

                PREVIEW_HEIGHT + PREVIEW_HEIGHT//2,

                PREVIEW_WIDTH

            )

        )

        bgr = cv2.cvtColor(

            yuv,

            cv2.COLOR_YUV2BGR_I420

        )

        rgb = cv2.cvtColor(

            bgr,

            cv2.COLOR_BGR2RGB

        )

        return bgr, rgb

    def stop(self):

        if self.pipe is not None:

            self.pipe.terminate()

            try:

                self.pipe.wait(timeout=2)

            except subprocess.TimeoutExpired:

                self.pipe.kill()

# ==========================================================
# TFLITE CLASSIFIER
# ==========================================================

class TFLiteClassifier:

    def __init__(self, model_path: Path):

        print("Carregando modelo...")

        self.interpreter = Interpreter(

            model_path=str(model_path)

        )

        self.interpreter.allocate_tensors()

        self.input_details = self.interpreter.get_input_details()[0]

        self.output_details = self.interpreter.get_output_details()[0]

        self.input_index = self.input_details["index"]

        self.output_index = self.output_details["index"]

        self.input_dtype = self.input_details["dtype"]

        self.output_dtype = self.output_details["dtype"]

        print("✓ Modelo carregado")

        print("Input dtype :", self.input_dtype)

        print("Output dtype:", self.output_dtype)

    # -----------------------------------------------------

    def preprocess(self, rgb):

        img = cv2.resize(

            rgb,

            MODEL_SIZE,

            interpolation=cv2.INTER_AREA

        )

        if self.input_dtype == np.float32:

            # O modelo (scripts/train_model.py) já embute
            # mobilenet_v2.preprocess_input como camada, então os pixels
            # crus 0-255 são normalizados dentro do próprio grafo TFLite.
            # Normalizar de novo aqui geraria uma dupla normalização.
            img = img.astype(np.float32)

        elif self.input_dtype == np.uint8:

            img = img.astype(np.uint8)

        else:

            raise RuntimeError(

                f"Dtype não suportado: {self.input_dtype}"

            )

        return np.expand_dims(

            img,

            axis=0

        )

    # -----------------------------------------------------

    def predict(self, rgb):

        img = self.preprocess(rgb)

        self.interpreter.set_tensor(

            self.input_index,

            img

        )

        start = time.perf_counter()

        self.interpreter.invoke()

        inference_ms = (

            time.perf_counter()

            - start

        ) * 1000

        scores = self.interpreter.get_tensor(

            self.output_index

        )[0]

        if scores.dtype != np.float32:

            scores = scores.astype(np.float32)

        ranking = np.argsort(scores)[::-1]

        return {

            "top1": int(ranking[0]),

            "top2": int(ranking[1]),

            "confidence": float(scores[ranking[0]]),

            "scores": scores,

            "time_ms": inference_ms

        }
# ==========================================================
# FPS COUNTER
# ==========================================================

class FPSCounter:

    def __init__(self):

        self.last = time.perf_counter()
        self.fps = 0.0

    def update(self):

        now = time.perf_counter()

        current = 1.0 / max(now - self.last, 1e-6)

        self.last = now

        # Média móvel para deixar o FPS estável
        self.fps = self.fps * 0.90 + current * 0.10

        return self.fps


# ==========================================================
# HUD
# ==========================================================

class HUD:

    def __init__(self, labels):

        self.labels = labels

    def draw_bar(
        self,
        image,
        x,
        y,
        width,
        height,
        percent,
        color
    ):

        cv2.rectangle(
            image,
            (x, y),
            (x + width, y + height),
            WHITE,
            2
        )

        filled = int(width * percent)

        cv2.rectangle(
            image,
            (x, y),
            (x + filled, y + height),
            color,
            -1
        )

    def draw(self, frame, result, fps):

        display = cv2.resize(
            frame,
            (DISPLAY_WIDTH, DISPLAY_HEIGHT)
        )

        label1 = self.labels[result["top1"]]
        label2 = self.labels[result["top2"]]

        confidence = result["confidence"]

        inference = result["time_ms"]

        scores = result["scores"]

        if confidence >= CONFIDENCE_THRESHOLD:
            color = GREEN
            status = "READY"
        else:
            color = ORANGE
            status = "LOW CONFIDENCE"

        cv2.putText(
            display,
            "MASTER TRASH",
            (15,35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            WHITE,
            2
        )

        cv2.putText(
            display,
            f"Prediction: {label1.upper()}",
            (15,75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            color,
            2
        )

        cv2.putText(
            display,
            f"Confidence: {confidence*100:.1f} %",
            (15,110),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            WHITE,
            2
        )

        self.draw_bar(
            display,
            15,
            125,
            250,
            20,
            confidence,
            color
        )

        cv2.putText(
            display,
            f"Second: {label2} ({scores[result['top2']]*100:.1f}%)",
            (15,180),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            WHITE,
            2
        )

        cv2.putText(
            display,
            f"FPS: {fps:.1f}",
            (15,220),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            WHITE,
            2
        )

        cv2.putText(
            display,
            f"Inference: {inference:.1f} ms",
            (15,255),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            WHITE,
            2
        )

        cv2.putText(
            display,
            f"Status: {status}",
            (15,290),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.70,
            color,
            2
        )

        return display


# ==========================================================
# OPTIONAL SERIAL (Arduino)
# ==========================================================

class Arduino:

    def __init__(self):

        self.serial = None

        if not ENABLE_SERIAL:
            return

        try:

            import serial

            self.serial = serial.Serial(
                SERIAL_PORT,
                BAUDRATE,
                timeout=1
            )

            print("Arduino conectado.")

        except Exception as e:

            print("Não foi possível conectar ao Arduino.")

            print(e)

    def send(self, text):

        if self.serial is None:
            return

        try:

            self.serial.write(
                (text + "\n").encode()
            )

        except Exception:
            pass

    def close(self):

        if self.serial is not None:
            self.serial.close()


# ==========================================================
# APPLICATION
# ==========================================================

class Application:

    def __init__(self):

        self.labels = load_labels(LABELS_PATH)

        self.camera = RaspberryCamera()

        self.classifier = TFLiteClassifier(discover_model())

        self.fps = FPSCounter()

        self.hud = HUD(self.labels)

        self.arduino = Arduino()

    def start(self):

        self.camera.start()

        print()

        print("=" * 60)
        print("MASTER TRASH READY")
        print("=" * 60)
        print()

        print("Pressione Q para sair.\n")

    def run(self):

        while True:

            try:

                frame_bgr, frame_rgb = self.camera.read()

                result = self.classifier.predict(frame_rgb)

                fps = self.fps.update()

                screen = self.hud.draw(
                    frame_bgr,
                    result,
                    fps
                )

                confidence = result["confidence"]

                label = self.labels[result["top1"]]

                if confidence >= CONFIDENCE_THRESHOLD:

                    self.arduino.send(label)

                else:

                    self.arduino.send("unknown")

                cv2.imshow(
                    "Master Trash AI",
                    screen
                )

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):

                    break

            except KeyboardInterrupt:

                break

            except RuntimeError as e:

                print(e)

                print("Tentando recuperar câmera...")

                try:

                    self.camera.stop()

                except Exception:
                    pass

                time.sleep(1)

                self.camera.start()

            except Exception as e:

                print()

                print("Erro:")

                print(e)

                print()

                time.sleep(0.5)

        self.camera.stop()

        self.arduino.close()

        cv2.destroyAllWindows()


# ==========================================================
# MAIN
# ==========================================================

def print_header():

    print()

    print("=" * 60)

    print("MASTER TRASH 2026")

    print("Real Time AI Classification")

    print("=" * 60)

    print()


def check_files():

    if not LABELS_PATH.exists():

        raise FileNotFoundError(

            f"Arquivo não encontrado:\n{LABELS_PATH}"

        )

    discover_model()


def main():

    print_header()

    check_files()

    app = Application()

    app.start()

    app.run()

    print()

    print("Aplicação encerrada.")

    print()


if __name__ == "__main__":

    main()
