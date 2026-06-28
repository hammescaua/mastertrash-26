"""
camera/capture.py

Captura imagens usando rpicam-vid (Arducam IMX519 16MP no Raspberry Pi 5).

Usa o sensor inteiro do IMX519 para manter o maior campo de visao possivel,
com stream 4:3 YUV420 e autofocus continuo rapido.
"""

import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from utils.logger import log, log_error

PREVIEW_W, PREVIEW_H = 1280, 960
FULL_SENSOR_MODE = "4656:3496"
FULL_SENSOR_ROI = "0,0,1,1"
AUTOFOCUS_SPEED = "fast"
CAMERA_SETTLE_SECONDS = 1
FRAME_SIZE = PREVIEW_W * PREVIEW_H + (PREVIEW_W * PREVIEW_H // 2)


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


class CameraCapture:
    def __init__(self, image_size: tuple = (224, 224)):
        self.model_input_size = image_size  # tamanho de entrada do TFLite
        self.pipe: subprocess.Popen | None = None

    def initialize(self) -> bool:
        try:
            self.pipe = subprocess.Popen(
                build_rpicam_vid_cmd(),
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=10**6,
            )

            log("Aguardando câmera estabilizar...")
            time.sleep(CAMERA_SETTLE_SECONDS)
            log("Câmera inicializada com rpicam-vid.")
            return True

        except Exception as e:
            log_error(f"Falha ao inicializar câmera: {e}")
            return False

    def capture_image(self) -> np.ndarray:
        """
        Retorna imagem RGB (H, W, 3) no tamanho do modelo, pronta para TFLite.

        Pipeline:
          rpicam-vid YUV420 full-sensor -> RGB -> resize para o classificador
        """
        if not self.pipe or not self.pipe.stdout:
            log_error("Câmera não inicializada.")
            return None
        try:
            raw_image = self.pipe.stdout.read(FRAME_SIZE)
            if len(raw_image) != FRAME_SIZE:
                log_error("Frame incompleto recebido da câmera.")
                return None

            yuv = np.frombuffer(raw_image, dtype=np.uint8).reshape(
                (PREVIEW_H + PREVIEW_H // 2, PREVIEW_W)
            )
            rgb = cv2.cvtColor(yuv, cv2.COLOR_YUV2RGB_I420)
            w, h = self.model_input_size
            resized = cv2.resize(rgb, (w, h))            # reduz para entrada do modelo
            log("Imagem capturada.")
            return resized
        except Exception as e:
            log_error(f"Erro ao capturar imagem: {e}")
            return None

    def save_debug_image(self, image_rgb: np.ndarray, folder: str = "debug_images/") -> None:
        """Salva imagem RGB em disco no formato BGR (padrão OpenCV/JPEG)."""
        try:
            dest = Path(folder)
            dest.mkdir(parents=True, exist_ok=True)
            filename = dest / f"debug_{int(time.time())}.jpg"
            cv2.imwrite(str(filename), cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))
            log(f"Debug salvo: {filename}")
        except Exception as e:
            log_error(f"Erro ao salvar debug: {e}")

    def stop(self):
        if self.pipe:
            self.pipe.terminate()
            try:
                self.pipe.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.pipe.kill()
                self.pipe.wait()
            self.pipe = None
            log("Câmera encerrada.")
