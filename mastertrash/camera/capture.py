"""
camera/capture.py

Captura imagens usando rpicam-vid (Arducam IMX519 16MP no Raspberry Pi 5).

Usa o sensor inteiro do IMX519 para manter o maior campo de visao possivel,
com stream 4:3 YUV420 e foco manual fixo — as mesmas condições usadas em
scripts/collect_images.py para montar o dataset. Autofoco contínuo faria a
câmera focar em distância diferente da que o modelo foi treinado, gerando
imagens fora da distribuição de treino e derrubando a confiança da predição.

Uma thread lê o pipe do rpicam-vid continuamente e guarda só o frame mais
recente. Sem isso, como o pipe do SO tem ~64KB de buffer (bem menor que um
frame, que ocupa ~1.8MB), o rpicam-vid trava escrevendo assim que o buffer
enche — e como o app só lê a câmera no instante da captura (não o tempo
todo), ele ficaria preso no primeiro frame gerado na inicialização, muito
antes do objeto estar na frente da câmera.
"""

import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from mastertrash.utils.logger import log, log_error

PREVIEW_W, PREVIEW_H = 1280, 960
FULL_SENSOR_MODE = "4656:3496"
FULL_SENSOR_ROI = "0,0,1,1"
CAMERA_SETTLE_SECONDS = 1
FRAME_SIZE = PREVIEW_W * PREVIEW_H + (PREVIEW_W * PREVIEW_H // 2)


def build_rpicam_vid_cmd(lens_position: float) -> list[str]:
    return [
        "rpicam-vid",
        "-t", "0",
        "--width", str(PREVIEW_W),
        "--height", str(PREVIEW_H),
        "--codec", "yuv420",
        "--nopreview",
        "--autofocus-mode", "manual",
        "--lens-position", f"{lens_position:.2f}",
        "--mode", FULL_SENSOR_MODE,
        "--roi", FULL_SENSOR_ROI,
        "-o", "-",
    ]


class CameraCapture:
    def __init__(self, image_size: tuple = (224, 224), lens_position: float = 10.0):
        self.model_input_size = image_size  # tamanho de entrada do TFLite
        self.lens_position = lens_position  # dioptrias, mesma unidade de collect_images.py
        self.pipe: subprocess.Popen | None = None

        self._lock = threading.Lock()
        self._latest_bgr: np.ndarray | None = None
        self._reader_thread: threading.Thread | None = None
        self._running = False

    def initialize(self) -> bool:
        try:
            self.pipe = subprocess.Popen(
                build_rpicam_vid_cmd(self.lens_position),
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=10**6,
            )

            log("Aguardando câmera estabilizar...")
            time.sleep(CAMERA_SETTLE_SECONDS)

            self._running = True
            self._reader_thread = threading.Thread(target=self._reader_loop, daemon=True)
            self._reader_thread.start()

            log("Câmera inicializada com rpicam-vid.")
            return True

        except Exception as e:
            log_error(f"Falha ao inicializar câmera: {e}")
            return False

    def _reader_loop(self):
        """Roda em background: mantém sempre o frame mais recente disponível."""
        while self._running and self.pipe and self.pipe.stdout:
            try:
                raw = self.pipe.stdout.read(FRAME_SIZE)
            except Exception as e:
                log_error(f"Erro lendo frame da câmera: {e}")
                break

            if len(raw) != FRAME_SIZE:
                continue

            yuv = np.frombuffer(raw, dtype=np.uint8).reshape(
                (PREVIEW_H + PREVIEW_H // 2, PREVIEW_W)
            )
            bgr = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_I420)

            with self._lock:
                self._latest_bgr = bgr

    def get_preview_frame(self) -> np.ndarray | None:
        """Frame atual em BGR (pronto para cv2.imshow), ou None se ainda não chegou nenhum."""
        with self._lock:
            return None if self._latest_bgr is None else self._latest_bgr.copy()

    def capture_image(self) -> np.ndarray:
        """
        Retorna imagem RGB (H, W, 3) no tamanho do modelo, pronta para TFLite.
        Sempre o frame mais recente lido pela thread de fundo — nunca um frame
        parado desde a inicialização da câmera.
        """
        with self._lock:
            bgr = None if self._latest_bgr is None else self._latest_bgr.copy()

        if bgr is None:
            log_error("Nenhum frame disponível ainda.")
            return None

        try:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            w, h = self.model_input_size
            resized = cv2.resize(rgb, (w, h))  # reduz para entrada do modelo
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
        self._running = False
        if self._reader_thread is not None:
            self._reader_thread.join(timeout=2)
            self._reader_thread = None

        if self.pipe:
            self.pipe.terminate()
            try:
                self.pipe.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.pipe.kill()
                self.pipe.wait()
            self.pipe = None
            log("Câmera encerrada.")
