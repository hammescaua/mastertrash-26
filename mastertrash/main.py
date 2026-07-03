"""
main.py

Ponto de entrada do Master Trash 4.0.
Orquestra a máquina de estados, câmera, classificador e Arduino.

Pode ser executado tanto como módulo (a partir da raiz do projeto):
    python -m mastertrash.main
quanto direto (ex: botão Run do VSCode):
    python mastertrash/main.py
"""

import time
import sys
from pathlib import Path

import cv2

# Quando executado direto (não como "python -m mastertrash.main"), o Python só
# coloca a pasta mastertrash/ no sys.path, e "from mastertrash import ..." falha
# com ModuleNotFoundError. Adicionamos a raiz do projeto manualmente nesse caso.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mastertrash import config
from mastertrash.camera.capture import CameraCapture
from mastertrash.ai.classifier import WasteClassifier
from mastertrash.serial_comm.arduino_controller import ArduinoController
from mastertrash.state_machine.states import StateMachine, State
from mastertrash.hardware.commands import CLASS_TO_COMMAND, RESET
from mastertrash.utils.logger import log, log_error, log_warning


def initialize_components():
    arduino = ArduinoController(config.SERIAL_PORT, config.BAUD_RATE)
    camera  = CameraCapture(image_size=config.IMAGE_SIZE, lens_position=config.LENS_POSITION)
    model   = WasteClassifier(config.MODEL_PATH, config.LABELS_PATH)

    if not arduino.connect():
        log_error("Não foi possível conectar ao Arduino. Encerrando.")
        sys.exit(1)

    if not camera.initialize():
        log_error("Não foi possível inicializar a câmera. Encerrando.")
        sys.exit(1)

    if not model.load_model():
        log_error("Não foi possível carregar o modelo. Encerrando.")
        sys.exit(1)

    return arduino, camera, model


def run():
    log("=== Master Trash 4.0 iniciado ===")

    arduino, camera, model = initialize_components()
    sm = StateMachine()

    try:
        while True:
            # --- PREVIEW: mostra o que a câmera enxerga em tempo real ---
            frame = camera.get_preview_frame()
            if frame is not None:
                cv2.imshow("Master Trash - Preview", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                log("Encerrando (Q pressionado na janela de preview).")
                break

            # --- IDLE: aguarda detecção ---
            if sm.is_in(State.IDLE):
                if arduino.is_object_detected():
                    sm.transition(State.OBJECT_DETECTED)

            # --- OBJECT_DETECTED: aguarda e captura ---
            elif sm.is_in(State.OBJECT_DETECTED):
                log("Objeto detectado.")
                time.sleep(config.CAPTURE_DELAY)
                sm.transition(State.CAPTURING_IMAGE)

            # --- CAPTURING_IMAGE ---
            elif sm.is_in(State.CAPTURING_IMAGE):
                # Vários frames espaçados no tempo, não só um — suaviza uma
                # captura única ruim (objeto ainda ajeitando, foco variando).
                images = []
                for i in range(config.CLASSIFY_SAMPLES):
                    img = camera.capture_image()
                    if img is not None:
                        images.append(img)
                    if i < config.CLASSIFY_SAMPLES - 1:
                        time.sleep(config.CLASSIFY_SAMPLE_INTERVAL)

                if not images:
                    log_error("Falha na captura da imagem.")
                    sm.transition(State.ERROR_STATE)
                    continue

                if config.SAVE_DEBUG_IMAGES:
                    camera.save_debug_image(images[-1], config.DEBUG_IMAGE_PATH)

                sm.transition(State.CLASSIFYING)

            # --- CLASSIFYING ---
            elif sm.is_in(State.CLASSIFYING):
                label, confidence = model.get_top_prediction_averaged(images)

                if confidence < config.CONFIDENCE_THRESHOLD:
                    log_warning(
                        f"Confiança baixa ({confidence * 100:.1f}%). "
                        "Descartando predição."
                    )
                    sm.transition(State.ERROR_STATE)
                    continue

                sm.transition(State.SENDING_COMMAND)

            # --- SENDING_COMMAND ---
            elif sm.is_in(State.SENDING_COMMAND):
                command = CLASS_TO_COMMAND.get(label)
                if not command:
                    log_error(f"Classe desconhecida: {label}")
                    sm.transition(State.ERROR_STATE)
                    continue

                if not arduino.send_command(command):
                    sm.transition(State.ERROR_STATE)
                    continue

                sm.transition(State.WAITING_SERVO)

            # --- WAITING_SERVO ---
            elif sm.is_in(State.WAITING_SERVO):
                log(f"Aguardando servo por {config.SERVO_WAIT_TIME}s...")
                time.sleep(config.SERVO_WAIT_TIME)
                sm.transition(State.RETURN_TO_IDLE)

            # --- RETURN_TO_IDLE ---
            elif sm.is_in(State.RETURN_TO_IDLE):
                log(f"Ciclo completo. Aguardando {config.CYCLE_COOLDOWN}s antes do próximo.")
                # Descarta qualquer OBJECT_DETECTED que tenha chegado enquanto
                # estávamos ocupados em WAITING_SERVO, senão o próximo ciclo
                # dispara instantaneamente ao entrar em IDLE.
                arduino.flush_input()
                time.sleep(config.CYCLE_COOLDOWN)
                sm.transition(State.IDLE)

            # --- ERROR_STATE ---
            elif sm.is_in(State.ERROR_STATE):
                log_error("Estado de erro. Resetando sensor do Arduino...")
                # O servo nunca recebeu MOVE_*, então o Arduino ficaria preso
                # esperando esse comando pra sempre e nunca mais detectaria
                # um novo objeto. RESET destrava o sensor sem mover o servo.
                arduino.send_command(RESET)
                time.sleep(2)
                arduino.flush_input()
                time.sleep(config.CYCLE_COOLDOWN)
                sm.force_idle()

            time.sleep(0.05)  # Evita busy-loop

    except KeyboardInterrupt:
        log("Interrompido pelo usuário.")
    finally:
        camera.stop()
        arduino.disconnect()
        cv2.destroyAllWindows()
        log("=== Master Trash 4.0 encerrado ===")


if __name__ == "__main__":
    run()
