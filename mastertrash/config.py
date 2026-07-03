"""
config.py

Todas as configurações do projeto em um único lugar.
Altere aqui sem precisar tocar no resto do código.
"""

from pathlib import Path

# --- Projeto ---
# Modelos e labels vêm sempre da mesma pasta que scripts/export_tflite.py gera,
# então o app de produção nunca fica dessincronizado do que foi treinado.
ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"

# --- Serial ---
SERIAL_PORT = "/dev/ttyACM0"   # Porta do Arduino no Raspberry Pi
BAUD_RATE = 9600

# --- Sensor ---
DISTANCE_THRESHOLD = 15        # Distância em cm para detectar objeto

# --- Câmera ---
IMAGE_SIZE = (224, 224)        # Tamanho de entrada do modelo
# Foco manual fixo (dioptrias). Precisa ser o MESMO valor usado em
# scripts/collect_images.py ao montar o dataset (LENS_POSITION lá), senão
# a câmera ao vivo foca numa distância diferente da que o modelo aprendeu.
LENS_POSITION = 10.0

# --- Modelo ---
MODEL_PATH = str(MODELS_DIR / "model_fp16.tflite")
LABELS_PATH = str(MODELS_DIR / "labels.txt")
# Só descarta a predição se a confiança for MUITO baixa — abaixo disso o
# modelo realmente não faz ideia. Entre isso e 100%, aceita o melhor palpite
# em vez de recusar, pra não depender tanto do caminho de erro/RESET.
CONFIDENCE_THRESHOLD = 0.40

# --- Servo ---
SERVO_WAIT_TIME = 3.0          # Segundos aguardando o servo completar o ciclo

# --- Captura ---
CAPTURE_DELAY = 1.0             # Segundos entre detecção e início da captura (assentar objeto/foco)
CLASSIFY_SAMPLES = 3            # Quantos frames capturar pra classificar
CLASSIFY_SAMPLE_INTERVAL = 0.15 # Segundos entre cada frame amostrado

# --- Ciclo ---
# Pausa extra depois de cada ciclo (sucesso ou erro), antes de voltar a aceitar
# uma nova detecção. Sem isso o sistema dispara de novo assim que volta pro
# IDLE, sem dar tempo real de a bandeja assentar nem de mensagens antigas da
# serial (que ficaram acumuladas durante a espera do servo) serem descartadas.
CYCLE_COOLDOWN = 1.5

# --- Debug ---
SAVE_DEBUG_IMAGES = True       # Salvar imagens capturadas para debug
DEBUG_IMAGE_PATH = str(ROOT / "debug_images")
