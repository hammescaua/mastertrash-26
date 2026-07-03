"""

scripts/collect_images.py



Coleta imagens para o dataset da Master Trash usando

Raspberry Pi 5 + Arducam IMX519 16MP.



Teclas:

    1 -> seleciona paper

    2 -> seleciona plastic

    3 -> seleciona metal

    4 -> seleciona organic

    SPACE -> tira a foto oficial na hora

    Q -> sair

"""



import cv2

import subprocess

import numpy as np

from pathlib import Path



# =============================================================================

# CONFIGURAÇÕES

# =============================================================================

# Mesma pasta usada por scripts/split_dataset.py e scripts/train_model.py.
ROOT = Path(__file__).resolve().parent.parent
BASE_DIR = ROOT / "dataset" / "raw"

CLASSES = ["paper", "plastic", "metal", "organic"]

SELECT_MAP = {
    ord(str(i + 1)): class_name
    for i, class_name in enumerate(CLASSES)
}



# O IMX519 tem sensor 4:3. Mantemos o preview em 4:3, mas forçamos
# o modo full-sensor no rpicam para ter o maior campo de visão possível.
PREVIEW_W, PREVIEW_H = 1280, 960
FULL_SENSOR_MODE = "4656:3496"
FULL_SENSOR_ROI = "0,0,1,1"
CAPTURE_TIMEOUT_MS = "250"

# Foco manual fixo evita o autofocus "caçando" quando o resíduo se move.
# A posição é em dioptrias: 2.0 ~= 50 cm, 2.5 ~= 40 cm, 3.0 ~= 33 cm.
LENS_POSITION = 10.0



# =============================================================================

# FUNÇÃO DE CAPTURA (FOTO REAL)

# =============================================================================

def build_preview_cmd(lens_position: float):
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
        "-o", "-"
    ]


def start_preview(lens_position: float):
    return subprocess.Popen(
        build_preview_cmd(lens_position),
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        bufsize=10**6,
    )


def stop_preview(pipe):
    pipe.terminate()
    pipe.wait()


def capturar_foto_real(class_name: str, lens_position: float):

    folder = BASE_DIR / class_name

    folder.mkdir(parents=True, exist_ok=True)

    

    # Conta quantos arquivos já existem para dar o número correto

    count = len(list(folder.glob("*.jpg"))) + 1

    filename = folder / f"{class_name}_{count:04d}.jpg"

    

    print(f"\n[CÂMERA] Capturando alta resolução com foco fixo {lens_position:.2f} para {class_name}...")

    

    try:

        # Captura usando sensor inteiro e a mesma posição de foco do preview.

        subprocess.run([

            "rpicam-still",

            "-o", str(filename),

            "--timeout", CAPTURE_TIMEOUT_MS,

            "--mode", FULL_SENSOR_MODE,

            "--roi", FULL_SENSOR_ROI,

            "--autofocus-mode", "manual",

            "--lens-position", f"{lens_position:.2f}",

            "--nopreview"

        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        print(f"[OK] Salvo com sucesso: {filename.name}")

    except subprocess.CalledProcessError as e:

        print("[ERRO] Falha ao capturar imagem:", e)



# =============================================================================

# LOOP PRINCIPAL

# =============================================================================

def main():

    selected_class = CLASSES[0] # Começa com 'organico' selecionado por padrão
    lens_position = LENS_POSITION

    

    print("=== INICIANDO CÂMERA (PREVIEW REALTIME) ===")

    print(f"Classe inicial ativa: {selected_class.upper()}")

    print("Teclas: 1=organico | 2=rejeito | 3=reciclavel | 4=reciclavel_seco")

    print("SPACE = Captura | Q = Sair")
    print("'[' e ']' ajustam foco manual | foco inicial =", f"{lens_position:.2f}")



    # Inicia o stream em segundo plano

    pipe = start_preview(lens_position)



    try:

        while True:

            # Tamanho do frame em bytes (YUV420)

            frame_size = PREVIEW_W * PREVIEW_H + (PREVIEW_W * PREVIEW_H // 2)

            raw_image = pipe.stdout.read(frame_size)

            

            if len(raw_image) != frame_size:

                continue



            # Converte os bytes da memória direto para imagem BGR (OpenCV)

            yuv = np.frombuffer(raw_image, dtype=np.uint8).reshape((PREVIEW_H + PREVIEW_H // 2, PREVIEW_W))

            frame = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_I420)



            # Desenha um texto simples na tela indicando a classe atual

            cv2.putText(frame, f"CLASSE ATUAL: {selected_class.upper()}", 

                        (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            cv2.putText(frame, "[ESPACO] TIRA FOTO", 

                        (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            cv2.putText(frame, f"FOCO MANUAL: {lens_position:.2f}", 

                        (15, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)



            cv2.imshow("Master Trash - Preview", frame)

            key = cv2.waitKey(1) & 0xFF



            if key == ord("q"):

                break

            elif key in SELECT_MAP:

                selected_class = SELECT_MAP[key]

                print(f"[CLASSE CHANGED] Agora salvando em: {selected_class.upper()}")

            elif key in (ord("["), ord("{")):

                lens_position = max(0.0, lens_position - 0.25)

                print(f"[FOCO] Lens position: {lens_position:.2f}")

                stop_preview(pipe)

                pipe = start_preview(lens_position)

            elif key in (ord("]"), ord("}")):

                lens_position += 0.25

                print(f"[FOCO] Lens position: {lens_position:.2f}")

                stop_preview(pipe)

                pipe = start_preview(lens_position)

            elif key == ord(" "):

                # Para o preview para liberar o hardware da câmera

                stop_preview(pipe)

                

                # Tira a foto oficial

                capturar_foto_real(selected_class, lens_position)

                

                # Reinicia o preview fluido na hora

                pipe = start_preview(lens_position)



    finally:

        stop_preview(pipe)

        cv2.destroyAllWindows()

        print("\nPrograma encerrado.")



if __name__ == "__main__":

    main()
