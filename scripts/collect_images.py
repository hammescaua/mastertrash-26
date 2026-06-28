"""

scripts/collect_images.py



Coleta imagens para o dataset da Master Trash usando

Raspberry Pi 5 + Arducam IMX519 16MP.



Teclas:

    1 -> seleciona organico

    2 -> seleciona rejeito

    3 -> seleciona reciclavel

    4 -> seleciona reciclavel_seco

    SPACE -> tira a foto oficial na hora

    Q -> sair

"""



import cv2

import os

import subprocess

import numpy as np

from pathlib import Path



# =============================================================================

# CONFIGURAÇÕES

# =============================================================================

BASE_DIR = Path("/home/caua/dataset")

CLASSES = ["organico", "rejeito", "reciclavel", "reciclavel_seco"]



SELECT_MAP = {

    ord("1"): "organico",

    ord("2"): "rejeito",

    ord("3"): "reciclavel",

    ord("4"): "reciclavel_seco",

}



# O IMX519 tem sensor 4:3. Mantemos o preview em 4:3, mas forçamos
# o modo full-sensor no rpicam para ter o maior campo de visão possível.
PREVIEW_W, PREVIEW_H = 1280, 960
FULL_SENSOR_MODE = "4656:3496"
FULL_SENSOR_ROI = "0,0,1,1"
AUTOFOCUS_SPEED = "fast"
CAPTURE_TIMEOUT_MS = "700"



# =============================================================================

# FUNÇÃO DE CAPTURA (FOTO REAL)

# =============================================================================

def capturar_foto_real(class_name: str):

    folder = BASE_DIR / class_name

    folder.mkdir(parents=True, exist_ok=True)

    

    # Conta quantos arquivos já existem para dar o número correto

    count = len(list(folder.glob("*.jpg"))) + 1

    filename = folder / f"{class_name}_{count:04d}.jpg"

    

    print(f"\n[CÂMERA] Focando e capturando alta resolução para {class_name}...")

    

    try:

        # Captura usando sensor inteiro e autofocus mais rapido.

        subprocess.run([

            "rpicam-still",

            "-o", str(filename),

            "--timeout", CAPTURE_TIMEOUT_MS,

            "--roi", FULL_SENSOR_ROI,

            "--autofocus-mode", "auto",

            "--autofocus-speed", AUTOFOCUS_SPEED,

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

    

    # Preview em 4:3 vindo do sensor inteiro, sem viewfinder fixo/cortado.

    cmd = [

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

        "-o", "-"

    ]

    

    print("=== INICIANDO CÂMERA (PREVIEW REALTIME) ===")

    print(f"Classe inicial ativa: {selected_class.upper()}")

    print("Teclas: 1=organico | 2=rejeito | 3=reciclavel | 4=reciclavel_seco")

    print("SPACE = Captura | Q = Sair")



    # Inicia o stream em segundo plano

    pipe = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=10**6)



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



            cv2.imshow("Master Trash - Preview", frame)

            key = cv2.waitKey(1) & 0xFF



            if key == ord("q"):

                break

            elif key in SELECT_MAP:

                selected_class = SELECT_MAP[key]

                print(f"[CLASSE CHANGED] Agora salvando em: {selected_class.upper()}")

            elif key == ord(" "):

                # Para o preview para liberar o hardware da câmera

                pipe.terminate()

                pipe.wait()

                

                # Tira a foto oficial

                capturar_foto_real(selected_class)

                

                # Reinicia o preview fluido na hora

                pipe = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=10**6)



    finally:

        pipe.terminate()

        cv2.destroyAllWindows()

        print("\nPrograma encerrado.")



if __name__ == "__main__":

    main()
