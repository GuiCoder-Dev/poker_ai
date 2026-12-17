"""
capture.py — Coleta de prints da mesa de poker para montar o dataset do YOLO.

Como funciona:
  1. Na primeira execução, o script tira um print da tela inteira e abre uma
     janela para você DESENHAR um retângulo em volta da mesa do PokerStars.
  2. Essa região é salva em `capture_region.json` e reaproveitada nas próximas
     execuções (assim todos os prints têm exatamente o mesmo tamanho).
  3. A partir daí, a cada 8 segundos ele captura só a região da mesa e salva
     um PNG em `training/datasets/raw/`.
  4. Para parar, aperte Ctrl+C no terminal.

Uso (rodando a partir da pasta poker_ai):
  python training/scripts/capture.py              -> usa a região salva (ou pede uma nova)
  python training/scripts/capture.py --reselect   -> força escolher a região de novo
  python training/scripts/capture.py --interval 5 -> muda o intervalo para 5 segundos
"""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import cv2  # OpenCV: usado para mostrar a imagem, selecionar a região e salvar o PNG
import mss  # Biblioteca rápida de captura de tela
import numpy as np

# ---------------------------------------------------------------------------
# Caminhos do projeto
# ---------------------------------------------------------------------------
# Usamos caminhos RELATIVOS ao próprio arquivo, e não "C:\Users\...", para o
# script funcionar em qualquer computador / pasta onde o projeto estiver.
#
# __file__            -> poker_ai/training/scripts/capture.py
# parents[0]          -> poker_ai/training/scripts
# parents[1]          -> poker_ai/training
SCRIPTS_DIR = Path(__file__).resolve().parent
TRAINING_DIR = SCRIPTS_DIR.parent
RAW_DIR = TRAINING_DIR / "datasets" / "raw"           # onde os prints são salvos
REGION_FILE = SCRIPTS_DIR / "capture_region.json"     # região da mesa escolhida


def grab(sct: mss.mss, region: dict) -> np.ndarray:
    """Captura uma região da tela e devolve como imagem do OpenCV (array BGR)."""
    # O mss devolve a imagem em BGRA (azul, verde, vermelho, alfa/transparência).
    shot = sct.grab(region)
    img = np.array(shot)
    # O OpenCV trabalha em BGR (sem o canal alfa), então descartamos o alfa.
    return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)


def select_region(sct: mss.mss, monitor_index: int) -> dict:
    """Mostra o print da tela inteira e deixa o usuário desenhar a região da mesa."""
    # sct.monitors[0] = todos os monitores juntos; [1] = monitor principal; [2] = segundo...
    monitor = sct.monitors[monitor_index]
    full = grab(sct, monitor)

    print("\n>> Desenhe um retângulo em volta da MESA com o mouse.")
    print(">> Depois aperte ENTER ou ESPAÇO para confirmar (C para cancelar).\n")

    # WINDOW_NORMAL permite redimensionar a janela, útil se a tela for grande.
    window = "Selecione a mesa"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    # selectROI devolve (x, y, largura, altura) do retângulo desenhado.
    x, y, w, h = cv2.selectROI(window, full, showCrosshair=True)
    cv2.destroyAllWindows()

    if w == 0 or h == 0:
        raise SystemExit("Nenhuma região selecionada. Encerrando.")

    # As coordenadas do selectROI são relativas ao print. Somamos o deslocamento
    # do monitor para virar coordenadas absolutas da tela (importa com 2+ monitores).
    region = {
        "left": int(monitor["left"] + x),
        "top": int(monitor["top"] + y),
        "width": int(w),
        "height": int(h),
    }

    # Salva a região para reaproveitar nas próximas execuções.
    REGION_FILE.write_text(json.dumps(region, indent=2), encoding="utf-8")
    print(f"Região salva em {REGION_FILE.name}: {region}")
    return region


def load_region() -> dict | None:
    """Lê a região salva anteriormente, se existir."""
    if REGION_FILE.exists():
        return json.loads(REGION_FILE.read_text(encoding="utf-8"))
    return None


def main() -> None:
    # --- Argumentos de linha de comando --------------------------------------
    parser = argparse.ArgumentParser(description="Tira prints da mesa de poker periodicamente.")
    parser.add_argument("--interval", type=float, default=8.0,
                        help="Segundos entre cada print (padrão: 8)")
    parser.add_argument("--reselect", action="store_true",
                        help="Escolher a região da mesa de novo")
    parser.add_argument("--monitor", type=int, default=1,
                        help="Qual monitor usar na seleção (1 = principal)")
    args = parser.parse_args()

    # Garante que a pasta de saída existe (cria se precisar).
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    # "with" garante que o mss libera os recursos ao terminar.
    with mss.mss() as sct:
        # --- Define a região da mesa -----------------------------------------
        region = None if args.reselect else load_region()
        if region is None:
            region = select_region(sct, args.monitor)
        else:
            print(f"Usando região salva: {region}  (use --reselect para trocar)")

        print(f"\nSalvando um print a cada {args.interval:g}s em: {RAW_DIR}")
        print("Aperte Ctrl+C para parar.\n")

        count = 0
        try:
            while True:
                img = grab(sct, region)

                # Nome do arquivo com data e hora: nunca repete e já fica em ordem.
                name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + ".png"
                cv2.imwrite(str(RAW_DIR / name), img)  # PNG = sem perda de qualidade

                count += 1
                print(f"[{count}] {name}")

                time.sleep(args.interval)
        except KeyboardInterrupt:
            # Ctrl+C cai aqui: encerramos sem mostrar erro.
            print(f"\nFim. {count} print(s) salvos em {RAW_DIR}")


# Só roda o main() quando o arquivo é executado diretamente
# (e não quando ele é importado por outro script).
if __name__ == "__main__":
    main()
