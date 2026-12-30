"""
watch.py — Assiste a um vídeo ou à câmera ao vivo e avisa quando a mesa muda.

A ideia:
  Para o OpenCV, vídeo e câmera são a mesma coisa: os dois entregam uma imagem
  (quadro) atrás da outra. O script pega alguns quadros por segundo, passa pelo
  modelo e compara com o que já sabia da mesa.

Etapas:
  1. Abre o vídeo ou a câmera.
  2. Pega --fps quadros por segundo (padrão: 2) e ignora os outros.
  3. Roda o modelo em cada um e mostra as caixas em uma janela.
  4. Resume a mesa em números: cartas na mesa, apostas, painéis...
  5. Se o resumo mudou e se repetiu em --confirm leituras seguidas (padrão: 2),
     a mudança é verdadeira: aparece no terminal e é salva.
  6. Ao terminar, tudo fica em uma pasta nova de training/datasets/detections/
     (ex.: detect_004_video_001_model_002):
       - frames/          o quadro limpo de cada mudança
       - boxes/           o mesmo quadro com as caixas desenhadas
       - detections.json  o resumo e as detecções de cada mudança

Uso (com o .venv do poker_ai ativo):
  python training/scripts/watch.py caminho/do/video_001.mkv
  python training/scripts/watch.py 0                      -> câmera (0 = a primeira, 1 = a segunda)
  python training/scripts/watch.py video.mkv --fps 1      -> 1 quadro por segundo
  python training/scripts/watch.py video.mkv --no-window  -> sem janela, o mais rápido possível

Para sair: aperte Q na janela, feche a janela, ou Ctrl+C no terminal.

Limite atual: o script conta os objetos, mas não lê valores. Se uma aposta passa de 20
para 80, a contagem continua a mesma e a mudança não aparece. Isso virá com o OCR.
"""

import argparse
import json
import sys
import threading
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from detect import detect, draw, save_image
from folders import DETECTIONS_DIR, latest_model, new_folder

WINDOW = "poker_ai (Q para sair)"


# ---------------------------------------------------------------- de onde vêm os quadros

class VideoSource:
    """Lê um arquivo de vídeo, pulando os quadros que não interessam."""

    def __init__(self, path: Path, fps: float):
        self.capture = cv2.VideoCapture(str(path))
        if not self.capture.isOpened():
            sys.exit(f"Não consegui abrir o vídeo: {path}")
        self.video_fps = self.capture.get(cv2.CAP_PROP_FPS) or 30
        # Ex.: vídeo de 60 quadros por segundo com --fps 2 -> usa 1 a cada 30.
        self.step = max(1, round(self.video_fps / fps))
        self.index = 0

    def read(self) -> tuple[float, np.ndarray] | None:
        """Devolve (segundo do vídeo, quadro), ou None quando o vídeo acaba."""
        if self.index > 0:
            # grab() avança sem montar a imagem: é bem mais rápido que read().
            for _ in range(self.step - 1):
                if not self.capture.grab():
                    return None
            self.index += self.step - 1
        ok, frame = self.capture.read()
        if not ok:
            return None
        seconds = self.index / self.video_fps
        self.index += 1
        return seconds, frame

    def close(self) -> None:
        self.capture.release()


class CameraSource:
    """Lê a câmera e entrega sempre o quadro mais recente.

    A câmera não espera o modelo terminar. Se os quadros fossem lidos um a um, eles
    formariam fila e a janela mostraria o passado. Por isso, uma thread (uma tarefa
    paralela) lê sem parar e guarda só o último.
    """

    def __init__(self, number: int):
        # CAP_DSHOW é o acesso à câmera do Windows que costuma abrir mais rápido.
        self.capture = cv2.VideoCapture(number, cv2.CAP_DSHOW)
        if not self.capture.isOpened():
            sys.exit(f"Não consegui abrir a câmera {number}. Ela está aberta em outro "
                     "programa (OBS, navegador)? Se tiver mais de uma, tente 1 ou 2.")
        # Pede Full HD em MJPG. Se a câmera não tiver, ela usa o que mais se aproxima.
        self.capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

        self.start = time.monotonic()
        self.latest: tuple[float, np.ndarray] | None = None
        self.running = True
        self.new_frame = threading.Condition()
        self.thread = threading.Thread(target=self._keep_reading, daemon=True)
        self.thread.start()

    def _keep_reading(self) -> None:
        while self.running:
            ok, frame = self.capture.read()
            with self.new_frame:
                if ok:
                    self.latest = (time.monotonic() - self.start, frame)
                else:
                    self.running = False
                self.new_frame.notify()

    def read(self) -> tuple[float, np.ndarray] | None:
        """Devolve o quadro mais novo, ou None se a câmera parou de responder."""
        with self.new_frame:
            self.new_frame.wait_for(lambda: self.latest or not self.running, timeout=10)
            item, self.latest = self.latest, None   # não entrega o mesmo quadro duas vezes
        if item is None:
            print("A câmera parou de enviar imagens.")
        return item

    def close(self) -> None:
        self.running = False
        self.thread.join(timeout=2)
        self.capture.release()


# ---------------------------------------------------------------- resumo da mesa

def is_hole_card(card: list[int], panels: list[list[int]]) -> bool:
    """Diz se a carta é de um jogador: ela fica encostada no topo de um painel."""
    x0, y0, x1, y1 = card
    center = (x0 + x1) / 2
    margin = y1 - y0   # a altura da carta serve de régua, em qualquer resolução
    return any(px0 <= center <= px1 and abs(y1 - py0) < margin * 0.5
               for px0, py0, px1, _ in panels)


def summarize(objects: list[dict]) -> dict[str, int]:
    """Transforma a lista de objetos em um resumo fácil de comparar."""
    counts = Counter(obj["class"] for obj in objects)
    panels = [obj["box"] for obj in objects if obj["class"] == "player_panel"]
    cards = [obj["box"] for obj in objects if obj["class"] == "card"]
    hole = sum(is_hole_card(card, panels) for card in cards)

    # A timer_bar fica de fora: ela acende e apaga a cada jogada e geraria avisos demais.
    # Ela continua salva na lista de objetos do JSON.
    return {
        "board_cards": len(cards) - hole,
        "hole_cards": hole,
        "card_backs": counts["card_back"],
        "panels": counts["player_panel"],
        "bets": counts["bet"],
        "pot": counts["pot"],
        "pot_chips": counts["pot_chips"],
        "dealer": counts["dealer_button"],
    }


def describe(state: dict[str, int]) -> str:
    """O resumo em português, para o terminal."""
    return (f"mesa: {state['board_cards']} cartas | "
            f"abertas: {state['hole_cards']} | viradas: {state['card_backs']} | "
            f"painéis: {state['panels']} | apostas: {state['bets']} | "
            f"fichas no pote: {'sim' if state['pot_chips'] else 'não'} | "
            f"dealer: {'sim' if state['dealer'] else 'não'}")


class ChangeDetector:
    """Só aceita uma mudança depois de vê-la em várias leituras seguidas."""

    def __init__(self, confirm: int):
        self.confirm = confirm
        self.current = None     # o que já foi confirmado
        self.candidate = None   # o que apareceu agora e ainda está em dúvida
        self.repeats = 0

    def update(self, state: dict[str, int]) -> bool:
        """Recebe a leitura nova e devolve True quando uma mudança é confirmada."""
        if state == self.candidate:
            self.repeats += 1
        else:
            self.candidate, self.repeats = state, 1

        if self.repeats >= self.confirm and state != self.current:
            self.current = state
            return True
        return False


# ---------------------------------------------------------------- janela e programa

def wait_or_quit(seconds: float) -> bool:
    """Mantém a janela viva pelo tempo pedido. Devolve True se a pessoa quis sair."""
    end = time.monotonic() + seconds
    while True:
        remaining = int((end - time.monotonic()) * 1000)
        # Espera em pedaços de até 50 ms, para o Q responder na hora.
        key = cv2.waitKey(min(50, max(1, remaining))) & 0xFF
        if key in (ord("q"), ord("Q")):
            return True
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:   # fechou no X
            return True
        if time.monotonic() >= end:
            return False


def clock(seconds: float) -> str:
    """65.4 -> "01:05.4" """
    return f"{int(seconds // 60):02d}:{seconds % 60:04.1f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Assiste a um vídeo ou câmera e avisa mudanças.")
    parser.add_argument("source", help="arquivo de vídeo, ou o número da câmera (ex.: 0)")
    parser.add_argument("--fps", type=float, default=2,
                        help="quadros analisados por segundo (padrão: 2)")
    parser.add_argument("--confirm", type=int, default=2,
                        help="leituras iguais seguidas para aceitar uma mudança (padrão: 2)")
    parser.add_argument("--conf", type=float, default=0.5,
                        help="confiança mínima, de 0 a 1 (padrão: 0.5)")
    parser.add_argument("--model", type=Path, default=None,
                        help="arquivo .pt do modelo (padrão: o de maior número em training/models)")
    parser.add_argument("--no-window", action="store_true", help="não abre a janela")
    args = parser.parse_args()

    if args.fps <= 0 or args.confirm < 1:
        sys.exit("--fps precisa ser maior que 0, e --confirm precisa ser 1 ou mais.")

    model_file = args.model or latest_model()
    if model_file is None:
        sys.exit("Nenhum modelo em training/models. O nome precisa ser como model_001.pt.")
    if not model_file.is_file():
        sys.exit(f"Modelo não encontrado: {model_file}")

    is_camera = args.source.isdigit()
    if not is_camera and not Path(args.source).is_file():
        sys.exit(f"Vídeo não encontrado: {args.source}")

    print(f"Modelo: {model_file.name} | {args.fps:g} quadro(s) por segundo")
    model = YOLO(model_file)
    class_ids = {name: i for i, name in model.names.items()}
    # A primeira detecção é sempre mais lenta; esta, com uma imagem preta, "aquece" o modelo.
    detect(model, np.zeros((720, 1280, 3), np.uint8), args.conf)

    if is_camera:
        source = CameraSource(int(args.source))
        source_name = f"camera_{args.source}"
    else:
        source = VideoSource(Path(args.source), args.fps)
        source_name = Path(args.source).stem

    out_dir = new_folder(DETECTIONS_DIR, "detect", f"_{source_name}_{model_file.stem}")
    (out_dir / "frames").mkdir()
    (out_dir / "boxes").mkdir()

    if not args.no_window:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(WINDOW, 1280, 720)

    interval = 1 / args.fps
    # A câmera sempre segue o relógio. O vídeo só segue quando há janela, para você assistir
    # na velocidade normal; sem janela, ele roda o mais rápido que o computador conseguir.
    real_time = is_camera or not args.no_window

    detector = ChangeDetector(args.confirm)
    changes = []
    times = []   # quanto o modelo demorou em cada quadro

    print()
    try:
        while True:
            started = time.monotonic()
            item = source.read()
            if item is None:
                break
            seconds, frame = item

            before = time.monotonic()
            objects = detect(model, frame, args.conf)
            times.append(time.monotonic() - before)

            state = summarize(objects)
            canvas = draw(frame, objects, class_ids)

            if detector.update(state):
                name = f"change_{len(changes) + 1:03d}.jpg"
                save_image(out_dir / "frames" / name, frame)
                save_image(out_dir / "boxes" / name, canvas)
                changes.append({"time": round(seconds, 2), "image": name,
                                "state": state, "objects": objects})
                print(f"{clock(seconds)}  {describe(state)}")

            # Espera só o que falta para a próxima leitura.
            pause = max(0.0, interval - (time.monotonic() - started)) if real_time else 0.0
            if args.no_window:
                time.sleep(pause)
            else:
                cv2.imshow(WINDOW, canvas)
                if wait_or_quit(pause):
                    break
    except KeyboardInterrupt:
        print("\nInterrompido.")
    finally:
        # Roda sempre, mesmo com erro ou Ctrl+C, para não perder o que já foi visto.
        source.close()
        cv2.destroyAllWindows()
        (out_dir / "detections.json").write_text(
            json.dumps(changes, indent=2, ensure_ascii=False), encoding="utf-8")

    if times:
        average = sum(times) / len(times)
        print(f"\n{len(times)} quadros analisados, {len(changes)} mudanças.")
        print(f"Tempo médio do modelo: {average * 1000:.0f} ms por quadro "
              f"(máximo de uns {1 / average:.1f} quadros por segundo neste computador)")
        if average > interval:
            print(f"O computador não acompanha --fps {args.fps:g}. Tente um valor menor.")
    print(f"Resultado salvo em: {out_dir}")


if __name__ == "__main__":
    main()
