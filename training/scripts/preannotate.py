"""
preannotate.py — Sugere caixas (pré-anotações) para os prints no Label Studio.

A ideia:
  Você não precisa desenhar todas as caixas do zero: o script sugere, e você só
  revisa. Ele tem dois modos.

Modo padrão — usa o SEU MODELO treinado:
  Roda o modelo de maior número de training/models em cada imagem sem anotação e
  envia o que ele encontrou. Funciona com prints, fotos e mesas diferentes, mas
  repete os erros do modelo: a revisão é obrigatória.

Modo --slots — usa posições fixas, sem modelo nenhum:
  Na mesa do Spin & Go, cada coisa aparece sempre nos mesmos lugares. O script
  aprende esses lugares ("slots") com os prints que você JÁ anotou e, em cada
  print novo, verifica com OpenCV o que existe em cada lugar. Só funciona com
  prints do capture.py, todos da mesma região e do mesmo tema.

Etapas do modo --slots:
  1. Baixa do Label Studio todos os prints e as anotações do projeto.
  2. Aprende os slots a partir das suas anotações (média das caixas parecidas).
  3. Para cada print, testa cada slot:
       - card ............ o slot está branco?
       - card_back ....... o slot está vermelho-escuro?
       - player_panel .... o slot tem a "pílula" escura do painel?
       - timer_bar ....... tem amarelo/verde embaixo do painel?
       - dealer_button ... algum slot parece com a ficha da estrela? (template matching)
       - pot ............. existe a etiqueta escura "Pote: X" no centro?
       - bet / pot_chips . algo mudou em relação à mesa vazia nessas regiões?
  4. Envia as caixas como "predictions" (sugestões) para o Label Studio.
     Suas anotações nunca são alteradas: você só revisa e clica em Submit.

Uso (com o Label Studio aberto e o .venv do poker_ai ativo):
  python training/scripts/preannotate.py              -> envia sugestões para as imagens sem anotação
  python training/scripts/preannotate.py --evaluate   -> só testa nas imagens já anotadas
  python training/scripts/preannotate.py --model training/models/model_001.pt
  python training/scripts/preannotate.py --slots      -> modo antigo, por posições

O token do Label Studio é pedido na hora (a digitação fica oculta) ou lido da
variável de ambiente LABEL_STUDIO_API_KEY. Ele nunca é salvo em arquivo.
"""

import argparse
import getpass
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import unquote

import cv2
import numpy as np
import requests

from folders import MANUAL_DIR, PREANNOTATE_DIR, latest_model, new_folder, original_images

# ---------------------------------------------------------------------------
# Configuração
# ---------------------------------------------------------------------------
# Nome que aparece no Label Studio para as sugestões do modo --slots.
# (no modo padrão, aparece o nome do modelo, como "model_001")
SLOTS_VERSION = "preannotate-v1"

# Mesmas classes, na mesma ordem, do Labeling Setup do Label Studio.
CLASSES = ["card", "card_back", "dealer_button", "player_panel",
           "bet", "pot", "pot_chips", "timer_bar"]


# ---------------------------------------------------------------------------
# Comunicação com o Label Studio (API HTTP)
# ---------------------------------------------------------------------------
class LabelStudio:
    """Cliente mínimo da API do Label Studio."""

    def __init__(self, url: str, token: str):
        self.url = url.rstrip("/")
        self.session = requests.Session()

        # O Label Studio tem dois tipos de token:
        #  - "Personal Access Token" (novo): é um JWT, com 3 partes separadas por ponto.
        #    Ele precisa ser trocado por um token de acesso temporário.
        #  - "Legacy Token" (antigo): é usado direto no cabeçalho.
        if token.count(".") == 2:
            r = self.session.post(f"{self.url}/api/token/refresh/", json={"refresh": token}, timeout=30)
            r.raise_for_status()
            self.session.headers["Authorization"] = f"Bearer {r.json()['access']}"
        else:
            self.session.headers["Authorization"] = f"Token {token}"

    def get_tasks(self, project_id: int) -> list[dict]:
        """Exporta todas as tarefas do projeto, com anotações e sugestões."""
        r = self.session.get(
            f"{self.url}/api/projects/{project_id}/export",
            params={"exportType": "JSON", "download_all_tasks": "true"},
            timeout=300,
        )
        r.raise_for_status()
        return r.json()

    def download(self, path: str) -> bytes:
        """Baixa um arquivo servido pelo Label Studio (ex.: /data/upload/1/x.png)."""
        r = self.session.get(f"{self.url}{path}", timeout=60)
        r.raise_for_status()
        return r.content

    def tasks_with_prediction(self, project_id: int, version: str) -> set[int]:
        """Números das tarefas que já têm uma sugestão desta versão.

        O get_tasks traz só o número de cada sugestão, sem dizer quem a fez.
        Por isso é preciso pedir a lista de sugestões do projeto.
        """
        r = self.session.get(f"{self.url}/api/predictions/", params={"task__project": project_id}, timeout=120)
        r.raise_for_status()
        return {p["task"] for p in r.json() if p.get("model_version") == version}

    def create_prediction(self, task_id: int, result: list[dict], version: str) -> None:
        """Cria uma sugestão (prediction) para uma tarefa.

        Às vezes o Label Studio falha por um instante (erro 500), por exemplo se o banco
        de dados dele estiver ocupado. Por isso tentamos até 4 vezes, esperando entre elas.
        """
        for wait in (1, 3, 6, None):
            r = self.session.post(
                f"{self.url}/api/predictions/",
                json={"task": task_id, "result": result, "model_version": version},
                timeout=30,
            )
            if r.status_code < 500 or wait is None:
                break
            time.sleep(wait)
        if not r.ok:
            # O motivo do erro vem no corpo da resposta: sem ele, só saberíamos o número.
            raise requests.HTTPError(f"{r.status_code}: {r.text[:500]}", response=r)


# ---------------------------------------------------------------------------
# Caixas: conversão entre o formato do Label Studio e pixels
# ---------------------------------------------------------------------------
# No Label Studio as caixas são guardadas em PORCENTAGEM do tamanho da imagem
# (x, y, width, height de 0 a 100). Aqui trabalhamos em pixels: (x0, y0, x1, y1).

def boxes_from_result(result: list[dict], w: int, h: int) -> list[tuple]:
    """Converte o resultado do Label Studio em [(classe, x0, y0, x1, y1), ...] em pixels."""
    boxes = []
    for r in result:
        if r.get("type") != "rectanglelabels":
            continue
        v = r["value"]
        x0 = v["x"] / 100 * w
        y0 = v["y"] / 100 * h
        x1 = x0 + v["width"] / 100 * w
        y1 = y0 + v["height"] / 100 * h
        boxes.append((v["rectanglelabels"][0], x0, y0, x1, y1))
    return boxes


def result_from_boxes(boxes: list[tuple], w: int, h: int) -> list[dict]:
    """Converte [(classe, x0, y0, x1, y1), ...] em pixels para o formato do Label Studio."""
    result = []
    for label, x0, y0, x1, y1 in boxes:
        result.append({
            "from_name": "label",      # o name do <RectangleLabels> no Labeling Setup
            "to_name": "image",        # o name do <Image>
            "type": "rectanglelabels",
            "original_width": w,
            "original_height": h,
            "image_rotation": 0,
            "value": {
                "x": x0 / w * 100, "y": y0 / h * 100,
                "width": (x1 - x0) / w * 100, "height": (y1 - y0) / h * 100,
                "rotation": 0, "rectanglelabels": [label],
            },
        })
    return result


def iou(a, b) -> float:
    """Intersection over Union: quanto duas caixas se sobrepõem (0 = nada, 1 = iguais)."""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


def center(b):
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


def expand(b, dx, dy, w, h):
    """Aumenta uma caixa em dx/dy pixels para cada lado, sem sair da imagem."""
    return (max(0, b[0] - dx), max(0, b[1] - dy), min(w, b[2] + dx), min(h, b[3] + dy))


def to_int(b):
    return tuple(int(round(v)) for v in b)


# ---------------------------------------------------------------------------
# Tarefas e imagens
# ---------------------------------------------------------------------------

def latest_annotation(task: dict) -> list[dict] | None:
    """Devolve o resultado da última anotação enviada (ignora as canceladas/puladas)."""
    valid = [a for a in task.get("annotations", []) if not a.get("was_cancelled") and a.get("result")]
    return valid[-1]["result"] if valid else None


def image_name(task: dict) -> str:
    """Nome da imagem da tarefa, sem o prefixo "xxxxxxxx-" que o Label Studio adiciona."""
    path = unquote(task["data"]["image"])         # ex.: /data/upload/1/ca7569ce-2026-12-15_18-05-25.png
    return Path(path).name.split("-", 1)[-1]


def is_manual(task: dict) -> bool:
    """Diz se a imagem veio da pasta datasets/manual."""
    return any(p.is_relative_to(MANUAL_DIR) for p in original_images().get(image_name(task), []))


def load_image(task: dict, ls: LabelStudio) -> np.ndarray:
    """Abre a imagem da tarefa: primeiro procura em captures/ e manual/, senão baixa do Label Studio."""
    local = original_images().get(image_name(task), [])
    # Se houver duas imagens com o mesmo nome, não dá para saber qual é: melhor baixar a certa.
    data = (np.fromfile(local[0], np.uint8) if len(local) == 1
            else np.frombuffer(ls.download(task["data"]["image"]), np.uint8))
    # imdecode (em vez de imread) funciona mesmo com acentos no caminho do Windows.
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


# ---------------------------------------------------------------------------
# Máscaras de cor (em HSV: matiz, saturação, brilho)
# ---------------------------------------------------------------------------
# O OpenCV usa matiz de 0 a 179 e saturação/brilho de 0 a 255.
# Pensar em HSV é mais fácil que em RGB: "branco" = pouca saturação e muito brilho.

def color_fraction(img, box, kind: str) -> float:
    """Fração (0 a 1) dos pixels da caixa que têm a cor pedida."""
    x0, y0, x1, y1 = to_int(box)
    crop = img[y0:y1, x0:x1]
    if crop.size == 0:
        return 0.0
    h, s, v = cv2.split(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV))
    masks = {
        "white": (s < 60) & (v > 150),                                     # frente das cartas
        "red": ((h <= 10) | (h >= 170)) & (s > 90) & (v > 60),             # verso das cartas
        "dark": (s < 90) & (v < 80),                                       # painel dos jogadores
        "timer": (s > 100) & (v > 120) & ((h <= 90) | (h >= 165)),         # barra amarela/verde
        "felt": (h >= 55) & (h <= 80) & (s > 150),                         # pano verde da mesa
    }
    return float(masks[kind].mean())


# Limite mínimo de cor para considerar que o objeto está no slot.
# (o painel de quem venceu a mão fica mais claro, por isso o limite do painel é baixo;
#  um lugar vazio na mesa fica perto de 0.08)
THRESHOLDS = {"card": 0.45, "card_back": 0.45, "player_panel": 0.2, "timer_bar": 0.08}
COLOR_OF = {"card": "white", "card_back": "red", "player_panel": "dark", "timer_bar": "timer"}


# ---------------------------------------------------------------------------
# Passo 2: aprender os slots com as anotações
# ---------------------------------------------------------------------------

def cluster_boxes(boxes: list[tuple], max_dist: float = 40) -> list[tuple]:
    """Agrupa caixas cujo centro está a menos de max_dist pixels e devolve a média de cada grupo."""
    groups: list[list[tuple]] = []
    for b in boxes:
        for g in groups:
            if np.hypot(*np.subtract(center(np.mean(g, axis=0)), center(b))) < max_dist:
                g.append(b)
                break
        else:
            groups.append([b])
    return [tuple(np.mean(g, axis=0)) for g in groups]


class TableModel:
    """Guarda o que foi aprendido: slots de cada classe, recortes do botão e a mesa vazia."""

    def __init__(self, examples: list[tuple[np.ndarray, list[tuple]]], all_images: list[np.ndarray]):
        h, w = examples[0][0].shape[:2]
        self.w, self.h = w, h

        # --- Slots: caixas médias de cada classe ------------------------------
        by_class = defaultdict(list)
        for _, boxes in examples:
            for label, *b in boxes:
                by_class[label].append(tuple(b))
        self.slots = {label: cluster_boxes(bs) for label, bs in by_class.items()}
        self._add_missing_timer_slots()

        # --- Botão do dealer: recortes que servem de "modelo" (template) -------
        self.dealer_templates = []
        for img, boxes in examples:
            for label, *b in boxes:
                if label == "dealer_button":
                    x0, y0, x1, y1 = to_int(b)
                    self.dealer_templates.append(img[y0:y1, x0:x1].copy())

        # --- Regiões onde aparecem apostas e fichas do pote ---------------------
        # O tamanho dessas caixas muda com o número (15 é curto, 1.150 é longo),
        # então procuramos numa região maior em volta do slot.
        self.bet_regions = [expand(b, 70, 12, w, h) for b in self.slots.get("bet", [])]
        self.pot_region = self._union_region("pot", 50, 20)
        self.pot_chips_region = self._union_region("pot_chips", 60, 15)

        # --- Mesa vazia (referência) -------------------------------------------
        # O fundo da mesa é idêntico em todos os prints. Para cada região, guardamos
        # o recorte com MAIS pano verde visível: é o momento em que ela estava vazia.
        # Depois, o que for diferente desse recorte é aposta/fichas.
        self.empty = {}
        for region in self.bet_regions + [self.pot_chips_region]:
            if region is None:
                continue
            best = max(all_images, key=lambda im: color_fraction(im, region, "felt"))
            x0, y0, x1, y1 = to_int(region)
            self.empty[region] = best[y0:y1, x0:x1].copy()

    def _union_region(self, label, dx, dy):
        bs = self.slots.get(label, [])
        if not bs:
            return None
        u = (min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs))
        return expand(u, dx, dy, self.w, self.h)

    def _add_missing_timer_slots(self):
        """Cria o slot da barra de tempo dos jogadores que não tinham exemplo anotado.

        A barra fica sempre na mesma posição em relação ao painel, então usamos a
        distância média painel -> barra dos exemplos que existem.
        """
        panels = self.slots.get("player_panel", [])
        timers = self.slots.setdefault("timer_bar", [])
        offsets, used = [], set()
        for t in timers:
            # painel cujo centro horizontal está mais perto e que fica acima da barra
            i = min(range(len(panels)), key=lambda k: abs(center(panels[k])[0] - center(t)[0]) + abs(panels[k][3] - t[1]))
            used.add(i)
            p = panels[i]
            offsets.append((t[0] - p[0], t[1] - p[1], t[2] - t[0], t[3] - t[1]))
        if not offsets:
            return
        dx, dy, tw, th = np.mean(offsets, axis=0)
        for i, p in enumerate(panels):
            if i not in used:
                timers.append((p[0] + dx, p[1] + dy, p[0] + dx + tw, p[1] + dy + th))


# ---------------------------------------------------------------------------
# Passo 3: detectar o que existe em cada print
# ---------------------------------------------------------------------------

def detect_dealer(img, model: TableModel):
    """Procura a ficha do dealer perto de cada slot conhecido (template matching)."""
    best_score, best_box = 0.0, None
    for slot in model.slots.get("dealer_button", []):
        x0, y0, x1, y1 = to_int(expand(slot, 25, 25, model.w, model.h))
        area = img[y0:y1, x0:x1]
        for tpl in model.dealer_templates:
            th, tw = tpl.shape[:2]
            if area.shape[0] < th or area.shape[1] < tw:
                continue
            # matchTemplate desliza o recorte pela área e mede a semelhança em cada posição.
            res = cv2.matchTemplate(area, tpl, cv2.TM_CCOEFF_NORMED)
            _, score, _, (mx, my) = cv2.minMaxLoc(res)
            if score > best_score:
                best_score, best_box = score, (x0 + mx, y0 + my, x0 + mx + tw, y0 + my + th)
    return best_box if best_score >= 0.7 else None


def changed_blobs(img, model: TableModel, region, exclude: list[tuple], min_area: int):
    """Acha os grupos de pixels que mudaram em relação à mesa vazia dentro de uma região."""
    x0, y0, x1, y1 = to_int(region)
    crop = img[y0:y1, x0:x1]
    diff = cv2.absdiff(crop, model.empty[region]).max(axis=2)
    mask = (diff > 35).astype(np.uint8)

    # Ignora o que já foi detectado como outra coisa (cartas, painéis, botão...).
    for b in exclude:
        bx0, by0, bx1, by1 = to_int(b)
        mask[max(0, by0 - y0):max(0, by1 - y0), max(0, bx0 - x0):max(0, bx1 - x0)] = 0

    # "Abrir" remove pontinhos soltos; "dilatar" junta fichas e número vizinhos num grupo só.
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    joined = cv2.dilate(mask, np.ones((15, 15), np.uint8))
    n, labels = cv2.connectedComponents(joined)

    blobs = []
    for i in range(1, n):
        ys, xs = np.nonzero((labels == i) & (mask > 0))
        if len(xs) >= min_area:
            blobs.append((x0 + xs.min(), y0 + ys.min(), x0 + xs.max() + 1, y0 + ys.max() + 1))
    return blobs


def detect_pot(img, model: TableModel, exclude: list[tuple]):
    """Acha a etiqueta escura "Pote: X" no centro da mesa."""
    if model.pot_region is None:
        return None
    x0, y0, x1, y1 = to_int(model.pot_region)
    v = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)[:, :, 2]
    mask = (v < 75).astype(np.uint8)
    for b in exclude:
        bx0, by0, bx1, by1 = to_int(b)
        mask[max(0, by0 - y0):max(0, by1 - y0), max(0, bx0 - x0):max(0, bx1 - x0)] = 0

    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    cx, cy = center(np.mean(model.slots["pot"], axis=0))
    candidates = []
    for i in range(1, n):
        bx, by, bw, bh, _ = stats[i]
        # Formato de etiqueta: baixa e não muito larga (o aviso "Full House..." é bem mais largo).
        if 20 <= bh <= 55 and 50 <= bw <= 250:
            box = (x0 + bx, y0 + by, x0 + bx + bw, y0 + by + bh)
            candidates.append((abs(center(box)[1] - cy) + abs(center(box)[0] - cx) / 4, box))
    return min(candidates)[1] if candidates else None


def predict(img, model: TableModel) -> list[tuple]:
    """Devolve as caixas sugeridas para um print: [(classe, x0, y0, x1, y1), ...]."""
    found = []

    # Cartas, painéis e barras: posição fixa, basta testar a cor do slot.
    for label in ("card", "card_back", "player_panel", "timer_bar"):
        for slot in model.slots.get(label, []):
            if color_fraction(img, slot, COLOR_OF[label]) >= THRESHOLDS[label]:
                found.append((label, *slot))

    dealer = detect_dealer(img, model)
    if dealer:
        found.append(("dealer_button", *dealer))

    # Áreas que NÃO podem virar aposta: o que já foi detectado e os lugares das barras
    # de tempo (a barra vazia, escura, também difere da mesa vazia).
    fixed = [tuple(b[1:]) for b in found] + list(model.slots.get("timer_bar", []))

    pot = detect_pot(img, model, [b[1:] for b in found if b[0] == "card"])
    if pot:
        found.append(("pot", *pot))
        fixed.append(pot)

    # Apostas: uma caixa por jogador, juntando fichas e número.
    for region in model.bet_regions:
        blobs = changed_blobs(img, model, region, fixed, min_area=150)
        if blobs:
            found.append(("bet", min(b[0] for b in blobs), min(b[1] for b in blobs),
                          max(b[2] for b in blobs), max(b[3] for b in blobs)))

    # Fichas do pote: uma caixa por monte (pode haver pote paralelo).
    if model.pot_chips_region is not None:
        for blob in changed_blobs(img, model, model.pot_chips_region, fixed, min_area=300):
            found.append(("pot_chips", *blob))

    return [(lab, *(float(v) for v in b)) for lab, *b in found]


# ---------------------------------------------------------------------------
# Modo --evaluate: compara as sugestões com as suas anotações
# ---------------------------------------------------------------------------

COLORS = {"card": (57, 57, 229), "card_back": (170, 36, 142), "dealer_button": (255, 255, 255),
          "player_panel": (229, 136, 30), "bet": (0, 140, 251), "pot": (193, 172, 0),
          "pot_chips": (53, 216, 253), "timer_bar": (3, 255, 118)}


def evaluate(examples, suggest, names):
    """Mostra, por classe, quantas caixas o script acertou nas imagens já anotadas.

    `suggest` é a função que recebe uma imagem e devolve as caixas sugeridas.
    """
    stats = {c: Counter() for c in CLASSES}
    out_dir = new_folder(PREANNOTATE_DIR, "evaluate")   # uma pasta nova a cada avaliação

    for (img, truth), name in zip(examples, names):
        pred = suggest(img)
        canvas = img.copy()
        for label in CLASSES:
            t = [b[1:] for b in truth if b[0] == label]
            p = [b[1:] for b in pred if b[0] == label]
            stats[label]["anotadas"] += len(t)
            stats[label]["sugeridas"] += len(p)
            free = list(p)
            for tb in t:
                # Acerto = sugestão da mesma classe cobrindo pelo menos metade da caixa anotada (IoU >= 0.5).
                match = max(free, key=lambda pb: iou(tb, pb), default=None)
                if match is not None and iou(tb, match) >= 0.5:
                    stats[label]["acertos"] += 1
                    free.remove(match)
        # Imagem de comparação: fino = sua anotação, grosso = sugestão do script.
        for label, *b in truth:
            cv2.rectangle(canvas, to_int(b)[:2], to_int(b)[2:], (0, 255, 0), 1)
        for label, *b in pred:
            x0, y0, x1, y1 = to_int(b)
            cv2.rectangle(canvas, (x0, y0), (x1, y1), COLORS[label], 3)
            cv2.putText(canvas, label, (x0, max(14, y0 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS[label], 2)
        cv2.imencode(".png", canvas)[1].tofile(str(out_dir / name))

    print(f"\n{'classe':<15}{'anotadas':>9}{'sugeridas':>11}{'acertos':>9}")
    for label in CLASSES:
        s = stats[label]
        print(f"{label:<15}{s['anotadas']:>9}{s['sugeridas']:>11}{s['acertos']:>9}")
    total = sum(stats.values(), Counter())
    print(f"{'TOTAL':<15}{total['anotadas']:>9}{total['sugeridas']:>11}{total['acertos']:>9}")
    print(f"\nImagens de comparação em: {out_dir}")
    print("(caixa fina verde = sua anotação, caixa grossa colorida = sugestão do script)")
    print("Atenção: se estas imagens foram usadas para aprender (no treino ou nos slots), o resultado é otimista.")


# ---------------------------------------------------------------------------
# Modo padrão: sugestões do modelo treinado
# ---------------------------------------------------------------------------

def model_suggester(model_file: Path, conf: float):
    """Carrega o modelo e devolve uma função que recebe a imagem e devolve as caixas."""
    # Importado só aqui porque o YOLO demora a carregar, e o modo --slots não precisa dele.
    from ultralytics import YOLO

    from detect import detect

    model = YOLO(model_file)
    return lambda img: [(o["class"], *o["box"]) for o in detect(model, img, conf)]


# ---------------------------------------------------------------------------
# Programa principal
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Sugere caixas para os prints no Label Studio.")
    parser.add_argument("--evaluate", action="store_true",
                        help="Só compara com os prints já anotados (não envia nada)")
    parser.add_argument("--project", type=int, default=1, help="ID do projeto no Label Studio (padrão: 1)")
    parser.add_argument("--url", default=os.environ.get("LABEL_STUDIO_URL", "http://localhost:8080"),
                        help="Endereço do Label Studio (padrão: http://localhost:8080)")
    parser.add_argument("--model", type=Path, default=None,
                        help="arquivo .pt do modelo (padrão: o de maior número em training/models)")
    parser.add_argument("--conf", type=float, default=0.5,
                        help="confiança mínima do modelo, de 0 a 1 (padrão: 0.5)")
    parser.add_argument("--slots", action="store_true",
                        help="Usa posições fixas em vez do modelo (só para prints do capture.py)")
    args = parser.parse_args()

    # Confere o modelo antes de pedir o token.
    model_file = None if args.slots else (args.model or latest_model())
    if not args.slots and model_file is None:
        sys.exit("Nenhum modelo em training/models. O nome precisa ser como model_001.pt (ou use --slots).")
    if model_file and not model_file.is_file():
        sys.exit(f"Modelo não encontrado: {model_file}")

    # --- Conectar ---------------------------------------------------------------
    token = os.environ.get("LABEL_STUDIO_API_KEY") or getpass.getpass("Token do Label Studio (fica oculto): ").strip()
    try:
        ls = LabelStudio(args.url, token)
        tasks = ls.get_tasks(args.project)
    except requests.ConnectionError:
        sys.exit(f"Não consegui conectar em {args.url}. O Label Studio está aberto?")
    except requests.HTTPError as e:
        sys.exit(f"O Label Studio recusou o pedido ({e.response.status_code}). Confira o token e o ID do projeto.")
    print(f"{len(tasks)} imagens no projeto {args.project}.")

    if args.slots:
        # Fotos e prints de outras mesas têm tudo em outro lugar e atrapalhariam os slots.
        manual = [t for t in tasks if is_manual(t)]
        if manual:
            tasks = [t for t in tasks if not is_manual(t)]
            print(f"Modo --slots: {len(manual)} imagens da pasta manual/ ficaram de fora.")

    # --- Separar anotadas e não anotadas ------------------------------------------
    annotated = [t for t in tasks if latest_annotation(t)]
    todo = [t for t in tasks if not latest_annotation(t)]
    print(f"{len(annotated)} anotadas, {len(todo)} sem anotação.")
    if not annotated and (args.slots or args.evaluate):
        sys.exit("Nenhuma imagem anotada ainda. Anote algumas no Label Studio antes de rodar.")

    # As anotadas servem de exemplo para os slots e de gabarito para o --evaluate.
    examples = []
    if args.slots or args.evaluate:
        print("Carregando imagens...")
        for t in annotated:
            img = load_image(t, ls)
            examples.append((img, boxes_from_result(latest_annotation(t), img.shape[1], img.shape[0])))

    # --- Escolher quem sugere as caixas --------------------------------------------
    if args.slots:
        version = SLOTS_VERSION
        table = TableModel(examples, [img for img, _ in examples] + [load_image(t, ls) for t in todo])
        suggest = lambda img: predict(img, table)
    else:
        version = model_file.stem
        suggest = model_suggester(model_file, args.conf)
    print(f"Sugestões feitas por: {version}")

    if args.evaluate:
        evaluate(examples, suggest, [image_name(t) for t in annotated])
        return

    # --- Enviar sugestões ----------------------------------------------------------
    sent = skipped = 0
    failed = []
    done = ls.tasks_with_prediction(args.project, version)
    for t in todo:
        # Não duplica: pula imagens que já têm sugestão desta mesma versão.
        if t["id"] in done:
            skipped += 1
            continue
        img = load_image(t, ls)
        boxes = suggest(img)
        try:
            ls.create_prediction(t["id"], result_from_boxes(boxes, img.shape[1], img.shape[0]), version)
        except requests.HTTPError as e:
            # Uma imagem com problema não impede as outras de receberem sugestões.
            print(f"    tarefa {t['id']}: o Label Studio recusou. {e}")
            failed.append(t["id"])
            continue
        sent += 1
        print(f"[{sent}] tarefa {t['id']}: {len(boxes)} caixas sugeridas")
    print(f"\nFim. {sent} sugestões enviadas, {skipped} já existiam.")
    if failed:
        print(f"{len(failed)} falharam (tarefas {failed}). Rode o script de novo para tentar só essas.")


if __name__ == "__main__":
    main()
