"""
prepare_dataset.py — Monta o dataset no formato do YOLO a partir do Label Studio.

A ideia:
  O Label Studio guarda os prints e as caixas que você desenhou. O YOLO precisa
  disso organizado em pastas, com um .txt por print e um data.yaml. Este script
  faz a conversão e deixa um .zip pronto para enviar ao Google Colab.

Etapas:
  1. Baixa do Label Studio os prints e as anotações.
  2. Agrupa os prints por MÃO: quando o botão do dealer muda de lugar, começou outra mão.
  3. Separa ~80% para treino e ~20% para validação, sem dividir uma mão entre os
     dois (prints da mesma mão são quase iguais, e o teste ficaria fácil demais).
  4. Gera as pastas, os .txt, o data.yaml e o .zip:

       training/datasets/yolo/
         images/train/  images/val/     <- os prints
         labels/train/  labels/val/     <- um .txt por print, com o mesmo nome
         data.yaml                      <- onde estão as imagens e o nome das classes
       training/datasets/yolo.zip

Uso (com o Label Studio aberto e o .venv do poker_ai ativo):
  python training/scripts/prepare_dataset.py
  python training/scripts/prepare_dataset.py --val 0.25   -> 25% para validação

Pode rodar quantas vezes quiser: a pasta yolo/ é refeita do zero a cada execução.
"""

import argparse
import getpass
import os
import random
import shutil
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import requests

# Reaproveita o que já existe no preannotate.py (que está nesta mesma pasta).
from preannotate import (CLASSES, TRAINING_DIR, LabelStudio, boxes_from_result,
                         center, latest_annotation, load_image)

OUT_DIR = TRAINING_DIR / "datasets" / "yolo"
ZIP_FILE = TRAINING_DIR / "datasets" / "yolo.zip"


# ---------------------------------------------------------------------------
# Conversão para o formato do YOLO
# ---------------------------------------------------------------------------

def yolo_lines(boxes: list[tuple], w: int, h: int) -> list[str]:
    """Converte caixas em pixels para linhas "classe centro_x centro_y largura altura"."""
    lines = []
    for label, x0, y0, x1, y1 in boxes:
        # Se a caixa passou um pouco da borda da imagem, corta no limite.
        x0, x1 = max(0, x0), min(w, x1)
        y0, y1 = max(0, y0), min(h, y1)
        # O YOLO usa frações (0 a 1) do tamanho da imagem, e não pixels.
        cx, cy = (x0 + x1) / 2 / w, (y0 + y1) / 2 / h
        bw, bh = (x1 - x0) / w, (y1 - y0) / h
        lines.append(f"{CLASSES.index(label)} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    return lines


# ---------------------------------------------------------------------------
# Agrupar os prints por mão
# ---------------------------------------------------------------------------

def capture_time(name: str) -> datetime | None:
    """Lê a data e a hora do nome do arquivo criado pelo capture.py."""
    try:
        return datetime.strptime(Path(name).stem, "%Y-%m-%d_%H-%M-%S")
    except ValueError:
        return None


def group_by_hand(items: list[dict]) -> list[list[dict]]:
    """Separa os prints, em ordem de captura, em grupos da mesma mão.

    O botão do dealer anda um lugar a cada mão. Então, se ele mudou de posição (ou se
    passou mais de 1 minuto entre um print e outro), consideramos que é outra mão.
    """
    groups: list[list[dict]] = []
    last_dealer, last_time = None, None
    for item in sorted(items, key=lambda i: i["name"]):
        dealer = next((center(b[1:]) for b in item["boxes"] if b[0] == "dealer_button"), None)
        when = capture_time(item["name"])

        moved = (dealer is not None and last_dealer is not None
                 and np.hypot(dealer[0] - last_dealer[0], dealer[1] - last_dealer[1]) > 60)
        paused = when is not None and last_time is not None and (when - last_time).total_seconds() > 60

        if not groups or moved or paused:
            groups.append([])
        groups[-1].append(item)
        last_dealer, last_time = dealer or last_dealer, when or last_time
    return groups


# ---------------------------------------------------------------------------
# Separar treino e validação
# ---------------------------------------------------------------------------

def count_classes(items: list[dict]) -> Counter:
    return Counter(b[0] for i in items for b in i["boxes"])


def split_groups(groups: list[list[dict]], val_fraction: float) -> tuple[list[dict], list[dict]]:
    """Escolhe quais mãos vão para a validação.

    Sorteia muitas combinações e fica com a mais equilibrada: aquela em que a validação
    tem perto de `val_fraction` dos prints E das caixas de cada classe. Assim nenhuma
    classe fica sem exemplos no teste.
    """
    everything = [i for g in groups for i in g]
    total = count_classes(everything)
    rng = random.Random(42)   # semente fixa: rodar de novo dá a mesma divisão

    best_error, best_ids = float("inf"), set()
    for _ in range(5000):
        order = list(range(len(groups)))
        rng.shuffle(order)
        ids, size = set(), 0
        for g in order:
            if size >= val_fraction * len(everything):
                break
            ids.add(g)
            size += len(groups[g])
        if len(ids) == len(groups):
            continue   # não sobraria nada para o treino

        val = count_classes([i for g in ids for i in groups[g]])
        error = 3 * abs(size / len(everything) - val_fraction)
        error += sum(abs(val[c] / total[c] - val_fraction) for c in total)
        if error < best_error:
            best_error, best_ids = error, ids

    train = [i for n, g in enumerate(groups) if n not in best_ids for i in g]
    val = [i for n, g in enumerate(groups) if n in best_ids for i in g]
    return train, val


# ---------------------------------------------------------------------------
# Gravar os arquivos
# ---------------------------------------------------------------------------

def write_dataset(splits: dict[str, list[dict]]) -> None:
    # Apaga a versão anterior, para não misturar divisões antigas com a nova.
    # (Tudo nesta pasta é gerado: os prints originais ficam em datasets/raw.)
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)

    for split, items in splits.items():
        images, labels = OUT_DIR / "images" / split, OUT_DIR / "labels" / split
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        for item in items:
            h, w = item["image"].shape[:2]
            stem = Path(item["name"]).stem
            cv2.imencode(".png", item["image"])[1].tofile(str(images / f"{stem}.png"))
            text = "\n".join(yolo_lines(item["boxes"], w, h)) + "\n"
            (labels / f"{stem}.txt").write_text(text, encoding="utf-8")

    # Sem a linha "path", o YOLO usa a própria pasta do data.yaml como base.
    # Assim o mesmo arquivo funciona no seu PC e no Colab.
    names = "\n".join(f"  {i}: {c}" for i, c in enumerate(CLASSES))
    (OUT_DIR / "data.yaml").write_text(
        f"train: images/train\nval: images/val\n\nnames:\n{names}\n", encoding="utf-8")

    shutil.make_archive(str(ZIP_FILE.with_suffix("")), "zip", OUT_DIR)


# ---------------------------------------------------------------------------
# Programa principal
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Monta o dataset do YOLO a partir do Label Studio.")
    parser.add_argument("--val", type=float, default=0.2,
                        help="Fração dos prints para validação (padrão: 0.2)")
    parser.add_argument("--project", type=int, default=1, help="ID do projeto no Label Studio (padrão: 1)")
    parser.add_argument("--url", default=os.environ.get("LABEL_STUDIO_URL", "http://localhost:8080"),
                        help="Endereço do Label Studio (padrão: http://localhost:8080)")
    args = parser.parse_args()
    if not 0 < args.val < 1:
        sys.exit("--val precisa ser um número entre 0 e 1, como 0.2.")

    # --- Buscar os dados ----------------------------------------------------------
    token = os.environ.get("LABEL_STUDIO_API_KEY") or getpass.getpass("Token do Label Studio (fica oculto): ").strip()
    try:
        ls = LabelStudio(args.url, token)
        tasks = ls.get_tasks(args.project)
    except requests.ConnectionError:
        sys.exit(f"Não consegui conectar em {args.url}. O Label Studio está aberto?")
    except requests.HTTPError as e:
        sys.exit(f"O Label Studio recusou o pedido ({e.response.status_code}). Confira o token e o ID do projeto.")

    items, ignored = [], []
    for t in tasks:
        result = latest_annotation(t)
        if not result:
            ignored.append(t["id"])
            continue
        img = load_image(t, ls)
        h, w = img.shape[:2]
        items.append({"name": Path(t["data"]["image"]).name.split("-", 1)[-1],
                      "image": img, "boxes": boxes_from_result(result, w, h)})
    if ignored:
        print(f"Aviso: {len(ignored)} prints sem anotação ficaram de fora (IDs {ignored}).")

    # --- Separar e gravar -----------------------------------------------------------
    groups = group_by_hand(items)
    if len(groups) < 2:
        sys.exit("Preciso de prints anotados de pelo menos 2 mãos para separar treino e validação.")
    train, val = split_groups(groups, args.val)
    write_dataset({"train": train, "val": val})

    # --- Resumo ---------------------------------------------------------------------
    print(f"\n{len(items)} prints de {len(groups)} mãos: {len(train)} para treino, {len(val)} para validação.")
    ct, cv = count_classes(train), count_classes(val)
    print(f"\n{'classe':<15}{'treino':>8}{'validação':>11}")
    for c in CLASSES:
        note = "   <- sem exemplos!" if not ct[c] or not cv[c] else ""
        print(f"{c:<15}{ct[c]:>8}{cv[c]:>11}{note}")
    print(f"\nPasta: {OUT_DIR}")
    print(f"Para enviar ao Colab: {ZIP_FILE} ({ZIP_FILE.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
