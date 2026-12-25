"""
detect.py — Roda o modelo treinado em imagens novas.

A ideia:
  O treino aconteceu no Colab. Aqui só USAMOS o modelo (inferência): ele recebe
  uma imagem e devolve onde está cada objeto. Nada é aprendido nesta etapa, e
  não precisa de GPU.

Etapas:
  1. Carrega o modelo de maior número em training/models (ex.: model_002.pt).
  2. Passa cada imagem por ele.
  3. Cria uma pasta nova em training/datasets/detections/, com o número do teste, o
     nome das imagens e o modelo usado (ex.: detect_001_photos_training_1_model_001):
       - uma cópia de cada imagem com as caixas desenhadas, para conferir no olho
       - detections.json, com todas as detecções em texto

Uso (com o .venv do poker_ai ativo):
  python training/scripts/detect.py training/datasets/manual/photos/photos_training_1
  python training/scripts/detect.py foto.jpg              -> uma imagem só
  python training/scripts/detect.py pasta --conf 0.25     -> aceita palpites menos seguros
  python training/scripts/detect.py pasta --model training/models/model_001.pt

As imagens originais não são alteradas.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from folders import DETECTIONS_DIR, latest_model, new_folder

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

# O mesmo tamanho usado no treino: o modelo aprendeu os objetos nesta escala.
IMAGE_SIZE = 1280

# Uma cor por classe, na ordem do data.yaml. O OpenCV usa azul-verde-vermelho (BGR).
COLORS = [
    (255, 80, 0),     # card
    (255, 220, 0),    # card_back
    (255, 255, 255),  # dealer_button
    (180, 220, 0),    # player_panel
    (0, 165, 255),    # bet
    (220, 100, 255),  # pot
    (80, 80, 255),    # pot_chips
    (0, 255, 220),    # timer_bar
]


def find_images(source: Path) -> list[Path]:
    """Devolve as imagens de uma pasta, ou a própria imagem se for um arquivo."""
    if source.is_file():
        return [source]
    return sorted(p for p in source.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)


def load_image(path: Path) -> np.ndarray | None:
    """Abre a imagem. O cv2.imread falha no Windows com acentos no caminho; assim não."""
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)


def save_image(path: Path, image: np.ndarray) -> None:
    """Salva a imagem em JPG, também aceitando acentos no caminho."""
    cv2.imencode(".jpg", image)[1].tofile(path)


def detect(model: YOLO, image: np.ndarray, conf: float) -> list[dict]:
    """Passa a imagem pelo modelo e devolve uma lista simples de objetos."""
    result = model.predict(image, imgsz=IMAGE_SIZE, conf=conf, device="cpu", verbose=False)[0]

    objects = []
    for box in result.boxes:
        objects.append({
            "class": model.names[int(box.cls)],
            "confidence": round(float(box.conf), 3),
            # Cantos da caixa em pixels: esquerda, topo, direita, base.
            "box": [round(v) for v in box.xyxy[0].tolist()],
        })
    return objects


def draw(image: np.ndarray, objects: list[dict], class_ids: dict[str, int]) -> np.ndarray:
    """Desenha as caixas em uma cópia da imagem."""
    canvas = image.copy()
    for obj in objects:
        x0, y0, x1, y1 = obj["box"]
        color = COLORS[class_ids[obj["class"]] % len(COLORS)]
        text = f"{obj['class']} {obj['confidence']:.2f}"

        cv2.rectangle(canvas, (x0, y0), (x1, y1), color, 2)

        # Fundo preto atrás do texto, para dar para ler em qualquer cor de mesa.
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        top = max(0, y0 - th - 6)
        cv2.rectangle(canvas, (x0, top), (x0 + tw + 4, top + th + 6), (0, 0, 0), -1)
        cv2.putText(canvas, text, (x0 + 2, top + th + 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description="Roda o modelo treinado em imagens novas.")
    parser.add_argument("source", type=Path, help="pasta com imagens, ou uma imagem")
    parser.add_argument("--conf", type=float, default=0.5,
                        help="confiança mínima, de 0 a 1 (padrão: 0.5)")
    parser.add_argument("--model", type=Path, default=None,
                        help="arquivo .pt do modelo (padrão: o de maior número em training/models)")
    args = parser.parse_args()

    model_file = args.model or latest_model()
    if model_file is None:
        sys.exit("Nenhum modelo em training/models. O nome precisa ser como model_001.pt.")
    if not model_file.is_file():
        sys.exit(f"Modelo não encontrado: {model_file}")
    if not args.source.exists():
        sys.exit(f"Pasta ou imagem não encontrada: {args.source}")

    images = find_images(args.source)
    if not images:
        sys.exit(f"Nenhuma imagem em {args.source} (aceitas: {', '.join(sorted(IMAGE_EXTENSIONS))})")

    print(f"Modelo: {model_file.name}\n")
    model = YOLO(model_file)
    class_ids = {name: i for i, name in model.names.items()}

    source = args.source.resolve()
    source_name = source.stem if source.is_file() else source.name
    out_dir = new_folder(DETECTIONS_DIR, "detect", f"_{source_name}_{model_file.stem}")

    report = {}
    totals = Counter()
    for i, path in enumerate(images, start=1):
        image = load_image(path)
        if image is None:
            print(f"[{i}/{len(images)}] {path.name}: não consegui abrir, pulando")
            continue

        objects = detect(model, image, args.conf)
        report[path.name] = objects
        save_image(out_dir / f"{path.name}.jpg", draw(image, objects, class_ids))

        counts = Counter(obj["class"] for obj in objects)
        totals.update(counts)
        summary = ", ".join(f"{name} {n}" for name, n in counts.items()) or "nada encontrado"
        print(f"[{i}/{len(images)}] {path.name}: {summary}")

    (out_dir / "detections.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nTotal em {len(report)} imagens (confiança mínima {args.conf}):")
    for name in model.names.values():
        print(f"  {name:14} {totals[name]}")
    print(f"\nResultado salvo em: {out_dir}")


if __name__ == "__main__":
    main()
