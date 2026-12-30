"""
folders.py — Onde cada coisa é guardada, e a numeração automática das pastas.

Não é para rodar: os outros scripts importam daqui. Assim, os caminhos do projeto
ficam escritos em um lugar só.

  training/models/                    model_001.pt, model_002.pt...  (você coloca aqui)
  training/datasets/
    captures/capture_001/             <- capture.py
    manual/photos/  manual/prints/    <- o que você adiciona à mão
    preannotate/evaluate_001/         <- preannotate.py --evaluate
    yolo/dataset_001/ e .zip          <- prepare_dataset.py
    detections/detect_001_.../        <- detect.py, watch.py
"""

import re
from functools import cache
from pathlib import Path

# __file__ -> poker_ai/training/scripts/folders.py, então dois níveis acima é training/.
SCRIPTS_DIR = Path(__file__).resolve().parent
TRAINING_DIR = SCRIPTS_DIR.parent
DATASETS_DIR = TRAINING_DIR / "datasets"

MODELS_DIR = TRAINING_DIR / "models"
CAPTURES_DIR = DATASETS_DIR / "captures"
MANUAL_DIR = DATASETS_DIR / "manual"
PREANNOTATE_DIR = DATASETS_DIR / "preannotate"
YOLO_DIR = DATASETS_DIR / "yolo"
DETECTIONS_DIR = DATASETS_DIR / "detections"


def numbered(parent: Path, prefix: str) -> dict[int, Path]:
    """Encontra os itens "prefixo_001", "prefixo_002"... e devolve {número: caminho}."""
    found = {}
    if parent.exists():
        for path in parent.iterdir():
            match = re.match(rf"{prefix}_(\d+)", path.name)
            if match:
                found[int(match.group(1))] = path
    return found


def new_folder(parent: Path, prefix: str, suffix: str = "") -> Path:
    """Cria a próxima pasta da sequência. Nunca reaproveita nem apaga uma existente.

    Ex.: se já existem capture_001 e capture_002, cria capture_003.
    """
    number = max(numbered(parent, prefix), default=0) + 1
    folder = parent / f"{prefix}_{number:03d}{suffix}"
    folder.mkdir(parents=True)
    return folder


def label_studio_name(name: str) -> str:
    """Nome que o Label Studio dá ao arquivo: troca espaços por _ e tira os parênteses.

    Ex.: "foto 18.18.48 (1).jpeg" -> "foto_18.18.48_1.jpeg"
    """
    return re.sub(r"[^-\w.]", "", name.strip().replace(" ", "_"))


@cache   # guarda o resultado: as pastas são lidas uma vez só por execução
def original_images() -> dict[str, list[Path]]:
    """Lista as imagens de captures/ e manual/, pelo nome que elas têm no Label Studio."""
    found: dict[str, list[Path]] = {}
    for root in (CAPTURES_DIR, MANUAL_DIR):
        for path in sorted(root.rglob("*")):
            if path.is_file():
                found.setdefault(label_studio_name(path.name), []).append(path)
    return found


def latest_model() -> Path | None:
    """Devolve o modelo de maior número em training/models, se houver algum."""
    models = {n: p for n, p in numbered(MODELS_DIR, "model").items() if p.suffix == ".pt"}
    return models[max(models)] if models else None
