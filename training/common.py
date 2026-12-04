"""Utilidades compartidas del pipeline de entrenamiento de ParasiTech."""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
WORK = ROOT / "work"          # datos preparados (no se versiona)
RUNS = ROOT / "runs"          # pesos y predicciones (no se versiona)
RESULTS = ROOT / "results"    # tablas para el artículo (sí se versiona)

# --------------------------------------------------------------------------- #
# Taxonomía de la rama Protozoos
# --------------------------------------------------------------------------- #
# Índice 0..6 = clase del modelo (YOLO); en COCO se usa índice + 1.
PROTOZOA_CLASSES = [
    "blastocystis",
    "chilomastix",
    "endolimax_nana",
    "entamoeba_coli",
    "entamoeba_hartmanni",
    "giardia",
    "iodamoeba",
]
BACKGROUND = "fondo"

# Nombre de la categoría en ParasitoBank -> índice en PROTOZOA_CLASSES
PB_TO_PROTOZOA = {
    "blastocystis": 0,
    "chillomastix": 1,
    "endolimaxNana": 2,
    "entamoebaColi": 3,
    "entamoebaHart": 4,
    "giardia": 5,
    "iodamoeba": 6,
}
PB_HELMINTHS = {"ascarisLumbricoides", "taenia", "tricocefalo", "strongyloides"}
PB_EXCLUDED = {"complejoEntamoeba", "coccidia"}

# --------------------------------------------------------------------------- #
# Taxonomía de la rama Helmintos (Chula-ParasiteEgg-11)
# --------------------------------------------------------------------------- #
HELMINTH_CLASSES = [
    "ascaris_lumbricoides",
    "capillaria_philippinensis",
    "enterobius_vermicularis",
    "fasciolopsis_buski",
    "hookworm",
    "hymenolepis_diminuta",
    "hymenolepis_nana",
    "opisthorchis_viverrini",
    "paragonimus",
    "taenia",
    "trichuris_trichiura",
]
# Nombre de la categoría en Chula-ParasiteEgg-11 -> índice en HELMINTH_CLASSES
CHULA_TO_HELMINTH = {
    "Ascaris lumbricoides": 0, "Capillaria philippinensis": 1, "Enterobius vermicularis": 2,
    "Fasciolopsis buski": 3, "Hookworm egg": 4, "Hymenolepis diminuta": 5, "Hymenolepis nana": 6,
    "Opisthorchis viverrine": 7, "Paragonimus spp": 8, "Taenia spp. egg": 9, "Trichuris trichiura": 10,
}
# Helmintos de ParasitoBank que también están en Chula (prueba externa)
PB_TO_HELMINTH = {"ascarisLumbricoides": 0, "taenia": 9, "tricocefalo": 10}
PB_HELMINTH_UNSEEN = {"strongyloides"}  # especie no vista en el entrenamiento
UNSEEN_LABEL = "no_vista"


def branch_classes(branch: str):
    return {"protozoa": PROTOZOA_CLASSES, "helminths": HELMINTH_CLASSES}[branch]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


class _NoWriter:
    def add_scalar(self, *a, **k):
        pass

    def close(self):
        pass


def tb_writer(logdir):
    """SummaryWriter de TensorBoard en logdir (o uno vacío si tensorboard no está instalado)."""
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError:
        print("Aviso: tensorboard no está instalado; no se guardan curvas (pip install tensorboard).")
        return _NoWriter()
    return SummaryWriter(log_dir=str(logdir))


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)


def coco_categories(classes):
    return [{"id": i + 1, "name": n} for i, n in enumerate(classes)]


def coco_subset(coco, image_ids):
    """COCO con solo las imágenes indicadas (y sus anotaciones)."""
    ids = set(image_ids)
    return {
        "info": coco.get("info", {}),
        "licenses": coco.get("licenses", []),
        "categories": coco["categories"],
        "images": [im for im in coco["images"] if im["id"] in ids],
        "annotations": [a for a in coco["annotations"] if a["image_id"] in ids],
    }


def branch_dir(branch: str) -> Path:
    return WORK / branch


def fold_paths(branch: str, fold: int) -> dict:
    d = branch_dir(branch) / "coco"
    return {role: d / f"fold{fold}_{role}.json" for role in ("train", "val", "test")}


def negatives_path(branch: str) -> Path:
    return branch_dir(branch) / "coco" / "negatives.json"


def extra_sets(branch: str) -> dict:
    """Conjuntos de prueba adicionales de la rama: coco/extra_<nombre>.json."""
    d = branch_dir(branch) / "coco"
    return {p.stem.replace("extra_", ""): p for p in sorted(d.glob("extra_*.json"))}


def run_dir_name(fold: int, seed: int = 0) -> str:
    """Carpeta de una corrida: fold<k>, o fold<k>_seed<s> para semillas adicionales."""
    return f"fold{fold}" + (f"_seed{seed}" if seed else "")


def parse_run_dir(name: str):
    """'fold0' -> (0, 0); 'fold0_seed2' -> (0, 2)."""
    fold, _, seed = name.partition("_seed")
    return int(fold.replace("fold", "")), int(seed or 0)


def images_dir(branch: str) -> Path:
    """Carpeta con las imágenes originales (enlace creado por prepare_*.py)."""
    return branch_dir(branch) / "yolo" / "images"
