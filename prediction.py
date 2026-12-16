"""Modelos de ParasiTech: detectores y clasificadores por tipo de parásito.

| Tipo      | Modo automático (detector)        | Modo manual (clasificador)        |
|-----------|-----------------------------------|-----------------------------------|
| Protozoo  | YOLO11-s, entrada 1280 px         | ViT-S/16, 7 especies + fondo      |
| Helminto  | Faster R-CNN R50-FPN v2, 640 px   | ResNet-50, 11 especies + fondo    |

Los pesos se descargan bajo demanda desde Hugging Face Hub (y quedan en la caché
local). Solo se mantiene en memoria un detector y un clasificador a la vez.

Configuración (variables de entorno o secrets de Streamlit Cloud):
    PARASITECH_HF_REPO     repo de modelos (por defecto "dromu/parasitech-models")
    PARASITECH_HF_PREFIX   carpeta dentro del repo (por defecto "modelos_parasitechV2")
    PARASITECH_MODELS_DIR  carpeta local con la misma estructura (protozoa/, helminths/);
                           si un archivo existe ahí, se usa en lugar de descargarlo
    HF_TOKEN               solo si el repo de modelos es privado
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from huggingface_hub import hf_hub_download
from PIL import Image

HF_REPO_ID = os.environ.get("PARASITECH_HF_REPO", "dromu/parasitech-models")
HF_PREFIX = os.environ.get("PARASITECH_HF_PREFIX", "modelos_parasitechV2").strip("/")
LOCAL_MODELS_DIR = Path(os.environ.get("PARASITECH_MODELS_DIR", "models"))

BACKGROUND = "fondo"
CONTEXT = 0.15          # margen alrededor del recuadro al recortar (igual que en el entrenamiento)
CROP_SIZE = 384         # lado de los recortes con que se entrenaron los clasificadores
DET_MIN_SCORE = 0.25    # confianza mínima para proponer una detección en el editor
DET_NMS_IOU = 0.5       # unir detecciones superpuestas aunque sean de distinta especie
DET_MAX = 50            # máximo de detecciones que se proponen en el editor

HELMINTH_CLASSES = [
    "ascaris_lumbricoides", "capillaria_philippinensis", "enterobius_vermicularis", "fasciolopsis_buski",
    "hookworm", "hymenolepis_diminuta", "hymenolepis_nana", "opisthorchis_viverrini", "paragonimus",
    "taenia", "trichuris_trichiura",
]

MODELS = {
    "Protozoo": {
        "detector": {"kind": "yolo", "file": "protozoa/detector_yolo11s_1280.pt", "imgsz": 1280},
        "classifier": {"file": "protozoa/classifier_vit_small.pt", "config": "protozoa/classifier_vit_small.json",
                       # Con label smoothing la confianza sin escalar no pasa de ~91 %; la
                       # temperatura del entrenamiento la lleva a la escala con que se midieron
                       # los resultados al 95 % (igual que en helmintos).
                       "use_temperature": True},
    },
    "Helminto": {
        "detector": {"kind": "frcnn", "file": "helminths/detector_frcnn_r50v2_640.pt",
                     "min_size": 640, "max_size": 1024, "classes": HELMINTH_CLASSES},
        "classifier": {"file": "helminths/classifier_resnet50.pt", "config": "helminths/classifier_resnet50.json",
                       "use_temperature": True},
    },
}

torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))


def model_path(rel: str) -> Path:
    """Archivo local si existe (desarrollo); si no, se descarga desde Hugging Face Hub."""
    local = LOCAL_MODELS_DIR / rel
    if local.exists() and local.stat().st_size > 0:
        return local
    filename = f"{HF_PREFIX}/{rel}" if HF_PREFIX else rel
    return Path(hf_hub_download(repo_id=HF_REPO_ID, filename=filename, token=os.environ.get("HF_TOKEN")))


# --------------------------------------------------------------------------- #
# Recortes (mismo procedimiento que training/make_crops.py)
# --------------------------------------------------------------------------- #
def square_crop(img: Image.Image, box, context: float = CONTEXT, out_size: int = CROP_SIZE) -> Image.Image:
    """Recorte cuadrado centrado en el recuadro, con margen; lo que cae fuera queda en negro."""
    x0, y0, x1, y1 = box
    side = max(x1 - x0, y1 - y0) * (1 + 2 * context)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    half = side / 2
    crop = img.crop((int(round(cx - half)), int(round(cy - half)), int(round(cx + half)), int(round(cy + half))))
    return crop.resize((out_size, out_size), Image.LANCZOS)


# --------------------------------------------------------------------------- #
# Detectores
# --------------------------------------------------------------------------- #
@st.cache_resource(max_entries=1, show_spinner=False)
def get_detector(parasite: str):
    cfg = MODELS[parasite]["detector"]
    path = model_path(cfg["file"])
    if cfg["kind"] == "yolo":
        from ultralytics import YOLO

        return YOLO(str(path))
    from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

    model = fasterrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None, min_size=cfg["min_size"],
                                       max_size=cfg["max_size"], box_detections_per_img=300,
                                       box_score_thresh=0.001)
    in_f = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_f, len(cfg["classes"]) + 1)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


def detect(image: Image.Image, parasite: str, min_score: float = DET_MIN_SCORE) -> list[dict]:
    """Detecciones en coordenadas de la imagen: [{box, label, score}] de mayor a menor confianza."""
    import torchvision

    cfg = MODELS[parasite]["detector"]
    model = get_detector(parasite)
    image = image.convert("RGB")
    if cfg["kind"] == "yolo":
        r = model.predict(image, imgsz=cfg["imgsz"], conf=min_score, iou=0.6, agnostic_nms=True,
                          max_det=100, device="cpu", verbose=False)[0]
        names = r.names
        boxes = r.boxes.xyxy.cpu()
        scores = r.boxes.conf.cpu()
        labels = [names[int(c)] for c in r.boxes.cls.tolist()]
    else:
        from torchvision.transforms import functional as TF

        with torch.inference_mode():
            out = model([TF.to_tensor(image)])[0]
        keep = out["scores"] >= min_score
        boxes, scores = out["boxes"][keep], out["scores"][keep]
        labels = [cfg["classes"][int(c) - 1] for c in out["labels"][keep].tolist()]
    if len(boxes):
        keep = torchvision.ops.nms(boxes.float(), scores.float(), DET_NMS_IOU).tolist()
    else:
        keep = []
    dets = [{"box": tuple(float(v) for v in boxes[i].tolist()), "label": labels[i], "score": float(scores[i])}
            for i in keep]
    return sorted(dets, key=lambda d: -d["score"])[:DET_MAX]


# --------------------------------------------------------------------------- #
# Clasificadores
# --------------------------------------------------------------------------- #
@st.cache_resource(max_entries=1, show_spinner=False)
def get_classifier(parasite: str):
    import timm
    from torchvision import transforms as T

    cfg = MODELS[parasite]["classifier"]
    meta = json.loads(model_path(cfg["config"]).read_text(encoding="utf-8"))
    model = timm.create_model(meta["arch"], pretrained=False, num_classes=len(meta["classes"]))
    model.load_state_dict(torch.load(model_path(cfg["file"]), map_location="cpu", weights_only=True))
    model.eval()
    data = timm.data.resolve_data_config({}, model=model)
    size = int(meta.get("img_size") or data["input_size"][-1])
    tf = T.Compose([T.Resize(size), T.CenterCrop(size), T.ToTensor(), T.Normalize(data["mean"], data["std"])])
    temperature = float(meta.get("temperature", 1.0)) if cfg["use_temperature"] else 1.0
    return {"model": model, "transform": tf, "classes": list(meta["classes"]), "temperature": temperature}


def classify(crops: list[Image.Image], parasite: str, batch: int = 8) -> list[list[tuple[str, float]]]:
    """Probabilidades por recorte, de mayor a menor: [[(clase, prob 0-1), ...], ...]."""
    if not crops:
        return []
    clf = get_classifier(parasite)
    out = []
    with torch.inference_mode():
        for i in range(0, len(crops), batch):
            x = torch.stack([clf["transform"](c.convert("RGB")) for c in crops[i:i + batch]])
            probs = torch.softmax(clf["model"](x) / clf["temperature"], dim=1).numpy()
            for row in probs:
                order = np.argsort(-row)
                out.append([(clf["classes"][j], float(row[j])) for j in order])
    return out
