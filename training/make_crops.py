"""Genera los recortes para entrenar los clasificadores (modo manual / dos etapas).

Tipos de recorte (columna "source" del manifiesto):
  gt    parásito anotado, con contexto alrededor
  bg    fondo aleatorio: zona del campo sin ningún parásito anotado
  hard  fondo difícil: detección de un detector que no coincide con ningún
        parásito (predicciones fuera de partición, pred_test.json de cada fold)

Cada recorte hereda la partición de su imagen, así que train/val/test de los
clasificadores coincide con la de los detectores.

Uso:
    python make_crops.py
    python make_crops.py --hard-negatives runs/protozoa/yolo11s_1280
"""
from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from common import (
    BACKGROUND, UNSEEN_LABEL, branch_classes, branch_dir, extra_sets, images_dir, load_json, seed_everything,
)


def square_crop(img: Image.Image, cx, cy, side, out_size):
    """Recorte cuadrado centrado; lo que cae fuera de la imagen queda en negro."""
    half = side / 2
    box = (int(round(cx - half)), int(round(cy - half)), int(round(cx + half)), int(round(cy + half)))
    return img.crop(box).resize((out_size, out_size), Image.LANCZOS)


def iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def intersects(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--branch", default="protozoa")
    ap.add_argument("--size", type=int, default=384, help="Lado del recorte guardado (px)")
    ap.add_argument("--context", type=float, default=0.15, help="Margen alrededor del recuadro (fracción por lado)")
    ap.add_argument("--bg-per-image", type=int, default=3)
    ap.add_argument("--hard-negatives", default=None, help="Carpeta de un detector: runs/<rama>/<modelo>")
    ap.add_argument("--hn-score", type=float, default=0.3, help="Confianza mínima de la detección")
    ap.add_argument("--hn-max-iou", type=float, default=0.1, help="IoU máximo con un parásito anotado")
    ap.add_argument("--hn-per-image", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    seed_everything(args.seed)
    rng = random.Random(args.seed)
    d = branch_dir(args.branch)
    coco = load_json(d / "coco" / "all.json")
    img_dir = images_dir(args.branch)
    out = d / "crops"
    classes = branch_classes(args.branch)
    labels = classes + [BACKGROUND] + ([UNSEEN_LABEL] if extra_sets(args.branch) else [])
    for name in labels:
        (out / name).mkdir(parents=True, exist_ok=True)

    with open(d / "splits.csv", encoding="utf-8") as fh:
        splits = {int(r["image_id"]): r for r in csv.DictReader(fh)}
    role_cols = [c for c in next(iter(splits.values())) if c.startswith("role_fold")]

    anns = defaultdict(list)
    for a in coco["annotations"]:
        anns[a["image_id"]].append(a)
    sides = [max(a["bbox"][2], a["bbox"][3]) * (1 + 2 * args.context) for a in coco["annotations"]]

    hard = defaultdict(list)
    if args.hard_negatives:
        found = sorted(Path(args.hard_negatives).glob("fold*/pred_test.json"))
        n_folds = len([c for c in next(iter(splits.values())) if c.startswith("role_fold")])
        if len(found) < n_folds:
            print(f"AVISO: el detector solo tiene {len(found)} de {n_folds} particiones terminadas; "
                  "el fondo difícil cubrirá solo esas imágenes. Conviene esperar a que terminen todas.")
        for f in found:
            for p in load_json(f):
                if p["score"] >= args.hn_score:
                    hard[p["image_id"]].append(p)
        print(f"Detecciones candidatas a fondo difícil: {sum(len(v) for v in hard.values())}")

    rows, n = [], defaultdict(int)
    for im in coco["images"]:
        if im["id"] not in splits:
            continue
        img = Image.open(img_dir / im["file_name"]).convert("RGB")
        W, H = img.size
        gray = np.asarray(img.convert("L"))
        meta = {"image_id": im["id"], "file_name": im["file_name"], "fold": splits[im["id"]]["fold"],
                **{c: splits[im["id"]][c] for c in role_cols}}
        gt_boxes = []

        def save(crop, label, source, key):
            rel = f"{label}/{Path(im['file_name']).stem}_{source}{key}.jpg"
            crop.save(out / rel, quality=95)
            rows.append({"path": rel, "label": label, "label_idx": labels.index(label), "source": source, **meta})
            n[(label, source)] += 1

        for a in anns[im["id"]]:
            x, y, w, h = a["bbox"]
            gt_boxes.append((x, y, x + w, y + h))
            side = max(w, h) * (1 + 2 * args.context)
            save(square_crop(img, x + w / 2, y + h / 2, side, args.size),
                 classes[a["category_id"] - 1], "gt", a["id"])

        # Fondo aleatorio: dentro del campo y sin tocar ningún parásito (con margen)
        margin = [(b[0] - 0.1 * (b[2] - b[0]), b[1] - 0.1 * (b[3] - b[1]),
                   b[2] + 0.1 * (b[2] - b[0]), b[3] + 0.1 * (b[3] - b[1])) for b in gt_boxes]
        placed = 0
        for attempt in range(60 * args.bg_per_image):
            if placed >= args.bg_per_image:
                break
            side = rng.choice(sides)
            cx, cy = rng.uniform(side / 2, W - side / 2), rng.uniform(side / 2, H - side / 2)
            box = (cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2)
            if any(intersects(box, m) for m in margin):
                continue
            patch = gray[int(box[1]):int(box[3]), int(box[0]):int(box[2])]
            if patch.size == 0 or (patch > 15).mean() < 0.8:  # fuera del campo del ocular
                continue
            save(square_crop(img, cx, cy, side, args.size), BACKGROUND, "bg", placed)
            placed += 1

        # Fondo difícil: detecciones que no corresponden a ningún parásito
        k = 0
        for p in sorted(hard.get(im["id"], []), key=lambda t: -t["score"]):
            if k >= args.hn_per_image:
                break
            x, y, w, h = p["bbox"]
            box = (x, y, x + w, y + h)
            if any(iou(box, g) > args.hn_max_iou for g in gt_boxes):
                continue
            side = max(w, h) * (1 + 2 * args.context)
            save(square_crop(img, x + w / 2, y + h / 2, side, args.size), BACKGROUND, "hard", k)
            k += 1

    # Conjuntos extra (prueba externa, especie no vista): solo recortes de parásitos, solo para evaluar
    for extra, path in extra_sets(args.branch).items():
        ex = load_json(path)
        ex_anns = defaultdict(list)
        for a in ex["annotations"] + ex.get("unseen_annotations", []):
            ex_anns[a["image_id"]].append(a)
        for im in ex["images"]:
            img = Image.open(img_dir / im["file_name"]).convert("RGB")
            meta = {"image_id": im["id"], "file_name": im["file_name"], "fold": extra,
                    **{c: extra for c in role_cols}}
            for a in ex_anns[im["id"]]:
                x, y, w, h = a["bbox"]
                label = classes[a["category_id"] - 1] if a["category_id"] > 0 else UNSEEN_LABEL
                rel = f"{label}/{Path(im['file_name']).stem}_{extra}{a['id']}.jpg"
                side = max(w, h) * (1 + 2 * args.context)
                square_crop(img, x + w / 2, y + h / 2, side, args.size).save(out / rel, quality=95)
                rows.append({"path": rel, "label": label, "label_idx": labels.index(label),
                             "source": extra, **meta})
                n[(label, extra)] += 1

    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print("Recortes generados:")
    for name in labels:
        parts = ", ".join(f"{s}={v}" for (lab, s), v in sorted(n.items()) if lab == name and v)
        print(f"  {name:20s} {parts}")
    print(f"Manifiesto: {out / 'manifest.csv'}")


if __name__ == "__main__":
    main()
