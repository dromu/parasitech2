"""Prepara ParasitoBank para la rama Protozoos.

- Quita las imágenes con helmintos (se guardan como conjunto de "campos negativos"
  para medir falsos positivos) y las que contienen clases excluidas
  (complejo Entamoeba y coccidias); se excluye la imagen completa para no
  dejar parásitos sin anotar, que el detector aprendería como fondo.
- Agrupa imágenes casi idénticas (dHash) para que no queden repartidas entre
  entrenamiento y prueba.
- Crea K particiones estratificadas por clase y agrupadas, cada una con
  train / val (interna, para elegir el checkpoint) / test (la partición externa).
- Exporta COCO (para la evaluación común) y YOLO (para Ultralytics).

Uso:
    python prepare_protozoa.py --ann /ruta/ParasitoBank.json --images /ruta/imagenes
"""
from __future__ import annotations

import argparse
import csv
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from common import (
    PB_EXCLUDED, PB_HELMINTHS, PB_TO_PROTOZOA, PROTOZOA_CLASSES, branch_dir,
    coco_categories, coco_subset, load_json, save_json,
)

BRANCH = "protozoa"


# --------------------------------------------------------------------------- #
# Agrupación de casi duplicados
# --------------------------------------------------------------------------- #
def dhash(path: Path, size: int = 16) -> np.ndarray:
    img = Image.open(path).convert("L").resize((size + 1, size), Image.BILINEAR)
    a = np.asarray(img, dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()


def group_images(images, img_dir: Path, threshold: int, groups_csv: str | None):
    """Devuelve {image_id: grupo}. Prioridad: CSV de grupos > dHash > sin agrupar."""
    if groups_csv:
        by_name = {}
        with open(groups_csv, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                by_name[row["file_name"]] = row["group"]
        missing = [im["file_name"] for im in images if im["file_name"] not in by_name]
        if missing:
            raise SystemExit(f"{len(missing)} imágenes sin grupo en {groups_csv}, ej.: {missing[:3]}")
        return {im["id"]: by_name[im["file_name"]] for im in images}

    if threshold < 0:
        return {im["id"]: f"img{im['id']}" for im in images}

    hashes = {}
    for im in images:
        p = img_dir / im["file_name"]
        if p.exists():
            hashes[im["id"]] = dhash(p)
    if len(hashes) < len(images):
        print(f"  Aviso: {len(images) - len(hashes)} imágenes no encontradas; no se agrupan.")

    parent = {i: i for i in hashes}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    ids = list(hashes)
    H = np.stack([hashes[i] for i in ids]) if ids else np.zeros((0, 256), bool)
    for a in range(len(ids)):
        d = (H[a + 1:] != H[a]).sum(axis=1)
        for b in np.nonzero(d <= threshold)[0]:
            ra, rb = find(ids[a]), find(ids[a + 1 + b])
            if ra != rb:
                parent[rb] = ra

    groups = {}
    for im in images:
        groups[im["id"]] = f"g{find(im['id'])}" if im["id"] in parent else f"img{im['id']}"
    n_multi = sum(1 for c in Counter(groups.values()).values() if c > 1)
    print(f"  Grupos de casi duplicados (umbral dHash={threshold}): {n_multi} grupos con >1 imagen")
    return groups


# --------------------------------------------------------------------------- #
# Particiones estratificadas y agrupadas
# --------------------------------------------------------------------------- #
def stratified_group_split(group_counts: dict, k: int, seed: int):
    """Asigna cada grupo a una de k particiones equilibrando el número de
    recuadros por clase (algoritmo voraz, grupos con clases raras primero)."""
    rng = np.random.default_rng(seed)
    groups = list(group_counts)
    total = np.sum([group_counts[g] for g in groups], axis=0).astype(float)
    target = np.maximum(total / k, 1e-9)
    rarity = 1.0 / np.maximum(total, 1)

    order = sorted(groups, key=lambda g: (-(group_counts[g] * rarity).max(),
                                          -group_counts[g].sum(), rng.random()))
    fold_counts = np.zeros((k, len(total)))
    fold_sizes = np.zeros(k)
    assign = {}
    for g in order:
        v = group_counts[g]
        cls = v > 0
        score = ((fold_counts[:, cls] + v[cls]) / target[cls]).sum(axis=1)
        best = np.lexsort((rng.random(k), fold_sizes, score))[0]
        assign[g] = int(best)
        fold_counts[best] += v
        fold_sizes[best] += 1
    return assign


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ann", required=True, help="JSON COCO de ParasitoBank")
    ap.add_argument("--images", required=True, help="Carpeta con las imágenes de ParasitoBank")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--inner-val", type=float, default=0.1, help="Fracción de train para validación interna")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dedup-threshold", type=int, default=10,
                    help="Distancia de Hamming dHash (de 256 bits) para agrupar casi duplicados; -1 desactiva")
    ap.add_argument("--groups-csv", default=None,
                    help="CSV opcional file_name,group (p. ej. muestra o lámina de origen)")
    ap.add_argument("--copy", action="store_true", help="Copiar imágenes en vez de crear enlaces simbólicos")
    args = ap.parse_args()

    src_dir = Path(args.images).resolve()
    out = branch_dir(BRANCH)
    coco_dir, yolo_dir = out / "coco", out / "yolo"
    for d in (coco_dir, yolo_dir / "images", yolo_dir / "labels"):
        d.mkdir(parents=True, exist_ok=True)

    pb = load_json(args.ann)
    cat_name = {c["id"]: c["name"] for c in pb["categories"]}
    unknown = set(cat_name.values()) - set(PB_TO_PROTOZOA) - PB_HELMINTHS - PB_EXCLUDED
    if unknown:
        raise SystemExit(f"Categorías no contempladas en la taxonomía: {unknown}")

    img_names = defaultdict(set)
    for a in pb["annotations"]:
        img_names[a["image_id"]].add(cat_name[a["category_id"]])

    helminth_imgs = {i for i, n in img_names.items() if n & PB_HELMINTHS}
    # Campos con helmintos y protozoos (p. ej. tras la revisión de anotaciones):
    # no sirven como "campo sin protozoos" ni para entrenar la rama; se excluyen.
    mixed_imgs = {i for i in helminth_imgs if img_names[i] & set(PB_TO_PROTOZOA)}
    negative_imgs = helminth_imgs - mixed_imgs
    excluded_imgs = {i for i, n in img_names.items() if n & PB_EXCLUDED and i not in helminth_imgs}
    keep = [im for im in pb["images"] if im["id"] not in helminth_imgs | excluded_imgs]
    keep_ids = {im["id"] for im in keep}
    print(f"ParasitoBank: {len(pb['images'])} imágenes")
    print(f"  con helmintos -> conjunto negativo: {len(negative_imgs)}")
    if mixed_imgs:
        print(f"  con helmintos y protozoos -> fuera: {len(mixed_imgs)}")
    print(f"  con clases excluidas {sorted(PB_EXCLUDED)} -> fuera: {len(excluded_imgs)}")
    print(f"  rama Protozoos: {len(keep)} imágenes")

    # COCO unificado de la rama (ids de categoría 1..7)
    anns = []
    for a in pb["annotations"]:
        if a["image_id"] in keep_ids:
            b = dict(a)
            b["category_id"] = PB_TO_PROTOZOA[cat_name[a["category_id"]]] + 1
            b.setdefault("iscrowd", 0)
            b["area"] = float(b["bbox"][2] * b["bbox"][3])
            anns.append(b)
    coco = {
        "info": {**pb.get("info", {}), "description": "ParasitoBank - rama Protozoos (ParasiTech)"},
        "licenses": pb.get("licenses", []),
        "categories": coco_categories(PROTOZOA_CLASSES),
        "images": keep,
        "annotations": anns,
    }
    save_json(coco, coco_dir / "all.json")

    negatives = {
        "info": coco["info"], "licenses": coco["licenses"], "categories": coco["categories"],
        "images": [im for im in pb["images"] if im["id"] in negative_imgs], "annotations": [],
    }
    save_json(negatives, coco_dir / "negatives.json")

    # Grupos y particiones
    groups = group_images(keep, src_dir, args.dedup_threshold, args.groups_csv)
    nc = len(PROTOZOA_CLASSES)
    gcounts = defaultdict(lambda: np.zeros(nc))
    for a in anns:
        gcounts[groups[a["image_id"]]][a["category_id"] - 1] += 1
    for im in keep:
        gcounts[groups[im["id"]]]  # grupos sin anotaciones (no debería haber)
    fold_of_group = stratified_group_split(dict(gcounts), args.folds, args.seed)

    roles = {}  # (fold, image_id) -> train/val/test
    for f in range(args.folds):
        train_groups = {g: v for g, v in gcounts.items() if fold_of_group[g] != f}
        n_bins = max(2, round(1 / args.inner_val))
        inner = stratified_group_split(train_groups, n_bins, args.seed + 1000 + f)
        for im in keep:
            g = groups[im["id"]]
            roles[(f, im["id"])] = "test" if fold_of_group[g] == f else ("val" if inner[g] == 0 else "train")

    # Exportación COCO por partición
    for f in range(args.folds):
        for role in ("train", "val", "test"):
            ids = [im["id"] for im in keep if roles[(f, im["id"])] == role]
            save_json(coco_subset(coco, ids), coco_dir / f"fold{f}_{role}.json")

    # Exportación YOLO: imágenes (enlace) + etiquetas normalizadas
    by_img = defaultdict(list)
    for a in anns:
        by_img[a["image_id"]].append(a)
    for im in keep + negatives["images"]:
        src, dst = src_dir / im["file_name"], yolo_dir / "images" / im["file_name"]
        if src.exists() and not dst.exists():
            if args.copy:
                shutil.copy2(src, dst)
            else:
                dst.symlink_to(src)
        W, H = im["width"], im["height"]
        lines = []
        for a in by_img.get(im["id"], []):
            x, y, w, h = a["bbox"]
            cx, cy = min(max((x + w / 2) / W, 0), 1), min(max((y + h / 2) / H, 0), 1)
            lines.append(f"{a['category_id'] - 1} {cx:.6f} {cy:.6f} {min(w / W, 1):.6f} {min(h / H, 1):.6f}")
        (yolo_dir / "labels" / (Path(im["file_name"]).stem + ".txt")).write_text("\n".join(lines))

    def write_list(path, ims):
        # Ruta dentro de work/ (sin resolver el enlace) para que Ultralytics encuentre labels/
        base = yolo_dir.resolve() / "images"
        path.write_text("\n".join(str(base / im["file_name"]) for im in ims) + "\n")

    write_list(yolo_dir / "negatives.txt", negatives["images"])
    for f in range(args.folds):
        for role in ("train", "val", "test"):
            write_list(yolo_dir / f"fold{f}_{role}.txt",
                       [im for im in keep if roles[(f, im["id"])] == role])
        with open(yolo_dir / f"fold{f}.yaml", "w") as fh:
            yaml.safe_dump({
                "path": str(yolo_dir.resolve()),
                "train": f"fold{f}_train.txt",
                "val": f"fold{f}_val.txt",
                "test": f"fold{f}_test.txt",
                "names": {i: n for i, n in enumerate(PROTOZOA_CLASSES)},
            }, fh, sort_keys=False, allow_unicode=True)

    # Registro de particiones y tabla de conteos (para el artículo)
    with open(out / "splits.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["image_id", "file_name", "group", "fold"] + [f"role_fold{f}" for f in range(args.folds)])
        for im in keep:
            g = groups[im["id"]]
            w.writerow([im["id"], im["file_name"], g, fold_of_group[g]]
                       + [roles[(f, im["id"])] for f in range(args.folds)])

    with open(out / "fold_class_counts.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["fold", "imagenes"] + PROTOZOA_CLASSES + ["total"])
        print("\nRecuadros por partición (conjunto de prueba de cada fold):")
        print("  fold imgs " + " ".join(f"{c[:10]:>10s}" for c in PROTOZOA_CLASSES))
        for f in range(args.folds):
            ids = {im["id"] for im in keep if roles[(f, im["id"])] == "test"}
            cnt = np.zeros(nc, int)
            for a in anns:
                if a["image_id"] in ids:
                    cnt[a["category_id"] - 1] += 1
            w.writerow([f, len(ids)] + cnt.tolist() + [int(cnt.sum())])
            print(f"  {f:4d} {len(ids):4d} " + " ".join(f"{v:10d}" for v in cnt))

    print(f"\nListo. Datos en {out}")


if __name__ == "__main__":
    main()
