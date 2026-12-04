"""Prepara la rama Helmintos: Chula-ParasiteEgg-11 + prueba externa en ParasitoBank.

- Entrenamiento: labels.json de Chula (11 especies). Se separa una validación
  interna estratificada por especie (y agrupando casi duplicados dentro de cada
  especie con dHash), que se usa para elegir el checkpoint y el umbral.
- Prueba: la prueba oficial de Chula (test_labels_200.json).
- Prueba externa (extra_externa): imágenes de ParasitoBank con Ascaris, Taenia o
  Trichuris (especies que también están en Chula), sin Strongyloides.
- Especie no vista (extra_no_vista): imágenes de ParasitoBank con Strongyloides.
- Campos negativos: imágenes de ParasitoBank sin helmintos (campos de protozoos).

Todas las imágenes se reducen UNA vez a --max-side px de lado mayor (con sus
recuadros), para que el entrenamiento no pierda tiempo decodificando fotos de
12 megapíxeles en cada época.

Uso:
    python prepare_helminths.py \\
        --train-ann /ruta/chula/labels.json --train-images /ruta/chula/data \\
        --test-ann /ruta/chula/test_labels_200.json --test-images /ruta/chula/test \\
        --pb-ann /ruta/ParasitoBank.json --pb-images /ruta/ParasitoBank/imagenes
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageOps

from common import (
    CHULA_TO_HELMINTH, HELMINTH_CLASSES, PB_HELMINTH_UNSEEN, PB_HELMINTHS, PB_TO_HELMINTH,
    UNSEEN_LABEL, branch_dir, coco_categories, load_json, save_json,
)
from prepare_protozoa import dhash, stratified_group_split

BRANCH = "helminths"


def _resize_one(job):
    """Reduce una imagen respetando la orientación en que se anotaron los recuadros.

    Devuelve (ancho_final, alto_final, ancho_anotado, alto_anotado)."""
    src, dst, max_side, W, H = job
    with Image.open(src) as im:
        # Si el tamaño guardado no coincide con el del JSON pero sí al girarla,
        # los recuadros se anotaron sobre la imagen ya orientada por EXIF.
        if im.size != (W, H) and im.size == (H, W):
            im = ImageOps.exif_transpose(im)
        aw, ah = im.size
        if not Path(dst).exists():
            im = im.convert("RGB")
            im.thumbnail((max_side, max_side), Image.LANCZOS)
            im.save(dst, quality=95)
            return (*im.size, aw, ah)
    with Image.open(dst) as out:
        return (*out.size, aw, ah)


def resize_all(jobs, workers):
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_resize_one, jobs, chunksize=32))


def convert(coco_src, img_src: Path, prefix: str, cat_map, out_img: Path, max_side: int, workers: int,
            keep_image=lambda names: True, next_ids=None):
    """Reduce las imágenes y reescala los recuadros. cat_map: nombre -> índice (o None = ignorar)."""
    cname = {c["id"]: c["name"] for c in coco_src["categories"]}
    anns = defaultdict(list)
    for a in coco_src["annotations"]:
        anns[a["image_id"]].append(a)
    chosen = [im for im in coco_src["images"] if keep_image({cname[a["category_id"]] for a in anns[im["id"]]})]
    missing = [im["file_name"] for im in chosen if not (img_src / im["file_name"]).exists()]
    if missing:
        raise SystemExit(f"Faltan {len(missing)} imágenes en {img_src}, ej.: {missing[:3]}")

    jobs = [(str(img_src / im["file_name"]), str(out_img / f"{prefix}{Path(im['file_name']).stem}.jpg"),
             max_side, im["width"], im["height"]) for im in chosen]
    sizes = resize_all(jobs, workers)

    images, out_anns = [], []
    for im, (w, h, aw, ah), job in zip(chosen, sizes, jobs):
        dst = job[1]
        iid = next_ids["img"]; next_ids["img"] += 1
        if (aw, ah) != (im["width"], im["height"]):
            print(f"  Aviso: {im['file_name']} mide {aw}x{ah} y el JSON dice {im['width']}x{im['height']}")
        sx, sy = w / aw, h / ah
        images.append({"id": iid, "file_name": Path(dst).name, "width": w, "height": h,
                       "source_file": im["file_name"]})
        for a in anns[im["id"]]:
            idx = cat_map(cname[a["category_id"]])
            if idx is None:
                continue
            x, y, bw, bh = a["bbox"]
            aid = next_ids["ann"]; next_ids["ann"] += 1
            out_anns.append({"id": aid, "image_id": iid, "category_id": idx + 1 if idx >= 0 else 0,
                             "bbox": [x * sx, y * sy, bw * sx, bh * sy], "area": bw * sx * bh * sy,
                             "iscrowd": 0, "label": cname[a["category_id"]]})
    return images, out_anns


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-ann", required=True)
    ap.add_argument("--train-images", required=True)
    ap.add_argument("--test-ann", required=True)
    ap.add_argument("--test-images", required=True)
    ap.add_argument("--pb-ann", required=True, help="JSON de ParasitoBank (prueba externa y campos negativos)")
    ap.add_argument("--pb-images", required=True)
    ap.add_argument("--max-side", type=int, default=1024)
    ap.add_argument("--inner-val", type=float, default=0.1)
    ap.add_argument("--dedup-threshold", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    out = branch_dir(BRANCH)
    coco_dir, yolo_dir = out / "coco", out / "yolo"
    img_out = yolo_dir / "images"
    for d in (coco_dir, img_out, yolo_dir / "labels"):
        d.mkdir(parents=True, exist_ok=True)
    cats = coco_categories(HELMINTH_CLASSES)
    ids = {"img": 1, "ann": 1}

    def chula_map(name):
        if name not in CHULA_TO_HELMINTH:
            raise SystemExit(f"Categoría de Chula no contemplada: {name}")
        return CHULA_TO_HELMINTH[name]

    print("Reduciendo imágenes de Chula (entrenamiento)…")
    tr_imgs, tr_anns = convert(load_json(args.train_ann), Path(args.train_images), "tr_", chula_map,
                               img_out, args.max_side, args.workers, next_ids=ids)
    print("Reduciendo imágenes de Chula (prueba oficial)…")
    te_imgs, te_anns = convert(load_json(args.test_ann), Path(args.test_images), "te_", chula_map,
                               img_out, args.max_side, args.workers, next_ids=ids)

    pb = load_json(args.pb_ann)
    pb_known = lambda n: bool(n & set(PB_TO_HELMINTH)) and not (n & PB_HELMINTH_UNSEEN)
    pb_unseen = lambda n: bool(n & PB_HELMINTH_UNSEEN)
    pb_negative = lambda n: bool(n) and not (n & PB_HELMINTHS)
    print("Reduciendo imágenes de ParasitoBank…")
    ext_imgs, ext_anns = convert(pb, Path(args.pb_images), "pb_", lambda n: PB_TO_HELMINTH.get(n),
                                 img_out, args.max_side, args.workers, keep_image=pb_known, next_ids=ids)
    uns_imgs, uns_anns = convert(pb, Path(args.pb_images), "pb_",
                                 lambda n: -1 if n in PB_HELMINTH_UNSEEN else PB_TO_HELMINTH.get(n),
                                 img_out, args.max_side, args.workers, keep_image=pb_unseen, next_ids=ids)
    neg_imgs, _ = convert(pb, Path(args.pb_images), "pb_", lambda n: None,
                          img_out, args.max_side, args.workers, keep_image=pb_negative, next_ids=ids)

    # Validación interna: estratificada por especie, agrupando casi duplicados dentro de cada especie
    cls_of = {a["image_id"]: a["category_id"] - 1 for a in tr_anns}
    groups = {}
    for c in range(len(HELMINTH_CLASSES)):
        members = [im for im in tr_imgs if cls_of.get(im["id"]) == c]
        if args.dedup_threshold < 0:
            for im in members:
                groups[im["id"]] = f"img{im['id']}"
            continue
        H = np.stack([dhash(img_out / im["file_name"]) for im in members])
        parent = list(range(len(members)))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        for a in range(len(members)):
            for b in np.nonzero((H[a + 1:] != H[a]).sum(axis=1) <= args.dedup_threshold)[0]:
                ra, rb = find(a), find(a + 1 + b)
                if ra != rb:
                    parent[rb] = ra
        for k, im in enumerate(members):
            groups[im["id"]] = f"c{c}_g{find(k)}"
    n_multi = sum(1 for v in Counter(groups.values()).values() if v > 1)
    print(f"Grupos de casi duplicados en entrenamiento: {n_multi}")

    gcounts = defaultdict(lambda: np.zeros(len(HELMINTH_CLASSES)))
    for a in tr_anns:
        gcounts[groups[a["image_id"]]][a["category_id"] - 1] += 1
    bins = stratified_group_split(dict(gcounts), max(2, round(1 / args.inner_val)), args.seed)
    role = {im["id"]: ("val" if bins[groups[im["id"]]] == 0 else "train") for im in tr_imgs}

    def coco(images, anns, desc):
        return {"info": {"description": desc}, "licenses": [], "categories": cats,
                "images": images, "annotations": [a for a in anns if a["category_id"] > 0]}

    train = [im for im in tr_imgs if role[im["id"]] == "train"]
    val = [im for im in tr_imgs if role[im["id"]] == "val"]
    sel = lambda ims: {im["id"] for im in ims}
    save_json(coco(train, [a for a in tr_anns if a["image_id"] in sel(train)], "Chula - entrenamiento"),
              coco_dir / "fold0_train.json")
    save_json(coco(val, [a for a in tr_anns if a["image_id"] in sel(val)], "Chula - validación interna"),
              coco_dir / "fold0_val.json")
    save_json(coco(te_imgs, te_anns, "Chula - prueba oficial"), coco_dir / "fold0_test.json")
    save_json(coco(tr_imgs + te_imgs, tr_anns + te_anns, "Chula - completo"), coco_dir / "all.json")
    save_json(coco(ext_imgs, ext_anns, "ParasitoBank - prueba externa"), coco_dir / "extra_externa.json")
    # Especie no vista: los recuadros de Strongyloides se guardan aparte (category_id 0)
    unseen = coco(uns_imgs, uns_anns, "ParasitoBank - especie no vista (Strongyloides)")
    unseen["unseen_annotations"] = [a for a in uns_anns if a["category_id"] == 0]
    save_json(unseen, coco_dir / "extra_no_vista.json")
    save_json(coco(neg_imgs, [], "ParasitoBank - campos sin helmintos"), coco_dir / "negatives.json")

    # Exportación YOLO
    by_img = defaultdict(list)
    for a in tr_anns + te_anns + ext_anns:
        if a["category_id"] > 0:
            by_img[a["image_id"]].append(a)
    for im in tr_imgs + te_imgs + ext_imgs + uns_imgs + neg_imgs:
        W, H = im["width"], im["height"]
        lines = [f"{a['category_id'] - 1} {(a['bbox'][0] + a['bbox'][2] / 2) / W:.6f} "
                 f"{(a['bbox'][1] + a['bbox'][3] / 2) / H:.6f} {a['bbox'][2] / W:.6f} {a['bbox'][3] / H:.6f}"
                 for a in by_img.get(im["id"], [])]
        (yolo_dir / "labels" / (Path(im["file_name"]).stem + ".txt")).write_text("\n".join(lines))
    base = img_out.resolve()
    for name, ims in (("fold0_train", train), ("fold0_val", val), ("fold0_test", te_imgs),
                      ("negatives", neg_imgs), ("extra_externa", ext_imgs), ("extra_no_vista", uns_imgs)):
        (yolo_dir / f"{name}.txt").write_text("\n".join(str(base / im["file_name"]) for im in ims) + "\n")
    with open(yolo_dir / "fold0.yaml", "w") as fh:
        yaml.safe_dump({"path": str(yolo_dir.resolve()), "train": "fold0_train.txt", "val": "fold0_val.txt",
                        "test": "fold0_test.txt", "names": {i: n for i, n in enumerate(HELMINTH_CLASSES)}},
                       fh, sort_keys=False, allow_unicode=True)

    # Registro de roles (lo usa make_crops.py)
    with open(out / "splits.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["image_id", "file_name", "group", "fold", "role_fold0"])
        for im in tr_imgs:
            w.writerow([im["id"], im["file_name"], groups[im["id"]], 0, role[im["id"]]])
        for im in te_imgs:
            w.writerow([im["id"], im["file_name"], "test", 0, "test"])

    with open(out / "class_counts.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["especie", "entrenamiento", "validacion", "prueba_chula", "externa_parasitobank"])
        cnt = lambda anns, ims: Counter(a["category_id"] - 1 for a in anns if a["image_id"] in sel(ims) and a["category_id"] > 0)
        ct, cv, cte, cex = cnt(tr_anns, train), cnt(tr_anns, val), cnt(te_anns, te_imgs), cnt(ext_anns, ext_imgs)
        print("\nRecuadros por especie:   entren.  valid.  prueba  externa")
        for i, n in enumerate(HELMINTH_CLASSES):
            w.writerow([n, ct[i], cv[i], cte[i], cex[i]])
            print(f"  {n:26s} {ct[i]:7d} {cv[i]:7d} {cte[i]:7d} {cex[i]:8d}")
        w.writerow([UNSEEN_LABEL + " (strongyloides)", 0, 0, 0, len(unseen["unseen_annotations"])])
    print(f"\nImágenes: entrenamiento {len(train)}, validación {len(val)}, prueba {len(te_imgs)}, "
          f"externa {len(ext_imgs)}, especie no vista {len(uns_imgs)}, campos negativos {len(neg_imgs)}")
    print(f"Listo. Datos en {out}")


if __name__ == "__main__":
    main()
