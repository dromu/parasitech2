"""Entrena un detector de Ultralytics (YOLO11 o RT-DETR) en una partición.

Al terminar guarda predicciones en formato COCO sobre:
  - val   (validación interna: se usa para elegir el umbral de confianza)
  - test  (la partición externa del fold: métricas que se reportan)
  - neg   (campos sin parásitos de la rama: falsos positivos)
  - extra (conjuntos coco/extra_*.json de la rama, p. ej. la prueba externa)

Con --seed distinto de 0 la corrida se guarda en fold<k>_seed<s>.

Uso:
    python train_yolo.py --model yolo11s.pt --fold 0
    python train_yolo.py --model rtdetr-l.pt --fold 0 --batch 4
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from common import (
    RUNS, branch_dir, extra_sets, fold_paths, images_dir, load_json, negatives_path, run_dir_name,
    save_json, seed_everything,
)


def patch_rtdetr():
    """Evita 'Inference tensors cannot be saved for backward' en RT-DETR (Ultralytics).

    El decodificador guarda en caché las anclas según el tamaño del mapa de
    características. Si se calcularon durante una pasada de inferencia (validación,
    conteo de FLOPs) y luego llega un lote de entrenamiento del mismo tamaño, se
    reutilizan tensores de inferencia y el backward falla. Aquí se fuerzan a
    recalcular en ese caso.
    """
    import torch
    from ultralytics.nn.modules.head import RTDETRDecoder

    if getattr(RTDETRDecoder, "_parasitech_patched", False):
        return
    original = RTDETRDecoder._get_decoder_input

    def _get_decoder_input(self, feats, shapes, *args, **kwargs):
        vm = getattr(self, "valid_mask", None)
        if torch.is_grad_enabled() and isinstance(vm, torch.Tensor) and vm.is_inference():
            self.shapes = []
        return original(self, feats, shapes, *args, **kwargs)

    RTDETRDecoder._get_decoder_input = _get_decoder_input
    RTDETRDecoder._parasitech_patched = True


def run_name(model: str, imgsz: int, tag: str) -> str:
    base = Path(model).stem.replace(".", "_")
    return f"{base}_{imgsz}" + (f"_{tag}" if tag else "")


def predict_coco(model, coco: dict, img_dir: Path, imgsz: int, device, batch: int = 8) -> list:
    """Predicciones (confianza mínima 0.001) en formato COCO para todas las imágenes."""
    id_of = {im["file_name"]: im["id"] for im in coco["images"]}
    paths = [str(img_dir / im["file_name"]) for im in coco["images"]]
    preds = []
    for i in range(0, len(paths), batch):
        for r in model.predict(paths[i:i + batch], imgsz=imgsz, conf=0.001, iou=0.6,
                               max_det=300, device=device, verbose=False):
            iid = id_of[Path(r.path).name]
            b = r.boxes
            for (x0, y0, x1, y1), s, c in zip(b.xyxy.tolist(), b.conf.tolist(), b.cls.tolist()):
                preds.append({"image_id": iid, "category_id": int(c) + 1,
                              "bbox": [x0, y0, x1 - x0, y1 - y0], "score": float(s)})
    return preds


def cpu_benchmark(weights: Path, is_detr: bool, coco: dict, img_dir: Path, imgsz: int, n: int) -> float:
    """Segundos por imagen en CPU (pregunta C6 del artículo)."""
    from ultralytics import RTDETR, YOLO

    m = (RTDETR if is_detr else YOLO)(str(weights))
    paths = [str(img_dir / im["file_name"]) for im in coco["images"][:n]]
    m.predict(paths[0], imgsz=imgsz, device="cpu", verbose=False)  # calentamiento
    t = time.perf_counter()
    for p in paths:
        m.predict(p, imgsz=imgsz, device="cpu", verbose=False)
    return (time.perf_counter() - t) / max(len(paths), 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--branch", default="protozoa")
    ap.add_argument("--model", required=True, help="yolo11s.pt, yolo11m.pt, rtdetr-l.pt (o .yaml sin preentrenar)")
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--patience", type=int, default=40)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="0")
    ap.add_argument("--cache", default=False, help="ram / disk / False")
    ap.add_argument("--tag", default="", help="Sufijo para distinguir variantes (ablaciones)")
    ap.add_argument("--cpu-bench", type=int, default=20, help="Imágenes para medir tiempo en CPU (0 = no)")
    args = ap.parse_args()

    from ultralytics import RTDETR, YOLO, settings

    settings.update({"tensorboard": True})  # curvas en la carpeta de la corrida
    seed_everything(args.seed)
    name = run_name(args.model, args.imgsz, args.tag)
    out = RUNS / args.branch / name / run_dir_name(args.fold, args.seed)
    out.mkdir(parents=True, exist_ok=True)
    data_yaml = branch_dir(args.branch) / "yolo" / f"fold{args.fold}.yaml"
    is_detr = "rtdetr" in Path(args.model).stem.lower()
    if is_detr:
        patch_rtdetr()

    model = (RTDETR if is_detr else YOLO)(args.model)
    t0 = time.time()
    model.train(
        data=str(data_yaml), imgsz=args.imgsz, epochs=args.epochs, patience=args.patience,
        batch=args.batch, workers=args.workers, device=args.device, seed=args.seed,
        deterministic=True, project=str(out.parent), name=out.name, exist_ok=True,
        cache=args.cache, cos_lr=True, close_mosaic=10,
        # Microscopía: el campo no tiene "arriba" ni "abajo". Sin rotación libre:
        # agranda los recuadros de objetos redondos y empeora la localización.
        fliplr=0.5, flipud=0.5, degrees=0.0,
        hsv_h=0.015, hsv_s=0.5, hsv_v=0.3, scale=0.3,
        plots=True, verbose=True,
    )
    train_min = (time.time() - t0) / 60

    best = out / "weights" / "best.pt"
    model = (RTDETR if is_detr else YOLO)(str(best))
    img_dir = images_dir(args.branch)
    paths = fold_paths(args.branch, args.fold)
    gt = {k: load_json(v) for k, v in paths.items()}
    neg = load_json(negatives_path(args.branch))

    t0 = time.time()
    save_json(predict_coco(model, gt["val"], img_dir, args.imgsz, args.device), out / "pred_val.json")
    save_json(predict_coco(model, gt["test"], img_dir, args.imgsz, args.device), out / "pred_test.json")
    gpu_s = (time.time() - t0) / max(len(gt["val"]["images"]) + len(gt["test"]["images"]), 1)
    save_json(predict_coco(model, neg, img_dir, args.imgsz, args.device), out / "pred_neg.json")
    for extra, path in extra_sets(args.branch).items():
        save_json(predict_coco(model, load_json(path), img_dir, args.imgsz, args.device),
                  out / f"pred_extra_{extra}.json")

    cpu_s = cpu_benchmark(best, is_detr, gt["test"], img_dir, args.imgsz, args.cpu_bench) if args.cpu_bench else None
    save_json({
        "model": name, "arch": Path(args.model).stem, "family": "ultralytics",
        "fold": args.fold, "seed": args.seed, "imgsz": args.imgsz, "epochs": args.epochs,
        "train_minutes": round(train_min, 1), "gpu_s_per_image": gpu_s, "cpu_s_per_image": cpu_s,
        "params_M": round(sum(p.numel() for p in model.model.parameters()) / 1e6, 2),
        "weights_MB": round(best.stat().st_size / 1e6, 1),
    }, out / "meta.json")
    print(f"Listo: {out}")


if __name__ == "__main__":
    main()
