"""Entrena Faster R-CNN (ResNet-50 FPN v2, torchvision) en una partición.

Mismo protocolo que train_yolo.py: el mejor checkpoint se elige con el mAP@0.5
de la validación interna y se guardan predicciones COCO de val / test / neg.

Uso:
    python train_frcnn.py --fold 0
"""
from __future__ import annotations

import argparse
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms import ColorJitter
from torchvision.transforms import functional as TF

from common import (
    RUNS, extra_sets, fold_paths, images_dir, load_json, negatives_path, run_dir_name, save_json,
    seed_everything, tb_writer,
)
from det_metrics import coco_map


class CocoDet(Dataset):
    def __init__(self, coco: dict, img_dir: Path, train: bool):
        self.images = coco["images"]
        self.img_dir, self.train = img_dir, train
        self.anns = {}
        for a in coco["annotations"]:
            self.anns.setdefault(a["image_id"], []).append(a)
        self.jitter = ColorJitter(0.3, 0.3, 0.3, 0.03)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        im = self.images[i]
        img = Image.open(self.img_dir / im["file_name"]).convert("RGB")
        W, H = img.size
        boxes, labels = [], []
        for a in self.anns.get(im["id"], []):
            x, y, w, h = a["bbox"]
            if w > 1 and h > 1:
                boxes.append([x, y, x + w, y + h]); labels.append(a["category_id"])
        boxes = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        if self.train:
            img = self.jitter(img)
            t = TF.to_tensor(img)
            if random.random() < 0.5:
                t = t.flip(-1); boxes[:, [0, 2]] = W - boxes[:, [2, 0]]
            if random.random() < 0.5:
                t = t.flip(-2); boxes[:, [1, 3]] = H - boxes[:, [3, 1]]
        else:
            t = TF.to_tensor(img)
        return t, {"boxes": boxes, "labels": torch.tensor(labels, dtype=torch.int64),
                   "image_id": im["id"]}


def collate(batch):
    return tuple(zip(*batch))


def build_model(num_classes: int, pretrained: bool, min_size: int, max_size: int):
    weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT if pretrained else None
    m = fasterrcnn_resnet50_fpn_v2(weights=weights, weights_backbone=None,
                                   min_size=min_size, max_size=max_size,
                                   box_detections_per_img=300, box_score_thresh=0.001)
    in_f = m.roi_heads.box_predictor.cls_score.in_features
    m.roi_heads.box_predictor = FastRCNNPredictor(in_f, num_classes + 1)  # +1 = fondo
    return m


@torch.no_grad()
def predict_coco(model, coco: dict, img_dir: Path, device, batch: int = 2) -> list:
    model.eval()
    ds = CocoDet(coco, img_dir, train=False)
    dl = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=2, collate_fn=collate)
    preds = []
    for imgs, tgts in dl:
        outs = model([i.to(device) for i in imgs])
        for o, t in zip(outs, tgts):
            for (x0, y0, x1, y1), s, c in zip(o["boxes"].tolist(), o["scores"].tolist(), o["labels"].tolist()):
                preds.append({"image_id": t["image_id"], "category_id": int(c),
                              "bbox": [x0, y0, x1 - x0, y1 - y0], "score": float(s)})
    return preds


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--branch", default="protozoa")
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=36)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--min-size", type=int, default=1333, help="Lado menor tras el redimensionado")
    ap.add_argument("--max-size", type=int, default=1333)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tag", default="")
    ap.add_argument("--cpu-bench", type=int, default=20)
    args = ap.parse_args()

    seed_everything(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    name = f"frcnn_r50v2_{args.min_size}" + (f"_{args.tag}" if args.tag else "")
    out = RUNS / args.branch / name / run_dir_name(args.fold, args.seed)
    out.mkdir(parents=True, exist_ok=True)

    paths = fold_paths(args.branch, args.fold)
    gt = {k: load_json(v) for k, v in paths.items()}
    neg = load_json(negatives_path(args.branch))
    img_dir = images_dir(args.branch)
    n_cls = len(gt["train"]["categories"])

    model = build_model(n_cls, not args.no_pretrained, args.min_size, args.max_size).to(device)
    dl = DataLoader(CocoDet(gt["train"], img_dir, train=True), batch_size=args.batch, shuffle=True,
                    num_workers=args.workers, collate_fn=collate, drop_last=True)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=1e-4)
    total = args.epochs * len(dl)
    warm = min(500, total // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda it: (it + 1) / warm if it < warm else 0.5 * (1 + math.cos(math.pi * (it - warm) / max(total - warm, 1))))
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    best_map, log = -1.0, []
    tb, step = tb_writer(out), 0
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        losses = []
        for imgs, tgts in dl:
            imgs = [i.to(device) for i in imgs]
            tgts = [{"boxes": t["boxes"].to(device), "labels": t["labels"].to(device)} for t in tgts]
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                parts = model(imgs, tgts)
                loss = sum(parts.values())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            scaler.step(opt); scaler.update(); sched.step()
            losses.append(loss.item())
            step += 1
            if step % 20 == 0:
                tb.add_scalar("train/loss", loss.item(), step)
                for k, v in parts.items():
                    tb.add_scalar(f"train/{k}", v.item(), step)
                tb.add_scalar("train/lr", opt.param_groups[0]["lr"], step)
        row = {"epoch": ep, "loss": float(np.mean(losses))}
        tb.add_scalar("epoch/train_loss", row["loss"], ep)
        if ep % args.eval_every == 0 or ep == args.epochs:
            row["val_mAP50"] = coco_map(gt["val"], predict_coco(model, gt["val"], img_dir, device))["mAP50"]
            if row["val_mAP50"] > best_map:
                best_map = row["val_mAP50"]
                torch.save(model.state_dict(), out / "best.pt")
            tb.add_scalar("epoch/val_mAP50", row["val_mAP50"], ep)
        log.append(row)
        print(row, flush=True)
    train_min = (time.time() - t0) / 60
    tb.close()
    save_json(log, out / "train_log.json")

    model.load_state_dict(torch.load(out / "best.pt", map_location=device, weights_only=True))
    t0 = time.time()
    save_json(predict_coco(model, gt["val"], img_dir, device), out / "pred_val.json")
    save_json(predict_coco(model, gt["test"], img_dir, device), out / "pred_test.json")
    gpu_s = (time.time() - t0) / max(len(gt["val"]["images"]) + len(gt["test"]["images"]), 1)
    save_json(predict_coco(model, neg, img_dir, device), out / "pred_neg.json")
    for extra, path in extra_sets(args.branch).items():
        save_json(predict_coco(model, load_json(path), img_dir, device), out / f"pred_extra_{extra}.json")

    cpu_s = None
    if args.cpu_bench:
        cpu_model = model.to("cpu").eval()
        ims = gt["test"]["images"][:args.cpu_bench]
        with torch.no_grad():
            cpu_model([TF.to_tensor(Image.open(img_dir / ims[0]["file_name"]).convert("RGB"))])
            t = time.perf_counter()
            for im in ims:
                cpu_model([TF.to_tensor(Image.open(img_dir / im["file_name"]).convert("RGB"))])
            cpu_s = (time.perf_counter() - t) / max(len(ims), 1)

    save_json({
        "model": name, "arch": "fasterrcnn_resnet50_fpn_v2", "family": "torchvision",
        "fold": args.fold, "seed": args.seed, "imgsz": args.min_size, "epochs": args.epochs,
        "train_minutes": round(train_min, 1), "gpu_s_per_image": gpu_s, "cpu_s_per_image": cpu_s,
        "best_val_mAP50": best_map,
        "params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
        "weights_MB": round((out / "best.pt").stat().st_size / 1e6, 1),
    }, out / "meta.json")
    print(f"Listo: {out}")


if __name__ == "__main__":
    main()
