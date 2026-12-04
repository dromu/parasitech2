"""Métricas de detección comunes a todos los modelos (formato COCO).

Todas las arquitecturas guardan sus predicciones en el mismo formato
(lista COCO de {image_id, category_id, bbox[x,y,w,h], score}) y se evalúan
aquí, para que la comparación sea justa.
"""
from __future__ import annotations

import contextlib
import copy
import io

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def _coco_from_dict(d) -> COCO:
    c = COCO()
    d = copy.deepcopy(d)
    for i, a in enumerate(d["annotations"], start=1):
        a.setdefault("id", i)
        a.setdefault("iscrowd", 0)
        a.setdefault("area", a["bbox"][2] * a["bbox"][3])
    c.dataset = d
    with contextlib.redirect_stdout(io.StringIO()):
        c.createIndex()
    return c


def class_agnostic(gt: dict, preds: list):
    """Misma evaluación pero sin importar la especie ("¿encontró el parásito?")."""
    gt2 = copy.deepcopy(gt)
    gt2["categories"] = [{"id": 1, "name": "parasito"}]
    for a in gt2["annotations"]:
        a["category_id"] = 1
    return gt2, [{**p, "category_id": 1} for p in preds]


def coco_map(gt: dict, preds: list) -> dict:
    """mAP@0.5:0.95, mAP@0.5 y AP@0.5 por clase."""
    cats = [c["id"] for c in gt["categories"]]
    out = {"mAP50_95": 0.0, "mAP50": 0.0, "AP50_per_class": {c: 0.0 for c in cats}}
    if not preds or not gt["annotations"]:
        return out
    cgt = _coco_from_dict(gt)
    with contextlib.redirect_stdout(io.StringIO()):
        cdt = cgt.loadRes(copy.deepcopy(preds))
        ev = COCOeval(cgt, cdt, "bbox")
        # maxDets por defecto [1, 10, 100]: summarize() calcula mAP@0.5:0.95 con 100
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    fix = lambda v: float("nan") if v < 0 else float(v)  # COCO usa -1 cuando no hay datos
    out["mAP50_95"], out["mAP50"] = fix(ev.stats[0]), fix(ev.stats[1])
    prec = ev.eval["precision"]  # [T, R, K, A, M]
    for k, cid in enumerate(ev.params.catIds):
        p = prec[0, :, k, 0, -1]
        p = p[p > -1]
        out["AP50_per_class"][cid] = float(p.mean()) if p.size else float("nan")
    return out


def _iou(box, boxes):
    x0 = np.maximum(box[0], boxes[:, 0]); y0 = np.maximum(box[1], boxes[:, 1])
    x1 = np.minimum(box[2], boxes[:, 2]); y1 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    a = (box[2] - box[0]) * (box[3] - box[1])
    b = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(a + b - inter, 1e-9)


def match_counts(gt: dict, preds: list, thr: float, iou_thr: float = 0.5):
    """TP/FP/FN por clase a un umbral de confianza (emparejamiento voraz)."""
    cats = [c["id"] for c in gt["categories"]]
    tp = {c: 0 for c in cats}; fp = {c: 0 for c in cats}; fn = {c: 0 for c in cats}
    gts, dts = {}, {}
    for a in gt["annotations"]:
        x, y, w, h = a["bbox"]
        gts.setdefault((a["image_id"], a["category_id"]), []).append([x, y, x + w, y + h])
    for p in preds:
        if p["score"] >= thr:
            x, y, w, h = p["bbox"]
            dts.setdefault((p["image_id"], p["category_id"]), []).append((p["score"], [x, y, x + w, y + h]))
    for key in set(gts) | set(dts):
        c = key[1]
        if c not in tp:
            continue
        g = np.array(gts.get(key, []), dtype=float).reshape(-1, 4)
        used = np.zeros(len(g), bool)
        for _, box in sorted(dts.get(key, []), key=lambda t: -t[0]):
            if len(g):
                ious = _iou(np.array(box), g)
                ious[used] = -1
                j = int(np.argmax(ious))
                if ious[j] >= iou_thr:
                    used[j] = True
                    tp[c] += 1
                    continue
            fp[c] += 1
        fn[c] += int((~used).sum())
    return tp, fp, fn


def prf(tp, fp, fn):
    TP, FP, FN = sum(tp.values()), sum(fp.values()), sum(fn.values())
    p = TP / (TP + FP) if TP + FP else 0.0
    r = TP / (TP + FN) if TP + FN else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f1


def best_threshold(gt: dict, preds: list, grid=None) -> float:
    """Umbral de confianza que maximiza F1 (se elige en la validación interna)."""
    grid = grid if grid is not None else np.round(np.arange(0.05, 0.96, 0.05), 2)
    scores = [(prf(*match_counts(gt, preds, t))[2], t) for t in grid]
    return float(max(scores)[1])


def image_level(gt: dict, preds: list, thr: float) -> dict:
    """Sensibilidad por imagen: imagen con parásito en la que hay ≥1 detección."""
    pos = {a["image_id"] for a in gt["annotations"]}
    hit = {p["image_id"] for p in preds if p["score"] >= thr}
    return {"img_sensitivity": len(pos & hit) / len(pos) if pos else float("nan")}


def negatives_metrics(neg: dict, preds: list, thr: float) -> dict:
    """Sobre campos sin protozoos: especificidad por imagen y falsos positivos por imagen."""
    ids = [im["id"] for im in neg["images"]]
    if not ids:
        return {"neg_specificity": float("nan"), "neg_fp_per_image": float("nan")}
    n_fp = {i: 0 for i in ids}
    for p in preds:
        if p["score"] >= thr and p["image_id"] in n_fp:
            n_fp[p["image_id"]] += 1
    return {
        "neg_specificity": sum(1 for v in n_fp.values() if v == 0) / len(ids),
        "neg_fp_per_image": float(np.mean(list(n_fp.values()))),
    }


def evaluate_run(gt_val, preds_val, gt_test, preds_test, neg=None, preds_neg=None) -> dict:
    """Todas las métricas de una corrida (un modelo en una partición)."""
    thr = best_threshold(gt_val, preds_val) if preds_val else 0.25
    m = coco_map(gt_test, preds_test)
    ag = coco_map(*class_agnostic(gt_test, preds_test))
    p, r, f1 = prf(*match_counts(gt_test, preds_test, thr))
    res = {
        "conf_threshold": thr,
        "mAP50_95": m["mAP50_95"], "mAP50": m["mAP50"],
        "agnostic_mAP50": ag["mAP50"],
        "precision": p, "recall": r, "F1": f1,
        **image_level(gt_test, preds_test, thr),
        "AP50_per_class": m["AP50_per_class"],
    }
    if neg is not None and preds_neg is not None:
        res.update(negatives_metrics(neg, preds_neg, thr))
    return res


def recall_per_class(gt: dict, preds: list, thr: float, iou_thr: float = 0.5) -> dict:
    """Sensibilidad por clase (solo clases con recuadros en gt)."""
    tp, _, fn = match_counts(gt, preds, thr, iou_thr)
    return {c: tp[c] / (tp[c] + fn[c]) for c in tp if tp[c] + fn[c] > 0}


def unseen_metrics(gt: dict, preds: list, thr: float, iou_thr: float = 0.3) -> dict:
    """Qué hace el modelo con una especie que no vio en el entrenamiento.

    gt["unseen_annotations"]: recuadros de la especie no vista. Una larva cuenta
    como 'confundida' si alguna detección (de cualquier especie) con confianza
    >= thr la cubre con IoU >= iou_thr; si no, 'sin detección' (lo deseable).
    """
    boxes = [(a["image_id"], a["bbox"]) for a in gt.get("unseen_annotations", [])]
    if not boxes:
        return {}
    by_img = {}
    for p in preds:
        if p["score"] >= thr:
            by_img.setdefault(p["image_id"], []).append(p)
    confused, scores, classes = 0, [], {}
    for iid, (x, y, w, h) in boxes:
        cand = by_img.get(iid, [])
        if not cand:
            continue
        b = np.array([[p["bbox"][0], p["bbox"][1], p["bbox"][0] + p["bbox"][2], p["bbox"][1] + p["bbox"][3]]
                      for p in cand])
        ious = _iou(np.array([x, y, x + w, y + h]), b)
        j = int(np.argmax(ious))
        if ious[j] >= iou_thr:
            confused += 1
            scores.append(cand[j]["score"])
            classes[cand[j]["category_id"]] = classes.get(cand[j]["category_id"], 0) + 1
    n = len(boxes)
    return {"unseen_n": n, "unseen_no_detection": (n - confused) / n, "unseen_confused": confused / n,
            "unseen_mean_conf": float(np.mean(scores)) if scores else float("nan"),
            "unseen_confused_as": classes}
