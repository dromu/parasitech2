"""Entrena un clasificador de timm sobre los recortes de una partición.

- Clases: 7 protozoos + "fondo" (sin fondo con --no-background, ablación A1).
- 50 épocas completas, sin parada temprana; se guarda la mejor época según el
  F1 macro de la validación interna.
- Calibración: temperature scaling ajustado en la validación interna (A5).
- Guarda predicciones del test y métricas en runs/<rama>_cls/<modelo>/fold<k>/.

Uso:
    python train_classifier.py --model convnext_tiny.fb_in22k_ft_in1k --fold 0
    python train_classifier.py --model convnext_tiny.fb_in22k_ft_in1k --fold 0 --hard-negatives --tag hn
"""
from __future__ import annotations

import argparse
import math
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms as T

from common import (
    BACKGROUND, RUNS, UNSEEN_LABEL, branch_classes, branch_dir, run_dir_name, save_json, seed_everything,
    tb_writer,
)


class CropDS(Dataset):
    def __init__(self, df, root, tf):
        self.paths = df["path"].tolist()
        self.y = df["y"].tolist()
        self.root, self.tf = root, tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(Image.open(self.root / self.paths[i]).convert("RGB")), self.y[i]


class Rot90:
    def __call__(self, img):
        return img.rotate(90 * np.random.randint(4))


def ece_score(probs, y, bins=15):
    conf, pred = probs.max(1), probs.argmax(1)
    acc = (pred == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)


def fit_temperature(logits, y):
    t = torch.zeros(1, requires_grad=True)
    lg, yy = torch.tensor(logits), torch.tensor(y)
    opt = torch.optim.LBFGS([t], lr=0.05, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(lg / t.exp(), yy)
        loss.backward()
        return loss

    opt.step(closure)
    return float(min(max(t.exp().item(), 0.25), 10.0))


@torch.no_grad()
def infer(model, dl, device):
    model.eval()
    out, ys = [], []
    for x, y in dl:
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            out.append(model(x.to(device)).float().cpu())
        ys.append(y)
    return torch.cat(out).numpy(), torch.cat(ys).numpy()


THRESHOLDS = (0.5, 0.95)  # 0.95 = umbral por defecto de la app


def metrics(probs, y, names, bg_idx, source):
    """Métricas sobre el MISMO test para todas las variantes (gt + fondo aleatorio + fondo difícil).

    y = -1 marca recortes de fondo cuando el modelo no tiene clase fondo (ablación A1).
    """
    pred = probs.argmax(1)
    known = y >= 0
    is_bg = (y == -1) | ((y == bg_idx) if bg_idx is not None else False)
    is_par = ~is_bg
    labels = list(range(len(names)))
    par_labels = [i for i in labels if i != bg_idx]

    p, r, f, s = precision_recall_fscore_support(y[known], pred[known], labels=labels, zero_division=0)
    cm_names = names if bg_idx is not None else names + ["fondo (sin clase)"]
    y_cm = np.where(known, y, len(names))
    res = {
        "accuracy": float((pred[known] == y[known]).mean()) if known.any() else float("nan"),
        "macro_F1": float(f1_score(y[known], pred[known], labels=labels, average="macro", zero_division=0)),
        "accuracy_parasites": float((pred[is_par] == y[is_par]).mean()) if is_par.any() else float("nan"),
        "macro_F1_parasites": float(f1_score(y[is_par], pred[is_par], labels=par_labels, average="macro",
                                             zero_division=0)),
        "per_class": {names[i]: {"precision": float(p[i]), "recall": float(r[i]), "F1": float(f[i]),
                                 "support": int(s[i])} for i in labels},
        "confusion_classes": cm_names,
        "confusion_matrix": confusion_matrix(y_cm, pred, labels=list(range(len(cm_names)))).tolist(),
        "ECE": ece_score(probs[known], y[known]) if known.any() else float("nan"),
    }
    if bg_idx is not None:
        res["parasite_sensitivity"] = float((pred[is_par] != bg_idx).mean()) if is_par.any() else float("nan")
        res["background_specificity"] = float((pred[is_bg] == bg_idx).mean()) if is_bg.any() else float("nan")

    # Decisión como en la app: se reporta un parásito si la clase ganadora no es fondo
    # y su confianza >= umbral. Así se comparan modelos con y sin clase fondo.
    conf = probs.max(1)
    for t in THRESHOLDS:
        reported = (pred != bg_idx if bg_idx is not None else np.ones_like(pred, bool)) & (conf >= t)
        k = f"{int(t * 100)}"
        res[f"sens_{k}"] = float(reported[is_par].mean()) if is_par.any() else float("nan")
        res[f"sens_correct_{k}"] = float((reported & (pred == y))[is_par].mean()) if is_par.any() else float("nan")
        for src in ("bg", "hard"):
            m = is_bg & (source == src)
            res[f"spec_{src}_{k}"] = float((~reported[m]).mean()) if m.any() else float("nan")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--branch", default="protozoa")
    ap.add_argument("--model", required=True, help="Nombre de timm, p. ej. resnet50.a1_in1k")
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--img-size", type=int, default=None, help="Por defecto, el del modelo preentrenado")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=0,
                    help="Épocas sin mejorar el F1 macro de validación antes de detenerse (0 = sin parada temprana)")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--no-background", action="store_true", help="Ablación A1: sin clase fondo")
    ap.add_argument("--hard-negatives", action="store_true", help="Incluir recortes de fondo difícil")
    ap.add_argument("--no-balance", action="store_true", help="Sin muestreo balanceado por clase")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tag", default="")
    ap.add_argument("--cpu-bench", type=int, default=50)
    args = ap.parse_args()

    import timm

    seed_everything(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    crops = branch_dir(args.branch) / "crops"
    df = pd.read_csv(crops / "manifest.csv")
    names = branch_classes(args.branch) + ([] if args.no_background else [BACKGROUND])
    df = df.assign(y=df["label"].map({n: i for i, n in enumerate(names)}).fillna(-1).astype(int))
    bg_idx = None if args.no_background else names.index(BACKGROUND)
    role = df[f"role_fold{args.fold}"]
    fit = df
    if not args.hard_negatives:
        fit = fit[fit["source"] != "hard"]
    if args.no_background:
        fit = fit[fit["y"] >= 0]
    parts = {"train": fit[role[fit.index] == "train"], "val": fit[role[fit.index] == "val"],
             "test": df[role == "test"]}  # mismo test para todas las variantes

    model = timm.create_model(args.model, pretrained=not args.no_pretrained, num_classes=len(names))
    cfg = timm.data.resolve_data_config({}, model=model)
    size = args.img_size or cfg["input_size"][-1]
    norm = T.Normalize(cfg["mean"], cfg["std"])
    tf_train = T.Compose([
        T.RandomResizedCrop(size, scale=(0.75, 1.0), ratio=(0.9, 1.1)),
        Rot90(), T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
        T.ColorJitter(0.25, 0.25, 0.2, 0.03), T.RandomApply([T.GaussianBlur(5, (0.1, 1.5))], p=0.2),
        T.ToTensor(), norm,
    ])
    tf_eval = T.Compose([T.Resize(size), T.CenterCrop(size), T.ToTensor(), norm])

    name = args.model.split(".")[0] + ("_nobg" if args.no_background else "") + (f"_{args.tag}" if args.tag else "")
    out = RUNS / f"{args.branch}_cls" / name / run_dir_name(args.fold, args.seed)
    out.mkdir(parents=True, exist_ok=True)

    train_ds = CropDS(parts["train"], crops, tf_train)
    if args.no_balance:
        sampler = None
    else:
        counts = parts["train"]["y"].value_counts()
        w = parts["train"]["y"].map(lambda c: 1.0 / counts[c]).values
        sampler = WeightedRandomSampler(torch.tensor(w, dtype=torch.double), len(w), replacement=True)
    dl_train = DataLoader(train_ds, batch_size=args.batch, sampler=sampler, shuffle=sampler is None,
                          num_workers=args.workers, drop_last=True, pin_memory=True)
    dl = {r: DataLoader(CropDS(parts[r], crops, tf_eval), batch_size=args.batch * 2,
                        num_workers=args.workers) for r in ("val", "test")}

    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    total, warm = args.epochs * len(dl_train), 2 * len(dl_train)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda it: (it + 1) / warm if it < warm else 0.5 * (1 + math.cos(math.pi * (it - warm) / max(total - warm, 1))))
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    crit = torch.nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    best, best_ep, log, t0 = -1.0, 0, [], time.time()
    tb, step = tb_writer(out), 0
    for ep in range(1, args.epochs + 1):
        model.train()
        losses = []
        for x, y in dl_train:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            losses.append(loss.item())
            step += 1
            if step % 20 == 0:
                tb.add_scalar("train/loss", loss.item(), step)
                tb.add_scalar("train/lr", opt.param_groups[0]["lr"], step)
        lv, yv = infer(model, dl["val"], device)
        f1 = f1_score(yv, lv.argmax(1), labels=list(range(len(names))), average="macro", zero_division=0)
        log.append({"epoch": ep, "loss": float(np.mean(losses)), "val_macro_F1": float(f1)})
        print(log[-1], flush=True)
        tb.add_scalar("epoch/train_loss", log[-1]["loss"], ep)
        tb.add_scalar("epoch/val_macro_F1", f1, ep)
        tb.add_scalar("epoch/val_accuracy", float((lv.argmax(1) == yv).mean()), ep)
        if f1 > best:
            best, best_ep = f1, ep
            torch.save(model.state_dict(), out / "best.pt")
        elif args.patience and ep - best_ep >= args.patience:
            print(f"Parada temprana en la época {ep}: sin mejora desde la época {best_ep}.")
            break
    train_min = (time.time() - t0) / 60
    tb.close()
    save_json(log, out / "train_log.json")

    model.load_state_dict(torch.load(out / "best.pt", map_location=device, weights_only=True))
    lv, yv = infer(model, dl["val"], device)
    temp = fit_temperature(lv, yv)
    lt, yt = infer(model, dl["test"], device)
    p_raw = torch.softmax(torch.tensor(lt), 1).numpy()
    p_cal = torch.softmax(torch.tensor(lt) / temp, 1).numpy()

    src = parts["test"]["source"].to_numpy()
    res = metrics(p_cal, yt, names, bg_idx, src)          # decisiones con probabilidades calibradas
    res["ECE"] = metrics(p_raw, yt, names, bg_idx, src)["ECE"]
    res["ECE_calibrated"] = ece_score(p_cal[yt >= 0], yt[yt >= 0]) if (yt >= 0).any() else float("nan")
    res["temperature"] = temp

    pred = parts["test"][["path", "label", "source", "image_id"]].copy()
    pred["pred"] = [names[i] for i in p_cal.argmax(1)]
    for i, n in enumerate(names):
        pred[f"p_{n}"] = p_cal[:, i]
    pred.to_csv(out / "pred_test.csv", index=False)

    # Conjuntos extra (rama Helmintos): prueba externa y especie no vista
    for extra in ("externa", "no_vista"):
        part = df[role == extra]
        if extra == "no_vista":  # solo la especie no vista, no los huevos conocidos de esas imágenes
            part = part[part["label"] == UNSEEN_LABEL]
        if part.empty:
            continue
        le, ye = infer(model, DataLoader(CropDS(part, crops, tf_eval), batch_size=args.batch * 2,
                                         num_workers=args.workers), device)
        pe = torch.softmax(torch.tensor(le) / temp, 1).numpy()
        pred_e, conf_e = pe.argmax(1), pe.max(1)
        is_par = pred_e != bg_idx if bg_idx is not None else np.ones_like(pred_e, bool)
        if extra == "externa":
            known = ye >= 0
            res["ext_accuracy"] = float((pred_e[known] == ye[known]).mean()) if known.any() else float("nan")
            res["ext_sens_95"] = float((is_par & (conf_e >= 0.95))[known].mean()) if known.any() else float("nan")
            res["ext_per_class_recall"] = {
                names[c]: float((pred_e[ye == c] == c).mean()) for c in sorted(set(ye[known].tolist()))}
        else:
            res["unseen_n"] = int(len(pe))
            res["unseen_pred_background"] = float((~is_par).mean())
            res["unseen_accepted_95"] = float((is_par & (conf_e >= 0.95)).mean())
            res["unseen_mean_conf"] = float(conf_e.mean())
        out_e = part[["path", "label", "image_id"]].copy()
        out_e["pred"] = [names[i] for i in pred_e]
        out_e["conf"] = conf_e
        out_e.to_csv(out / f"pred_{extra}.csv", index=False)

    cpu_s = None
    if args.cpu_bench:
        m_cpu = model.to("cpu").eval()
        xs = [tf_eval(Image.open(crops / p).convert("RGB")).unsqueeze(0) for p in parts["test"]["path"][:args.cpu_bench]]
        with torch.no_grad():
            m_cpu(xs[0])
            t = time.perf_counter()
            for x in xs:
                m_cpu(x)
            cpu_s = (time.perf_counter() - t) / max(len(xs), 1)

    save_json({
        **res, "model": name, "arch": args.model, "fold": args.fold, "seed": args.seed, "img_size": size,
        "classes": names, "n_train": len(parts["train"]), "n_val": len(parts["val"]), "n_test": len(parts["test"]),
        "best_val_macro_F1": best, "best_epoch": best_ep, "epochs_trained": len(log), "train_minutes": round(train_min, 1), "cpu_s_per_crop": cpu_s,
        "params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
    }, out / "metrics.json")
    print(f"Test: acc parásitos={res['accuracy_parasites']:.3f}  F1 macro parásitos={res['macro_F1_parasites']:.3f}  "
          f"sens@95={res['sens_95']:.3f}  espec. fondo@95={res['spec_bg_95']:.3f}  "
          f"ECE={res['ECE']:.3f}->{res['ECE_calibrated']:.3f}")
    print(f"Listo: {out}")


if __name__ == "__main__":
    main()
