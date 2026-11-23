"""Evalúa todas las corridas de detección y genera las tablas del artículo.

Recorre runs/<rama>/<modelo>/fold*/ y produce en results/<rama>/:
  - detection_per_fold.csv   una fila por modelo y partición
  - detection_summary.csv    media ± desviación entre particiones
  - detection_summary.md     la misma tabla en Markdown
  - detection_ap50_per_class.csv

Uso:
    python evaluate_detection.py --branch protozoa
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from common import RESULTS, RUNS, fold_paths, load_json, negatives_path
from det_metrics import evaluate_run

MAIN_COLS = ["mAP50", "mAP50_95", "agnostic_mAP50", "precision", "recall", "F1",
             "img_sensitivity", "neg_specificity", "neg_fp_per_image",
             "gpu_s_per_image", "cpu_s_per_image", "params_M", "train_minutes"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--branch", default="protozoa")
    args = ap.parse_args()

    runs_dir = RUNS / args.branch
    out_dir = RESULTS / args.branch
    out_dir.mkdir(parents=True, exist_ok=True)
    neg = load_json(negatives_path(args.branch))

    rows, per_class = [], []
    for fold_dir in sorted(runs_dir.glob("*/fold*")):
        if not (fold_dir / "pred_test.json").exists():
            continue
        model, fold = fold_dir.parent.name, int(fold_dir.name.replace("fold", ""))
        gt = {k: load_json(v) for k, v in fold_paths(args.branch, fold).items()}
        cat_names = {c["id"]: c["name"] for c in gt["test"]["categories"]}
        pneg = load_json(fold_dir / "pred_neg.json") if (fold_dir / "pred_neg.json").exists() else None
        r = evaluate_run(gt["val"], load_json(fold_dir / "pred_val.json"),
                         gt["test"], load_json(fold_dir / "pred_test.json"), neg, pneg)
        meta = load_json(fold_dir / "meta.json") if (fold_dir / "meta.json").exists() else {}
        for cid, ap50 in r.pop("AP50_per_class").items():
            per_class.append({"model": model, "fold": fold, "clase": cat_names[cid], "AP50": ap50})
        rows.append({"model": model, "fold": fold, **r,
                     **{k: meta.get(k) for k in ("gpu_s_per_image", "cpu_s_per_image", "params_M", "train_minutes")}})
        print(f"{model:28s} fold{fold}  mAP50={r['mAP50']:.3f}  F1={r['F1']:.3f}  recall={r['recall']:.3f}")

    if not rows:
        raise SystemExit(f"No hay corridas con predicciones en {runs_dir}")

    df = pd.DataFrame(rows).sort_values(["model", "fold"])
    df.to_csv(out_dir / "detection_per_fold.csv", index=False)

    cols = [c for c in MAIN_COLS if c in df]
    num = df[["model"]].copy()
    for c in cols:
        num[c] = pd.to_numeric(df[c], errors="coerce")
    g = num.groupby("model")[cols]
    summary = g.mean().add_suffix("_mean").join(g.std().add_suffix("_std")).join(g.size().rename("n_folds"))
    summary = summary.sort_values("mAP50_mean", ascending=False)
    summary.to_csv(out_dir / "detection_summary.csv")

    def fmt(m, s, pct=True):
        if m is None or pd.isna(m):
            return "—"
        v = f"{m * 100:.1f}" if pct else f"{m:.3f}"
        if s is None or pd.isna(s):
            return v
        return v + (f" ± {s * 100:.1f}" if pct else f" ± {s:.3f}")

    lines = ["| Modelo | Folds | mAP@0.5 | mAP@0.5:0.95 | mAP@0.5 sin especie | "
             "Precisión | Sensibilidad | F1 | Especificidad (neg.) | FP/imagen (neg.) | s/img CPU |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for model, s in summary.iterrows():
        lines.append(
            f"| {model} | {int(s['n_folds'])} | {fmt(s['mAP50_mean'], s['mAP50_std'])} | "
            f"{fmt(s['mAP50_95_mean'], s['mAP50_95_std'])} | "
            f"{fmt(s['agnostic_mAP50_mean'], s['agnostic_mAP50_std'])} | "
            f"{fmt(s['precision_mean'], s['precision_std'])} | {fmt(s['recall_mean'], s['recall_std'])} | "
            f"{fmt(s['F1_mean'], s['F1_std'])} | {fmt(s.get('neg_specificity_mean'), s.get('neg_specificity_std'))} | "
            f"{fmt(s.get('neg_fp_per_image_mean'), s.get('neg_fp_per_image_std'), pct=False)} | "
            f"{fmt(s.get('cpu_s_per_image_mean'), s.get('cpu_s_per_image_std'), pct=False)} |")
    (out_dir / "detection_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    pc = pd.DataFrame(per_class)
    pc = pc.groupby(["model", "clase"])["AP50"].agg(["mean", "std"]).reset_index()
    pc.pivot(index="clase", columns="model", values="mean").to_csv(out_dir / "detection_ap50_per_class.csv")

    print("\n" + "\n".join(lines))
    print(f"\nTablas en {out_dir}")


if __name__ == "__main__":
    main()
