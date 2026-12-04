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

from common import RESULTS, RUNS, branch_dir, fold_paths, load_json, negatives_path, parse_run_dir
from det_metrics import best_threshold, coco_map, evaluate_run, prf, match_counts, recall_per_class, unseen_metrics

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

    extra_dir = branch_dir(args.branch) / "coco"
    rows, per_class, ext_rows = [], [], []
    for fold_dir in sorted(runs_dir.glob("*/fold*")):
        if not (fold_dir / "pred_test.json").exists():
            continue
        model = fold_dir.parent.name
        fold, seed = parse_run_dir(fold_dir.name)
        gt = {k: load_json(v) for k, v in fold_paths(args.branch, fold).items()}
        cat_names = {c["id"]: c["name"] for c in gt["test"]["categories"]}
        pneg = load_json(fold_dir / "pred_neg.json") if (fold_dir / "pred_neg.json").exists() else None
        r = evaluate_run(gt["val"], load_json(fold_dir / "pred_val.json"),
                         gt["test"], load_json(fold_dir / "pred_test.json"), neg, pneg)
        meta = load_json(fold_dir / "meta.json") if (fold_dir / "meta.json").exists() else {}
        for cid, ap50 in r.pop("AP50_per_class").items():
            per_class.append({"model": model, "fold": fold, "clase": cat_names[cid], "AP50": ap50})
        # Prueba externa y especie no vista (rama Helmintos)
        ext = {}
        thr = r["conf_threshold"]
        if (fold_dir / "pred_extra_externa.json").exists() and (extra_dir / "extra_externa.json").exists():
            g_ext, p_ext = load_json(extra_dir / "extra_externa.json"), load_json(fold_dir / "pred_extra_externa.json")
            m = coco_map(g_ext, p_ext)
            p, rc, f1 = prf(*match_counts(g_ext, p_ext, thr))
            ext = {"model": model, "fold": fold, "seed": seed, "ext_mAP50": m["mAP50"],
                   "ext_precision": p, "ext_recall": rc, "ext_F1": f1}
            present = {a["category_id"] for a in g_ext["annotations"]}
            for cid, v in m["AP50_per_class"].items():
                if cid in present:
                    ext[f"ext_AP50_{cat_names[cid]}"] = v
            for cid, v in recall_per_class(g_ext, p_ext, thr).items():
                ext[f"ext_recall_{cat_names[cid]}"] = v
        if (fold_dir / "pred_extra_no_vista.json").exists() and (extra_dir / "extra_no_vista.json").exists():
            u = unseen_metrics(load_json(extra_dir / "extra_no_vista.json"),
                               load_json(fold_dir / "pred_extra_no_vista.json"), thr)
            confused_as = u.pop("unseen_confused_as", {})
            ext.update({"model": model, "fold": fold, "seed": seed, **u,
                        "unseen_top_class": cat_names.get(max(confused_as, key=confused_as.get), "—") if confused_as else "—"})
        if ext:
            ext_rows.append(ext)
        rows.append({"model": model, "fold": fold, "seed": seed, **r,
                     **{k: meta.get(k) for k in ("gpu_s_per_image", "cpu_s_per_image", "params_M", "train_minutes")}})
        print(f"{model:28s} {fold_dir.name:12s} mAP50={r['mAP50']:.3f}  F1={r['F1']:.3f}  recall={r['recall']:.3f}"
              + (f"  externa mAP50={ext['ext_mAP50']:.3f}" if "ext_mAP50" in ext else ""))

    if not rows:
        raise SystemExit(f"No hay corridas con predicciones en {runs_dir}")

    df = pd.DataFrame(rows).sort_values(["model", "fold", "seed"])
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

    lines = ["| Modelo | Corridas | mAP@0.5 | mAP@0.5:0.95 | mAP@0.5 sin especie | "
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

    if ext_rows:
        ex = pd.DataFrame(ext_rows).sort_values(["model", "fold", "seed"])
        ex.to_csv(out_dir / "detection_external_per_run.csv", index=False)
        num_cols = [c for c in ex.columns if c not in ("model", "fold", "seed", "unseen_top_class")]
        ex[num_cols] = ex[num_cols].apply(pd.to_numeric, errors="coerce")
        ge = ex.groupby("model")[num_cols]
        es = ge.mean().add_suffix("_mean").join(ge.std().add_suffix("_std")).join(ge.size().rename("n"))
        es.to_csv(out_dir / "detection_external_summary.csv")
        sp = [c.replace("ext_AP50_", "") for c in num_cols if c.startswith("ext_AP50_")]
        hdr = (["Modelo", "n", "mAP@0.5 ext.", "Sensib. ext.", "F1 ext."] + [f"AP@0.5 {c}" for c in sp]
               + [f"Sensib. {c}" for c in sp] + ["Especie no vista: sin detección", "confundida", "conf. media"])
        el = ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
        for model, s in es.iterrows():
            cells = [model, str(int(s["n"])), fmt(s.get("ext_mAP50_mean"), s.get("ext_mAP50_std")),
                     fmt(s.get("ext_recall_mean"), s.get("ext_recall_std")), fmt(s.get("ext_F1_mean"), s.get("ext_F1_std"))]
            cells += [fmt(s.get(f"ext_AP50_{c}_mean"), s.get(f"ext_AP50_{c}_std")) for c in sp]
            cells += [fmt(s.get(f"ext_recall_{c}_mean"), s.get(f"ext_recall_{c}_std")) for c in sp]
            cells += [fmt(s.get("unseen_no_detection_mean"), s.get("unseen_no_detection_std")),
                      fmt(s.get("unseen_confused_mean"), s.get("unseen_confused_std")),
                      fmt(s.get("unseen_mean_conf_mean"), s.get("unseen_mean_conf_std"))]
            el.append("| " + " | ".join(cells) + " |")
        (out_dir / "detection_external.md").write_text("\n".join(el) + "\n", encoding="utf-8")
        print("\nPrueba externa / especie no vista:\n" + "\n".join(el))

    print("\n" + "\n".join(lines))
    print(f"\nTablas en {out_dir}")


if __name__ == "__main__":
    main()
