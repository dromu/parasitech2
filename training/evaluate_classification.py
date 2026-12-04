"""Reúne las métricas de los clasificadores y genera las tablas del artículo.

Produce en results/<rama>/:
  - classification_per_fold.csv
  - classification_summary.csv / .md   (media ± desviación entre particiones)
  - classification_f1_per_class.csv
  - confusion_<modelo>.csv              (matriz sumada sobre las particiones)

Uso:
    python evaluate_classification.py --branch protozoa
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from common import RESULTS, RUNS, load_json

COLS = ["accuracy", "macro_F1", "accuracy_parasites", "macro_F1_parasites",
        "parasite_sensitivity", "background_specificity",
        "sens_50", "sens_correct_50", "spec_bg_50", "spec_hard_50",
        "sens_95", "sens_correct_95", "spec_bg_95", "spec_hard_95",
        "ECE", "ECE_calibrated", "cpu_s_per_crop", "params_M", "train_minutes",
        "ext_accuracy", "ext_sens_95", "unseen_pred_background", "unseen_accepted_95", "unseen_mean_conf"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--branch", default="protozoa")
    args = ap.parse_args()

    runs = RUNS / f"{args.branch}_cls"
    out = RESULTS / args.branch
    out.mkdir(parents=True, exist_ok=True)

    rows, per_class, cms = [], [], {}
    for f in sorted(runs.glob("*/fold*/metrics.json")):
        m = load_json(f)
        model = f.parent.parent.name
        rows.append({"model": model, "fold": m["fold"], **{c: m.get(c, np.nan) for c in COLS}})
        for cname, v in m["per_class"].items():
            per_class.append({"model": model, "fold": m["fold"], "clase": cname, "F1": v["F1"]})
        cm = np.array(m["confusion_matrix"])
        cls = m.get("confusion_classes", m["classes"])
        cms.setdefault(model, (cls, np.zeros_like(cm)))
        cms[model] = (cls, cms[model][1] + cm)
    if not rows:
        raise SystemExit(f"No hay métricas en {runs}")

    df = pd.DataFrame(rows).sort_values(["model", "fold"])
    df[COLS] = df[COLS].apply(pd.to_numeric, errors="coerce")
    df.to_csv(out / "classification_per_fold.csv", index=False)
    g = df.groupby("model")[COLS]
    summary = g.mean().add_suffix("_mean").join(g.std().add_suffix("_std")).join(g.size().rename("n_folds"))
    summary = summary.sort_values("macro_F1_parasites_mean", ascending=False)
    summary.to_csv(out / "classification_summary.csv")

    def fmt(m, s, pct=True):
        if m is None or pd.isna(m):
            return "—"
        v = f"{m * 100:.1f}" if pct else f"{m * 1000:.0f}"
        if s is None or pd.isna(s):
            return v
        return v + (f" ± {s * 100:.1f}" if pct else f" ± {s * 1000:.0f}")

    lines = ["| Modelo | Corridas | Exactitud (parásitos) | F1 macro (parásitos) | "
             "Sensibilidad @95 % | Especie correcta @95 % | Especif. fondo aleatorio @95 % | "
             "Especif. fondo difícil @95 % | ECE | ECE calibrado | ms/recorte CPU |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for model, s in summary.iterrows():
        f = lambda c, pct=True: fmt(s[f"{c}_mean"], s[f"{c}_std"], pct)
        lines.append(
            f"| {model} | {int(s['n_folds'])} | {f('accuracy_parasites')} | {f('macro_F1_parasites')} | "
            f"{f('sens_95')} | {f('sens_correct_95')} | {f('spec_bg_95')} | {f('spec_hard_95')} | "
            f"{f('ECE')} | {f('ECE_calibrated')} | {f('cpu_s_per_crop', False)} |")
    (out / "classification_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    if summary["ext_accuracy_mean"].notna().any():
        el = ["| Modelo | Exactitud externa | Sensib. externa @95 % | Especie no vista: clasificada como fondo | "
              "aceptada como parásito @95 % | confianza media |", "|---|---|---|---|---|---|"]
        for model, s in summary.iterrows():
            f = lambda c: fmt(s[f"{c}_mean"], s[f"{c}_std"])
            el.append(f"| {model} | {f('ext_accuracy')} | {f('ext_sens_95')} | {f('unseen_pred_background')} | "
                      f"{f('unseen_accepted_95')} | {f('unseen_mean_conf')} |")
        (out / "classification_external.md").write_text("\n".join(el) + "\n", encoding="utf-8")
        lines += ["", "Prueba externa / especie no vista:"] + el

    pc = pd.DataFrame(per_class).groupby(["model", "clase"])["F1"].mean().reset_index()
    pc.pivot(index="clase", columns="model", values="F1").to_csv(out / "classification_f1_per_class.csv")
    for model, (names, cm) in cms.items():
        pd.DataFrame(cm, index=names, columns=names).to_csv(out / f"confusion_{model}.csv")

    print("\n".join(lines))
    print(f"\nTablas en {out}")


if __name__ == "__main__":
    main()
