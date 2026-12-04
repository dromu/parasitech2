"""Aplica la revisión de posibles parásitos sin anotar.

Toma el JSON original de ParasitoBank, los candidatos (candidatos.csv) y las
decisiones del experto (decisiones.csv, descargado desde revision.html), y:
  - agrega un recuadro por cada candidato marcado como "parásito", con la
    especie elegida (campo extra "source": "revision_parasitech")
  - escribe el JSON corregido (no modifica el original)
  - resume cuántos candidatos eran parásitos reales (dato para el artículo)

Uso:
    python apply_review.py --ann /ruta/ParasitoBank.json \\
        --decisions ~/Descargas/decisiones.csv --out /ruta/ParasitoBank_revisado.json
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

from common import PB_TO_PROTOZOA, PROTOZOA_CLASSES, RESULTS, ROOT, load_json, save_json


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ann", required=True, help="JSON COCO original de ParasitoBank")
    ap.add_argument("--decisions", required=True, help="decisiones.csv descargado de revision.html")
    ap.add_argument("--candidates", default=str(ROOT / "review" / "protozoa" / "candidatos.csv"))
    ap.add_argument("--out", required=True, help="Ruta del JSON corregido")
    args = ap.parse_args()

    pb = load_json(args.ann)
    with open(args.candidates, encoding="utf-8") as fh:
        cands = {r["id"]: r for r in csv.DictReader(fh)}
    with open(args.decisions, encoding="utf-8") as fh:
        decs = {r["id"]: r for r in csv.DictReader(fh)}

    unknown = set(decs) - set(cands)
    if unknown:
        raise SystemExit(f"{len(unknown)} decisiones no corresponden a candidatos.csv (¿otra revisión?): {sorted(unknown)[:5]}")

    name_to_pb_id = {c["name"]: c["id"] for c in pb["categories"]}
    species_to_pb = {PROTOZOA_CLASSES[i]: name for name, i in PB_TO_PROTOZOA.items()}
    next_id = max(a["id"] for a in pb["annotations"]) + 1
    added = []
    for cid, d in decs.items():
        if d["decision"] != "parasito":
            continue
        c = cands[cid]
        x0, y0, x1, y1 = (float(c[k]) for k in ("x0", "y0", "x1", "y1"))
        added.append({
            "id": next_id, "image_id": int(c["image_id"]),
            "category_id": name_to_pb_id[species_to_pb[d["especie"]]],
            "bbox": [x0, y0, x1 - x0, y1 - y0], "area": (x1 - x0) * (y1 - y0), "iscrowd": 0,
            "source": "revision_parasitech", "review_id": cid,
        })
        next_id += 1

    out = dict(pb)
    out["annotations"] = pb["annotations"] + added
    out["info"] = {**pb.get("info", {}), "version": str(pb.get("info", {}).get("version", "1.00")) + "-revisado",
                   "revision": f"{len(added)} recuadros agregados tras revisar detecciones de ParasiTech"}
    save_json(out, args.out)

    # ---- Resumen para el artículo
    n = Counter(d["decision"] for d in decs.values())
    by_votes = defaultdict(Counter)
    by_species = defaultdict(Counter)
    agree = Counter()
    for cid, d in decs.items():
        c = cands[cid]
        by_votes[int(c["votos"])][d["decision"]] += 1
        by_species[c["especie_sugerida"]][d["decision"]] += 1
        if d["decision"] == "parasito":
            agree["igual" if d["especie"] == c["especie_sugerida"] else "distinta"] += 1
    total = sum(n.values())
    pct = lambda a, b: f"{100 * a / b:.1f} %" if b else "—"
    lines = [
        "# Revisión de posibles parásitos sin anotar", "",
        f"- Candidatos revisados: {total} de {len(cands)}",
        f"- Parásitos reales (sin anotar): **{n['parasito']}** ({pct(n['parasito'], total)})",
        f"- Detritus: {n['detritus']} ({pct(n['detritus'], total)})",
        f"- Dudosos: {n['dudoso']} ({pct(n['dudoso'], total)})",
        f"- Especie sugerida por el modelo correcta: {pct(agree['igual'], n['parasito'])} de los parásitos confirmados",
        "", "## Según cuántos detectores coincidían", "",
        "| Detectores | Revisados | Parásitos | % parásitos |", "|---|---|---|---|",
    ]
    for v in sorted(by_votes, reverse=True):
        t = sum(by_votes[v].values())
        lines.append(f"| {v} | {t} | {by_votes[v]['parasito']} | {pct(by_votes[v]['parasito'], t)} |")
    lines += ["", "## Según la especie sugerida", "",
              "| Especie sugerida | Revisados | Parásitos | % parásitos |", "|---|---|---|---|"]
    for s in PROTOZOA_CLASSES:
        t = sum(by_species[s].values())
        if t:
            lines.append(f"| {s} | {t} | {by_species[s]['parasito']} | {pct(by_species[s]['parasito'], t)} |")
    added_by_sp = Counter(PROTOZOA_CLASSES[PB_TO_PROTOZOA[next(k for k, v in name_to_pb_id.items() if v == a['category_id'])]]
                          for a in added)
    lines += ["", "## Recuadros agregados por especie", "", "| Especie | Agregados |", "|---|---|"]
    lines += [f"| {s} | {added_by_sp[s]} |" for s in PROTOZOA_CLASSES if added_by_sp[s]]

    RESULTS.joinpath("protozoa").mkdir(parents=True, exist_ok=True)
    report = RESULTS / "protozoa" / "revision_anotaciones.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nJSON corregido: {args.out}\nResumen: {report}")


if __name__ == "__main__":
    main()
