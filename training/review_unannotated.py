"""Busca posibles parásitos SIN ANOTAR y genera una página para revisarlos.

Candidatos = detecciones con buena confianza que no coinciden con ningún recuadro
anotado. Se combinan varios detectores: si varios marcan el mismo objeto, es muy
probable que sea un parásito real, y esos candidatos se muestran primero.

Fuentes de predicciones (sin ver la imagen durante el entrenamiento):
  - imágenes de la rama: pred_test.json de cada partición (predicción fuera de partición)
  - campos negativos (con helmintos): pred_neg.json de la partición 0

Salida en review/<rama>/:
  candidatos.csv        un candidato por fila (id, imagen, recuadro, votos, especie sugerida)
  revision.html         página para revisar en el navegador (funciona sin internet)
  img/                  recortes ampliados y de contexto

Después de revisar, en la página se descarga decisiones.csv y se aplica con
apply_review.py.

Uso:
    python review_unannotated.py
    python review_unannotated.py --detectors runs/protozoa/yolo11s_1280 runs/protozoa/yolo11m_1280 --max 200
"""
from __future__ import annotations

import argparse
import csv
import html
import json
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

from common import PROTOZOA_CLASSES, RUNS, ROOT, branch_dir, images_dir, load_json

DISPLAY = {
    "blastocystis": ("Blastocystis", "spp."),
    "chilomastix": ("Chilomastix mesnili", ""),
    "endolimax_nana": ("Endolimax nana", ""),
    "entamoeba_coli": ("Entamoeba coli", ""),
    "entamoeba_hartmanni": ("Entamoeba hartmanni", ""),
    "giardia": ("Giardia intestinalis", ""),
    "iodamoeba": ("Iodamoeba bütschlii", ""),
}


def iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def contained(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return inter / small if small > 0 else 0.0


def xyxy(b):
    x, y, w, h = b
    return (x, y, x + w, y + h)


def load_detector(det_dir: Path, n_folds: int):
    """Predicciones fuera de partición de un detector: {image_id: [pred, ...]}."""
    preds = defaultdict(list)
    found = 0
    for f in range(n_folds):
        p = det_dir / f"fold{f}" / "pred_test.json"
        if p.exists():
            found += 1
            for d in load_json(p):
                preds[d["image_id"]].append(d)
    p = det_dir / "fold0" / "pred_neg.json"
    if p.exists():
        for d in load_json(p):
            preds[d["image_id"]].append(d)
    return preds, found


def crop_views(img: Image.Image, box, zoom_px=256, ctx_px=420):
    """Recorte ampliado del objeto y vista de contexto con el recuadro dibujado."""
    x0, y0, x1, y1 = box
    cx, cy, side = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0)
    z = side * 1.6
    zoom = img.crop((int(cx - z / 2), int(cy - z / 2), int(cx + z / 2), int(cy + z / 2)))
    zoom = zoom.resize((zoom_px, zoom_px), Image.LANCZOS)
    c = max(side * 6, 300)
    left, top = int(cx - c / 2), int(cy - c / 2)
    ctx = img.crop((left, top, left + int(c), top + int(c))).copy()
    d = ImageDraw.Draw(ctx)
    lw = max(2, int(c / 150))
    d.rectangle((x0 - left - lw, y0 - top - lw, x1 - left + lw, y1 - top + lw), outline=(224, 17, 95), width=lw)
    ctx = ctx.resize((ctx_px, ctx_px), Image.LANCZOS)
    return zoom, ctx


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--branch", default="protozoa")
    ap.add_argument("--detectors", nargs="*", default=None,
                    help="Carpetas de detectores (por defecto, todos los de runs/<rama> a resolución completa)")
    ap.add_argument("--score", type=float, default=0.3, help="Confianza mínima de una detección")
    ap.add_argument("--max-iou-gt", type=float, default=0.1, help="IoU máximo con un recuadro anotado")
    ap.add_argument("--merge-iou", type=float, default=0.4, help="IoU para unir detecciones de distintos modelos")
    ap.add_argument("--min-votes", type=int, default=1, help="Mínimo de detectores que coinciden")
    ap.add_argument("--max", type=int, default=300, help="Máximo de candidatos a revisar")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    d = branch_dir(args.branch)
    coco = load_json(d / "coco" / "all.json")
    neg = load_json(d / "coco" / "negatives.json")
    n_folds = len([c for c in open(d / "splits.csv", encoding="utf-8").readline().strip().split(",")
                   if c.startswith("role_fold")])
    images = {im["id"]: im for im in coco["images"] + neg["images"]}
    neg_ids = {im["id"] for im in neg["images"]}

    gt = defaultdict(list)
    for a in coco["annotations"]:
        gt[a["image_id"]].append(xyxy(a["bbox"]))

    if args.detectors:
        det_dirs = [Path(p) for p in args.detectors]
    else:
        det_dirs = sorted(p for p in (RUNS / args.branch).iterdir()
                          if p.is_dir() and not p.name.endswith("_640"))
    detectors = {}
    for p in det_dirs:
        preds, found = load_detector(p, n_folds)
        if found < n_folds:
            print(f"  Aviso: {p.name} tiene {found}/{n_folds} particiones; se usa igual.")
        if found:
            detectors[p.name] = preds
    if not detectors:
        raise SystemExit("No hay predicciones de detectores en runs/. Entrena los detectores primero.")
    print(f"Detectores: {', '.join(detectors)}")

    # Detecciones que no coinciden con ningún recuadro anotado
    clusters = defaultdict(list)  # image_id -> [cluster]
    for name, preds in detectors.items():
        for iid, plist in preds.items():
            if iid not in images:
                continue
            for p in plist:
                if p["score"] < args.score:
                    continue
                box = xyxy(p["bbox"])
                if any(iou(box, g) > args.max_iou_gt or contained(box, g) > 0.5 for g in gt[iid]):
                    continue
                for cl in clusters[iid]:
                    if iou(box, cl["box"]) >= args.merge_iou:
                        cl["members"].append((name, p))
                        break
                else:
                    clusters[iid].append({"box": box, "members": [(name, p)]})

    cands = []
    for iid, cls in clusters.items():
        for cl in cls:
            best = {}  # mejor detección de cada detector dentro del grupo
            for name, p in cl["members"]:
                if name not in best or p["score"] > best[name]["score"]:
                    best[name] = p
            w = sum(p["score"] for p in best.values())
            box = tuple(sum(xyxy(p["bbox"])[k] * p["score"] for p in best.values()) / w for k in range(4))
            votes = defaultdict(float)
            for p in best.values():
                votes[PROTOZOA_CLASSES[p["category_id"] - 1]] += p["score"]
            cands.append({
                "image_id": iid, "file_name": images[iid]["file_name"],
                "campo_negativo": int(iid in neg_ids),
                "x0": round(box[0], 1), "y0": round(box[1], 1), "x1": round(box[2], 1), "y1": round(box[3], 1),
                "votos": len(best), "detectores": "+".join(sorted(best)),
                "confianza_media": round(w / len(best), 3), "confianza_max": round(max(p["score"] for p in best.values()), 3),
                "especie_sugerida": max(votes, key=votes.get),
            })
    cands = [c for c in cands if c["votos"] >= args.min_votes]
    cands.sort(key=lambda c: (-c["votos"], -c["confianza_media"]))
    total = len(cands)
    cands = cands[:args.max]
    for i, c in enumerate(cands, 1):
        c["id"] = f"c{i:04d}"

    out = Path(args.out) if args.out else ROOT / "review" / args.branch
    (out / "img").mkdir(parents=True, exist_ok=True)
    img_dir = images_dir(args.branch)
    by_img = defaultdict(list)
    for c in cands:
        by_img[c["file_name"]].append(c)
    for fn, cs in by_img.items():
        img = Image.open(img_dir / fn).convert("RGB")
        for c in cs:
            zoom, ctx = crop_views(img, (c["x0"], c["y0"], c["x1"], c["y1"]))
            zoom.save(out / "img" / f"{c['id']}_zoom.jpg", quality=92)
            ctx.save(out / "img" / f"{c['id']}_ctx.jpg", quality=88)

    fields = ["id", "image_id", "file_name", "campo_negativo", "x0", "y0", "x1", "y1", "votos", "detectores",
              "confianza_media", "confianza_max", "especie_sugerida"]
    with open(out / "candidatos.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows({k: c[k] for k in fields} for c in cands)

    write_html(out / "revision.html", cands, len(detectors))

    dist = defaultdict(int)
    for c in cands:
        dist[c["votos"]] += 1
    print(f"Candidatos encontrados: {total} (se muestran {len(cands)})")
    print("  por número de detectores que coinciden: " +
          ", ".join(f"{v} det.: {n}" for v, n in sorted(dist.items(), reverse=True)))
    print(f"Abre en el navegador: {out / 'revision.html'}")


def write_html(path: Path, cands: list, n_det: int):
    opts = "".join(f'<option value="{k}">{html.escape(v[0])}{" " + v[1] if v[1] else ""}</option>'
                   for k, v in DISPLAY.items())
    data = json.dumps([{k: c[k] for k in ("id", "file_name", "votos", "detectores", "confianza_media",
                                         "especie_sugerida", "campo_negativo")} for c in cands], ensure_ascii=False)
    page = TEMPLATE.replace("__DATA__", data).replace("__OPTS__", opts).replace("__NDET__", str(n_det))
    path.write_text(page, encoding="utf-8")


TEMPLATE = r"""<!doctype html>
<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Revisión de anotaciones · ParasiTech</title>
<style>
:root{--ink:#1f1a24;--muted:#6b6275;--line:#e4dce9;--brand:#5b2a5e;--bg:#f7f4f9;--card:#fff;
--ok:#1e6b35;--okbg:#e3f3e8;--no:#8a1c1c;--nobg:#fbe4e4;--maybe:#8a4b00;--maybebg:#fff1dc}
*{box-sizing:border-box}body{margin:0;font:15px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif;color:var(--ink);background:var(--bg)}
header{position:sticky;top:0;z-index:5;background:var(--brand);color:#fff;padding:12px 20px;display:flex;flex-wrap:wrap;gap:12px 24px;align-items:center}
header h1{font-size:17px;margin:0;font-weight:650}header .stats{font-size:14px;opacity:.95}
header button{background:#fff;color:var(--brand);border:0;border-radius:8px;padding:7px 12px;font-weight:650;cursor:pointer}
header label{font-size:14px}main{max-width:1180px;margin:0 auto;padding:18px 16px 60px}
.help{background:#fff;border:1px solid var(--line);border-radius:12px;padding:12px 16px;margin-bottom:16px;color:var(--muted);font-size:14px}
kbd{background:#eee;border:1px solid #ccc;border-bottom-width:2px;border-radius:4px;padding:0 5px;font-size:12px;color:#333}
.card{background:var(--card);border:2px solid var(--line);border-radius:14px;padding:14px;margin-bottom:14px;display:grid;grid-template-columns:auto auto 1fr;gap:14px;align-items:start;scroll-margin-top:90px}
.card.focus{border-color:var(--brand);box-shadow:0 0 0 3px #5b2a5e22}
.card img{display:block;border-radius:8px;background:#000}.zoom{width:200px;height:200px}.ctx{width:260px;height:260px}
.meta{font-size:14px;color:var(--muted)}.meta b{color:var(--ink)}.sp{font-style:italic}
.votes{display:inline-block;background:#efe7f3;color:var(--brand);border-radius:999px;padding:1px 9px;font-weight:650;font-size:13px}
.neg{display:inline-block;background:#fff1dc;color:#8a4b00;border-radius:999px;padding:1px 9px;font-size:12px;margin-left:6px}
.actions{display:flex;flex-wrap:wrap;gap:8px;margin-top:12px;align-items:center}
.actions button{border:1px solid var(--line);background:#fff;border-radius:9px;padding:8px 12px;font-weight:600;cursor:pointer;font-size:14px}
.actions select{padding:7px;border-radius:8px;border:1px solid var(--line);font-size:14px;font-style:italic}
.card[data-d="parasito"]{border-color:#7fc495;background:var(--okbg)}.card[data-d="detritus"]{border-color:#e3a1a1;background:var(--nobg)}
.card[data-d="dudoso"]{border-color:#f0c37a;background:var(--maybebg)}
.badge{font-weight:700;font-size:13px;margin-left:auto}
@media(max-width:820px){.card{grid-template-columns:1fr}.zoom,.ctx{width:100%;height:auto}}
</style></head><body>
<header><h1>Revisión de posibles parásitos sin anotar</h1>
<span class="stats" id="stats"></span>
<label><input type="checkbox" id="hide"> Ocultar revisados</label>
<button id="dl">Descargar decisiones.csv</button></header>
<main>
<div class="help">Cada tarjeta es una detección de los modelos (__NDET__ detectores) que <b>no coincide con ningún recuadro anotado</b>.
Izquierda: el objeto ampliado. Derecha: su contexto en el campo, con el recuadro en rojo.
Atajos: <kbd>1</kbd> parásito · <kbd>2</kbd> detritus · <kbd>3</kbd> dudoso · <kbd>↑</kbd><kbd>↓</kbd> moverse.
Las decisiones se guardan solas en este navegador; al terminar, pulsa <b>Descargar decisiones.csv</b>.</div>
<div id="list"></div></main>
<script>
const DATA = __DATA__;
const OPTS = `__OPTS__`;
const KEY = "parasitech_review_" + DATA.length + "_" + (DATA[0] ? DATA[0].file_name : "");
let dec = {}; try { dec = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) {}
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(dec)); } catch (e) {} };
const list = document.getElementById("list"); let focus = 0;
const label = {parasito: "✔ Parásito", detritus: "✖ Detritus", dudoso: "? Dudoso"};
DATA.forEach((c, i) => {
  const el = document.createElement("div"); el.className = "card"; el.id = c.id; el.dataset.i = i;
  el.innerHTML = `<img class="zoom" loading="lazy" src="img/${c.id}_zoom.jpg" alt="">
  <img class="ctx" loading="lazy" src="img/${c.id}_ctx.jpg" alt="">
  <div><div class="meta"><b>${c.id}</b> · ${c.file_name}${c.campo_negativo == 1 ? '<span class="neg">campo sin protozoos anotados</span>' : ''}</div>
  <div class="meta" style="margin-top:6px"><span class="votes">${c.votos} de __NDET__ detectores</span> · confianza ${(c.confianza_media * 100).toFixed(0)} %</div>
  <div class="meta" style="margin-top:6px">${c.detectores}</div>
  <div class="actions"><button data-a="parasito">1 · Parásito</button>
  <select title="Especie">${OPTS}</select>
  <button data-a="detritus">2 · Detritus</button><button data-a="dudoso">3 · Dudoso</button>
  <span class="badge"></span></div></div>`;
  const sel = el.querySelector("select");
  sel.value = (dec[c.id] && dec[c.id].especie) || c.especie_sugerida;
  sel.onchange = () => { if (dec[c.id]) { dec[c.id].especie = sel.value; save(); } };
  el.querySelectorAll("button").forEach(b => b.onclick = () => { setFocus(i, false); decide(b.dataset.a); });
  el.onclick = (e) => { if (e.target.tagName === "IMG" || e.target.classList.contains("card")) setFocus(i, false); };
  list.appendChild(el); paint(el, c);
});
function paint(el, c) {
  const d = dec[c.id]; el.dataset.d = d ? d.decision : "";
  el.querySelector(".badge").textContent = d ? label[d.decision] : "";
  el.style.display = (document.getElementById("hide").checked && d) ? "none" : "";
}
function stats() {
  const v = Object.values(dec), n = (k) => v.filter(x => x.decision === k).length;
  document.getElementById("stats").textContent =
    `Revisados ${v.length}/${DATA.length} · parásitos ${n("parasito")} · detritus ${n("detritus")} · dudosos ${n("dudoso")}`;
}
function setFocus(i, scroll = true) {
  focus = Math.max(0, Math.min(DATA.length - 1, i));
  document.querySelectorAll(".card.focus").forEach(e => e.classList.remove("focus"));
  const el = list.children[focus]; el.classList.add("focus");
  if (scroll) el.scrollIntoView({block: "center", behavior: "smooth"});
}
function decide(a) {
  const c = DATA[focus], el = list.children[focus];
  dec[c.id] = {decision: a, especie: a === "parasito" ? el.querySelector("select").value : ""};
  save(); paint(el, c); stats();
  let j = focus + 1; while (j < DATA.length && list.children[j].style.display === "none") j++;
  if (j < DATA.length) setFocus(j);
}
document.addEventListener("keydown", (e) => {
  if (e.target.tagName === "SELECT") return;
  if (e.key === "1") decide("parasito"); else if (e.key === "2") decide("detritus");
  else if (e.key === "3") decide("dudoso");
  else if (e.key === "ArrowDown" || e.key === "j") { e.preventDefault(); setFocus(focus + 1); }
  else if (e.key === "ArrowUp" || e.key === "k") { e.preventDefault(); setFocus(focus - 1); }
});
document.getElementById("hide").onchange = () => { DATA.forEach((c, i) => paint(list.children[i], c)); };
document.getElementById("dl").onclick = () => {
  const rows = [["id", "decision", "especie"]].concat(Object.entries(dec).map(([k, v]) => [k, v.decision, v.especie]));
  const blob = new Blob([rows.map(r => r.join(",")).join("\n") + "\n"], {type: "text/csv"});
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = "decisiones.csv"; a.click();
};
stats(); if (DATA.length) setFocus(0, false);
</script></body></html>
"""


if __name__ == "__main__":
    main()
