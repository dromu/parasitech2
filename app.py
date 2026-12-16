"""ParasiTech: apoyo al diagnóstico parasitológico con inteligencia artificial."""
import hashlib
import os
from datetime import date
from io import BytesIO

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from contorCircle import segment_field
from prediction import BACKGROUND, classify, detect, get_classifier, get_detector, square_crop
from report import (DISCLAIMER, HELMINTOS, PROTOZOOS, encode, html_name, plain_name,
                    render_report, sci_name)
from streamlit_img_label import st_img_label
from streamlit_img_label.manage import ImageManager

# --------------------------------------------------------------------------- #
# Configuración
# --------------------------------------------------------------------------- #
TEMP_DIR = "temp_files"
GALLERY_DIR = "imgExamples"
LOGO = "staticImages/parasitechLogo.png"

MAX_PROCESS_SIDE = 4096      # lado máximo de la imagen (se conserva la resolución original)
CANVAS_SIZES = {"Mediana": 720, "Grande": 960, "Muy grande": 1200}  # lado máx. del editor (px)
DEFAULT_CONF = 95            # confianza mínima del clasificador para reportar un hallazgo
DEFAULT_DET_CONF = 50        # confianza mínima del detector (su escala no es una probabilidad)
BOX_COLOR = "#E0115F"
PREVIEW_SIDE = 1600          # vista previa en pantalla; la descarga va a resolución completa
# Niveles de confianza que se muestran en cada resultado (no cambian qué se reporta)
CONF_LEVELS = [(80, "Alta", "pt-lvl-high"), (60, "Media", "pt-lvl-mid"), (0, "Baja", "pt-lvl-low")]
MATCH_IOU = 0.6              # un recuadro "es" la detección si se superpone al menos así

SPECIES = {
    # size: diámetro típico del objeto como % del lado de la imagen (mín, máx)
    "Protozoo": {"desc": "Quistes y trofozoítos", "icon": "🦠", "size": (1.2, 10.0)},
    "Helminto": {"desc": "Huevos y larvas", "icon": "🪱", "size": (3.0, 30.0)},
}

st.set_page_config(
    page_title="ParasiTech · Diagnóstico parasitológico con IA",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS = """
<style>
#MainMenu, footer {visibility: hidden;}
.block-container {padding-top: 2rem; padding-bottom: 1rem; padding-left: 2.5rem;
    padding-right: 2.5rem; max-width: 100%;}
[data-testid="stSidebar"] [data-testid="stImage"] {margin-bottom: -0.5rem;}
.pt-hero {
    background: linear-gradient(120deg, #5B2A5E 0%, #7A3E7E 55%, #9C5A9F 100%);
    color: #fff; border-radius: 16px; padding: 1.6rem 1.8rem; margin-bottom: 1.2rem;
}
.pt-hero h1 {color: #fff; font-size: 1.9rem; margin: 0 0 .3rem 0; padding: 0;}
.pt-hero p {margin: 0; opacity: .92; font-size: 1.02rem;}
.pt-chip {
    display: inline-block; padding: .18rem .65rem; border-radius: 999px; font-size: .8rem;
    font-weight: 600; margin: .6rem .4rem 0 0; background: rgba(255,255,255,.18); color: #fff;
}
.pt-step {
    border: 1px solid #E7E0EC; border-radius: 14px; padding: 1.1rem 1.2rem; height: 100%;
    background: #FBF9FC;
}
.pt-step .num {
    display: inline-flex; align-items: center; justify-content: center; width: 2rem;
    height: 2rem; border-radius: 50%; background: #5B2A5E; color: #fff; font-weight: 700;
    margin-bottom: .5rem;
}
.pt-step h4 {margin: .2rem 0 .3rem 0; padding: 0; font-size: 1.05rem;}
.pt-step p {margin: 0; color: #5d5566; font-size: .93rem;}
.pt-label i, .pt-finding i, .pt-alt i {font-family: Georgia, "Times New Roman", serif;}
.pt-label {font-size: 1.15rem; font-weight: 700; margin: .25rem 0 .1rem 0; color: #1F1A24;}
.pt-region {font-size: .78rem; font-weight: 700; letter-spacing: .04em; color: #8a7f93;
    text-transform: uppercase;}
.pt-badge-ok, .pt-badge-warn {
    display: inline-block; padding: .1rem .55rem; border-radius: 999px; font-size: .75rem;
    font-weight: 700;
}
.pt-badge-ok {background: #E6F4EA; color: #1E6B35;}
.pt-lvl-high, .pt-lvl-mid, .pt-lvl-low {display: inline-block; padding: .1rem .55rem;
    border-radius: 999px; font-size: .75rem; font-weight: 700; margin-right: .3rem;}
.pt-lvl-high {background: #E6F4EA; color: #1E6B35;}
.pt-lvl-mid {background: #FFF7D6; color: #7A5C00;}
.pt-lvl-low {background: #FDE8DD; color: #9A3412;}
.pt-badge-warn {background: #FFF4E5; color: #8A4B00;}
.pt-badge-off {display: inline-block; padding: .1rem .55rem; border-radius: 999px;
    font-size: .75rem; font-weight: 700; background: #EEEEEE; color: #666;}
.pt-removed {text-decoration: line-through; color: #9a93a0;}
.pt-alt {font-size: .85rem; color: #5d5566; margin: .1rem 0;}
.pt-findings {font-size: .95rem; margin: .2rem 0 1rem 0; color: #3b3342;}
.pt-finding {
    display: inline-block; margin: .25rem .35rem .25rem 0; padding: .3rem .75rem;
    border-radius: 999px; background: #F4EEF7; border: 1px solid #E2D6E8; color: #3b1d40;
}
.pt-finding-conf {font-size: .78rem; color: #7a6c83; margin-left: .25rem;}
.pt-species {
    border: 1px solid #E7E0EC; border-radius: 14px; padding: 1rem 1.2rem .6rem 1.2rem;
    background: #FBF9FC; height: 100%;
}
.pt-species-head {display: flex; justify-content: space-between; align-items: center;
    font-weight: 700; font-size: 1.08rem; color: #3b1d40;}
.pt-species-count {font-size: .75rem; font-weight: 700; background: #5B2A5E; color: #fff;
    padding: .15rem .6rem; border-radius: 999px;}
.pt-species-sub {font-size: .85rem; color: #7a6c83; margin: .15rem 0 .5rem 0;}
.pt-species ol {columns: 2; column-gap: 1.5rem; margin: 0 0 .4rem 1.1rem; padding: 0;}
.pt-species li, .pt-side-list li {margin: .15rem 0; font-size: .93rem; color: #2a2230;
    break-inside: avoid;}
.pt-species i, .pt-side-list i {font-family: Georgia, "Times New Roman", serif;}
.pt-side-list {margin: 0 0 0 1.1rem; padding: 0;}
.pt-disclaimer {
    display: flex; gap: .7rem; align-items: flex-start; background: #FFF8E6;
    border: 1px solid #F3D58A; border-left: 4px solid #D99A00; border-radius: 10px;
    padding: .75rem 1rem; margin: .4rem 0 1rem 0; font-size: .9rem; color: #5A4300;
}
.pt-disclaimer b {color: #4A3600;}
.pt-footer {
    margin-top: 2.5rem; padding: 1.1rem 0 .4rem 0; border-top: 1px solid #E7E0EC;
    text-align: center; font-size: .82rem; color: #6b6275; line-height: 1.6;
}
.pt-footer a {color: #5B2A5E; text-decoration: none; font-weight: 600;}
</style>
"""


# --------------------------------------------------------------------------- #
# Utilidades de imagen
# --------------------------------------------------------------------------- #
@st.cache_data(max_entries=8, show_spinner=False)
def load_field(path: str):
    """Abre la imagen, la orienta y recorta automáticamente el campo del ocular."""
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    img.thumbnail((MAX_PROCESS_SIDE, MAX_PROCESS_SIDE))
    return segment_field(img)


def processed_image(path: str) -> Image.Image:
    return load_field(path)[0]


@st.cache_data(max_entries=16, show_spinner=False)
def auto_detections(path: str, parasite: str):
    """Detecciones del detector entrenado, en coordenadas de la imagen procesada."""
    return detect(processed_image(path), parasite)


def box_iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class CachedImageManager(ImageManager):
    def initProcess(self):
        self._img = processed_image(self._filename)


def save_upload(uploaded) -> str:
    """Guarda la imagen subida con un nombre único por contenido."""
    os.makedirs(TEMP_DIR, exist_ok=True)
    data = uploaded.getvalue()
    ext = os.path.splitext(uploaded.name)[1].lower() or ".png"
    path = os.path.join(TEMP_DIR, hashlib.md5(data).hexdigest() + ext)
    if not os.path.exists(path):
        with open(path, "wb") as f:
            f.write(data)
    return path


def gallery_files():
    exts = (".png", ".jpg", ".jpeg")
    return sorted(f for f in os.listdir(GALLERY_DIR) if f.lower().endswith(exts))


def rect_to_box(rect):
    left, top = int(rect["left"]), int(rect["top"])
    return left, top, left + int(rect["width"]), top + int(rect["height"])


# --------------------------------------------------------------------------- #
# Secciones de la interfaz
# --------------------------------------------------------------------------- #
def sidebar():
    st.sidebar.image(LOGO, use_column_width=True)

    st.sidebar.markdown("##### 1 · Tipo de parásito")
    parasite = st.sidebar.radio(
        "Tipo de parásito",
        list(SPECIES),
        captions=[SPECIES[s]["desc"] for s in SPECIES],
        horizontal=True,
        label_visibility="collapsed",
    )

    names = HELMINTOS if parasite == "Helminto" else PROTOZOOS
    with st.sidebar.expander(f"📚 {len(names)} especies de {parasite.lower()}s que reconoce"):
        st.markdown(
            "<ol class='pt-side-list'>" + "".join(f"<li>{html_name(n)}</li>" for n in names)
            + "</ol>", unsafe_allow_html=True,
        )

    st.sidebar.markdown("##### 2 · Imagen de la muestra")
    source = st.sidebar.radio(
        "Origen", ["Subir imagen", "Galería de ejemplos"], label_visibility="collapsed"
    )
    img_path, img_name = None, None
    if source == "Subir imagen":
        uploaded = st.sidebar.file_uploader(
            "Imagen de microscopio", type=["png", "jpg", "jpeg"],
            help="Fotografía tomada a través del microscopio (PNG o JPG, máx. 25 MB).",
        )
        if uploaded:
            img_path, img_name = save_upload(uploaded), uploaded.name
    else:
        files = gallery_files()
        choice = st.sidebar.selectbox(
            "Ejemplo", files, format_func=lambda f: os.path.splitext(f)[0]
        )
        if choice:
            img_path, img_name = os.path.join(GALLERY_DIR, choice), choice

    st.sidebar.markdown("##### 3 · Análisis")
    mode = st.sidebar.radio(
        "Modo", ["Manual", "Automático"], index=0, horizontal=True,
        label_visibility="collapsed",
        captions=["Tú marcas las regiones", "El detector las encuentra"],
    )
    min_conf = st.sidebar.slider(
        "Confianza mínima del clasificador", 50, 100, DEFAULT_CONF, step=1, format="%d %%",
        help="Solo se reportan las regiones con esta confianza o más. Las demás quedan "
             "como descartadas y se pueden incluir manualmente.",
    )
    det_conf = DEFAULT_DET_CONF
    if mode == "Automático":
        det_conf = st.sidebar.slider(
            "Confianza mínima del detector", 10, 95, DEFAULT_DET_CONF, step=5, format="%d %%",
            help="Umbral para las regiones encontradas por el detector. Su confianza no es una "
                 "probabilidad, por eso tiene un umbral propio, más bajo que el del clasificador.",
        )

    analyze = st.sidebar.button(
        "🔍  Analizar muestra", type="primary", use_container_width=True,
        disabled=img_path is None,
    )
    if st.sidebar.button("Limpiar resultados", use_container_width=True):
        st.session_state.pop("results", None)

    st.sidebar.caption(
        "Herramienta de apoyo. Los resultados deben ser confirmados por personal "
        "de laboratorio calificado."
    )
    settings = {"mode": mode, "thr": {"cls": float(min_conf), "det": float(det_conf)}}
    return parasite, img_path, img_name, analyze, settings


def header(parasite):
    info = SPECIES[parasite]
    st.markdown(
        f"""
        <div class="pt-hero">
          <h1>Análisis parasitológico asistido por IA</h1>
          <p>Detecta automáticamente huevos y quistes en la imagen del microscopio y
             obtén su clasificación con el nivel de confianza.</p>
          <span class="pt-chip">{info['icon']} {parasite}</span>
          <span class="pt-chip">🔬 {info['desc']}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def species_section():
    """Especies que reconocen los modelos de ParasiTech."""
    st.markdown("#### Especies que reconoce")
    groups = [
        ("🪱", "Helmintos", HELMINTOS, "huevos"),
        ("🦠", "Protozoos", PROTOZOOS, "quistes y trofozoítos"),
    ]
    cols = st.columns(2)
    for col, (icon, title, names, what) in zip(cols, groups):
        items = "".join(f"<li>{html_name(n)}</li>" for n in names)
        col.markdown(
            f'''<div class="pt-species">
                 <div class="pt-species-head"><span>{icon} {title}</span>
                   <span class="pt-species-count">{len(names)} especies</span></div>
                 <div class="pt-species-sub">Identificación de {what}</div>
                 <ol>{items}</ol>
               </div>''',
            unsafe_allow_html=True,
        )


def empty_state():
    steps = [
        ("1", "Elige el tipo", f"Selecciona si buscas <b>helmintos</b> ({len(HELMINTOS)} especies) "
                               f"o <b>protozoos</b> ({len(PROTOZOOS)} especies); cada grupo usa "
                               "un modelo especializado."),
        ("2", "Carga la imagen", "Sube una foto del microscopio o prueba con una imagen "
                                 "de la <b>galería de ejemplos</b>."),
        ("3", "Analiza", "Pulsa <b>Analizar muestra</b>: la app detecta las estructuras y "
                         "las clasifica. Puedes corregir las regiones si hace falta."),
    ]
    cols = st.columns(3)
    for col, (n, title, text) in zip(cols, steps):
        col.markdown(
            f'<div class="pt-step"><div class="num">{n}</div><h4>{title}</h4><p>{text}</p></div>',
            unsafe_allow_html=True,
        )
    st.write("")
    st.info("👈 Comienza cargando una imagen desde el panel lateral.")
    st.write("")
    species_section()


def clamp_rects(rects, width, height):
    """Ajusta los recuadros a los límites de la imagen y descarta los vacíos."""
    out = []
    for r in rects:
        x0, y0 = max(0.0, r["left"]), max(0.0, r["top"])
        x1 = min(float(width), r["left"] + r["width"])
        y1 = min(float(height), r["top"] + r["height"])
        if x1 - x0 >= 4 and y1 - y0 >= 4:
            out.append({**r, "left": x0, "top": y0, "width": x1 - x0, "height": y1 - y0})
    return out


def run_analysis(im, rects, parasite, resized_img, sig, dets=None):
    """Clasifica las regiones del editor.

    Modo automático: los recuadros que coinciden con una detección conservan la
    especie y la confianza del detector; los que el usuario agregó o movió se
    clasifican con el clasificador. Modo manual: todo pasa por el clasificador.
    """
    rw, rh = im._img.width / resized_img.width, im._img.height / resized_img.height
    rects = clamp_rects(rects, resized_img.width, resized_img.height)
    if not rects:
        st.warning("No hay regiones dentro de la imagen para analizar.", icon="✏️")
        return
    full_img = im._img
    items, to_classify = [], []
    for r in rects:
        box = rect_to_box(r)
        full_box = (box[0] * rw, box[1] * rh, box[2] * rw, box[3] * rh)
        crop = square_crop(full_img, full_box)
        thumb = crop.copy()
        thumb.thumbnail((360, 360))
        item = {"box": box, "full_box": tuple(int(v) for v in full_box), "crop": thumb,
                "alternatives": [], "background": False, "bg_prob": 0.0}
        match = max(dets or [], key=lambda d: box_iou(d["box"], full_box), default=None)
        if match is not None and box_iou(match["box"], full_box) >= MATCH_IOU:
            item.update(label=match["label"], confidence=round(match["score"] * 100, 2), method="Detector")
        else:
            item["method"] = "Clasificador"
            to_classify.append((item, crop))
        items.append(item)

    if to_classify:
        with st.spinner(f"Clasificando {len(to_classify)} región(es)…"):
            probs = classify([c for _, c in to_classify], parasite)
        for (item, _), p in zip(to_classify, probs):
            parasites = [(l, v) for l, v in p if l != BACKGROUND]
            bg = dict(p).get(BACKGROUND, 0.0)
            item.update(label=parasites[0][0], confidence=round(parasites[0][1] * 100, 2),
                        alternatives=[(l, round(v * 100, 2)) for l, v in parasites[1:3]],
                        background=p[0][0] == BACKGROUND, bg_prob=round(bg * 100, 2))

    # Numeración: primero lo que se reporta, por confianza
    items.sort(key=lambda r: (r["background"], -r["confidence"]))
    for i, r in enumerate(items, start=1):
        r["n"] = i
    st.session_state["results"] = {
        "sig": sig, "parasite": parasite, "items": items,
        "id": hashlib.md5(repr(sig).encode()).hexdigest()[:10], "reports": {},
    }


def threshold(r, thr):
    """Umbral que corresponde a la región según quién la clasificó."""
    return thr["det"] if r.get("method") == "Detector" else thr["cls"]


def reported(r, thr):
    """Se reporta automáticamente si no es fondo y alcanza su confianza mínima."""
    return not r.get("background") and r["confidence"] >= threshold(r, thr)


def thr_text(items, thr):
    """Texto de los umbrales que aplican a estas regiones."""
    parts = []
    if any(r.get("method") == "Clasificador" for r in items):
        parts.append(f"clasificador ≥ {thr['cls']:.0f} %")
    if any(r.get("method") == "Detector" for r in items):
        parts.append(f"detector ≥ {thr['det']:.0f} %")
    return " · ".join(parts) or f"confianza ≥ {thr['cls']:.0f} %"


def result_card(r, thr, rid):
    removed = st.session_state.get(f"rm_{rid}_{r['n']}", False)
    with st.container(border=True):
        c_img, c_txt = st.columns([1, 1.6], vertical_alignment="center")
        c_img.image(r["crop"], use_column_width=True)
        with c_txt:
            level, css = conf_level(r["confidence"])
            badge = f'<span class="{css}">Confianza {level.lower()}</span>'
            if removed:
                badge = '<span class="pt-badge-off">Quitada del reporte</span>'
            elif not reported(r, thr):
                badge += '<span class="pt-badge-warn">Incluida manualmente</span>'
            label_cls = "pt-label pt-removed" if removed else "pt-label"
            st.markdown(
                f'<div class="pt-region">Región {r["n"]} · {r.get("method", "")}</div>'
                f'<div class="{label_cls}">{html_name(r["label"])}</div>{badge}',
                unsafe_allow_html=True,
            )
        st.progress(min(r["confidence"] / 100, 1.0), text=f"Confianza: {r['confidence']:.1f} %")
        if r["alternatives"]:
            alts = " · ".join(f"{html_name(l)} ({p:.1f} %)" for l, p in r["alternatives"])
            st.markdown(f'<div class="pt-alt">Otras opciones: {alts}</div>', unsafe_allow_html=True)
        if reported(r, thr):
            st.checkbox("Quitar del reporte", key=f"rm_{rid}_{r['n']}",
                        help="Excluye esta región de la imagen de salida y del CSV.")
        else:
            st.button("Devolver a descartadas", key=f"undo_{rid}_{r['n']}",
                      on_click=_set_manual, args=(rid, r["n"], False))


def conf_level(conf):
    """(texto, clase CSS) del nivel de confianza."""
    for cut, name, css in CONF_LEVELS:
        if conf >= cut:
            return name, css
    return CONF_LEVELS[-1][1], CONF_LEVELS[-1][2]


def _set_manual(rid, n, value):
    st.session_state[f"man_{rid}_{n}"] = value


def get_report(res, included, img_path, thr):
    """Imagen de salida (vista previa + descarga), recalculada solo si cambia la selección."""
    key = (thr["cls"], thr["det"], tuple(r["n"] for r in included))
    if key not in res["reports"]:
        marked = [{**r, "manual": not reported(r, thr)} for r in included]
        full = render_report(processed_image(img_path), marked, res["parasite"], thr["cls"],
                             criteria=thr_text(res["items"], thr))
        res["reports"] = {key: (encode(full, max_side=PREVIEW_SIDE), encode(full))}
    return res["reports"][key]


def show_results(res, img_name, img_path, stale, thr):
    items = res["items"]
    rid = res["id"]
    confident = [r for r in items if reported(r, thr)]
    discarded = [r for r in items if not reported(r, thr)]
    manual = [r for r in discarded if st.session_state.get(f"man_{rid}_{r['n']}", False)]
    shown = sorted(confident + manual, key=lambda r: r["n"])
    included = [r for r in shown if not st.session_state.get(f"rm_{rid}_{r['n']}", False)]

    st.subheader("Resultados")
    if stale:
        st.warning(
            "Las regiones cambiaron desde el último análisis. "
            "Pulsa **Analizar muestra** para actualizar los resultados.", icon="⚠️",
        )

    # Hallazgos: clases reportadas con su número de regiones
    counts = {}
    for r in included:
        if not sci_name(r["label"])[2]:
            continue
        c = counts.setdefault(r["label"], {"n": 0, "max": 0.0})
        c["n"] += 1
        c["max"] = max(c["max"], r["confidence"])
    if counts:
        chips = "".join(
            f'<span class="pt-finding">{html_name(label)} × {c["n"]} '
            f'<span class="pt-finding-conf">máx. {c["max"]:.1f} %</span></span>'
            for label, c in sorted(counts.items(), key=lambda kv: -kv[1]["max"])
        )
        st.markdown(f'<div class="pt-findings">Hallazgos: {chips}</div>', unsafe_allow_html=True)
    else:
        st.info(
            f"Ninguna región alcanzó la confianza mínima ({thr_text(items, thr)}). Revisa las regiones "
            "descartadas: puedes incluir manualmente las que consideres hallazgos reales.",
        )

    confs = [r["confidence"] for r in included]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Regiones analizadas", len(items))
    m2.metric("En el reporte", len(included),
              help=f"Regiones con {thr_text(items, thr)}, más las incluidas manualmente, "
                   "menos las quitadas.")
    m3.metric("Confianza promedio", f"{sum(confs) / len(confs):.1f} %" if confs else "—")
    m4.metric("Tipo de parásito", res["parasite"])

    cols = st.columns(3)
    for i, r in enumerate(shown):
        with cols[i % 3]:
            result_card(r, thr, rid)

    pending = [r for r in discarded if r not in manual]
    if pending:
        label = f"Regiones descartadas ({len(pending)}) · fondo o por debajo de {thr_text(items, thr)}"
        with st.expander(label, expanded=False):
            st.caption(
                "Suelen ser detritus u objetos que el modelo no reconoce con seguridad. "
                "Pulsa **Incluir en el reporte** en las que consideres hallazgos reales: se agregan a la "
                "imagen de salida y al CSV."
            )
            dcols = st.columns(4)
            for i, r in enumerate(pending):
                with dcols[i % 4].container(border=True):
                    st.image(r["crop"], use_column_width=True)
                    if r.get("background"):
                        txt = (f'Región {r["n"]} · <b>fondo</b> ({r["bg_prob"]:.1f} %) · '
                               f'posible {html_name(r["label"])} ({r["confidence"]:.1f} %)')
                    else:
                        txt = f'Región {r["n"]} · {html_name(r["label"])} · {r["confidence"]:.1f} %'
                    st.markdown(f'<div class="pt-alt">{txt}</div>', unsafe_allow_html=True)
                    st.button("➕ Incluir en el reporte", key=f"inc_{rid}_{r['n']}",
                              on_click=_set_manual, args=(rid, r["n"], True),
                              use_container_width=True)

    with st.spinner("Generando imagen de salida…"):
        preview, full = get_report(res, included, img_path, thr)

    st.write("")
    left, right = st.columns([1.5, 1])
    with left:
        st.markdown("**Imagen de salida**")
        st.image(preview, use_column_width=True)
    with right:
        st.markdown("**Resumen del reporte**")
        df = pd.DataFrame([
            {
                "Región": r["n"],
                "Clasificación": plain_name(r["label"]),
                "Confianza (%)": r["confidence"],
                "Nivel": conf_level(r["confidence"])[0],
                "Método": r.get("method", ""),
                "Inclusión": "Automática" if reported(r, thr) else "Manual",
            }
            for r in included
        ], columns=["Región", "Clasificación", "Confianza (%)", "Nivel", "Método", "Inclusión"])
        st.dataframe(df, hide_index=True, use_container_width=True)

        base = os.path.splitext(img_name or "muestra")[0]
        st.download_button(
            "⬇️  Descargar imagen (alta resolución)", data=full,
            file_name=f"parasitech_{base}.jpg", mime="image/jpeg", use_container_width=True,
        )
        csv = df.assign(Tipo=res["parasite"], Imagen=img_name).to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "⬇️  Descargar resultados (CSV)", data=csv,
            file_name=f"parasitech_{base}.csv", mime="text/csv", use_container_width=True,
        )


def same_regions(a, b, tol):
    """Compara dos firmas de análisis con tolerancia en píxeles (redondeos del editor)."""
    if a[:2] != b[:2] or len(a[2]) != len(b[2]):
        return False
    return all(abs(x - y) <= tol for ba, bb in zip(a[2], b[2]) for x, y in zip(ba, bb))


def disclaimer():
    st.markdown(
        '<div class="pt-disclaimer"><span>⚠️</span><div><b>Herramienta de apoyo.</b> '
        f'{DISCLAIMER} No reemplaza el examen microscópico ni el criterio del profesional '
        'de laboratorio.</div></div>',
        unsafe_allow_html=True,
    )


def footer():
    year = date.today().year
    st.markdown(
        f"""
        <div class="pt-footer">
          © 2024–{year} ParasiTech · Todos los derechos reservados<br>
          Desarrollado por
          <a href="https://orcid.org/0009-0001-9428-4192" target="_blank">Jader Muñoz</a>,
          <a href="https://orcid.org/0000-0003-3538-6313" target="_blank">Reinel Vasquez</a> y
          <a href="https://orcid.org/0000-0003-1548-942X" target="_blank">Rubiel Vargas</a><br>
          Financiado por la «Implementación del Proyecto Jóvenes Investigadores e Innovadores
          en el Departamento del Cauca» BPIN 2020000100043
        </div>
        """,
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------- #
# Aplicación
# --------------------------------------------------------------------------- #
def main():
    st.markdown(CSS, unsafe_allow_html=True)
    parasite, img_path, img_name, analyze, cfg = sidebar()
    header(parasite)
    disclaimer()

    if img_path is None:
        empty_state()
        footer()
        return

    try:
        im = CachedImageManager(img_path, 0)
    except Exception:
        st.error("No se pudo abrir la imagen. Verifica que sea un archivo PNG o JPG válido.")
        footer()
        return

    c_info, c_size = st.columns([3, 2], vertical_alignment="center")
    with c_size:
        size_name = st.radio(
            "Tamaño de la imagen", list(CANVAS_SIZES), index=1, horizontal=True,
            key="canvas_size",
        )
    with c_info:
        if load_field(img_path)[1]:
            st.caption("🔬 Se detectó el campo del ocular y se eliminó automáticamente "
                       "el área que lo rodea.")
    side = CANVAS_SIZES[size_name]
    resized_img = im.resizing_img(side, side)
    rw, rh = im._img.width / resized_img.width, im._img.height / resized_img.height
    auto = cfg["mode"] == "Automático"

    if parasite == "Helminto":
        st.info(
            "Los modelos de helmintos se entrenaron con imágenes de cámara de microscopio. "
            "En fotografías tomadas con celular a través del ocular su sensibilidad es menor: "
            "revisa la imagen completa y agrega a mano los huevos que no se marquen.", icon="ℹ️",
        )

    dets = None
    if auto:
        try:
            with st.spinner(f"Buscando estructuras con el detector de {parasite.lower()}s…"):
                dets = auto_detections(img_path, parasite)
        except Exception as e:
            print(f"[ParasiTech] Error en el detector de {parasite}: {e}")
            st.error(f"El detector de {parasite.lower()}s no está disponible en este momento. "
                     "Puedes usar el modo manual.")
            dets = []
        im._rects = [{"left": d["box"][0], "top": d["box"][1], "width": d["box"][2] - d["box"][0],
                      "height": d["box"][3] - d["box"][1], "label": ""} for d in dets]
        n = len(dets)
        st.markdown(f"**El detector encontró {n} estructura{'s' if n != 1 else ''}**")
        if n:
            st.caption(
                "Pulsa **Analizar muestra** para ver los resultados. Antes puedes quitar un "
                "recuadro (selecciónalo y pulsa *Quitar seleccionado*), moverlo o agregar otro "
                "con **+ Agregar recuadro**: los recuadros nuevos o movidos los clasifica el "
                "clasificador."
            )
        else:
            st.caption("No se encontraron estructuras. Puedes agregar recuadros a mano con "
                       "**+ Agregar recuadro**.")
        canvas_key = "auto-" + hashlib.md5(repr((img_path, side, parasite)).encode()).hexdigest()[:12]
    else:
        st.markdown("**Marca las regiones a analizar**")
        st.caption(
            "Pulsa **+ Agregar recuadro**, arrástralo sobre cada estructura y ajusta su tamaño "
            "desde las esquinas. Puedes marcar varias regiones a la vez."
        )
        canvas_key = "manual-" + hashlib.md5(f"{img_path}|{side}".encode()).hexdigest()[:12]

    initial = im.get_resized_rects()
    rects = st_img_label(resized_img, box_color=BOX_COLOR, rects=initial, key=canvas_key)

    # Firma en coordenadas de la imagen original (no cambia al cambiar el tamaño del editor)
    sig = (img_path, parasite, tuple(
        tuple(int(v * f) for v, f in zip(rect_to_box(r), (rw, rh, rw, rh))) for r in rects
    ))

    if analyze:
        if not rects:
            st.warning("No hay regiones para analizar. Agrega al menos un recuadro.", icon="✏️")
        else:
            try:
                with st.spinner(f"Cargando el clasificador de {parasite.lower()}s…"):
                    get_classifier(parasite)
            except Exception as e:
                print(f"[ParasiTech] Error cargando el clasificador de {parasite}: {e}")
                st.error(f"El clasificador de {parasite.lower()}s no está disponible en este "
                         "momento. Intenta de nuevo en unos minutos.")
            else:
                run_analysis(im, rects, parasite, resized_img, sig, dets if auto else None)

    res = st.session_state.get("results")
    if res and res["sig"][0] == img_path:
        st.divider()
        tol = 0.01 * max(im._img.size)
        show_results(res, img_name, img_path, stale=not same_regions(res["sig"], sig, tol),
                     thr=cfg["thr"])

    footer()


main()
