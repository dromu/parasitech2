#!/usr/bin/env bash
# Rama Protozoos completa repartida entre dos GPUs (opción 1: un entrenamiento por GPU).
#
#   bash run_protozoa_2gpus.sh
#
# Fases (cada una espera a que la anterior termine en ambas GPUs):
#   1. Detectores: 25 corridas (4 modelos × 5 particiones + ablación 640 px)
#   2. Evaluación de detectores y generación ÚNICA de los recortes
#      (el fondo difícil necesita las 5 particiones del detector terminadas)
#   3. Clasificadores: 20 corridas + ablación A1 (10)
#   4. Evaluación de clasificadores
#
# Variables opcionales:
#   GPUS="0 1"        GPUs a usar
#   FOLDS="0 1 2 3 4" particiones
#   WORKERS=6         procesos de carga de datos por entrenamiento (2 entrenamientos a la vez)
#   BEST=convnext_tiny.fb_in22k_ft_in1k   clasificador para la ablación A1
#   HN_DETECTOR=runs/protozoa/yolo11s_1280 detector para el fondo difícil
#   DRY_RUN=1         solo muestra los trabajos, no entrena
#
# Si se interrumpe, al relanzarlo se saltan las corridas ya terminadas.
# Los logs de cada corrida quedan en logs/protozoa/<nombre>.log
set -euo pipefail
cd "$(dirname "$0")"
export GPUS=${GPUS:-"0 1"}
FOLDS=${FOLDS:-"0 1 2 3 4"}
W=${WORKERS:-6}
BEST=${BEST:-convnext_tiny.fb_in22k_ft_in1k}
HN_DETECTOR=${HN_DETECTOR:-runs/protozoa/yolo11s_1280}
LOGS=logs/protozoa
mkdir -p "$LOGS"

det_done() { [ -f "runs/protozoa/$1/fold$2/meta.json" ]; }
cls_done() { [ -f "runs/protozoa_cls/$1/fold$2/metrics.json" ]; }

run_jobs() {  # $1 = archivo de trabajos
  local n; n=$(grep -c . "$1" || true)
  if [ "$n" -eq 0 ]; then echo "  (nada pendiente)"; return 0; fi
  if [ "${DRY_RUN:-0}" = 1 ]; then sed 's/^/  /' "$1"; return 0; fi
  bash run_parallel.sh "$1" "$LOGS"
}

# ---------------------------------------------------------------- Fase 1
echo "== Fase 1: detectores =="
J=$LOGS/jobs_detectores.txt; : > "$J"
# Los más lentos primero, para que las dos GPUs terminen a la par
for f in $FOLDS; do det_done rtdetr-l_1280 "$f"    || echo "rtdetr-l_1280_f$f python train_yolo.py --model rtdetr-l.pt --fold $f --imgsz 1280 --batch 4 --workers $W" >> "$J"; done
for f in $FOLDS; do det_done frcnn_r50v2_1333 "$f" || echo "frcnn_r50v2_1333_f$f python train_frcnn.py --fold $f --batch 4 --workers $W" >> "$J"; done
for f in $FOLDS; do det_done yolo11m_1280 "$f"     || echo "yolo11m_1280_f$f python train_yolo.py --model yolo11m.pt --fold $f --imgsz 1280 --batch 8 --workers $W" >> "$J"; done
for f in $FOLDS; do det_done yolo11s_1280 "$f"     || echo "yolo11s_1280_f$f python train_yolo.py --model yolo11s.pt --fold $f --imgsz 1280 --batch 16 --workers $W" >> "$J"; done
for f in $FOLDS; do det_done yolo11s_640 "$f"      || echo "yolo11s_640_f$f python train_yolo.py --model yolo11s.pt --fold $f --imgsz 640 --batch 32 --workers $W" >> "$J"; done
run_jobs "$J"

# ---------------------------------------------------------------- Fase 2
echo "== Fase 2: evaluación de detectores y recortes =="
if [ "${DRY_RUN:-0}" != 1 ]; then
  python evaluate_detection.py --branch protozoa
  if [ ! -f work/protozoa/crops/manifest.csv ]; then
    if [ -d "$HN_DETECTOR" ]; then
      python make_crops.py --hard-negatives "$HN_DETECTOR"
    else
      echo "Aviso: no existe $HN_DETECTOR; recortes sin fondo difícil."
      python make_crops.py
    fi
  fi
fi

# ---------------------------------------------------------------- Fase 3
echo "== Fase 3: clasificadores =="
J=$LOGS/jobs_clasificadores.txt; : > "$J"
B=${BEST%%.*}
for f in $FOLDS; do
  cls_done tf_efficientnetv2_s "$f"   || echo "tf_efficientnetv2_s_f$f python train_classifier.py --model tf_efficientnetv2_s.in21k_ft_in1k --fold $f --img-size 384 --batch 32 --workers $W" >> "$J"
  cls_done vit_small_patch16_224 "$f" || echo "vit_small_patch16_224_f$f python train_classifier.py --model vit_small_patch16_224.augreg_in21k_ft_in1k --fold $f --workers $W" >> "$J"
  cls_done convnext_tiny "$f"         || echo "convnext_tiny_f$f python train_classifier.py --model convnext_tiny.fb_in22k_ft_in1k --fold $f --workers $W" >> "$J"
  cls_done resnet50 "$f"              || echo "resnet50_f$f python train_classifier.py --model resnet50.a1_in1k --fold $f --workers $W" >> "$J"
done
for f in $FOLDS; do
  cls_done "${B}_nobg" "$f" || echo "${B}_nobg_f$f python train_classifier.py --model $BEST --fold $f --no-background --workers $W" >> "$J"
  if [ "${DRY_RUN:-0}" = 1 ] || grep -q ",hard," work/protozoa/crops/manifest.csv 2>/dev/null; then
    cls_done "${B}_hn" "$f" || echo "${B}_hn_f$f python train_classifier.py --model $BEST --fold $f --hard-negatives --tag hn --workers $W" >> "$J"
  fi
done
run_jobs "$J"

# ---------------------------------------------------------------- Fase 4
echo "== Fase 4: evaluación de clasificadores =="
[ "${DRY_RUN:-0}" = 1 ] || python evaluate_classification.py --branch protozoa
echo "Listo. Tablas en results/protozoa/"
