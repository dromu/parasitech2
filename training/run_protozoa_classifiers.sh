#!/usr/bin/env bash
# Genera los recortes y entrena todos los clasificadores de la rama Protozoos.
#
#   bash run_protozoa_classifiers.sh
#   FOLDS="0" bash run_protozoa_classifiers.sh
#
# Variables opcionales:
#   HN_DETECTOR  detector del que se sacan los "fondos difíciles" (ablación A1).
#                Por defecto runs/protozoa/yolo11s_1280 si existe.
#   BEST         clasificador sobre el que se corren las ablaciones A1.
set -euo pipefail
cd "$(dirname "$0")"
FOLDS=${FOLDS:-"0 1 2 3 4"}
HN_DETECTOR=${HN_DETECTOR:-runs/protozoa/yolo11s_1280}
BEST=${BEST:-convnext_tiny.fb_in22k_ft_in1k}

# 1) Recortes (parásitos, fondo aleatorio y, si hay detector, fondo difícil)
if [ ! -f work/protozoa/crops/manifest.csv ]; then
  if [ -d "$HN_DETECTOR" ]; then
    python make_crops.py --hard-negatives "$HN_DETECTOR"
  else
    echo "Aviso: no existe $HN_DETECTOR; se generan recortes sin fondo difícil."
    python make_crops.py
  fi
fi

done_run() { [ -f "runs/protozoa_cls/$1/fold$2/metrics.json" ]; }

# 2) Comparación de arquitecturas (C2), todas con clase "fondo"
for f in $FOLDS; do
  done_run resnet50 "$f"              || python train_classifier.py --model resnet50.a1_in1k --fold "$f"
  done_run tf_efficientnetv2_s "$f"   || python train_classifier.py --model tf_efficientnetv2_s.in21k_ft_in1k --fold "$f" --img-size 384 --batch 32
  done_run convnext_tiny "$f"         || python train_classifier.py --model convnext_tiny.fb_in22k_ft_in1k --fold "$f"
  done_run vit_small_patch16_224 "$f" || python train_classifier.py --model vit_small_patch16_224.augreg_in21k_ft_in1k --fold "$f"
done

# 3) Ablación A1 sobre el clasificador elegido: sin fondo y con fondo difícil
B=${BEST%%.*}
for f in $FOLDS; do
  done_run "${B}_nobg" "$f" || python train_classifier.py --model "$BEST" --fold "$f" --no-background
  if grep -q ",hard," work/protozoa/crops/manifest.csv; then
    done_run "${B}_hn" "$f" || python train_classifier.py --model "$BEST" --fold "$f" --hard-negatives --tag hn
  fi
done

python evaluate_classification.py --branch protozoa
