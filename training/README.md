# Entrenamiento de modelos de ParasiTech

Pipeline para entrenar y comparar detectores y clasificadores, y generar las
tablas del artículo. Esta carpeta es independiente de la app: tiene su propio
`requirements.txt` y no se instala en Streamlit Cloud.

Cubre la **rama Protozoos** (ParasitoBank) y la **rama Helmintos**
(Chula-ParasiteEgg-11, con prueba externa en ParasitoBank).

## 1. Instalación (equipo con GPU)

```bash
python -m venv .venv-train && source .venv-train/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r training/requirements.txt
```

## 2. Datos: rama Protozoos

```bash
cd training
python prepare_protozoa.py --ann /ruta/ParasitoBank.json --images /ruta/imagenes_parasitobank
```

Qué hace:

| Paso | Detalle |
|---|---|
| Clases | 7 protozoos: *Blastocystis*, *Chilomastix*, *Endolimax nana*, *Entamoeba coli*, *E. hartmanni*, *Giardia*, *Iodamoeba* |
| Excluidas | Complejo *Entamoeba* y coccidias: se quita la **imagen completa** (si solo se borra el recuadro, el detector aprende ese quiste como fondo) |
| Helmintos | Las imágenes con helmintos no se usan para entrenar: quedan como **campos negativos** para medir falsos positivos |
| Casi duplicados | Se agrupan por similitud (dHash) para que no queden repartidos entre entrenamiento y prueba. Si tienen el dato de la muestra o lámina, pásenlo con `--groups-csv` (columnas `file_name,group`) |
| Particiones | 5 particiones estratificadas por clase y agrupadas. En cada una: `train` (≈72 %), `val` interna (≈8 %, para elegir el checkpoint y el umbral) y `test` (20 %, lo que se reporta) |
| Salidas | `work/protozoa/coco/` (evaluación común), `work/protozoa/yolo/` (Ultralytics), `splits.csv` y `fold_class_counts.csv` (tabla de datos del artículo) |

## 3. Detectores (C1, A2)

```bash
FOLDS="0" bash run_protozoa_detectors.sh   # primero una partición, para revisar
bash run_protozoa_detectors.sh             # todas
```

| Modelo | Script | Entrada | Lote (RTX 3090) |
|---|---|---|---|
| YOLO11-s | `train_yolo.py --model yolo11s.pt` | 1280 | 16 |
| YOLO11-m | `train_yolo.py --model yolo11m.pt` | 1280 | 8 |
| RT-DETR-L | `train_yolo.py --model rtdetr-l.pt` | 1280 | 4 |
| Faster R-CNN R50-FPN v2 | `train_frcnn.py` | 1333 | 4 |
| YOLO11-s (ablación A2) | `train_yolo.py --model yolo11s.pt --imgsz 640` | 640 | 32 |

Cada corrida guarda en `runs/protozoa/<modelo>/fold<k>/` los pesos, `meta.json`
(tiempos, parámetros) y predicciones COCO de `val`, `test` y campos negativos.
Todas se evalúan con el **mismo código** (`det_metrics.py`, pycocotools), no con
las métricas internas de cada librería, para que la comparación sea justa.

`evaluate_detection.py` genera en `results/protozoa/`:

- `detection_summary.md / .csv`: media ± desviación entre particiones de
  mAP@0.5, mAP@0.5:0.95, **mAP sin especie** (¿encontró
  el parásito aunque se equivoque de especie? Si es mucho mayor que el mAP normal,
  apoya el enfoque de dos etapas), precisión, sensibilidad, F1, sensibilidad por
  imagen, especificidad y falsos positivos por imagen en campos negativos, y
  tiempo por imagen en CPU.
- `detection_ap50_per_class.csv`: AP@0.5 por especie.
- El umbral de confianza para precisión / sensibilidad / F1 se elige en la
  validación interna (máximo F1) y se aplica al test.

## Con dos GPUs (en paralelo)

`run_protozoa_2gpus.sh` hace toda la rama Protozoos usando las dos GPUs a la vez:
un entrenamiento distinto en cada una, con una **cola compartida**. Cada GPU toma
la siguiente corrida pendiente apenas termina la anterior, así ninguna queda
ociosa (los modelos más lentos van primero para que terminen a la par).

```bash
DRY_RUN=1 bash run_protozoa_2gpus.sh     # ver la lista de corridas sin entrenar
bash run_protozoa_2gpus.sh               # todo: detectores -> recortes -> clasificadores
```

| Fase | Qué hace |
|---|---|
| 1 | 25 corridas de detectores repartidas entre las dos GPUs |
| 2 | Evalúa detectores y genera los recortes **una sola vez** (el fondo difícil necesita las 5 particiones del detector) |
| 3 | 30 corridas de clasificadores (incluida la ablación A1) repartidas entre las dos GPUs |
| 4 | Evalúa clasificadores |

- Avance en pantalla: qué GPU empieza o termina cada corrida. El detalle de
  cada una queda en `logs/protozoa/<corrida>.log` (por ejemplo
  `tail -f logs/protozoa/yolo11m_1280_f2.log`).
- Si una corrida falla (por ejemplo, falta de memoria), la otra GPU sigue
  trabajando, la fase termina avisando cuáles fallaron (`logs/protozoa/fallidos.txt`)
  y el script se detiene antes de la siguiente fase. Al relanzarlo se saltan las
  corridas ya terminadas.
- Variables: `GPUS="0 1"`, `FOLDS`, `WORKERS` (6 por entrenamiento por defecto;
  bájalo si el equipo tiene menos de 12 núcleos), `BEST`, `HN_DETECTOR`.
- Los tiempos en CPU que se miden al final de cada corrida quedan afectados por
  el otro entrenamiento en curso. Para la comparación C6 del artículo conviene
  volver a medirlos con el equipo libre.
- `run_parallel.sh` es genérico: recibe un archivo de trabajos
  (`<nombre> <comando>` por línea) y sirve también para la rama Helmintos.

## Seguimiento con TensorBoard

Todos los entrenamientos guardan sus curvas en la carpeta de cada corrida
(`runs/<rama>/<modelo>/fold<k>/` y `runs/<rama>_cls/<modelo>/fold<k>/`):

| Modelos | Curvas |
|---|---|
| YOLO11 / RT-DETR | pérdidas, mAP@0.5, mAP@0.5:0.95, precisión, sensibilidad y tasa de aprendizaje (registro nativo de Ultralytics) |
| Faster R-CNN | pérdida total y por componente cada 20 iteraciones, tasa de aprendizaje, pérdida por época y mAP@0.5 de validación |
| Clasificadores | pérdida cada 20 iteraciones, tasa de aprendizaje, pérdida por época, F1 macro y exactitud de validación |

Abrir TensorBoard (en otra terminal, mientras se entrena):

```bash
tensorboard --logdir training/runs --port 6006
```

y entrar a http://localhost:6006. Para ver solo un modelo:
`--logdir training/runs/protozoa/yolo11s_1280`. Si el equipo con GPU es remoto,
desde tu computador: `ssh -L 6006:localhost:6006 usuario@servidor` y luego
abrir http://localhost:6006.

`train_yolo.py` activa la opción `tensorboard` en la configuración global de
Ultralytics (`yolo settings`), que queda activada para otros proyectos en ese
equipo; se desactiva con `yolo settings tensorboard=False`.

## 4. Clasificadores (C2, A1, A5)

```bash
bash run_protozoa_classifiers.sh
```

1. `make_crops.py` genera los recortes de cada parásito (con 15 % de contexto),
   recortes de **fondo** aleatorio dentro del campo y, si ya existe un detector,
   **fondo difícil**: detecciones de ese detector que no coinciden con ningún
   parásito (se usan las predicciones fuera de partición, `pred_test.json`).
2. `train_classifier.py` entrena con timm (7 protozoos + fondo):

| Modelo (timm) | Entrada |
|---|---|
| `resnet50.a1_in1k` | 224 |
| `tf_efficientnetv2_s.in21k_ft_in1k` | 384 |
| `convnext_tiny.fb_in22k_ft_in1k` | 224 |
| `vit_small_patch16_224.augreg_in21k_ft_in1k` | 224 |

   Muestreo balanceado por clase, AdamW con coseno, *label smoothing*, **50 épocas
   completas, sin parada temprana**; se guarda la mejor época según el F1 macro de
   la validación interna (`best_epoch` queda en `metrics.json`), y *temperature scaling* para la calibración.
3. Ablación A1 sobre el clasificador elegido (`BEST=...`): sin clase fondo
   (`--no-background`) y con fondo difícil (`--hard-negatives`).
4. `evaluate_classification.py` genera `classification_summary.md / .csv`,
   F1 por clase y matrices de confusión sumadas.

## Rama Helmintos (Chula-ParasiteEgg-11)

Se entrenan los mismos **4 detectores** y **4 clasificadores** (11 especies + fondo)
que en protozoos, con **1 semilla** (8 corridas en total), repartidos en las dos GPUs.

```bash
python prepare_helminths.py \
    --train-ann /ruta/chula/labels.json --train-images /ruta/chula/imagenes_entrenamiento \
    --test-ann /ruta/chula/test_labels_200.json --test-images /ruta/chula/imagenes_prueba \
    --pb-ann /ruta/ParasitoBank.json --pb-images /ruta/ParasitoBank/imagenes
nohup bash run_helminths_2gpus.sh > logs_helminths_total.txt 2>&1 &
```

| Conjunto | Origen | Uso |
|---|---|---|
| Entrenamiento / validación interna (10 %) | `labels.json` de Chula (11.000 imágenes) | Entrenar y elegir checkpoint y umbral |
| Prueba | `test_labels_200.json` de Chula (2.200 imágenes) | Métricas principales |
| Prueba externa | ParasitoBank: *Ascaris*, *Taenia*, *Trichuris* | Generalización a fotos por ocular de otro laboratorio |
| Especie no vista | ParasitoBank: *Strongyloides* | ¿El modelo la ignora o la confunde con otra especie? |
| Campos negativos | ParasitoBank sin helmintos (campos de protozoos) | Falsos positivos |

- Las imágenes se reducen **una vez** a 1024 px de lado mayor (con sus recuadros;
  se respeta la orientación EXIF con que se anotaron). El detector entrena a 640 px.
| Modelo | Entrada | Épocas | Lote |
|---|---|---|---|
| YOLO11-s, YOLO11-m | 640 | 100 (paciencia 40) | 32 |
| RT-DETR-L | 640 | 100 (paciencia 40) | 16 |
| Faster R-CNN R50-FPN v2 | 640 (lado mayor ≤ 1024) | 12 (con ~10.000 imágenes, ≈ 12.000 pasos) | 8 |
| ResNet-50, ConvNeXt-T, ViT-S | 224 | 50 | 64 |
| EfficientNetV2-S | 384 | 50 | 32 |

- Los clasificadores usan 1 recorte de fondo aleatorio por imagen. Como nada depende
  de un detector previo, detectores y clasificadores comparten la misma cola.
- Otra semilla: `SEED=1 bash run_helminths_2gpus.sh` (se guarda en `fold0_seed1`).
- Tablas en `results/helminths/`: `detection_summary.md`, `detection_external.md`
  (prueba externa por especie y especie no vista), `classification_summary.md` y
  `classification_external.md`.

## Revisión de parásitos sin anotar

Si en ParasitoBank quedaron parásitos sin anotar, el detector los "encuentra"
y se cuentan como falsos positivos (y en el entrenamiento se aprenden como
fondo). Para corregirlo, después de entrenar los detectores:

```bash
python review_unannotated.py                 # busca candidatos y crea review/protozoa/revision.html
```

- Candidatos: detecciones con confianza ≥ 0,3 que no coinciden con ningún
  recuadro anotado, combinando todos los detectores (predicciones fuera de
  partición). Primero aparecen los que marcaron **varios detectores a la vez**.
- `revision.html` se abre en el navegador, sin internet. Por cada candidato
  muestra el objeto ampliado y su contexto en el campo. Atajos: `1` parásito
  (con la especie en la lista), `2` detritus, `3` dudoso, `↑`/`↓` moverse.
  Lo revisado se guarda solo en el navegador; al terminar, **Descargar decisiones.csv**.

```bash
python apply_review.py --ann /ruta/ParasitoBank.json --decisions ~/Descargas/decisiones.csv \
    --out /ruta/ParasitoBank_revisado.json
```

- Agrega un recuadro por cada "parásito" (con `"source": "revision_parasitech"`),
  sin modificar el JSON original.
- Escribe `results/protozoa/revision_anotaciones.md`: porcentaje de candidatos que
  eran parásitos reales, según cuántos detectores coincidían y según la especie
  (dato para el artículo).
- Para reentrenar con las anotaciones corregidas, vuelve a correr
  `prepare_protozoa.py --ann /ruta/ParasitoBank_revisado.json ...` en una copia
  limpia de `work/` y `runs/` (o guarda las anteriores para comparar antes y después).

## 5. Correspondencia con el artículo

| Comparación | Qué corre | Tabla |
|---|---|---|
| C1 Detectores | `run_protozoa_detectors.sh` | `detection_summary.md` |
| A2 Resolución | `yolo11s_640` vs `yolo11s_1280` | `detection_summary.md` |
| S2 Falsos positivos en campos sin protozoos | columnas `neg_*` | `detection_summary.md` |
| C2 Clasificadores | `run_protozoa_classifiers.sh` | `classification_summary.md` |
| A1 Clase fondo | `<modelo>_nobg` vs `<modelo>` vs `<modelo>_hn` | `classification_summary.md` |
| A5 Calibración | columnas `ECE` y `ECE_calibrated` | `classification_summary.md` |
| C6 Tiempo en CPU | `cpu_s_per_image`, `cpu_s_per_crop` | ambas |

Pendiente para las siguientes etapas: dos etapas (A+B),
inferencia por mosaicos (SAHI), línea base con los modelos actuales y pruebas
estadísticas entre modelos.

## Licencias

- ParasitoBank: CC BY 4.0.
- Ultralytics (YOLO11, RT-DETR): AGPL-3.0. Si ParasiTech se comercializa, hay
  que revisar esta dependencia (ver la discusión en el plan del artículo).
- torchvision (Faster R-CNN) y timm: licencias permisivas (BSD / Apache-2.0).
