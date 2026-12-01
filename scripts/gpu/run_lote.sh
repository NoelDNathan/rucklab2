#!/usr/bin/env bash
# Lote grande de render + detector entrenado a fondo, en GPU. Desde la raíz del repo, tras setup.sh:
#   N=60 P=3 MODELO=yolo11m.pt EPOCAS=60 IMGSZ=1280 bash scripts/gpu/run_lote.sh
# Reanudable: si se corta, vuelve a lanzarlo y sigue donde iba.
set -euo pipefail
# shellcheck disable=SC1091
source .venv/bin/activate
export RUCKSIM_RENDER_DEVICE=GPU RUCKSIM_TORCH_DEVICE=0
N=${N:-60}                 # secuencias de 60 s (cada una aporta 120 frames a 2 fps)
W=${W:-1920}; H=${H:-1080} # resolución del render
SAMPLES=${SAMPLES:-32}
MODELO=${MODELO:-yolo11m.pt}
EPOCAS=${EPOCAS:-60}
IMGSZ=${IMGSZ:-1280}
BATCH=${BATCH:-16}

# 1) clip de validación (el mismo partido que en el informe: partido_s0, frames 840–1440)
#    (en paralelo con el lote: el render deja la GPU casi parada)
if [ ! -f outputs/render/partido_s0_f840/render_meta.json ]; then
  ( python -m rucksim.pipeline configs/scenarios/partido.yaml --seed 0 --out outputs/partido_s0 &&
    python -m rucksim.blender.render_seq outputs/partido_s0 --out outputs/render/partido_s0_f840 \
      --start 840 --end 1440 --seed 3 --width "$W" --height "$H" --samples "$SAMPLES" ) > outputs/val.log 2>&1 &
fi
# 2) lote de entrenamiento (semillas distintas de las del lote de CPU). El render deja la GPU casi
#    parada (lo frena la CPU por frame), así que se reparte en P procesos en paralelo.
P=${P:-3}
for k in $(seq 0 $((P - 1))); do
  python -m rucksim.blender.batch --out "outputs/det_v2/p$k" --n $(( (N + P - 1) / P )) --seconds 60 --fps-out 2 \
      --width "$W" --height "$H" --samples "$SAMPLES" --seed0 $((1000 * (k + 1))) > "outputs/det_v2_p$k.log" 2>&1 &
done
wait
# 3) detector entrenado a fondo (sin congelar), con efectos de móvil
python -m tracking_lab.train_detector --renders outputs/det_v2/p*/renders --val outputs/render/partido_s0_f840 \
    --model "$MODELO" --epochs "$EPOCAS" --imgsz "$IMGSZ" --batch "$BATCH" --phone-aug \
    --name "$(basename "$MODELO" .pt)_${IMGSZ}" --device 0 --workers 8 --out outputs/det_train_gpu
# 4) lo que hay que traer de vuelta: pesos y métricas (pequeños)
mkdir -p resultados_gpu
cp outputs/det_train_gpu/*/weights/best.pt "resultados_gpu/$(basename "$MODELO" .pt)_${IMGSZ}_best.pt"
cp outputs/det_train_gpu/calidad_afinado_*.json resultados_gpu/
echo "Hecho. Pesos y métricas en resultados_gpu/"
