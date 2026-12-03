#!/usr/bin/env bash
# Tanda 3 en GPU: simulación estilo Veo (como el vídeo real) y RF-DETR afinado con ella.
# Desde la raíz del repo, tras setup.sh:   P=6 N=60 bash scripts/gpu/run_tanda3.sh
# Reanudable (el lote salta lo ya renderizado). Al final deja resultados_gpu/tanda3_* para bajar.
# Nada del vídeo real del usuario viene a esta máquina: la evaluación se hace en la sesión.
#
#   1) lote: N secuencias de 30 s a 2 fps, 1280×720, personas MPFB, estilo veo (cámara en el medio campo a 3,5–6 m
#      de alto y 2,5–6 m tras la banda, plano abierto, 720p muy comprimido, césped artificial, campos pequeños);
#   2) conjunto COCO (6 secuencias enteras para validar; sin caja los jugadores con menos de MINVIS visible, como en el
#      etiquetado real) y RF-DETR-M afinado a 960 px desde los pesos COCO;
#   3) empaquetado: pesos, registros y una muestra de frames.
set -uo pipefail
# shellcheck disable=SC1091
source .venv/bin/activate
export RUCKSIM_RENDER_DEVICE=GPU RUCKSIM_TORCH_DEVICE=0
P=${P:-7}; N=${N:-60}; EP=${EP:-15}; MINVIS=${MINVIS:-0.5}   # 7 renders MPFB como mucho en una 4090
O=outputs/tanda3
R=resultados_gpu
mkdir -p $O/logs $R
date +%s > $O/t0
export PATH="$HOME/.local/bin:$PATH"
command -v gcc >/dev/null || (timeout 120 apt-get update -q; timeout 300 apt-get install -y -q gcc) > $O/logs/apt_gcc.log 2>&1
uv pip install "rfdetr[train,loggers]" > $O/logs/pip_rfdetr.log 2>&1

# 1) render en paralelo: P procesos con el mismo plan, cada uno su parte
for k in $(seq 0 $((P - 1))); do
  python -m rucksim.blender.batch --out $O/lote --n "$N" --seconds 30 --fps-out 2 --width 1280 --height 720 \
    --samples 16 --seed0 3000 --personas mpfb --estilo veo --worker "$k/$P" > $O/logs/lote_$k.log 2>&1 &
done
wait
date +%s > $O/t_render
ls -d $O/lote/renders/*/labels_yolo | wc -l > $O/logs/n_renders.txt

# 2) entrenamiento
python -m tracking_lab.train_rfdetr --renders "$O/lote/renders/*" --data $O/coco --out $O/rfdetr \
  --epochs "$EP" --batch 8 --accum 2 --min-vis "$MINVIS" > $O/logs/rfdetr.log 2>&1
date +%s > $O/t_train

# 3) empaquetado
cp $O/rfdetr/checkpoint_best_total.pth $R/tanda3_rfdetr_veo_best.pth 2>/dev/null || \
  cp "$(ls -t $O/rfdetr/*.pth | head -1)" $R/tanda3_rfdetr_veo_best.pth
cp $O/rfdetr/*.json $O/rfdetr/*.txt $O/rfdetr/*.csv $R/ 2>/dev/null
tar czf $R/tanda3_logs.tgz $O/logs $O/t0 $O/t_render $O/t_train $O/lote/plan.json
tar czf $R/tanda3_muestra.tgz $(ls $O/coco/valid/*.jpg | head -40) $O/coco/valid/_annotations.coco.json
# datos pequeños de cada render (cajas con visibilidad, táctica, cámara): para reetiquetar sin volver a renderizar
(cd $O/lote/renders && tar czf ../../../../$R/tanda3_renders_meta.tgz */boxes.npz */tactical.* */camera.npz */render_meta.json)
tar cf $R/tanda3_coco.tar -C $O coco/train coco/valid lote/plan.json
echo "tanda3 terminada"
