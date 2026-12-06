#!/usr/bin/env bash
# Tanda 6 en GPU (centro de datos): re-ID entre compañeros con vídeo real SIN etiquetas + detecciones y embeddings de
# los clips sintéticos para elegir cortes y unión en la simulación.
#
# La sesión sube a `entrada/` (en piezas `.cMMM` de 90 MB, `subir_trozos.py`) y deja `entrada/listo`:
#   videos.tar   santboi1_720.mp4 santboi2_720.mp4 daventry_720.mp4 prueba1_resto_a.mp4 prueba1_resto_b.mp4
#                (vídeos privados del usuario: solo en centros de datos; se borran al destruir la máquina)
#   sim.tar      los 8 clips de la tanda 4: <clip>/video.mp4
#   real.tar     prueba1-corte/frames30 + dets30_rfdetr.npy + lines.json (solo para EMBEBER; el GT no viene)
#   clean.pt     re-ID de octubre
#   intervalos_danados.json   segundos con bloques a cero en los .MOV de Sant Boi (se quitan sus detecciones)
#   tanda6_sha256.txt
# Desde la raíz del repo:
#     bash scripts/gpu/run_tanda6.sh
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
O=outputs/tanda6
R=resultados_gpu
E=entrada
PASOS=${PASOS:-4000}
NP=${NP:-$(nproc)}
mkdir -p $O/logs $R $E
date +%s > $O/t0

# 1) entorno mínimo (como la tanda 5) + transformers para DINOv2
command -v gcc >/dev/null || (timeout 120 apt-get update -q; timeout 300 apt-get install -y -q gcc ffmpeg) > $O/logs/apt.log 2>&1
command -v ffmpeg >/dev/null || (timeout 120 apt-get update -q; timeout 300 apt-get install -y -q ffmpeg) >> $O/logs/apt.log 2>&1
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh > $O/logs/uv.log 2>&1
[ -d .venv ] || uv venv --python 3.13 .venv > $O/logs/venv.log 2>&1
# shellcheck disable=SC1091
source .venv/bin/activate
uv pip install -e . "rfdetr[train,loggers]" transformers > $O/logs/pip.log 2>&1
python -c "import torch, rfdetr, transformers; print('torch', torch.__version__, 'CUDA', torch.cuda.is_available())" \
  > $O/logs/entorno.txt 2>&1
python -c "from transformers import AutoModel; AutoModel.from_pretrained('facebook/dinov2-small'); AutoModel.from_pretrained('facebook/dinov2-base')" \
  > $O/logs/hf.log 2>&1
date +%s > $O/t_setup

# 2) datos
while [ ! -f $E/listo ]; do sleep 10; done
for p in $(awk '{print $2}' $E/tanda6_sha256.txt); do
  ls $E/$p.c* >/dev/null 2>&1 && cat $E/$p.c* > $E/$p && rm -f $E/$p.c*
done
(cd $E && sha256sum -c tanda6_sha256.txt) > $O/logs/sha.txt 2>&1 || { echo "SHA-256 mal"; cat $O/logs/sha.txt; exit 1; }
mkdir -p $O/videos $O/sim $O/real
tar xf $E/videos.tar -C $O/videos && tar xf $E/sim.tar -C $O/sim && tar xf $E/real.tar -C $O/real
rm -f $E/videos.tar $E/sim.tar $E/real.tar
date +%s > $O/t_datos

nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 10 > $O/logs/gpu_uso.csv &
SMI=$!

# 3) frames: vídeos reales a 15 fps en trozos de 150 s; clips sintéticos a 30 fps
for v in santboi1 santboi2 daventry prueba1_resto_a prueba1_resto_b; do
  f=$O/videos/$v.mp4; [ -f $f ] || f=$O/videos/${v}_720.mp4
  echo "python -m tracking_lab.tramos_reales frames --video $f --nombre $v --out $O/tramos --excluir $E/intervalos_danados.json"
done | xargs -P 5 -I{} bash -c "{}" > $O/logs/frames.log 2>&1
for c in $O/sim/*/; do
  mkdir -p $c/frames30
  ffmpeg -v error -i $c/video.mp4 -q:v 2 -start_number 0 $c/frames30/%06d.jpg
done
date +%s > $O/t_frames

# 4) detecciones RF-DETR-M (COCO, 960) en la GPU: clips sintéticos (como `det_rfdetr`) y trozos reales
python - > $O/logs/det_sim.log 2>&1 <<'EOF'
from pathlib import Path
import numpy as np
from tracking_lab.det_rfdetr import detect
for d in sorted(Path("outputs/tanda6/sim").iterdir()):
    fr = sorted((d / "frames30").glob("*.jpg"))
    np.save(d / "dets30_rfdetr_bruto.npy", detect(fr))
    print("HECHO", d.name, flush=True)
EOF
python -m tracking_lab.tramos_reales detectar --out $O/tramos --device cuda --lote 16 > $O/logs/det_real.log 2>&1
date +%s > $O/t_det

# 5) tramos (CPU, en paralelo) y preparación de los clips sintéticos
ls -d $O/tramos/*/ | xargs -P "$NP" -I{} python -m tracking_lab.tramos_reales tramos --trozo {} > $O/logs/tramos.log 2>&1
ls -d $O/sim/*/ | xargs -P 8 -I{} python -m tracking_lab.sim_asociacion preparar --clip {} > $O/logs/sim_prep.log 2>&1
python -m tracking_lab.sim_asociacion crops_real --src $O/real/prueba1-corte --lines $O/real/lines.json \
  --out $O/real/crops_rfdetr.npy > $O/logs/crops_real.log 2>&1
date +%s > $O/t_tramos

# 6) re-ID: A = Sant Boi (valida en Daventry); C = A + resto de prueba1 sin etiquetas. small desde clean; base desde DINOv2.
mkdir -p $O/reid
python -m tracking_lab.train_reid_tramos --tramos $O/tramos --train santboi1 santboi2 --val daventry --arch small \
  --init $E/clean.pt --descongelar 6 --pasos "$PASOS" --out $O/reid/A_small.pt > $O/logs/reid_A_small.log 2>&1
python -m tracking_lab.train_reid_tramos --tramos $O/tramos --train santboi1 santboi2 --val daventry --arch base \
  --descongelar 4 --pasos "$PASOS" --out $O/reid/A_base.pt > $O/logs/reid_A_base.log 2>&1
python -m tracking_lab.train_reid_tramos --tramos $O/tramos --train santboi1 santboi2 prueba1_resto_a prueba1_resto_b \
  --val daventry --arch small --init $E/clean.pt --descongelar 6 --pasos "$PASOS" --out $O/reid/C_small.pt \
  > $O/logs/reid_C_small.log 2>&1
python -m tracking_lab.train_reid_tramos --tramos $O/tramos --train santboi1 santboi2 prueba1_resto_a prueba1_resto_b \
  --val daventry --arch base --descongelar 4 --pasos "$PASOS" --out $O/reid/C_base.pt > $O/logs/reid_C_base.log 2>&1
date +%s > $O/t_reid

# 7) embeddings de todos los modelos (clean incluido) en los clips sintéticos y en el clip real
mkdir -p $O/emb
for m in $E/clean.pt $O/reid/A_small.pt $O/reid/A_base.pt $O/reid/C_small.pt $O/reid/C_base.pt; do
  n=$(basename $m .pt)
  [ -f $m ] || continue
  for c in $O/sim/*/; do
    python -m tracking_lab.sim_asociacion embeber --crops $c/crops.npy --modelo $m --out $O/emb/sim_$(basename $c)_$n.npy
  done
  python -m tracking_lab.sim_asociacion embeber --crops $O/real/crops_rfdetr.npy --modelo $m --out $O/emb/real_$n.npy
done > $O/logs/emb.log 2>&1
date +%s > $O/t_emb
kill $SMI 2>/dev/null

# 8) empaquetado por prioridad: logs → modelos → embeddings y detecciones → tramos (recortes, para R2)
tar czf $R/tanda6_logs.tgz $O/logs $O/t0 $O/t_* $O/reid/*.json $O/tramos/*/tramos.json $O/tramos/*/info.json 2>/dev/null
cp $O/reid/*.pt $R/ 2>/dev/null
tar cf $R/tanda6_emb.tar -C $O emb
tar cf $R/tanda6_sim_dets.tar -C $O $(cd $O && ls sim/*/dets30_*.npy sim/*/Hs.npy)
tar cf $R/tanda6_tramos.tar -C $O $(cd $O && ls tramos/*/tramos.npz tramos/*/dets_bruto.npy)
date +%s > $O/t_fin
(cd $R && sha256sum tanda6_* *.pt > tanda6_sha256_resultados.txt)
ls -la $R
echo "tanda6 terminada"
