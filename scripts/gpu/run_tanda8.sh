#!/usr/bin/env bash
# Tanda 8 en GPU: autoetiquetas de Hospitalet con el maestro (receta 1 de la tanda 7).
#
#   1) pasada (`hosp_pasada.py`): maestro en todos los frames + re-ID, color, CMC; T5 (árbitro) y dorsal cada 3 frames;
#   2) pistas (`hosp_track.py`): tracker v3 por trozos de 60 s, encadenado entre trozos, equipo coherente por vídeo.
#
# Nada del tramo reservado para el examen final (17:46:00–17:46:30) ni de su margen (17:45:00–17:47:30) se decodifica
# (`hosp_pasada.EXCLUIR`). Las autoetiquetas no se miden con nada: el examen será ese tramo, etiquetado a mano.
#
# La sesión sube a `entrada/` (si faltan en la máquina) `tanda8_datos.tar` con los pesos del maestro, T5, re-ID, lector
# de dorsales y cuantiles de referencia, y `tanda8_sha256.txt` (piezas `.c000`); y los vídeos directamente de R2 a
# `entrada/videos/` (piezas `.c0000` y `<vídeo>.sha256`, `r2_a_gpu.py`). Al acabar deja `entrada/listo8`.
# Desde la raíz del repo:
#     bash scripts/gpu/run_tanda8.sh [procesos_gpu]
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
NP=${1:-4}
O=outputs/tanda8
R=resultados_gpu
E=entrada
V=$E/videos
mkdir -p $O/logs $R $V
date +%s > $O/t0
paso() { echo "$(date +%T) $*" | tee -a $O/logs/progreso.txt; }
falla() { echo "$(date +%T) FALLO $*" | tee -a $O/logs/fallos.txt $O/logs/progreso.txt; }

# 1) entorno mínimo; RF-DETR necesita gcc (Triton); el lector de dorsales, el backbone de ultralytics
paso entorno
command -v gcc >/dev/null || (timeout 120 apt-get update -q; timeout 300 apt-get install -y -q gcc) > $O/logs/apt_gcc.log 2>&1
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh > $O/logs/uv.log 2>&1
[ -d .venv ] || uv venv --python 3.13 .venv > $O/logs/venv.log 2>&1
# shellcheck disable=SC1091
source .venv/bin/activate
uv pip install -e ".[eval]" "rfdetr[train,loggers]==1.13.0" av > $O/logs/pip.log 2>&1
# sin dependencias: ultralytics pide opencv-python, que chocaría con el headless
uv pip install --no-deps "ultralytics==8.4.224" ultralytics-thop polars psutil > $O/logs/pip_ultra.log 2>&1
python -c "import torch, rfdetr, av; print('torch', torch.__version__, 'CUDA', torch.cuda.is_available())" > $O/logs/entorno.txt 2>&1
python -c "from transformers import AutoModel; AutoModel.from_pretrained('facebook/dinov2-small')" >> $O/logs/entorno.txt 2>&1
python -c "from ultralytics import YOLO; YOLO('yolo11n-cls.pt')" >> $O/logs/entorno.txt 2>&1 || falla ultralytics
cat $O/logs/entorno.txt
date +%s > $O/t_setup

# 2) datos
paso esperando datos
while [ ! -f $E/listo8 ]; do sleep 10; done
[ -f $E/tanda8_sha256.txt.c000 ] && mv $E/tanda8_sha256.txt.c000 $E/tanda8_sha256.txt
if [ -f $E/tanda8_sha256.txt ]; then
  for p in $(awk '{print $2}' $E/tanda8_sha256.txt); do
    cat $E/$p.c* > $E/$p && rm -f $E/$p.c*
  done
  (cd $E && sha256sum -c tanda8_sha256.txt) > $O/logs/sha.txt 2>&1 || { falla SHA-256 datos; cat $O/logs/sha.txt; exit 1; }
  tar xf $E/tanda8_datos.tar && rm -f $E/tanda8_datos.tar
fi
# en la máquina de la tanda 7, T5 ya está en resultados_gpu
[ -f outputs/vast/tanda7/t7_T5.pth ] || { mkdir -p outputs/vast/tanda7; cp $R/t7_T5.pth outputs/vast/tanda7/ 2>/dev/null; }
for f in outputs/vast/tanda4/tanda4_rfdetr_veo2_best.pth outputs/vast/tanda4/tanda4_umbral_sim.json \
         outputs/vast/tanda7/t7_T5.pth outputs/real/octubre/reid/clean.pt outputs/modelos/dorsal_veo2/dorsal.pt \
         outputs/real/prueba1-corte/dets30_rfdetr_bruto.npy outputs/real/prueba1-corte/dets30_rfdetr.npy; do
  [ -f "$f" ] || { falla "falta $f"; exit 1; }
done
for s in "$V"/*.sha256; do
  n="${s%.sha256}"
  cat "$n".c* > "$n" && rm -f "$n".c*
  (cd $V && sha256sum -c "$(basename "$s")") >> $O/logs/sha.txt 2>&1 || { falla "SHA-256 $n"; exit 1; }
done
paso "datos listos: $(ls "$V" | grep -vc sha256) vídeos"
date +%s > $O/t_datos

nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 10 > $O/logs/gpu_uso.csv &
SMI=$!
vmstat 30 > $O/logs/cpu_uso.txt &
VM=$!

# 3) pasada
paso "pasada con $NP procesos"
python scripts/gpu/hosp_pasada.py --videos "$V"/*.MOV "$V"/*.mp4 --out $O/pasada \
  --maestro outputs/vast/tanda4/tanda4_rfdetr_veo2_best.pth --umbral outputs/vast/tanda4/tanda4_umbral_sim.json \
  --t5 outputs/vast/tanda7/t7_T5.pth --dorsal outputs/modelos/dorsal_veo2/dorsal.pt --procesos "$NP" \
  > $O/logs/pasada.log 2>&1 || falla "pasada (ver fallos.txt de la pasada)"
tail -1 $O/logs/pasada.log | tee -a $O/logs/progreso.txt
date +%s > $O/t_pasada

# 4) pistas (solo CPU)
paso pistas
RUCKSIM_TORCH_DEVICE=cpu python scripts/gpu/hosp_track.py --pasada $O/pasada --out $O/pistas \
  --procesos $(( $(nproc) - 2 )) > $O/logs/pistas.log 2>&1 || falla pistas
grep -E "^[^ ]+: .* cajas" $O/logs/pistas.log | tee -a $O/logs/progreso.txt
date +%s > $O/t_pistas

# 5) empaquetar: pistas, índices de frames, torsos, fotos y la pasada sin embeddings (para revisar en la sesión)
paso empaquetar
python - <<'EOF' > $O/logs/ligeros.log 2>&1
import numpy as np
from pathlib import Path
o = Path("outputs/tanda8/ligeros")
o.mkdir(parents=True, exist_ok=True)
for f in sorted(Path("outputs/tanda8/pasada/trozos").glob("*.npz")):
    z = np.load(f)
    np.savez_compressed(o / f.name, **{k: z[k] for k in ("idx", "t", "H", "det", "raw", "t5", "dor", "meta")})
EOF
cp $O/pasada/plan.json $O/pistas/ 2>/dev/null
tar czf $R/t8_pistas.tgz -C $O pistas -C pasada indices
tar czf $R/t8_ligeros.tgz -C $O ligeros
tar cf $R/t8_torsos.tar -C $O/pasada torsos
tar cf $R/t8_fotos.tar -C $O/pasada fotos
kill $SMI $VM 2>/dev/null
cp $O/pasada/fallos.txt $O/logs/fallos_pasada.txt 2>/dev/null
tar czf $R/t8_logs.tgz $O/logs $O/t0 $O/t_*
(cd $R && sha256sum t8_* > t8_sha256.txt)
paso "tanda8 terminada"
