#!/usr/bin/env bash
# Tanda 5 en GPU: RF-DETR-M reentrenado con el lote de la tanda 4 (mismas imágenes, mismo reparto entrenamiento/
# validación, misma receta) pero con las etiquetas agrandadas por los márgenes medidos SOLO en la simulación
# (`tracking_lab/cajas_convencion.py`: ~1 px por lado). No se renderiza nada y nada del vídeo real viene a esta máquina.
#
# La sesión sube los trozos del lote (`tanda4_lote.tar.partNN`, partidos en piezas `.cMMM` de 90 MB porque el túnel
# no acepta cuerpos grandes) a `entrada/` mientras aquí se instala el entorno; al acabar deja `entrada/listo`.
# Desde la raíz del repo:
#     bash scripts/gpu/run_tanda5.sh
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
O=outputs/tanda5
R=resultados_gpu
E=entrada
EP=${EP:-10}
MARGEN=${MARGEN:-"0.89 0.9 0.94 1.09"}
mkdir -p $O/logs $R $E
date +%s > $O/t0

# 1) entorno mínimo: sin Blender (no se renderiza); RF-DETR necesita gcc (Triton)
command -v gcc >/dev/null || (timeout 120 apt-get update -q; timeout 300 apt-get install -y -q gcc) > $O/logs/apt_gcc.log 2>&1
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh > $O/logs/uv.log 2>&1
[ -d .venv ] || uv venv --python 3.13 .venv > $O/logs/venv.log 2>&1
# shellcheck disable=SC1091
source .venv/bin/activate
uv pip install -e . "rfdetr[train,loggers]" > $O/logs/pip.log 2>&1
python -c "import torch, rfdetr; print('torch', torch.__version__, 'CUDA', torch.cuda.is_available())" > $O/logs/entorno.txt 2>&1
date +%s > $O/t_setup

# 2) datos: esperar las piezas, recomponer los trozos, comprobar SHA-256 y descomprimir
while [ ! -f $E/listo ]; do sleep 10; done
for p in $(awk '{print $2}' $E/tanda4_sha256_lote.txt); do
  cat $E/$p.c* > $E/$p && rm -f $E/$p.c*
done
(cd $E && sha256sum -c tanda4_sha256_lote.txt) > $O/logs/sha.txt 2>&1 || { echo "SHA-256 mal"; cat $O/logs/sha.txt; exit 1; }
cat $E/tanda4_lote.tar.part* | tar x -C $O && rm -f $E/tanda4_lote.tar.part*
ls -d $O/lote/renders/*/render_meta.json | wc -l > $O/logs/n_renders.txt
date +%s > $O/t_datos

# 3) entrenamiento (la misma orden que la tanda 4 más --margen)
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 10 > $O/logs/gpu_uso.csv &
SMI=$!
python -m tracking_lab.train_rfdetr --renders "$O/lote/renders/*" --data $O/coco --out $O/rfdetr --n-val 8 \
  --epochs "$EP" --batch 8 --accum 2 --min-vis 0.5 --margen $MARGEN > $O/logs/rfdetr.log 2>&1
date +%s > $O/t_train
kill $SMI 2>/dev/null
cp $O/rfdetr/checkpoint_best_total.pth $R/tanda5_rfdetr_margen_best.pth 2>/dev/null || \
  cp "$(ls -t $O/rfdetr/*.pth | head -1)" $R/tanda5_rfdetr_margen_best.pth

# 4) umbral de mejor F1 en la validación sintética (afinado y COCO, con las etiquetas agrandadas) y empaquetado
python -m tracking_lab.umbral_sim --valid $O/coco/valid --pesos $R/tanda5_rfdetr_margen_best.pth \
  --out $R/tanda5_umbral_sim.json --paso 1 > $O/logs/umbral_sim.log 2>&1
date +%s > $O/t_fin
tar czf $R/tanda5_logs.tgz $O/logs $O/t0 $O/t_* $O/rfdetr/*.json $O/rfdetr/*.csv $O/rfdetr/*.yaml 2>/dev/null
(cd $R && sha256sum tanda5_* > tanda5_sha256.txt)
ls -la $R
echo "tanda5 terminada"
