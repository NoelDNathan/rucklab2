#!/usr/bin/env bash
# Tanda 12: SAM 3.1 (Object Multiplex) en los contactos (`tracking_lab/sam_contactos.py propagar --modelo sam31`).
#
# SAM 3.1 no sigue objetos sembrados con clics y con todo el frame no cabe en 24 GB: texto «person» sobre la zona del
# grupo, en trozos de 150 frames encadenados por solape (las cajas del trozo anterior van de ejemplo), y a cada jugador de v3 la pista de SAM que coincide con su caja
# al entrar (ver `_propagar_evento_31`). Código de Meta (paquete `sam3` de GitHub; transformers no trae 3.1).
# Primero la melé (el evento más largo: prueba de memoria), luego el resto. Solo propaga: elegir y medir, en la CPU.
#
# Subido antes: /root/subidas/frames_sim.tar, frames_real.tar y /root/hf_sam31/sam3.1_multiplex.pt (sin token de HF en
# la máquina). Desde la raíz del repo:   bash scripts/gpu/run_tanda12.sh
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
# shellcheck disable=SC1091
source .venv/bin/activate
export SAM31_CKPT=/root/hf_sam31/sam3.1_multiplex.pt PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
O=outputs/tanda12
mkdir -p $O/logs
paso() { echo "$(date +%T) $*" | tee -a $O/logs/progreso.txt; }
falla() { echo "$(date +%T) FALLO $*" | tee -a $O/logs/fallos.txt $O/logs/progreso.txt; }
date +%s > $O/t0
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 10 > $O/logs/gpu_uso.csv &
SMI=$!

paso "datos"
[ -f $O/datos_ok ] || {
  for t in /root/subidas/frames_sim.tar /root/subidas/frames_real.tar; do [ -f "$t" ] && { tar xf "$t" || falla "tar $t"; }; done
  touch $O/datos_ok; }
# su pyproject pide numpy < 2 (sin ruedas para Python 3.13): sin dependencias y las demás a mano; usa pkg_resources
python -c "from sam3.model_builder import build_sam3_multiplex_video_predictor" 2>/dev/null || {
  uv pip install -q --no-deps "git+https://github.com/facebookresearch/sam3.git"
  uv pip install -q timm ftfy regex iopath einops pycocotools opencv-python-headless huggingface-hub tqdm "setuptools<81"
} >> $O/logs/instalar.log 2>&1
python -c "from sam3.model_builder import build_sam3_multiplex_video_predictor" >> $O/logs/instalar.log 2>&1 \
  || { falla "importar sam3"; kill $SMI; exit 1; }

for c in mele_s4602 partido_s4600 partido_s4600_B rucks_s4601 rucks_s4601_B mele_s4602_B touche_maul_s4603 \
         touche_maul_s4603_B prueba1 gotics; do
  paso "propagar sam31 $c"
  python -m tracking_lab.sam_contactos propagar --modelo sam31 --clips $c >> $O/logs/propagar.log 2>&1 \
    || falla "propagar sam31 $c"
  grep -h "^$c: " $O/logs/propagar.log | tail -1 | tee -a $O/logs/progreso.txt
done
date +%s > $O/t_fin
kill $SMI
tar cf $O/sam31_caches.tar outputs/sam/*/sam31.npz
paso "FIN"
