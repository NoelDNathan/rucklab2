#!/usr/bin/env bash
# Tanda 12: SAM 3.1 (Object Multiplex) en los contactos (`tracking_lab/sam_contactos.py propagar --modelo sam31`).
#
# Igual que la tanda 11, pero con el código de Meta (paquete `sam3` de GitHub; transformers no trae SAM 3.1) y semillas
# por clics (en 3.1 una caja es un ejemplo de concepto, no la semilla de un objeto). Dos variantes, en orden:
#   1) clics positivos en torso y cadera;  2) además, clics negativos en los vecinos (`--negativos`).
# Solo propaga: elegir (simulación) y medir (prueba1, Gòtics) se hace después en la CPU.
#
# Subido antes: /root/subidas/frames_sim.tar, frames_real.tar y /root/hf_sam31/sam3.1_multiplex.pt (la máquina no tiene
# token de Hugging Face). Desde la raíz del repo:   bash scripts/gpu/run_tanda12.sh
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
for t in /root/subidas/frames_sim.tar /root/subidas/frames_real.tar; do [ -f "$t" ] && { tar xf "$t" || falla "tar $t"; }; done
python -c "from sam3.model_builder import build_sam3_multiplex_video_predictor" 2>/dev/null || \
  uv pip install -q "git+https://github.com/facebookresearch/sam3.git" einops pycocotools decord opencv-python-headless \
  >> $O/logs/instalar.log 2>&1 || falla "instalar sam3"
python -c "from sam3.model_builder import build_sam3_multiplex_video_predictor" >> $O/logs/instalar.log 2>&1 \
  || { falla "importar sam3"; kill $SMI; exit 1; }

paso "prueba corta"
python -m tracking_lab.sam_contactos propagar --modelo sam31 --clips partido_s4600 --max-eventos 2 --sufijo _prueba \
  > $O/logs/prueba.log 2>&1 || { falla "prueba corta"; kill $SMI; exit 1; }
grep -h eventos $O/logs/prueba.log | tee -a $O/logs/progreso.txt

SIM="partido_s4600 partido_s4600_B rucks_s4601 rucks_s4601_B mele_s4602 mele_s4602_B touche_maul_s4603 touche_maul_s4603_B"
for v in "" "--negativos"; do
  for c in $SIM prueba1 gotics; do
    paso "propagar sam31 $v $c"
    python -m tracking_lab.sam_contactos propagar --modelo sam31 $v --clips $c >> $O/logs/propagar${v:+_neg}.log 2>&1 \
      || falla "propagar sam31 $v $c"
    grep -h "^$c: " $O/logs/propagar${v:+_neg}.log | tail -1 | tee -a $O/logs/progreso.txt
  done
done
date +%s > $O/t_fin
kill $SMI
tar cf $O/sam31_caches.tar outputs/sam/*/sam31*.npz
paso "FIN"
