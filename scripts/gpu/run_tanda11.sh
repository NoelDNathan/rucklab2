#!/usr/bin/env bash
# Tanda 11: SAM en los contactos (`tracking_lab/sam_contactos.py propagar`).
#
# Por cada evento de grupo de v3 (8 clips de la simulación + prueba1 y Gòtics) siembra SAM con las cajas de v3 al entrar
# en el grupo y propaga las máscaras. Tres variantes, en orden de prioridad (si se acaba el tiempo, se pierde la última):
#   1) SAM 3 sobre el frame entero;  2) SAM 3 sobre la zona del grupo ampliada (`--recorte`);  3) SAM 2.1 large.
# Solo propaga: elegir (simulación) y medir (prueba1, Gòtics) se hace después en la CPU.
#
# Subido antes: frames_sim.tar, frames_real.tar (frames30 + salidas de v3) y los pesos de facebook/sam3 en
# /root/hf_sam3/ (la máquina no tiene token de Hugging Face). Desde la raíz del repo:   bash scripts/gpu/run_tanda11.sh
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
# shellcheck disable=SC1091
source .venv/bin/activate
export HF_HOME=/root/hf HF_HUB_DISABLE_XET=1
O=outputs/tanda11
mkdir -p $O/logs
paso() { echo "$(date +%T) $*" | tee -a $O/logs/progreso.txt; }
falla() { echo "$(date +%T) FALLO $*" | tee -a $O/logs/fallos.txt $O/logs/progreso.txt; }
date +%s > $O/t0
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 10 > $O/logs/gpu_uso.csv &
SMI=$!

paso "datos"
for t in /root/subidas/frames_sim.tar /root/subidas/frames_real.tar; do tar xf "$t" || falla "tar $t"; done
python -c "from transformers import Sam3TrackerVideoModel" 2>/dev/null || uv pip install -q -U "transformers>=5.25" \
  || falla "transformers"
# pesos de SAM 3 como caché local de Hugging Face (sin red)
SNAP=$HF_HOME/hub/models--facebook--sam3/snapshots/local
mkdir -p "$SNAP" $HF_HOME/hub/models--facebook--sam3/refs
cp /root/hf_sam3/* "$SNAP"/ && echo local > $HF_HOME/hub/models--facebook--sam3/refs/main || falla "pesos sam3"

CLIPS="partido_s4600 partido_s4600_B rucks_s4601 rucks_s4601_B mele_s4602 mele_s4602_B touche_maul_s4603 touche_maul_s4603_B prueba1 gotics"
for v in "sam3" "sam3 --recorte" "large"; do
  set -- $v
  paso "propagar $v"
  HF_HUB_OFFLINE=$([ "$1" = sam3 ] && echo 1 || echo 0) \
    python -m tracking_lab.sam_contactos propagar --modelo $v --clips $CLIPS >> $O/logs/propagar_${1}${2:+_rec}.log 2>&1 \
    || falla "propagar $v"
  grep -h "eventos" $O/logs/propagar_${1}${2:+_rec}.log | tail -10 | tee -a $O/logs/progreso.txt
done
date +%s > $O/t_fin
kill $SMI
tar cf $O/sam_cachés.tar outputs/sam/*/*.npz
paso "FIN"
