#!/usr/bin/env bash
# ¿Cuánto cuesta el denoise de Cycles en CPU frente a GPU a 1080p? 3 frames de una secuencia, con el
# resto de procesos pausados (PIDs como argumentos) para medir limpio.
#   bash scripts/gpu/prueba_denoise.sh SEQ_DIR PID...
set -uo pipefail
source .venv/bin/activate
export RUCKSIM_RENDER_DEVICE=GPU
S=$1; shift
kill -STOP "$@"
t() {
  rm -rf "/root/t_$1"
  local a=$(date +%s.%N)
  RUCKSIM_DENOISE_GPU=$2 python -m rucksim.blender.render_seq "$S" --out "/root/t_$1" --start 0 --end 46 --step 15 \
      --width 1920 --height 1080 --samples 32 --seed 1 $3 2>&1 | grep -E "s/frame" | tail -1
  echo "$1 total $(echo "$(date +%s.%N) - $a" | bc) s"
}
t A_denoise_cpu 0 ""
t B_denoise_gpu 1 ""
t C_sin_denoise 0 --no-denoise
kill -CONT "$@"
echo reanudados
