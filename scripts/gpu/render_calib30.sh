#!/usr/bin/env bash
# Clips de 10 s a 30 fps (frames consecutivos) para evaluar la calibración por líneas con cámaras de
# 3 a 11 m y jugadas distintas. Usa secuencias ya simuladas del lote det_v2.
#   bash scripts/gpu/render_calib30.sh
set -euo pipefail
# shellcheck disable=SC1091
source .venv/bin/activate
export RUCKSIM_RENDER_DEVICE=GPU
mkdir -p outputs/calib30
for s in p1/seqs/mele_s2007 p2/seqs/rucks_s3011 p0/seqs/touche_maul_s1003 p0/seqs/rucks_s1001 \
         p0/seqs/patadas_s1009 p3/seqs/touche_maul_s4003; do
  n=$(basename "$s")
  python -m rucksim.blender.render_seq "outputs/det_v2/$s" --out "outputs/calib30/$n" --start 600 --end 900 \
      --width 960 --height 540 --samples 16 --seed 5 > "outputs/calib30/$n.log" 2>&1 &
done
wait
cd outputs/calib30 && tar cf /root/calib30.tar --exclude='*/frames/*' --exclude='*/gt_frames/*' \
    --exclude='*/exr/*' --exclude='*.mp4' ./*/
ls -la /root/calib30.tar
