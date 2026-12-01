#!/usr/bin/env bash
# Evaluación final de la calibración por líneas (mismo protocolo en todos los clips):
# centro de la cámara con 0,5 m de error, clic de arranque en el frame 0 (±0,5°, ±3 % de zoom),
# prior de roll σ 1° en las recuperaciones, relocalización global al perderse.
#   bash scripts/calib_final.sh
cd "$(dirname "$0")/.." || exit 1
O=docs/lab_v1/calib_final
run() {  # nombre directorio [args...]
  local n=$1 d=$2; shift 2
  python -m tracking_lab.calib_lineas "$d" --out "$O/$n.json" "$@" > "$O/$n.log" 2>&1 && echo "fin $n" || echo "FALLO $n"
}
# 1) clips de validación (20 s a 30 fps): el 540p con cajas verdaderas y el 1080p con las del YOLO11m
run val540 outputs/render/partido_s0_f840 &
run val1080_dets_m outputs/render_1080/partido_s0_f840 --dets dets_m_gpu_1280.npy &
wait
# el 1080p también arrancando en el frame con más líneas (sus primeros frames solo tienen discontinuas
# paralelas); se hace el último para que su camera_lineas.npz sea el que usan el tracking y el vídeo
run val1080_dets_m_arranque_auto outputs/render_1080/partido_s0_f840 --dets dets_m_gpu_1280.npy --frame-inicial auto &
# 2) seis clips de 10 s a 30 fps, cámaras de 3 a 11 m: con clic aproximado y sin clic
for c in mele_s2007 rucks_s3011 touche_maul_s1003; do run "30fps_$c" "outputs/calib30/$c" & done; wait
for c in rucks_s1001 patadas_s1009 touche_maul_s4003; do run "30fps_$c" "outputs/calib30/$c" & done; wait
for c in mele_s2007 rucks_s3011 touche_maul_s1003; do
  run "30fps_sinclic_$c" "outputs/calib30/$c" --init global --init-err-deg 0.5 --init-yaw-deg 15 --init-err-zoom 0.2 & done; wait
for c in rucks_s1001 patadas_s1009 touche_maul_s4003; do
  run "30fps_sinclic_$c" "outputs/calib30/$c" --init global --init-err-deg 0.5 --init-yaw-deg 15 --init-err-zoom 0.2 & done; wait
# 3) prueba de estrés: 12 clips a 2 fps (saltos grandes entre frames)
set -- $(ls outputs/det_v1/renders)
while [ $# -gt 0 ]; do
  for c in "$1" "$2" "$3"; do [ -n "$c" ] && run "2fps_$c" "outputs/det_v1/renders/$c" & done; wait
  shift 3 2>/dev/null || shift $#
done
echo TODO_TERMINADO
