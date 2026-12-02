#!/usr/bin/env bash
# Tanda 2 en GPU: render con personas MPFB (sin entrenar; el entrenamiento va en otra tanda corta).
# Desde la raíz del repo, tras setup.sh:   P=6 bash scripts/gpu/run_tanda2.sh
# Reanudable: cada render sigue donde iba. Al final deja resultados_gpu/tanda2_*.tar para bajar.
#
#   1) medida de aceleración: el mismo tramo que en CPU (partido_s0 840–960, 960×540, 16 muestras,
#      MPFB): en la CPU de la sesión fueron 9,0 s/frame;
#   2) 6 clips de 20 s a 30 fps y 1080p para tracking (cruces y agrupamientos), incluido el clip de
#      validación de siempre (partido_s0 840–1440) para comparar con el de maniquíes;
#   3) lote de entrenamiento: 48 secuencias de 60 s a 2 fps y 1080p (detector, re-ID, articulaciones);
#   4) dorsales con personas MPFB (lector de dorsales);
#   5) empaquetado: PNG → JPEG (calidad 92) y fuera EXR; vídeos y etiquetas tal cual.
set -uo pipefail
# shellcheck disable=SC1091
source .venv/bin/activate
export RUCKSIM_RENDER_DEVICE=GPU RUCKSIM_TORCH_DEVICE=0
P=${P:-6}; N=${N:-48}; W=1920; H=1080; S=32
O=outputs/tanda2
mkdir -p $O/logs resultados_gpu
date +%s > $O/t0

# 1) aceleración (un proceso, como en CPU)
gen() { [ -f "$O/seqs/$1_s$2/camera.npz" ] || python -m rucksim.pipeline configs/scenarios/$1.yaml --seed "$2" --out "$O/seqs/$1_s$2" > "$O/logs/gen_$1_$2.log" 2>&1; }
gen partido 0
[ -f $O/bench/render_meta.json ] || python -m rucksim.blender.render_seq $O/seqs/partido_s0 \
  --out $O/bench --start 840 --end 960 --width 960 --height 540 --samples 16 --personas mpfb > $O/logs/bench.log 2>&1

# secuencias de simulación para los clips (la de validación: partido semilla 0)
gen rucks 500; gen touche_maul 501; gen mele 502; gen partido 503; gen patadas 504

# 2–4) cola de trabajos en paralelo (el render deja la GPU a medias: lo frena la CPU por frame)
{
  echo "python -m rucksim.blender.render_seq $O/seqs/partido_s0 --out $O/clips/partido_s0_f840 --start 840 --end 1440 --seed 3 --width $W --height $H --samples $S --personas mpfb"
  for c in rucks_s500 touche_maul_s501 mele_s502 partido_s503 patadas_s504; do
    echo "python -m rucksim.blender.render_seq $O/seqs/$c --out $O/clips/$c --start 1200 --end 1800 --seed 7 --width $W --height $H --samples $S --personas mpfb"
  done
  for k in $(seq 0 $((P - 1))); do
    echo "python -m rucksim.blender.batch --out $O/lote/p$k --n $(( (N + P - 1) / P )) --seconds 60 --fps-out 2 --width $W --height $H --samples $S --seed0 $((2000 + 100 * k)) --personas mpfb"
  done
  echo "python -m rucksim.blender.dorsal_dataset --out $O/dorsal_mpfb --n 400 --seed 77 --personas mpfb"
} > $O/trabajos.txt
mkdir -p $O/jobs
n=0
while read -r cmd; do
  n=$((n + 1))
  printf '%s > %s 2>&1; echo "fin %s $?" >> %s\n' "$cmd" "$O/logs/trabajo_$n.log" "$n" "$O/logs/hechos.txt" > "$O/jobs/$n.sh"
done < $O/trabajos.txt
ls $O/jobs/*.sh | xargs -P "$P" -n 1 bash

# 5) empaquetado
python - <<'PY'
import cv2, shutil
from pathlib import Path
O = Path("outputs/tanda2")
for d in list(O.glob("lote/p*/renders/*")) + list(O.glob("clips/*")) + [O / "bench"]:
    shutil.rmtree(d / "exr", ignore_errors=True)
    for sub in ("frames", "frames_movil"):
        src = d / sub
        if not src.exists():
            continue
        if d.parent.name == "clips" or d.name == "bench":      # clips: bastan los vídeos (y se reextraen)
            shutil.rmtree(src)
            continue
        dst = d / (sub + "_jpg")
        dst.mkdir(exist_ok=True)
        for p in sorted(src.glob("*.png")):
            cv2.imwrite(str(dst / (p.stem + ".jpg")), cv2.imread(str(p)), [cv2.IMWRITE_JPEG_QUALITY, 92])
        shutil.rmtree(src)
for p in (O / "dorsal_mpfb" / "images").glob("*.png"):
    cv2.imwrite(str(p.with_suffix(".jpg")), cv2.imread(str(p)), [cv2.IMWRITE_JPEG_QUALITY, 95])
    p.unlink()
PY
python - <<'PY'
import json, time
from pathlib import Path
O = Path("outputs/tanda2")
m = json.loads((O / "bench" / "render_meta.json").read_text()) if (O / "bench" / "render_meta.json").exists() else {}
r = {"bench_s_por_frame_gpu": m.get("sec_per_frame"), "bench_s_por_frame_cpu": 9.0,
     "horas_tanda": (time.time() - int((O / "t0").read_text())) / 3600,
     "hechos": (O / "logs" / "hechos.txt").read_text().split("\n") if (O / "logs" / "hechos.txt").exists() else []}
(O / "resumen.json").write_text(json.dumps(r, indent=1))
print(r)
PY
tar -cf resultados_gpu/tanda2_clips.tar $O/clips $O/bench $O/resumen.json $O/logs $O/seqs/partido_s0/scenario.json
tar -cf resultados_gpu/tanda2_lote.tar $O/lote
tar -cf resultados_gpu/tanda2_dorsal.tar $O/dorsal_mpfb
ls -la resultados_gpu
echo "Hecho."
