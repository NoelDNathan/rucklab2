#!/usr/bin/env bash
# Tanda 4 en GPU: lote grande estilo Veo (veo2) con DOS cámaras, una en cada banda (mismo partido, mismos jugadores),
# clips a 30 fps para tracking y RF-DETR afinado con todo.
# Desde la raíz del repo, tras setup.sh (y `vast.py subir` del npz de LaFAN1 si se quieren caídas reales):
#     P=7 N=150 MAXH=4 bash scripts/gpu/run_tanda4.sh
# Reanudable (el lote salta lo ya renderizado). Nada del vídeo real del usuario viene a esta máquina.
#
#   0) medida de aceleración: la misma orden que en la CPU de la sesión (2 secuencias de 3 s a 2 fps, 1280×720,
#      12 muestras, dos cámaras): en CPU, 10,7 s por imagen y cámara y 63 s de montaje de escena;
#   1) cola de P procesos: primero NC clips de 20 s a 30 fps (tracking), luego el lote (N partidos de 30 s a 2 fps =
#      60 frames × 2 cámaras) en trozos de unas 7 secuencias. Si el render pasa de MAXH horas desde el comienzo, se
#      para la cola (lo terminado vale; el resto queda reanudable) para no salirse del presupuesto;
#   2) compactación continua (frames_movil a JPEG, fuera PNG limpios y EXR): sin ella no cabe en el disco;
#   3) conjunto COCO (validación: partidos enteros, con sus dos cámaras) y RF-DETR-M afinado a 960 px;
#   4) empaquetado en trozos de < 2 GB (la sesión tiene poco disco: se bajan, se suben a R2 y se borran uno a uno).
set -uo pipefail
# shellcheck disable=SC1091
source .venv/bin/activate
export RUCKSIM_RENDER_DEVICE=GPU RUCKSIM_TORCH_DEVICE=0
P=${P:-7}; N=${N:-150}; NC=${NC:-4}; EP=${EP:-10}; MINVIS=${MINVIS:-0.5}; MAXH=${MAXH:-4}
TROZOS=${TROZOS:-$(( (N + 6) / 7 ))}
O=outputs/tanda4
R=resultados_gpu
mkdir -p $O/logs $O/jobs $R
[ -f $O/t0 ] || date +%s > $O/t0
T0=$(cat $O/t0)
export PATH="$HOME/.local/bin:$PATH"
[ -f outputs/assets/lafan1/lafan_caidas.npz ] && echo "caídas: LaFAN1" > $O/logs/caidas.txt \
  || echo "caídas: CMU (falta outputs/assets/lafan1/lafan_caidas.npz)" > $O/logs/caidas.txt
command -v gcc >/dev/null || (timeout 120 apt-get update -q; timeout 300 apt-get install -y -q gcc) > $O/logs/apt_gcc.log 2>&1
uv pip install "rfdetr[train,loggers]" > $O/logs/pip_rfdetr.log 2>&1     # antes del render: cambia paquetes

# uso de GPU y CPU durante toda la tanda (para decidir si otra vez 4090 o una 3090)
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 10 > $O/logs/gpu_uso.csv &
SMI=$!
python - > $O/logs/cpu_uso.csv <<'PY' &
import time
def snap():
    v = list(map(int, open("/proc/stat").readline().split()[1:]))
    return sum(v), v[3] + v[4]
a = snap()
while True:
    time.sleep(10)
    b = snap()
    print(f"{time.time():.0f},{100 * (1 - (b[1] - a[1]) / max(b[0] - a[0], 1)):.0f}", flush=True)
    a = b
PY
CPU=$!

# árbol de procesos por PID (nunca pkill -f / pgrep -f: casan con la propia orden del agente). El padre va primero:
# si muere antes un hijo, xargs alcanza a lanzar el trabajo siguiente
arbol() { local h; echo "$1"; for h in $(ps -o pid= --ppid "$1" 2>/dev/null); do arbol "$h"; done; }

# 0) aceleración (un proceso, la misma orden que en la sesión)
date +%s > $O/t_bench0
python -m rucksim.blender.batch --out $O/bench --n 2 --seconds 3 --fps-out 2 --width 1280 --height 720 --samples 12 \
  --seed0 7100 --personas mpfb --estilo veo2 --camaras 2 > $O/logs/bench.log 2>&1
date +%s > $O/t_bench1

# 1) cola de trabajos
{
  for k in $(seq 0 $((NC - 1))); do
    echo "python -m rucksim.blender.batch --out $O/clips --n $NC --seconds 20 --fps-out 30 --width 1280 --height 720 --samples 16 --seed0 4600 --personas mpfb --estilo veo2 --camaras 2 --worker $k/$NC"
  done
  for k in $(seq 0 $((TROZOS - 1))); do
    echo "python -m rucksim.blender.batch --out $O/lote --n $N --seconds 30 --fps-out 2 --width 1280 --height 720 --samples 16 --seed0 4000 --personas mpfb --estilo veo2 --camaras 2 --worker $k/$TROZOS"
  done
} > $O/trabajos.txt
rm -f $O/jobs/*.sh
n=0
while read -r cmd; do
  n=$((n + 1))
  printf '%s > %s 2>&1; echo "fin %s $?" >> %s\n' "$cmd" "$O/logs/trabajo_$n.log" "$n" "$O/logs/hechos.txt" \
    > "$O/jobs/$(printf %03d $n).sh"
done < $O/trabajos.txt
ls $O/jobs/*.sh | xargs -P "$P" -n 1 bash &
COLA=$!

# 2) compactación mientras se renderiza, y tope de horas
while kill -0 $COLA 2>/dev/null; do
  sleep 120
  python scripts/gpu/compactar.py $O/lote/renders >> $O/logs/compactar.log 2>&1
  python scripts/gpu/compactar.py $O/clips/renders --clips >> $O/logs/compactar.log 2>&1
  if [ $(( $(date +%s) - T0 )) -gt "$(python -c "print(int($MAXH * 3600))")" ]; then
    echo "tope de $MAXH h: paro la cola $(date)" >> $O/logs/tope.txt
    kill $(arbol $COLA) 2>/dev/null
    sleep 5
  fi
done
date +%s > $O/t_render
python scripts/gpu/compactar.py $O/lote/renders >> $O/logs/compactar.log 2>&1
python scripts/gpu/compactar.py $O/clips/renders --clips >> $O/logs/compactar.log 2>&1
# un render cortado a medias (sin render_meta.json) no sirve: fuera, para que no entre en el conjunto
for d in $O/lote/renders/* $O/clips/renders/*; do
  [ -f "$d/render_meta.json" ] || { echo "incompleto: $d" >> $O/logs/tope.txt; rm -rf "$d"; }
done
ls -d $O/lote/renders/*/render_meta.json 2>/dev/null | wc -l > $O/logs/n_renders.txt

# 3) entrenamiento
python -m tracking_lab.train_rfdetr --renders "$O/lote/renders/*" --data $O/coco --out $O/rfdetr --n-val 8 \
  --epochs "$EP" --batch 8 --accum 2 --min-vis "$MINVIS" > $O/logs/rfdetr.log 2>&1
date +%s > $O/t_train
kill $SMI $CPU 2>/dev/null

# 4) empaquetado (sin el COCO: se rehace en la sesión desde el lote con build_coco)
python - <<'PY'
import json
from pathlib import Path
O = Path("outputs/tanda4")
t = {k: int((O / k).read_text()) for k in ("t0", "t_bench0", "t_bench1", "t_render", "t_train") if (O / k).exists()}
bench = {}
for m in O.glob("bench/renders/*/render_meta.json"):
    j = json.loads(m.read_text())
    bench[m.parent.name] = {"build_s": j.get("build_s"), "sec_per_frame": j.get("sec_per_frame")}
r = {"tiempos_h": {k: round((v - t["t0"]) / 3600, 3) for k, v in t.items()}, "bench_gpu": bench,
     "bench_cpu": {"sec_per_frame": 10.7, "build_s": 63.4},
     "renders_lote": len(list(O.glob("lote/renders/*/render_meta.json"))),
     "renders_clips": len(list(O.glob("clips/renders/*/render_meta.json"))),
     "hechos": (O / "logs/hechos.txt").read_text().split("\n") if (O / "logs/hechos.txt").exists() else []}
(O / "resumen.json").write_text(json.dumps(r, indent=1))
print(r)
PY
cp $O/rfdetr/checkpoint_best_total.pth $R/tanda4_rfdetr_veo2_best.pth 2>/dev/null || \
  cp "$(ls -t $O/rfdetr/*.pth | head -1)" $R/tanda4_rfdetr_veo2_best.pth
tar czf $R/tanda4_logs.tgz $O/logs $O/t* $O/resumen.json $O/lote/plan.json $O/clips/plan.json \
  $O/rfdetr/*.json $O/rfdetr/*.txt $O/rfdetr/*.csv $O/bench/renders 2>/dev/null
tar cf - -C $O lote/renders lote/plan.json | split -b 1900M -d -a 2 - $R/tanda4_lote.tar.part
tar cf - -C $O clips/renders clips/plan.json | split -b 1900M -d -a 2 - $R/tanda4_clips.tar.part
(cd $R && sha256sum tanda4_* > tanda4_sha256.txt)
ls -la $R
echo "tanda4 terminada"
