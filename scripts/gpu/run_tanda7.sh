#!/usr/bin/env bash
# Tanda 7 en GPU: detectores entrenados con el GT real de un partido y medidos en el otro, y maestro final.
#
#   receta 0: RF-DETR-M de COCO (D0)                       — se mide en prueba1 y en Gòtics
#   receta 1: afinado con la simulación, tanda 4 (D1)      — ídem
#   receta 2: afinado con la simulación + margen, tanda 5 (D2) — ídem
#   receta 3: COCO → GT real (D3 con prueba1, medido en Gòtics; R3 con Gòtics, medido en prueba1)
#   receta 4: tanda 5 → GT real (D4 / R4)
#   receta 5: COCO → GT real sobremuestreado + 2000 renders con árbitro (D5 / R5)
#
# Regla fijada de antemano (`tracking_lab/eval_detectores.py`): media de HOTA@0,5 en los dos partidos; a menos de
# 0,01, desempata IDF1 y después los cambios de id. Nunca se mide un modelo en el partido con el que se entrenó o se
# ajustó (umbral incluido: el de cada modelo sale de la validación de SU partido de entrenamiento).
# El maestro (receta ganadora con prueba1 + Gòtics) no se mide: solo sacará etiquetas de Hospitalet (tanda 8). Al
# final, velocidad de detección en dos muestras de 60 s de Hospitalet (fuera del tramo reservado para el examen).
#
# La sesión sube a `entrada/` (piezas `.cNNN` de 90 MB): `tanda7_datos.tar` (conjuntos COCO reales, frames a 30 fps
# de los dos clips, GT, re-ID, pesos de las tandas 4 y 5, muestras de Hospitalet), dos trozos del lote de la tanda 4
# y `tanda7_sha256.txt`; al acabar deja `entrada/listo`. Desde la raíz del repo:
#     bash scripts/gpu/run_tanda7.sh
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
O=outputs/tanda7
R=resultados_gpu
E=entrada
M=$O/m
DT=$O/dets
P1=$O/datos/prueba1
GO=$O/datos/gotics
T4=outputs/vast/tanda4
T5=outputs/vast/tanda5
mkdir -p $O/logs $O/evals $R $E $M $DT
date +%s > $O/t0
paso() { echo "$(date +%T) $*" | tee -a $O/logs/progreso.txt; }
falla() { echo "$(date +%T) FALLO $*" | tee -a $O/logs/fallos.txt $O/logs/progreso.txt; }

# 1) entorno mínimo (sin Blender); RF-DETR necesita gcc (Triton)
paso entorno
command -v gcc >/dev/null || (timeout 120 apt-get update -q; timeout 300 apt-get install -y -q gcc) > $O/logs/apt_gcc.log 2>&1
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh > $O/logs/uv.log 2>&1
[ -d .venv ] || uv venv --python 3.13 .venv > $O/logs/venv.log 2>&1
# shellcheck disable=SC1091
source .venv/bin/activate
uv pip install -e ".[eval]" "rfdetr[train,loggers]==1.13.0" > $O/logs/pip.log 2>&1
python -c "import torch, rfdetr; print('torch', torch.__version__, 'CUDA', torch.cuda.is_available())" > $O/logs/entorno.txt 2>&1
cat $O/logs/entorno.txt
date +%s > $O/t_setup

# 2) datos: esperar las piezas, recomponer, comprobar SHA-256 y descomprimir
paso esperando datos
while [ ! -f $E/listo ]; do sleep 10; done
# subir_trozos manda también los archivos pequeños como pieza .c000
[ -f $E/tanda7_sha256.txt.c000 ] && mv $E/tanda7_sha256.txt.c000 $E/tanda7_sha256.txt
for p in $(awk '{print $2}' $E/tanda7_sha256.txt); do
  cat $E/$p.c* > $E/$p && rm -f $E/$p.c*
done
(cd $E && sha256sum -c tanda7_sha256.txt) > $O/logs/sha.txt 2>&1 || { falla SHA-256; cat $O/logs/sha.txt; exit 1; }
tar xf $E/tanda7_datos.tar && rm -f $E/tanda7_datos.tar
# dos trozos seguidos del tar del lote: la primera y la última secuencia quedan cortadas y se quitan
cat $E/tanda4_lote.tar.part02 $E/tanda4_lote.tar.part03 | tar xv -C $O > $O/logs/tar_lote.txt 2> $O/logs/tar_lote.err
rm -f $E/tanda4_lote.tar.part0*
for s in $(grep -o '^lote/renders/[^/]*' $O/logs/tar_lote.txt | sed -n '1p;$p' | sort -u); do rm -rf "${O:?}/$s"; done
ls -d $O/lote/renders/*/boxes.npz | wc -l > $O/logs/n_renders.txt
paso "datos listos: $(cat $O/logs/n_renders.txt) secuencias del lote"
date +%s > $O/t_datos

nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 10 > $O/logs/gpu_uso.csv &
SMI=$!
export RUCKSIM_TORCH_DEVICE=cuda
EVS=""
# medida de un (modelo, clip) en un proceso aparte, solo CPU (los embeddings ya están en caché)
lanzar_eval() {  # receta modelo clip umbral|none
  local f=$O/evals/$1_$2_$3 u=null
  [ "$4" != none ] && u="\"$4\""
  printf '[{"receta": "%s", "modelo": "%s", "clip": "%s", "dets": "%s", "umbral": %s}]\n' \
    "$1" "$2" "$3" "$DT/$2_$3.npy" "$u" > "$f.pares.json"
  RUCKSIM_TORCH_DEVICE=cpu OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 \
    python -m tracking_lab.eval_detectores --pares "$f.pares.json" --out "$f.res.json" > "$f.log" 2>&1 &
  EVS="$EVS $!"
}

# 3) modelos que no se entrenan (D0–D2) en los dos clips; banda de Gòtics con las detecciones de COCO
paso detectar D0 D1 D2
python scripts/gpu/tanda7_detectar.py --modelo D0 --pesos none --clips prueba1 gotics --out $DT \
  > $O/logs/det_D0.log 2>&1 || falla det D0
python -m tracking_lab.banda --frames outputs/real/gotics-corte/frames30 --dets $DT/D0_gotics.npy \
  --out outputs/real/gotics-corte/banda.json > $O/logs/banda.log 2>&1 &
BANDA=$!
python scripts/gpu/tanda7_detectar.py --modelo D1 --pesos $T4/tanda4_rfdetr_veo2_best.pth --clips prueba1 gotics \
  --out $DT > $O/logs/det_D1.log 2>&1 || falla det D1
python scripts/gpu/tanda7_detectar.py --modelo D2 --pesos $T5/tanda5_rfdetr_margen_best.pth --clips prueba1 gotics \
  --out $DT > $O/logs/det_D2.log 2>&1 || falla det D2
declare -A U=([D0]=none [D1]=$T4/tanda4_umbral_sim.json [D2]=$T5/tanda5_umbral_sim.json)
for n in D0 D1 D2; do
  python scripts/gpu/tanda7_detectar.py --modelo $n --pesos x --umbral "${U[$n]}" --clips prueba1 --out $DT \
    --solo-embeber >> $O/logs/emb.log 2>&1 || falla emb $n prueba1
  lanzar_eval "${n#D}" $n prueba1 "${U[$n]}"
done
wait $BANDA || falla banda
tail -1 $O/logs/banda.log
for n in D0 D1 D2; do
  python scripts/gpu/tanda7_detectar.py --modelo $n --pesos x --umbral "${U[$n]}" --clips gotics --out $DT \
    --solo-embeber >> $O/logs/emb.log 2>&1 || falla emb $n gotics
  lanzar_eval "${n#D}" $n gotics "${U[$n]}"
done
date +%s > $O/t_det0

# 4) entrenar, umbral en la validación de su partido, detectar en el otro y medir (en segundo plano)
entrenar() {  # nombre, argumentos de train_mezcla
  local n=$1; shift
  paso "entrenar $n"
  python -m tracking_lab.train_mezcla --out $M/$n "$@" > $O/logs/train_$n.log 2>&1 || { falla entreno $n; return 1; }
  cp $M/$n/checkpoint_best_total.pth $R/t7_$n.pth || { falla pesos $n; return 1; }
  rm -f $M/$n/last.ckpt
  python -m tracking_lab.umbral_sim --valid $M/$n/datos/valid --pesos $R/t7_$n.pth --out $R/t7_${n}_umbral.json \
    --paso 1 --multiclase > $O/logs/umbral_$n.log 2>&1 || { falla umbral $n; return 1; }
  date +%s > $O/t_$n
}
modelo() {  # nombre receta clip_de_medida, argumentos de train_mezcla
  local n=$1 rec=$2 clip=$3; shift 3
  entrenar $n "$@" || return 1
  python scripts/gpu/tanda7_detectar.py --modelo $n --pesos $R/t7_$n.pth --umbral $R/t7_${n}_umbral.json \
    --clips $clip --out $DT --embeber > $O/logs/det_$n.log 2>&1 || { falla det $n; return 1; }
  lanzar_eval $rec $n $clip $R/t7_${n}_umbral.json
}
REN="$O/lote/renders/*"
modelo D3 3 gotics  --real $P1:1 --epochs 40
modelo R3 3 prueba1 --real $GO:2 --epochs 40
modelo D4 4 gotics  --real $P1:1 --epochs 40 --pesos $T5/tanda5_rfdetr_margen_best.pth
modelo R4 4 prueba1 --real $GO:2 --epochs 40 --pesos $T5/tanda5_rfdetr_margen_best.pth
modelo D5 5 gotics  --real $P1:4 --renders "$REN" --sim-max 2000 --epochs 10
modelo R5 5 prueba1 --real $GO:6 --renders "$REN" --sim-max 2000 --epochs 10

# 5) aplicar la regla
paso esperando medidas
# shellcheck disable=SC2086
wait $EVS
python -m tracking_lab.eval_detectores --juntar $O/evals --out $R/t7_detectores.json > $O/logs/juntar.log 2>&1 \
  || { falla juntar; cat $O/logs/juntar.log; }
cat $O/logs/juntar.log
G=$(python -c "import json; print(json.load(open('$R/t7_detectores.json'))['ganador'])" 2>/dev/null || echo 0)
paso "receta ganadora: $G"
date +%s > $O/t_evals

# 6) maestro: la receta ganadora con los dos partidos (no se mide; su umbral, con las dos validaciones juntas)
case "$G" in
  0) PM=none; UM=none ;;
  1) PM=$T4/tanda4_rfdetr_veo2_best.pth; UM=$T4/tanda4_umbral_sim.json ;;
  2) PM=$T5/tanda5_rfdetr_margen_best.pth; UM=$T5/tanda5_umbral_sim.json ;;
  3) entrenar T --real $P1:1 $GO:2 --epochs 40 ;;
  4) entrenar T --real $P1:1 $GO:2 --epochs 40 --pesos $T5/tanda5_rfdetr_margen_best.pth ;;
  5) entrenar T --real $P1:4 $GO:6 --renders "$REN" --sim-max 3600 --epochs 10 ;;
esac
if [ "$G" -ge 3 ] 2>/dev/null; then PM=$R/t7_T.pth; UM=$R/t7_T_umbral.json; fi
printf '{"receta": "%s", "pesos": "%s", "umbral": "%s"}\n' "$G" "$PM" "$UM" > $R/t7_maestro.json
date +%s > $O/t_maestro

# 7) velocidad en las muestras de Hospitalet (planear la tanda 8)
paso velocidad Hospitalet
python scripts/gpu/tanda7_velocidad.py --pesos "$PM" --videos outputs/videos_privados/hospitalet/muestras/* \
  --out $O/hosp > $O/logs/velocidad.log 2>&1 || falla velocidad
cp $O/hosp/velocidad.json $R/t7_velocidad.json 2>/dev/null
kill $SMI 2>/dev/null
date +%s > $O/t_fin

# 8) empaquetar
tar czf $R/t7_dets.tgz $DT $O/hosp outputs/real/gotics-corte/banda.json outputs/real/gotics-corte/banda.cesped.npy \
  2>/dev/null
tar czf $R/t7_logs.tgz $O/logs $O/evals $O/t0 $O/t_* $M/*/metrics.csv $M/*/training_config.json $M/*/conjunto.json \
  $M/*/hparams.yaml 2>/dev/null
(cd $R && sha256sum t7_* > t7_sha256.txt)
ls -la $R
paso "tanda7 terminada"
