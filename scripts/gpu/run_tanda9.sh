#!/usr/bin/env bash
# Tanda 9 en la misma máquina de la tanda 8 (vídeos, entorno y datos de la tanda 7 ya están): detector alumno con las
# autoetiquetas de Hospitalet.
#
#   1) conjunto del alumno (`hosp_alumno_datos.py`): 1 frame/s de Hospitalet, pistas de ≥ 1 s, dudas tapadas;
#   2) S1 = maestro (receta 1, tanda 4) afinado con Hospitalet + 2000 renders, SIN GT real: se mide en prueba1 y en
#      Gòtics (no ha visto ninguno) con la regla de la tanda 7 frente a la receta 1 (sus medidas de la tanda 7);
#   3) solo si S1 gana: F = lo mismo + GT real de prueba1 y Gòtics (no se mide: es el modelo final).
#
# El umbral de cada modelo sale de su validación (Hospitalet; F también la de los dos partidos), nunca del partido con
# el que se mide. El tramo reservado de Hospitalet no entra en nada. Desde la raíz del repo:
#     bash scripts/gpu/run_tanda9.sh
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
# shellcheck disable=SC1091
source .venv/bin/activate
O=outputs/tanda9
R=resultados_gpu
M=$O/m
DT=outputs/tanda7/dets
T4=outputs/vast/tanda4
T7=outputs/tanda7
P1=$T7/datos/prueba1
GO=$T7/datos/gotics
mkdir -p $O/logs $O/evals $R $M
paso() { echo "$(date +%T) $*" | tee -a $O/logs/progreso.txt; }
falla() { echo "$(date +%T) FALLO $*" | tee -a $O/logs/fallos.txt $O/logs/progreso.txt; }

# Con SIN_ESPERA=1 arranca ya (la tanda 8 terminó por otro camino, p. ej. la 8b).
if [ -z "${SIN_ESPERA:-}" ]; then
  paso "esperando a la tanda 8"
  while ! grep -q "tanda8 terminada" outputs/tanda8/logs/progreso.txt 2>/dev/null; do
    grep -q FALLO outputs/tanda8/logs/progreso.txt 2>/dev/null && { falla "la tanda 8 falló: no sigo"; exit 1; }
    sleep 30
  done
fi
date +%s > $O/t0
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 10 > $O/logs/gpu_uso.csv &
SMI=$!

# 1) datos
paso "datos del alumno"
python scripts/gpu/hosp_alumno_datos.py --t8 outputs/tanda8 --out $O/datos/hosp --procesos 16 \
  > $O/logs/datos.log 2>&1 || { falla datos; tail -20 $O/logs/datos.log; exit 1; }
tail -1 $O/logs/datos.log | tee -a $O/logs/progreso.txt
date +%s > $O/t_datos

EVS=""
lanzar_eval() {  # receta modelo clip umbral
  local f=$O/evals/$1_$2_$3
  printf '[{"receta": "%s", "modelo": "%s", "clip": "%s", "dets": "%s", "umbral": "%s"}]\n' \
    "$1" "$2" "$3" "$DT/$2_$3.npy" "$4" > "$f.pares.json"
  RUCKSIM_TORCH_DEVICE=cpu OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 \
    python -m tracking_lab.eval_detectores --pares "$f.pares.json" --out "$f.res.json" > "$f.log" 2>&1 &
  EVS="$EVS $!"
}
entrenar() {  # nombre, argumentos de train_mezcla
  local n=$1; shift
  paso "entrenar $n"
  python -m tracking_lab.train_mezcla --out $M/$n "$@" > $O/logs/train_$n.log 2>&1 || { falla entreno $n; return 1; }
  cp $M/$n/checkpoint_best_total.pth $R/t9_$n.pth || { falla pesos $n; return 1; }
  rm -f $M/$n/last.ckpt
  python -m tracking_lab.umbral_sim --valid $M/$n/datos/valid --pesos $R/t9_$n.pth --out $R/t9_${n}_umbral.json \
    --paso 1 --multiclase > $O/logs/umbral_$n.log 2>&1 || { falla umbral $n; return 1; }
  date +%s > $O/t_$n
}

# 2) S1 y su medida en los dos partidos
REN="$T7/lote/renders/*"
if entrenar S1 --real $O/datos/hosp:1 --renders "$REN" --sim-max 2000 --epochs 8 --pesos $T4/tanda4_rfdetr_veo2_best.pth
then
  python scripts/gpu/tanda7_detectar.py --modelo S1 --pesos $R/t9_S1.pth --umbral $R/t9_S1_umbral.json \
    --clips prueba1 gotics --out $DT --embeber > $O/logs/det_S1.log 2>&1 || falla det S1
  for c in prueba1 gotics; do lanzar_eval S1 S1 $c $R/t9_S1_umbral.json; done
  cp $T7/evals/1_D1_*.res.json $O/evals/          # receta 1 (el maestro), medida igual en la tanda 7
  paso "esperando medidas"
  # shellcheck disable=SC2086
  wait $EVS
  python -m tracking_lab.eval_detectores --juntar $O/evals --out $R/t9_detectores.json > $O/logs/juntar.log 2>&1 \
    || { falla juntar; cat $O/logs/juntar.log; }
  cat $O/logs/juntar.log | tee -a $O/logs/progreso.txt
fi
G=$(python -c "import json; print(json.load(open('$R/t9_detectores.json'))['ganador'])" 2>/dev/null || echo 1)
paso "gana: $G"
date +%s > $O/t_evals

# 3) modelo final (no se mide), solo si el alumno gana al maestro
if [ "$G" = S1 ]; then
  entrenar F --real $O/datos/hosp:1 $P1:4 $GO:6 --renders "$REN" --sim-max 2000 --epochs 8 \
    --pesos $T4/tanda4_rfdetr_veo2_best.pth || true
fi
kill $SMI 2>/dev/null
date +%s > $O/t_fin

# 4) empaquetar (sin las imágenes de Hospitalet: se rehacen en 3 min con los vídeos y las pistas)
tar czf $R/t9_logs.tgz $O/logs $O/evals $O/t0 $O/t_* $O/datos/hosp/conjunto.json $M/*/metrics.csv \
  $M/*/training_config.json $M/*/datos/conjunto.json 2>/dev/null
tar czf $R/t9_dets.tgz $DT/S1_* 2>/dev/null
(cd $R && sha256sum t9_* > t9_sha256.txt)
ls -la $R | grep t9_
paso "tanda9 terminada"
