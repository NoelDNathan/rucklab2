#!/usr/bin/env bash
# Tanda 9, paso 3 abreviado (si S1 gana): el F previsto (8 épocas desde el maestro) no cabía en el tope de 5 $. Aquí F
# sale de los pesos de S1 con 3 épocas más, añadiendo el GT real de prueba1 y Gòtics. Antes se quitan del conjunto de
# Hospitalet las cajas de espectadores pegados a la cámara (`hosp_alumno_filtrar.py`). F no se mide: es el modelo
# final para sacar las etiquetas de Hospitalet. Lo lanza un guardián al cortar `run_tanda9.sh` justo antes de su F.
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
# shellcheck disable=SC1091
source .venv/bin/activate
O=outputs/tanda9
R=resultados_gpu
M=$O/m
DT=outputs/tanda7/dets
T7=outputs/tanda7
P1=$T7/datos/prueba1
GO=$T7/datos/gotics
REN="$T7/lote/renders/*"
paso() { echo "$(date +%T) $*" | tee -a $O/logs/progreso.txt; }
falla() { echo "$(date +%T) FALLO $*" | tee -a $O/logs/fallos.txt $O/logs/progreso.txt; }

paso "filtrar espectadores"
python scripts/gpu/hosp_alumno_filtrar.py --t8 outputs/tanda8 --datos $O/datos/hosp > $O/logs/filtrar.log 2>&1 \
  || falla filtrar
cat $O/logs/filtrar.log | tee -a $O/logs/progreso.txt
paso "entrenar F (desde S1, 3 épocas)"
rm -rf $M/F
if python -m tracking_lab.train_mezcla --out $M/F --real $O/datos/hosp:1 $P1:4 $GO:6 --renders "$REN" \
     --sim-max 2000 --epochs 3 --pesos $R/t9_S1.pth > $O/logs/train_F.log 2>&1; then
  cp $M/F/checkpoint_best_total.pth $R/t9_F.pth
  rm -f $M/F/last.ckpt
  python -m tracking_lab.umbral_sim --valid $M/F/datos/valid --pesos $R/t9_F.pth --out $R/t9_F_umbral.json \
    --paso 1 --multiclase > $O/logs/umbral_F.log 2>&1 || falla umbral F
else
  falla entreno F
fi
date +%s > $O/t_fin
tar czf $R/t9_logs.tgz $O/logs $O/evals $O/t0 $O/t_* $O/datos/hosp/conjunto.json $M/*/metrics.csv \
  $M/*/training_config.json $M/*/datos/conjunto.json 2>/dev/null
tar czf $R/t9_dets.tgz $DT/S1_* 2>/dev/null
(cd $R && sha256sum t9_* > t9_sha256.txt)
ls -la $R | grep t9_
paso "tanda9 terminada"
