#!/usr/bin/env bash
# Tras `run_tanda6.sh`: A_small se entrenó con la versión que solo guardaba el «mejor» en la validación sin etiquetas
# (saturada: ~0,97 ya en el paso 0). Se reentrena con la versión que guarda el final y el paso 1000, y se embeben
# los puntos intermedios de todos los modelos para elegir en la simulación.
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
O=outputs/tanda6
R=resultados_gpu
E=entrada
# shellcheck disable=SC1091
source .venv/bin/activate
while [ ! -f $O/t_fin ]; do sleep 20; done
mv $O/reid/A_small.pt $O/reid/A_small_v1_mejorval.pt
python -m tracking_lab.train_reid_tramos --tramos $O/tramos --train santboi1 santboi2 --val daventry --arch small \
  --init $E/clean.pt --descongelar 6 --pasos 4000 --out $O/reid/A_small.pt > $O/logs/reid_A_small_v2.log 2>&1
mkdir -p $O/emb_extra
for m in $O/reid/A_small.pt $O/reid/A_small_p1000.pt $O/reid/A_base_p1000.pt $O/reid/C_small_p1000.pt \
         $O/reid/C_base_p1000.pt; do
  n=$(basename $m .pt)
  [ -f $m ] || continue
  for c in $O/sim/*/; do
    python -m tracking_lab.sim_asociacion embeber --crops $c/crops.npy --modelo $m --out $O/emb_extra/sim_$(basename $c)_$n.npy
  done
  python -m tracking_lab.sim_asociacion embeber --crops $O/real/crops_rfdetr.npy --modelo $m --out $O/emb_extra/real_$n.npy
done > $O/logs/emb_extra.log 2>&1
tar cf $R/tanda6_emb_extra.tar -C $O emb_extra
cp $O/reid/A_small.pt $R/A_small_v2.pt
cp $O/reid/*_p1000.pt $R/ 2>/dev/null
tar czf $R/tanda6_logs_extra.tgz $O/logs $O/reid/*.json
(cd $R && sha256sum tanda6_emb_extra.tar A_small_v2.pt *_p1000.pt tanda6_logs_extra.tgz > tanda6_sha256_extra.txt)
date +%s > $O/t_extra
echo "extra terminada"
