#!/usr/bin/env bash
# Tanda 10 (fase 2 del plan de identidad, punto 3): lector de dorsales con un modelo de visión y lenguaje (Qwen3-VL,
# Apache 2.0) sin entrenar, frente a DorsalNet.
#
#   1) DorsalNet afinado por pliegues de pistas en los 1.200 recortes de Hospitalet (`lectores.py kfold`);
#   2) banco: Qwen3-VL 4B y 8B, recortes escalados a 224 y 320 px, en los 1.200 de Hospitalet y en la muestra de
#      3.000 recortes de los clips ELEGIR del render;
#   3) se elige la configuración con la suma de los AP de los dos bancos; entre las que quedan a ≤ 0,02 de la mejor,
#      la más barata (nunca con COMPROBAR, que solo mide);
#   4) con la elegida: todos los recortes ≥ 40 px de los 8 clips del render (94 k) y todos los torsos de Hospitalet
#      de la tanda 8 (160 k; ninguno en el margen del examen).
#
# Datos subidos antes: outputs/lectores/{hosp_1200.npz,render_elegir.npz,render/*.tar}, outputs/tanda8/torsos/*.tar,
# outputs/modelos/dorsal_veo2/dorsal.pt. Desde la raíz del repo:   bash scripts/gpu/run_tanda10.sh
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
# shellcheck disable=SC1091
source .venv/bin/activate
export HF_HOME=/root/hf HF_XET_HIGH_PERFORMANCE=1
python -c "import sklearn" 2>/dev/null || uv pip install -q scikit-learn      # lectores medir (AUC)
O=outputs/tanda10
L=outputs/lectores
mkdir -p $O/logs
paso() { echo "$(date +%T) $*" | tee -a $O/logs/progreso.txt; }
falla() { echo "$(date +%T) FALLO $*" | tee -a $O/logs/fallos.txt $O/logs/progreso.txt; }
date +%s > $O/t0
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv,noheader -l 10 > $O/logs/gpu_uso.csv &
SMI=$!

paso "modelos"
for m in Qwen/Qwen3-VL-4B-Instruct Qwen/Qwen3-VL-8B-Instruct; do
  python -c "from huggingface_hub import snapshot_download as s; print(s('$m'))" >> $O/logs/descarga.log 2>&1 \
    || falla "descarga $m"
done
date +%s > $O/t_modelos

paso "kfold"
python -m tracking_lab.lectores kfold > $O/logs/kfold.log 2>&1 || falla kfold

paso "banco"
for t in 4B 8B; do
  for lado in 224 320; do
    c=vlm${t,,}_${lado}
    for b in hosp_1200 render_elegir; do
      [ -f $L/${c}_$b.npy ] && continue
      python -m tracking_lab.lector_vlm --modelo Qwen/Qwen3-VL-$t-Instruct --lado $lado --npz $L/$b.npz \
        --out $L/${c}_$b.npy --bs 64 >> $O/logs/banco_$c.log 2>&1 || falla "banco $c $b"
      tail -1 $O/logs/banco_$c.log | tee -a $O/logs/progreso.txt
    done
  done
done
python -m tracking_lab.lectores medir --sufijos > $O/logs/medir.log 2>&1 || falla medir
cat $O/logs/medir.log | tee -a $O/logs/progreso.txt
date +%s > $O/t_banco

# 3) elección: suma de AP (hosp + render ELEGIR); empate (≤ 0,02) → menos parámetros × tokens de imagen
python - > $O/elegido.json <<'PY' || { falla eleccion; exit 1; }
import json
m = json.load(open("outputs/lectores/medidas.json"))
coste = {"vlm4b_224": 4 * 64, "vlm4b_320": 4 * 100, "vlm8b_224": 8 * 64, "vlm8b_320": 8 * 100}
s = {c: m[f"hosp/{c}"]["AP"] + m[f"render_elegir/{c}"]["AP"] for c in coste
     if f"hosp/{c}" in m and f"render_elegir/{c}" in m}
mejor = max(s.values())
c = min((k for k in s if s[k] >= mejor - 0.02), key=coste.get)
print(json.dumps({"elegido": c, "modelo": f"Qwen/Qwen3-VL-{c[3:5].upper()}-Instruct", "lado": int(c[-3:]),
                  "suma_AP": s}))
PY
cat $O/elegido.json | tee -a $O/logs/progreso.txt
MOD=$(python -c "import json; print(json.load(open('$O/elegido.json'))['modelo'])")
LADO=$(python -c "import json; print(json.load(open('$O/elegido.json'))['lado'])")

paso "render entero con $MOD a $LADO px"
python -m tracking_lab.lector_vlm --modelo "$MOD" --lado "$LADO" --tars $L/render --out $L/vlm_render --bs 96 \
  > $O/logs/render.log 2>&1 || falla render
tail -1 $O/logs/render.log | tee -a $O/logs/progreso.txt
date +%s > $O/t_render

paso "torsos de Hospitalet con $MOD a $LADO px"
python -m tracking_lab.lector_vlm --modelo "$MOD" --lado "$LADO" --tars outputs/tanda8/torsos --out $L/vlm_torsos \
  --bs 96 > $O/logs/torsos.log 2>&1 || falla torsos
tail -1 $O/logs/torsos.log | tee -a $O/logs/progreso.txt
date +%s > $O/t_torsos

kill $SMI
tar -czf resultados_tanda10.tgz $L/*.npy $L/medidas.json $L/vlm_render $L/vlm_torsos $O 2>/dev/null
sha256sum resultados_tanda10.tgz > resultados_tanda10.sha256
paso "tanda10 terminada"
