#!/usr/bin/env bash
# Tanda 8b: rehacer los trozos de la pasada que un paquete dañado dejó cortados, cuando termine la tanda 9.
#
# Los tres vídeos largos de Hospitalet (`1era parte.MOV`, `2da parte A.MOV`, `2nda Parte B.mp4`) tienen bloques de 4 KB
# a cero. La primera versión de `hosp_pasada.decodificar` paraba el trozo en el primer paquete que no se podía
# decodificar; la nueva lo salta y apunta los frames con artefactos (`danados`). Aquí: borrar los trozos cortados
# (sin `danados` y con menos frames de los que tocan), rehacerlos, recalcular las pistas y volver a empaquetar.
#     bash scripts/gpu/run_tanda8b.sh PID_DE_RUN_TANDA9
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
# shellcheck disable=SC1091
source .venv/bin/activate
O=outputs/tanda8
R=resultados_gpu
paso() { echo "$(date +%T) 8b $*" | tee -a $O/logs/progreso.txt; }
falla() { echo "$(date +%T) 8b FALLO $*" | tee -a $O/logs/fallos.txt $O/logs/progreso.txt; }

paso "esperando a que acabe la tanda 9 (PID $1)"
while kill -0 "$1" 2>/dev/null; do sleep 30; done
paso "trozos cortados"
python - <<'EOF' > $O/logs/cortados.txt 2>&1
import json
from pathlib import Path

import numpy as np

p = Path("outputs/tanda8/pasada")
for f in sorted((p / "trozos").glob("*.npz")):
    z = np.load(f)
    m = json.loads(str(z["meta"]))
    if "danados" not in z.files and len(z["idx"]) < m["f1x"] - m["f0"]:
        print(f.stem, len(z["idx"]), m["f1x"] - m["f0"])
        f.unlink()
        (p / "torsos" / f"{f.stem}.tar").unlink(missing_ok=True)
EOF
paso "$(wc -l < $O/logs/cortados.txt) trozos cortados"
cat $O/logs/cortados.txt
V=entrada/videos
python scripts/gpu/hosp_pasada.py --videos "$V"/*.MOV "$V"/*.mp4 --out $O/pasada \
  --maestro outputs/vast/tanda4/tanda4_rfdetr_veo2_best.pth --umbral outputs/vast/tanda4/tanda4_umbral_sim.json \
  --t5 outputs/vast/tanda7/t7_T5.pth --dorsal outputs/modelos/dorsal_veo2/dorsal.pt --procesos 5 \
  > $O/logs/pasada_8b.log 2>&1 || falla "pasada 8b"
tail -1 $O/logs/pasada_8b.log | tee -a $O/logs/progreso.txt
paso pistas
RUCKSIM_TORCH_DEVICE=cpu python scripts/gpu/hosp_track.py --pasada $O/pasada --out $O/pistas \
  --procesos $(( $(nproc) - 2 )) > $O/logs/pistas_8b.log 2>&1 || falla pistas
grep -E "^[^ ]+: .* cajas" $O/logs/pistas_8b.log | tee -a $O/logs/progreso.txt
paso empaquetar
python - <<'EOF' > $O/logs/ligeros_8b.log 2>&1
import numpy as np
from pathlib import Path
o = Path("outputs/tanda8/ligeros")
o.mkdir(parents=True, exist_ok=True)
for f in sorted(Path("outputs/tanda8/pasada/trozos").glob("*.npz")):
    z = np.load(f)
    ks = [k for k in ("idx", "t", "H", "det", "raw", "t5", "dor", "danados", "meta") if k in z.files]
    np.savez_compressed(o / f.name, **{k: z[k] for k in ks})
EOF
cp $O/pasada/plan.json $O/pistas/ 2>/dev/null
tar czf $R/t8_pistas.tgz -C $O pistas -C pasada indices
tar czf $R/t8_ligeros.tgz -C $O ligeros
tar cf $R/t8_torsos.tar -C $O/pasada torsos
tar cf $R/t8_fotos.tar -C $O/pasada fotos
cp outputs/hosp_ceros.json $O/logs/ 2>/dev/null
tar czf $R/t8_logs.tgz $O/logs $O/t0 $O/t_*
(cd $R && sha256sum t8_* > t8_sha256.txt)
paso "tanda8b terminada"
