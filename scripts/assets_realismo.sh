#!/usr/bin/env bash
# Personas realistas (render con --personas mpfb): instala la extensión MPFB2 en el bpy del entorno.
# Los ciclos de movimiento capturado ya están en el repositorio (rucksim/blender/data/cmu_ciclos.npz);
# para regenerarlos: python -m rucksim.blender.mocap preparar  (baja ~150 MB de Hugging Face).
# Ejecutar desde la raíz del repositorio:   bash scripts/assets_realismo.sh
set -euo pipefail
D=outputs/assets/descargas
mkdir -p "$D"
ZIP="$D/mpfb-2.0.18.zip"
SHA=c075b3e9b94b8e5556a5f03f4653602d02ea306de08126e8f55ed6dee28a2dad
URL="https://extensions.blender.org/download/sha256:$SHA/add-on-mpfb-v2.0.18.zip?repository=%2Fapi%2Fv1%2Fextensions%2F&blender_version_min=4.2.0"
if [ ! -s "$ZIP" ]; then
  curl -sL --retry 3 --max-time 600 -o "$ZIP" "$URL"
fi
echo "$SHA  $ZIP" | sha256sum -c -
python - <<'PY'
from rucksim.blender.humans import ensure_mpfb
HS = ensure_mpfb()
import bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
ensure_mpfb()
from rucksim.blender.mocap import load_library
lib = load_library()
print("MPFB listo |", len(lib["names"]), "ciclos de CMU:", ", ".join(sorted(set(lib["cls"].tolist()))))
PY
# entornos fotográficos (HDRI de Poly Haven, CC0) para --estilo veo2: ~500 MB, con MD5
python -m rucksim.blender.hdri bajar
