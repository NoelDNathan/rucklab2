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
# recursos CC0 de MakeHuman para --estilo veo2 (pelo, cejas, pieles con textura): ~280 MB, se extrae una parte
MH_ZIP="$D/makehuman_system_assets_cc0.zip"
MH_SHA=b542127a8e25547c7c29c19f2d1d2adb9a664c80396ecd694095dbc8028a0107
if [ ! -s "$MH_ZIP" ]; then
  curl -sL --retry 3 --max-time 900 -o "$MH_ZIP" \
    "https://files.makehumancommunity.org/asset_packs/makehuman_system_assets/makehuman_system_assets_cc0.zip"
fi
echo "$MH_SHA  $MH_ZIP" | sha256sum -c -
if [ ! -d outputs/assets/makehuman/hair ]; then
  mkdir -p outputs/assets/makehuman
  unzip -q -o "$MH_ZIP" 'hair/*' 'skins/young_*_male*' 'skins/middleage_*_male*' 'eyebrows/*' -d outputs/assets/makehuman
fi
