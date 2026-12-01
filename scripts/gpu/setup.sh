#!/usr/bin/env bash
# Prepara una máquina con GPU NVIDIA (vast.ai, RunPod, tu PC…) para RuckSim.
# Ejecutar desde la raíz del repositorio clonado:   bash scripts/gpu/setup.sh
set -euo pipefail
if command -v apt-get >/dev/null; then
  SUDO=""; [ "$(id -u)" -ne 0 ] && SUDO="sudo"
  # algunos hosts no llegan a security.ubuntu.com y apt se queda colgado: tiempo límite y sin abortar
  APT_OPTS="-o Acquire::http::Timeout=20 -o Acquire::https::Timeout=20 -o Acquire::Retries=1"
  $SUDO apt-get $APT_OPTS update -qq || echo "aviso: apt-get update incompleto"
  $SUDO apt-get $APT_OPTS install -y -qq ffmpeg git curl libgl1 libxi6 libxkbcommon0 libsm6 libxrender1 libxxf86vm1 libxfixes3 >/dev/null
fi
# bpy 5.3 (Blender como módulo de Python) necesita Python 3.13: entorno propio con uv
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
uv venv --python 3.13 .venv
# shellcheck disable=SC1091
source .venv/bin/activate
uv pip install -e ".[dev,eval,blender]" ultralytics albumentations OpenEXR
python - <<'PY'
import bpy, torch
import rucksim.blender.build as B
print("Blender", bpy.app.version_string, "| torch", torch.__version__, "| CUDA", torch.cuda.is_available())
print("Cycles GPU:", B._enable_gpu())
PY
# personas realistas (MPFB2): opcional, no bloquea si falla la descarga
bash scripts/assets_realismo.sh || echo "aviso: sin personas realistas (MPFB)"
python -m pytest -q
echo "Listo. Activa el entorno con: source .venv/bin/activate"
