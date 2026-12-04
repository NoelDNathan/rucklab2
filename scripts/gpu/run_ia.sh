#!/usr/bin/env bash
# Tanda IA: jugadores de rugby generados (foto con Z-Image-Turbo, 3D con TRELLIS) para comparar realismo.
# Imagen: pytorch/pytorch:2.4.0-cuda12.1-cudnn9-devel (TRELLIS necesita nvcc y torch 2.4). Desde la raíz del repo:
#     bash scripts/gpu/run_ia.sh
# Deja resultados_gpu/ia_glb.tgz (GLB + recortes) y ia_fotos.tgz. Reanudable.
set -uo pipefail
O=outputs/ia
R=resultados_gpu
mkdir -p $O/logs $R
date +%s > $O/t0
export PIP_CONSTRAINT=$PWD/$O/constraints.txt
printf 'torch==2.4.0\ntorchvision==0.19.0\n' > "$PIP_CONSTRAINT"
export HF_HUB_ENABLE_HF_TRANSFER=0 TORCH_CUDA_ARCH_LIST="8.9"   # hf_transfer se colgaba con este repo

# 1) dependencias
if [ ! -f $O/deps_ok ]; then
  (
    set -e
    command -v git >/dev/null || (timeout 120 apt-get update -q && timeout 300 apt-get install -y -q git)
    timeout 300 apt-get install -y -q libgl1 libglib2.0-0 libegl1 libgomp1 libusb-1.0-0 >/dev/null 2>&1 || true
    pip install -q pillow imageio imageio-ffmpeg tqdm easydict opencv-python-headless scipy ninja rembg onnxruntime \
      trimesh xatlas pyvista pymeshfix igraph "transformers==4.46.3" "huggingface_hub==0.26.5" hf_transfer plyfile
    pip install -q git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8
    pip install -q xformers==0.0.27.post2 --index-url https://download.pytorch.org/whl/cu121
    pip install -q spconv-cu120
    pip install -q kaolin -f https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.4.0_cu121.html
    mkdir -p /tmp/ext
    [ -d /tmp/ext/nvdiffrast ] || git clone -q https://github.com/NVlabs/nvdiffrast.git /tmp/ext/nvdiffrast
    pip install -q --no-build-isolation /tmp/ext/nvdiffrast
    [ -d /tmp/ext/mip-splatting ] || git clone -q https://github.com/autonomousvision/mip-splatting.git /tmp/ext/mip-splatting
    pip install -q --no-build-isolation /tmp/ext/mip-splatting/submodules/diff-gaussian-rasterization/
    [ -d $HOME/TRELLIS ] || git clone -q --recurse-submodules https://github.com/microsoft/TRELLIS.git $HOME/TRELLIS
    # open3d solo lo importa la variante de texto (y choca con la libstdc++ de conda): módulo vacío
    mkdir -p $HOME/stubs/open3d && printf "class geometry:\n    TriangleMesh = object\n" > $HOME/stubs/open3d/__init__.py
    # entorno aparte para Z-Image (diffusers y transformers recientes, otro torch)
    pip install -q uv
    [ -d $HOME/zimg ] || uv venv -q -p 3.11 $HOME/zimg
    VIRTUAL_ENV=$HOME/zimg PIP_CONSTRAINT= uv pip install -q torch --index-url https://download.pytorch.org/whl/cu124
    VIRTUAL_ENV=$HOME/zimg PIP_CONSTRAINT= uv pip install -q "diffusers>=0.36" "transformers>=4.51" accelerate hf_transfer sentencepiece
    $HOME/zimg/bin/python -c "from diffusers import ZImagePipeline; import torch; print('zimg ok', torch.__version__)"
    python -c "import torch, xformers, spconv, nvdiffrast.torch, diff_gaussian_rasterization, kaolin; print('deps ok', torch.__version__, torch.cuda.is_available())"
  ) > $O/logs/deps.log 2>&1 && touch $O/deps_ok
fi
date +%s > $O/t_deps
[ -f $O/deps_ok ] || { echo "dependencias con errores: $O/logs/deps.log"; exit 1; }

# 2) fotos (Z-Image) y 3) 3D (TRELLIS), en procesos separados para liberar la GPU entre uno y otro
PIP_CONSTRAINT= $HOME/zimg/bin/python scripts/gpu/ia/gen_fotos.py $O/fotos --n-semillas 2 > $O/logs/fotos.log 2>&1
date +%s > $O/t_fotos
PYTHONPATH=$HOME/TRELLIS:$HOME/stubs python scripts/gpu/ia/trellis_glb.py $O/fotos $O/glb > $O/logs/trellis.log 2>&1
date +%s > $O/t_trellis

# 4) empaquetado
tar czf $R/ia_glb.tgz -C $O glb
tar czf $R/ia_fotos.tgz -C $O fotos logs t0 t_deps t_fotos t_trellis
echo "tanda ia terminada"
