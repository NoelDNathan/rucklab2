"""Foto → persona 3D con textura (GLB) con TRELLIS (Microsoft, MIT).

    PYTHONPATH=$HOME/TRELLIS python scripts/gpu/ia/trellis_glb.py FOTOS OUT
"""
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("ATTN_BACKEND", "xformers")
os.environ.setdefault("SPCONV_ALGO", "native")

from PIL import Image  # noqa: E402

from trellis.pipelines import TrellisImageTo3DPipeline  # noqa: E402
from trellis.utils import postprocessing_utils  # noqa: E402


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    pipe = TrellisImageTo3DPipeline.from_pretrained("microsoft/TRELLIS-image-large")
    pipe.cuda()
    for p in sorted(src.glob("*.png")):
        dst = out / f"{p.stem}.glb"
        if dst.exists():
            continue
        t = time.time()
        try:
            img = Image.open(p)
            pre = pipe.preprocess_image(img)
            pre.save(out / f"{p.stem}_recorte.png")
            r = pipe.run(pre, seed=1, preprocess_image=False,
                         sparse_structure_sampler_params={"steps": 12, "cfg_strength": 7.5},
                         slat_sampler_params={"steps": 12, "cfg_strength": 3.0})
            glb = postprocessing_utils.to_glb(r["gaussian"][0], r["mesh"][0], simplify=0.9, texture_size=2048)
            glb.export(str(dst))
            print(p.stem, f"{time.time() - t:.0f} s", flush=True)
        except Exception as e:  # una foto mala no para el lote
            print(p.stem, "ERROR", repr(e)[:300], flush=True)


if __name__ == "__main__":
    main()
