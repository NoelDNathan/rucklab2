"""Fotos de jugadores de rugby de cuerpo entero con Z-Image-Turbo (Apache 2.0, sin registro), para pasarlas a 3D con
TRELLIS. (FLUX.1-schnell pide aceptar la licencia con una cuenta de Hugging Face.)

    python scripts/gpu/ia/gen_fotos.py OUT [--n-semillas 2]

Equipación blanca y lisa (luego se recolorea por equipos conservando pliegues y sombras), brazos algo separados del
cuerpo (postura A: facilita poner el esqueleto) y fondo liso (TRELLIS lo recorta).
"""
import argparse
import json
from pathlib import Path

import torch

QUIEN = [
    "muscular white man in his twenties with short brown hair and broad shoulders",
    "heavy-set Pacific Islander prop forward with a very big build and dark curly hair",
    "lean athletic black man with very short hair, a fast winger",
    "stocky white man in his thirties with a short beard, a back-row forward",
    "tall lanky white man with blond hair, a lock forward",
    "compact muscular man of South Asian descent with short black hair, a scrum-half",
    "big black man with a shaved head and a thick neck, a hooker",
    "athletic mixed-race man with short dreadlocks tied back, a centre",
    "white man in his late twenties with a buzz cut and slightly chubby belly, an amateur prop",
    "slim white man with dark wavy hair and stubble, a fly-half",
    "muscular East Asian man with short black hair, a flanker",
    "red-haired freckled white man with a muscular build, a number eight",
]
FOTO = ("full body studio photograph of a {who}, rugby player, standing upright in a relaxed A-pose with both arms "
        "held slightly away from the body and hands open, feet shoulder-width apart, facing the camera, wearing a plain "
        "white short-sleeve rugby jersey without any logo or number, plain white rugby shorts, white knee-high socks and "
        "black rugby boots, the whole body visible from the top of the head to the boots, plain light grey seamless "
        "background, soft even studio lighting, sharp focus, photorealistic")


# brazos bien separados (en la primera tanda TRELLIS fundía brazos y manos con el tronco y la cadera)
FOTO_A = FOTO.replace("standing upright in a relaxed A-pose with both arms held slightly away from the body and hands "
                      "open", "standing upright in a wide A-pose with both arms straight and raised about 40 degrees "
                      "away from the torso, hands open and far from the hips, clear gap between arms and body")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--n-semillas", type=int, default=2)
    ap.add_argument("--brazos-abiertos", action="store_true")
    a = ap.parse_args()
    foto = FOTO_A if a.brazos_abiertos else FOTO
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    from diffusers import ZImagePipeline
    import os
    src = os.environ.get("ZIMAGE_PATH", "Tongyi-MAI/Z-Image-Turbo")   # carpeta local si se bajó aparte (aria2)
    pipe = ZImagePipeline.from_pretrained(src, torch_dtype=torch.bfloat16)
    pipe.enable_model_cpu_offload()
    meta = []
    for i, who in enumerate(QUIEN):
        for s in range(a.n_semillas):
            name = f"j{i:02d}_{s}"
            if (out / f"{name}.png").exists():
                continue
            g = torch.Generator("cuda").manual_seed(1000 * i + s + (500 if a.brazos_abiertos else 0))
            im = pipe(prompt=foto.format(who=who), height=1344, width=768, num_inference_steps=9, guidance_scale=0.0,
                      generator=g).images[0]
            im.save(out / f"{name}.png")
            meta.append({"nombre": name, "quien": who, "semilla": 1000 * i + s})
            print(name, flush=True)
    (out / "fotos.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
