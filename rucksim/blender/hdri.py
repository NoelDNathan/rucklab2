"""Entornos fotográficos reales (HDRI de Poly Haven, CC0) para la luz y el fondo del render.

    python -m rucksim.blender.hdri bajar        # ~500 MB en outputs/assets/hdri (lo llama assets_realismo.sh)

La lista fija (`data/hdri.json`, con MD5) mezcla atardeceres, tardes de sol y días nublados en parques, estadios y
campos. El sol se coloca en la dirección del píxel más brillante del HDRI, así sombras y cielo cuadran.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

LISTA = Path(__file__).parent / "data" / "hdri.json"
DIR = Path("outputs/assets/hdri")


def lista():
    return json.loads(LISTA.read_text())


def ruta(h):
    return DIR / Path(h["url"]).name


def bajar():
    DIR.mkdir(parents=True, exist_ok=True)
    for h in lista():
        p = ruta(h)
        if p.exists() and hashlib.md5(p.read_bytes()).hexdigest() == h["md5"]:
            continue
        subprocess.run(["curl", "-sL", "--retry", "3", "--max-time", "600", "-o", str(p), h["url"]], check=True)
        if hashlib.md5(p.read_bytes()).hexdigest() != h["md5"]:
            raise RuntimeError(f"MD5 distinto: {p}")
        print("bajado", p.name, flush=True)


def sol(h):
    """(elevación, acimut) en grados del sol según el HDRI (píxel más brillante tras suavizar), y su intensidad
    relativa (0 en días nublados sin sol). Se guarda en caché junto al archivo."""
    p = ruta(h)
    cache = p.with_suffix(".sol.json")
    if cache.exists():
        return json.loads(cache.read_text())
    import cv2
    im = cv2.imread(str(p), cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR)
    small = cv2.resize(im, (512, 256), interpolation=cv2.INTER_AREA)
    lum = small @ np.array([0.0722, 0.7152, 0.2126], np.float32)
    lum = cv2.GaussianBlur(lum, (5, 5), 0)
    v, u = np.unravel_index(int(lum.argmax()), lum.shape)
    elev = 90.0 - (v + 0.5) / 256 * 180.0
    # equirectangular de Blender: u = 0,5 mira a −X... el acimut se convierte en `setup_world_hdri`
    lon = ((u + 0.5) / 512 - 0.5) * 360.0
    pico = float(lum.max() / max(np.median(lum), 1e-6))
    out = {"elev": float(elev), "lon": float(lon), "pico": pico}
    cache.write_text(json.dumps(out))
    return out


if __name__ == "__main__" and sys.argv[1:] == ["bajar"]:
    bajar()
