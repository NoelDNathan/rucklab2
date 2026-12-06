"""Compacta los renders terminados de un lote en la máquina de GPU (cada imagen deja dos PNG de ~1,3 MB: con muchas
decenas de miles no caben en el disco).

    python scripts/gpu/compactar.py outputs/tanda4/lote/renders           # frames_movil a JPEG, sin frames/ limpios
    python scripts/gpu/compactar.py outputs/tanda4/clips/renders --clips   # sin PNG: quedan video.mp4 y video_limpio.mp4

Solo toca carpetas con `render_meta.json` (terminadas: el render ya no las reanuda) y deja la marca `.compactado`.
`train_rfdetr.build_coco` lee `frames_movil/*.jpg` igual que los PNG.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import cv2


def compactar(d: Path, clips: bool, calidad: int = 95) -> int:
    n = 0
    fm = d / "frames_movil"
    if clips:
        shutil.rmtree(fm, ignore_errors=True)
    else:
        for png in sorted(fm.glob("*.png")):
            im = cv2.imread(str(png))
            if im is None or not cv2.imwrite(str(png.with_suffix(".jpg")), im, [cv2.IMWRITE_JPEG_QUALITY, calidad]):
                continue                                   # si falla, se queda el PNG
            png.unlink()
            n += 1
    shutil.rmtree(d / "frames", ignore_errors=True)        # los limpios: el vídeo limpio queda en video_limpio.mp4
    shutil.rmtree(d / "exr", ignore_errors=True)
    (d / ".compactado").write_text(str(n))
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("renders")
    ap.add_argument("--clips", action="store_true", help="borra también frames_movil (quedan los vídeos)")
    a = ap.parse_args()
    for d in sorted(Path(a.renders).glob("*")):
        if (d / "render_meta.json").exists() and not (d / ".compactado").exists():
            print(d.name, compactar(d, a.clips), flush=True)


if __name__ == "__main__":
    main()
