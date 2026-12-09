"""Banco real de Gòtics a partir de la exportación «CVAT for video 1.1» y del vídeo original.

    python -m tracking_lab.prep_gotics --video outputs/videos_privados/gotics/1parte.MOV \
        --xml outputs/videos_privados/gotics/annotations.xml --real outputs/real/gotics --src outputs/real/gotics-corte

- La tarea de CVAT empieza en el frame 2700 del vídeo (90,1 s; comprobado con los 180 frames exportados: el desfase
  es el mismo en todos) y etiqueta uno de cada 10 frames (0–1790), es decir, 3 por segundo.
- Cajas fiables = fotogramas clave de CVAT (puestas o retocadas a mano). Las interpoladas (`keyframe=0`) van a
  `ignorar.txt`: al final del tramo muchas flotan sobre nada. No puntúan y, al entrenar, se tapan.
- **Medida:** frames 0–1190 (los 120 primeros etiquetados), donde la tarea estaba terminada.
  **Entrenamiento** (solo cuando Gòtics no es el partido que se mide): todos los frames clave (0–1790).
- Todo a 1280×720 (como prueba1: los parámetros del tracker están en píxeles de esa resolución).
- Formato de `eval_real.load_real`: `gt/gt/gt.txt` (MOT, frame desde 1, clase 1 = jugador, 2 = árbitro) y `frames/`.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

OFFSET = 2700          # frame del vídeo = OFFSET + frame de CVAT
STEP = 10              # CVAT etiqueta uno de cada 10 frames
ULTIMO_MEDIDA = 1190   # último frame de CVAT que se usa para medir
ESCALA = 2 / 3         # 1920×1080 → 1280×720
CLASES = {"player": 1, "referee": 2}


def leer_cvat(xml_path):
    """Filas (frame_cvat, id, x1, y1, x2, y2, clase, keyframe, dorsal) a 1280×720."""
    root = ET.parse(xml_path).getroot()
    filas = []
    for t in root.findall("track"):
        tid, cls = int(t.get("id")), CLASES[t.get("label")]
        for b in t.findall("box"):
            if b.get("outside") == "1":
                continue
            x1, y1, x2, y2 = (float(b.get(k)) * ESCALA for k in ("xtl", "ytl", "xbr", "ybr"))
            num = next(((a.text or "").strip() for a in b.findall("attribute") if a.get("name") == "number"), "")
            filas.append((int(b.get("frame")), tid + 1, x1, y1, x2, y2, cls, int(b.get("keyframe") == "1"), num))
    return filas


def escribir_mot(path, filas):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for fr, tid, x1, y1, x2, y2, cls, *_ in sorted(filas):
            f.write(f"{fr // STEP + 1},{tid},{x1:.2f},{y1:.2f},{x2 - x1:.2f},{y2 - y1:.2f},1,{cls},1.0\n")


def extraer_frames(video, out, n):
    out.mkdir(parents=True, exist_ok=True)
    if len(list(out.glob("*.jpg"))) == n:
        return
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(video), "-vf",
                    f"select=between(n\\,{OFFSET}\\,{OFFSET + n - 1}),scale=1280:720", "-fps_mode", "passthrough",
                    "-q:v", "2", "-start_number", "0", str(out / "%06d.jpg")], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--xml", required=True)
    ap.add_argument("--real", default="outputs/real/gotics")
    ap.add_argument("--src", default="outputs/real/gotics-corte")
    a = ap.parse_args()
    real, src = Path(a.real), Path(a.src)
    filas = leer_cvat(a.xml)
    n = max(f[0] for f in filas) + 1
    extraer_frames(a.video, src / "frames30", n)
    fiables = [f for f in filas if f[7] == 1]
    dudosas = [f for f in filas if f[7] == 0]
    escribir_mot(real / "gt" / "gt" / "gt.txt", [f for f in fiables if f[0] <= ULTIMO_MEDIDA])
    escribir_mot(real / "gt" / "ignorar.txt", [f for f in dudosas if f[0] <= ULTIMO_MEDIDA])
    escribir_mot(real / "entreno" / "gt.txt", fiables)
    escribir_mot(real / "entreno" / "ignorar.txt", dudosas)
    (real / "gt" / "gt" / "labels.txt").write_text("player\nreferee\nother\n")
    fr = real / "frames"
    fr.mkdir(parents=True, exist_ok=True)
    for k in range(0, ULTIMO_MEDIDA + 1, STEP):
        dst = fr / f"{k // STEP:06d}.jpg"
        if not dst.exists():
            # enlace relativo: el árbol se copia tal cual a la máquina de GPU
            dst.symlink_to(os.path.relpath((src / "frames30" / f"{k:06d}.jpg").resolve(), fr.resolve()))
    dorsales = [(f[0], f[1], f[8]) for f in fiables if f[8]]
    meta = {"offset_video": OFFSET, "step": STEP, "fps_gt": 3, "ultimo_medida": ULTIMO_MEDIDA, "n_frames30": n,
            "cajas_fiables": len(fiables), "cajas_ignoradas": len(dudosas),
            "medida": {"frames": ULTIMO_MEDIDA // STEP + 1,
                       "cajas": sum(f[0] <= ULTIMO_MEDIDA for f in fiables),
                       "ignoradas": sum(f[0] <= ULTIMO_MEDIDA for f in dudosas),
                       "arbitro": sum(f[0] <= ULTIMO_MEDIDA and f[6] == 2 for f in fiables)},
            "cajas_con_dorsal": len(dorsales)}
    (real / "meta.json").write_text(json.dumps(meta, indent=1))
    np.save(real / "dorsales.npy", np.array(dorsales, dtype=object), allow_pickle=True)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
