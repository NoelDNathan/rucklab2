"""Hospitalet: bajar cada vídeo de R2 (uno a la vez: hay poco disco), sacar su audio y las marcas de tiempo, y cortar
trozos de muestra. Después, `tracking_lab/sincro_audio.py` calcula los desfases entre cámaras.

    python scripts/hospitalet_audio.py --out outputs/videos_privados/hospitalet

- Audio mono a 16 kHz en `audio/<nombre>.wav` (con el desfase entre el inicio del audio y el del vídeo en
  `tiempos.json`).
- Muestras de 60 s (`muestras/`) para medir la velocidad del detector en la GPU: A 2200–2260 s y el clip B de las
  18:06:12, que se solapan. Fuera del tramo reservado para el examen (17:45:00–17:47:30).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r2  # noqa: E402

PREFIJO = "fuentes/propios/hospitalet/camB/"
MUESTRAS = {"1era parte.MOV": (2200, 60), "VID20261114180612.mp4": (0, 60)}


def inicio(f, tipo):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", f"{tipo}:0", "-show_entries", "stream=start_time",
                        "-of", "csv=p=0", str(f)], capture_output=True, text=True)
    try:
        return float(r.stdout.strip().split(",")[0])
    except ValueError:
        return 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/videos_privados/hospitalet")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "audio").mkdir(parents=True, exist_ok=True)
    (out / "muestras").mkdir(parents=True, exist_ok=True)
    tiempos_p = out / "tiempos.json"
    tiempos = json.loads(tiempos_p.read_text()) if tiempos_p.exists() else {}
    claves = sorted(k for k in r2.listar(PREFIJO) if k.lower().endswith((".mov", ".mp4")))
    for k in claves:
        nombre = k.split("/")[-1]
        wav = out / "audio" / (Path(nombre).stem + ".wav")
        if wav.exists() and nombre in tiempos:
            continue
        tmp = out / ("_bajando" + Path(nombre).suffix)
        r2._curl([r2._url(k)], out_file=tmp)
        # paquetes AAC dañados (el iPhone tiene ~16 s sueltos): se rellenan con silencio para no correr el tiempo
        r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(tmp), "-vn", "-af",
                            "aresample=async=1:first_pts=0", "-ac", "1", "-ar", "16000", str(wav)],
                           capture_output=True, text=True)
        dur = lambda f: float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",  # noqa: E731
                                              "csv=p=0", str(f)], capture_output=True, text=True).stdout.strip() or 0)
        tiempos[nombre] = {"inicio_video": inicio(tmp, "v"), "inicio_audio": inicio(tmp, "a"),
                           "dur_video": dur(tmp), "dur_wav": dur(wav),
                           "errores_audio": sum("Invalid data" in x for x in r.stderr.splitlines())}
        if nombre in MUESTRAS:
            t0, dur = MUESTRAS[nombre]
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(t0), "-i", str(tmp), "-t", str(dur), "-c", "copy",
                            str(out / "muestras" / f"muestra_{Path(nombre).stem}{Path(nombre).suffix}")], check=True)
        tmp.unlink()
        tiempos_p.write_text(json.dumps(tiempos, indent=1))
        print(nombre, tiempos[nombre], flush=True)
    print("FIN audio")


if __name__ == "__main__":
    main()
