"""Sube archivos grandes a la instancia en piezas de 90 MB (el túnel de Cloudflare no acepta cuerpos grandes), con
varias conexiones a la vez. Cada archivo `x` llega como `destino/x.c000`, `x.c001`, …; se recompone con `cat x.c* > x`.

    python scripts/gpu/subir_trozos.py ID /root/rucklab2/entrada outputs/vast/tanda4/tanda4_lote.tar.part0* --listo
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).parent))
import vast  # noqa: E402

PIEZA = 90 * 1024 * 1024


def subir_pieza(ag, local, off, n, remoto, intentos=6):
    with open(local, "rb") as f:
        f.seek(off)
        data = f.read(n)
    for k in range(intentos):
        try:
            r = requests.put(ag.url + "/archivo", params={"ruta": remoto}, headers=ag.h, data=data, timeout=600)
            r.raise_for_status()
            if r.json().get("bytes") == n:
                return n
        except requests.RequestException as e:
            print(f"  reintento {remoto}: {e}", flush=True)
        time.sleep(2 ** k)
    raise RuntimeError(f"no se pudo subir {remoto}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("id", type=int)
    ap.add_argument("destino")
    ap.add_argument("archivos", nargs="+")
    ap.add_argument("--hilos", type=int, default=4)
    ap.add_argument("--listo", action="store_true", help="al acabar, crea destino/listo")
    a = ap.parse_args()
    ag = vast.Agente(vast.load_state(a.id))
    tareas = []
    for p in a.archivos:
        size = Path(p).stat().st_size
        for k, off in enumerate(range(0, size, PIEZA)):
            tareas.append((p, off, min(PIEZA, size - off), f"{a.destino}/{Path(p).name}.c{k:03d}"))
    total, hecho, t0 = sum(t[2] for t in tareas), 0, time.time()
    with ThreadPoolExecutor(a.hilos) as ex:
        for n in ex.map(lambda t: subir_pieza(ag, *t), tareas):
            hecho += n
            if hecho == total or (hecho // PIEZA) % 10 == 0:
                print(f"{hecho / 1e9:6.2f}/{total / 1e9:.2f} GB  {hecho / max(time.time() - t0, 1) / 1e6:5.1f} MB/s",
                      flush=True)
    if a.listo:
        tmp = Path(a.archivos[0]).with_name(".listo")
        tmp.write_text("ok\n")
        ag.subir(tmp, f"{a.destino}/listo")
        tmp.unlink()
    print("subida completa", flush=True)


if __name__ == "__main__":
    main()
