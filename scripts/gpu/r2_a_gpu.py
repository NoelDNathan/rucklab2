"""Pasa objetos grandes de R2 a la máquina de GPU sin guardarlos aquí: los lee de la API de R2 en streaming
(el proxy pone el token) y los sube por el túnel en piezas de 90 MB (`destino/<nombre>.cNNN`, se recompone con
`cat x.c* > x`), con varias subidas a la vez. Comprueba el SHA-256 mientras lee y escribe `destino/<nombre>.sha256`.

    python scripts/gpu/r2_a_gpu.py ID /root/rucklab2/entrada/videos \
        "fuentes/propios/hospitalet/camB/1era parte.MOV" --sha 3e96…  [--listo]

La máquina de GPU nunca ve credenciales de R2. Solo para centros de datos si son vídeos privados.
"""
from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parents[1]))
import r2  # noqa: E402
import vast  # noqa: E402
from subir_trozos import PIEZA  # noqa: E402

import requests  # noqa: E402


def subir_bytes(ag, data, remoto, intentos=6):
    for k in range(intentos):
        try:
            r = requests.put(ag.url + "/archivo", params={"ruta": remoto}, headers=ag.h, data=data, timeout=600)
            r.raise_for_status()
            if r.json().get("bytes") == len(data):
                return len(data)
        except requests.RequestException as e:
            print(f"  reintento {remoto}: {e}", flush=True)
        time.sleep(2 ** k)
    raise RuntimeError(f"no se pudo subir {remoto}")


def pasar(ag, clave, destino, sha=None, hilos=4):
    nombre = Path(clave).name
    p = subprocess.Popen(["curl", "-sS", "--fail", "--max-time", "7200", r2._url(clave)], stdout=subprocess.PIPE)
    h, total, k, t0 = hashlib.sha256(), 0, 0, time.time()
    pendientes = []
    with ThreadPoolExecutor(hilos) as ex:
        while True:
            b = p.stdout.read(PIEZA)
            if not b:
                break
            h.update(b)
            total += len(b)
            pendientes.append(ex.submit(subir_bytes, ag, b, f"{destino}/{nombre}.c{k:04d}"))
            k += 1
            while sum(not f.done() for f in pendientes) >= 2 * hilos:     # no acumular más de 8 piezas en memoria
                time.sleep(0.2)
            if k % 10 == 0:
                print(f"  {nombre}: {total / 1e9:.2f} GB  {total / (time.time() - t0) / 1e6:.1f} MB/s", flush=True)
        for f in pendientes:
            f.result()
    p.wait()
    if p.returncode != 0:
        raise RuntimeError(f"curl {p.returncode} en {clave}")
    dig = h.hexdigest()
    if sha and dig != sha:
        raise RuntimeError(f"SHA-256 distinto en {clave}: {dig} != {sha}")
    subir_bytes(ag, f"{dig}  {nombre}\n".encode(), f"{destino}/{nombre}.sha256")
    print(f"OK {nombre}: {total / 1e9:.2f} GB en {k} piezas, {total / (time.time() - t0) / 1e6:.1f} MB/s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("id", type=int)
    ap.add_argument("destino")
    ap.add_argument("claves", nargs="+")
    ap.add_argument("--sha", nargs="*", default=None, help="SHA-256 esperado de cada clave (mismo orden)")
    ap.add_argument("--hilos", type=int, default=4)
    ap.add_argument("--listo", action="store_true", help="al acabar, crea destino/listo")
    a = ap.parse_args()
    ag = vast.Agente(vast.load_state(a.id))
    shas = a.sha or [None] * len(a.claves)
    for clave, sha in zip(a.claves, shas):
        pasar(ag, clave, a.destino, sha, a.hilos)
    if a.listo:
        subir_bytes(ag, b"ok\n", f"{a.destino}/listo")
    print("todo subido", flush=True)


if __name__ == "__main__":
    main()
