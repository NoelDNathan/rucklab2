"""Sube a R2 los resultados nuevos de `outputs/`. Lo lanza el hook Stop de Claude Code (`r2_sync_hook.sh`) al acabar
cada turno; también se puede usar a mano.

    python scripts/r2_sync.py                  # subir lo nuevo o cambiado
    python scripts/r2_sync.py --simular        # solo decir qué subiría
    python scripts/r2_sync.py --marcar RUTA…   # dar por conocido (sin subir): p. ej. lo recién extraído de un tar de R2
    python scripts/r2_sync.py --marcar-todo    # ídem con todo `outputs/`

- Manifiesto `outputs/.r2_sync.json` {ruta: [tamaño, mtime_ns]}: se sube lo que no está o ha cambiado. Sin manifiesto
  (sesión nueva) se da todo por conocido y no se sube nada: lo que hay vino de R2 o se regenera. `r2.py bajar` marca
  lo que baja.
- Solo archivos quietos desde hace ≥ 2 min (un experimento en marcha aún los escribe). Si quedan archivos recientes,
  espera y repite (hasta ~30 min).
- Fuera: fotogramas, audio, vídeos, renders de prueba, recursos y copias de la GPU (se regeneran o ya están en R2).
- Destino `rucklab2/sync/<carpeta de primer nivel>/<ruta>` con su `INDICE.json` (SHA-256), como el resto de `r2.py`.
  Más de 300 archivos nuevos en una carpeta van en un tar (muchas peticiones seguidas disparan el 429 de la API).
- Más de 3 GB en una pasada, o sin sitio en el disco para empaquetar: no sube eso y deja aviso en
  `outputs/.r2_sync_aviso` (el hook lo enseña). Registro en `outputs/.r2_sync.log`.
"""
from __future__ import annotations

import argparse
import fcntl
import fnmatch
import json
import shutil
import sys
import tarfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r2  # noqa: E402

RAIZ = Path(__file__).resolve().parent.parent
OUT = RAIZ / "outputs"
MANIFIESTO = OUT / ".r2_sync.json"
AVISO = OUT / ".r2_sync_aviso"
PREFIJO = "rucklab2/sync"

QUIETO_S = 120
MAX_PASADA = 3e9
MAX_ARCHIVOS = 300
ESPERA_S, MAX_ESPERAS = 60, 30

CARPETAS_FUERA = {"vast", "assets", "referencias", "render", "realismo", "r2"}
PATRONES_CARPETA_FUERA = ["prueba_*", "frames*", "audio", "__pycache__", ".*"]
EXT_FUERA = {".mp4", ".mov", ".mkv", ".avi", ".wav", ".m4a", ".pid", ".tmp", ".lock", ".parte"}
NOMBRES_FUERA = ["frames*", ".r2_sync*", ".parte", "*.part[0-9][0-9][0-9]"]


def excluido(rel: Path) -> bool:
    partes = rel.parts
    if partes[0] in CARPETAS_FUERA:
        return True
    if any(fnmatch.fnmatch(p, pat) for p in partes[:-1] for pat in PATRONES_CARPETA_FUERA):
        return True
    if rel.suffix.lower() in EXT_FUERA:
        return True
    return any(fnmatch.fnmatch(rel.name, pat) for pat in NOMBRES_FUERA)


def recorrer(raiz=OUT):
    """{ruta relativa a outputs/: (tamaño, mtime_ns)} de todo lo que no está excluido."""
    res = {}
    for p in raiz.rglob("*"):
        try:
            if not p.is_file() or p.is_symlink():
                continue
            rel = p.relative_to(OUT)
            if excluido(rel):
                continue
            st = p.stat()
            res[str(rel)] = (st.st_size, st.st_mtime_ns)
        except (OSError, ValueError):
            continue
    return res


def leer_manifiesto():
    try:
        return json.loads(MANIFIESTO.read_text())
    except (OSError, ValueError):
        return None


def guardar_manifiesto(m):
    tmp = MANIFIESTO.with_suffix(".tmp")
    tmp.write_text(json.dumps(m))
    tmp.replace(MANIFIESTO)


def marcar(rutas):
    """Da por conocidos (sin subir) los archivos bajo `rutas`. La usa también `r2.py bajar`."""
    m = leer_manifiesto() or {}
    n = 0
    for r in rutas:
        r = Path(r).resolve()
        if not r.is_relative_to(OUT.resolve()):
            continue
        for rel, v in recorrer(r if r.is_dir() else r.parent).items():
            if r.is_dir() or (OUT / rel).resolve() == r:
                m[rel] = list(v)
                n += 1
    guardar_manifiesto(m)
    return n


def avisar(texto):
    print("AVISO:", texto, flush=True)
    with open(AVISO, "a") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M ") + texto + "\n")


def subir_grupo(top, rels, actual, simular):
    """Sube los archivos `rels` (rutas relativas a outputs/) de la carpeta de primer nivel `top`."""
    tam = sum(actual[r][0] for r in rels)
    destino = f"{PREFIJO}/{top}"
    if len(rels) <= MAX_ARCHIVOS:
        print(f"[{top}] {len(rels)} archivos, {tam / 1e6:.1f} MB -> {destino}", flush=True)
        if not simular:
            r2.subir([OUT / r for r in rels], destino, base=OUT / top if (OUT / top).is_dir() else OUT)
        return
    nombre = f"lote_{time.strftime('%Y%m%d-%H%M%S')}.tar"
    print(f"[{top}] {len(rels)} archivos, {tam / 1e6:.1f} MB -> {destino}/{nombre} (tar)", flush=True)
    if simular:
        return
    tmpdir = OUT / ".r2_sync_tmp"
    tmpdir.mkdir(exist_ok=True)
    if shutil.disk_usage(tmpdir).free < tam + 1e9:
        avisar(f"sin sitio en el disco para empaquetar {top} ({tam / 1e9:.1f} GB): subirlo a mano")
        raise RuntimeError("sin sitio")
    tar = tmpdir / nombre
    try:
        with tarfile.open(tar, "w") as t:
            for r in rels:
                t.add(OUT / r, arcname=r)
        r2.subir([tar], destino, base=tmpdir)
    finally:
        tar.unlink(missing_ok=True)


def pasada(simular=False):
    """Una pasada. Devuelve cuántos archivos nuevos quedan pendientes por estar aún recientes."""
    m = leer_manifiesto()
    actual = recorrer()
    if m is None:
        guardar_manifiesto({k: list(v) for k, v in actual.items()})
        print(f"Sin manifiesto: {len(actual)} archivos dados por conocidos; no se sube nada.", flush=True)
        return 0
    ahora = time.time_ns()
    nuevos, recientes = [], 0
    for rel, (tam, mt) in actual.items():
        if m.get(rel) == [tam, mt]:
            continue
        if (ahora - mt) / 1e9 < QUIETO_S:
            recientes += 1
            continue
        nuevos.append(rel)
    if not nuevos:
        return recientes
    total = sum(actual[r][0] for r in nuevos)
    if total > MAX_PASADA:
        avisar(f"{len(nuevos)} archivos nuevos, {total / 1e9:.1f} GB: demasiado para subir solo. Revisar y subir a "
               f"mano, o marcar con --marcar. Ejemplos: {', '.join(sorted(nuevos)[:5])}")
        return 0
    grupos = {}
    for rel in nuevos:
        grupos.setdefault(Path(rel).parts[0] if len(Path(rel).parts) > 1 else "_raiz", []).append(rel)
    for top, rels in sorted(grupos.items()):
        try:
            subir_grupo(top, rels, actual, simular)
        except Exception as e:  # noqa: BLE001 — se reintenta en la siguiente pasada
            print(f"[{top}] FALLO: {e}", flush=True)
            continue
        if not simular:
            m = leer_manifiesto() or {}
            for r in rels:
                m[r] = list(actual[r])
            guardar_manifiesto(m)
    return recientes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--simular", action="store_true")
    ap.add_argument("--marcar", nargs="+")
    ap.add_argument("--marcar-todo", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    if a.marcar or a.marcar_todo:
        n = marcar(a.marcar or [OUT])
        print(f"{n} archivos dados por conocidos")
        return
    with open(OUT / ".r2_sync.lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Ya hay otra sincronización en marcha.", flush=True)
            return
        print(time.strftime("== %Y-%m-%d %H:%M:%S sincronización"), flush=True)
        for _ in range(MAX_ESPERAS):
            if not pasada(a.simular) or a.simular:
                break
            time.sleep(ESPERA_S)
        print(time.strftime("== %H:%M:%S fin"), flush=True)


if __name__ == "__main__":
    main()
