"""Sube a R2 los resultados nuevos de `outputs/`. Lo lanza el hook Stop de Claude Code (`r2_sync_hook.sh`) al acabar
cada turno; también se puede usar a mano.

    python scripts/r2_sync.py                    # subir lo nuevo o cambiado (si no pasa de 0,1 GB)
    python scripts/r2_sync.py --simular          # solo decir qué subiría
    python scripts/r2_sync.py --revisar          # lo que espera revisión: tamaños y si ya está en R2
    python scripts/r2_sync.py --aprobar [RUTA…]  # subir lo revisado (las copias exactas de R2 solo se marcan)
    python scripts/r2_sync.py --marcar RUTA…     # dar por conocido sin subir (p. ej. lo extraído de un tar de R2)
    python scripts/r2_sync.py --marcar-todo      # ídem con todo `outputs/`
    python scripts/r2_sync.py --hook             # lo usa el hook: avisos y, si hay algo pendiente, parar el turno

- Manifiesto `outputs/.r2_sync.json` {ruta: [tamaño, mtime_ns]}: se sube lo que no está o ha cambiado. Sin manifiesto
  (sesión nueva) se da todo por conocido y no se sube nada: lo que hay vino de R2 o se regenera. `r2.py bajar` marca
  lo que baja.
- Solo archivos quietos desde hace ≥ 2 min (un experimento en marcha aún los escribe). Si quedan archivos recientes,
  espera y repite (hasta ~30 min).
- **Una pasada de más de 0,1 GB no se sube sola**: queda en `outputs/.r2_sync_pendiente.json` y el hook para el turno
  para que Claude la revise antes (`--revisar`: copias exactas por SHA-256 en los `INDICE.json` de todo el bucket,
  mismo nombre y tamaño, carpetas con el mismo nombre en R2) y decida: `--aprobar` o `--marcar`.
- Fuera: fotogramas, audio, vídeos, renders de prueba, recursos y copias de la GPU (se regeneran o ya están en R2).
- Destino `rucklab2/sync/<carpeta de primer nivel>/<ruta>` con su `INDICE.json` (SHA-256), como el resto de `r2.py`.
  Más de 300 archivos nuevos en una carpeta van en un tar (muchas peticiones seguidas disparan el 429 de la API).
- Registro en `outputs/.r2_sync.log`. Avisos (fallos al subir, sin sitio para empaquetar) en `outputs/.r2_sync_aviso`:
  el hook los enseña una vez.
"""
from __future__ import annotations

import argparse
import fcntl
import fnmatch
import json
import os
import shutil
import sys
import tarfile
import time
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r2  # noqa: E402

RAIZ = Path(__file__).resolve().parent.parent
OUT = RAIZ / "outputs"
MANIFIESTO = OUT / ".r2_sync.json"
AVISO = OUT / ".r2_sync_aviso"
PENDIENTE = OUT / ".r2_sync_pendiente.json"     # lo que pasa del umbral y espera revisión
REVISADO = OUT / ".r2_sync_revisado.json"       # lo que enseñó --revisar (solo eso sube --aprobar)
CANDADO_BUCLE = OUT / ".r2_sync.lock"           # una sola sincronización con reintentos a la vez
CANDADO_PASADA = OUT / ".r2_sync_pasada.lock"   # manifiesto y subidas, también para --aprobar y --marcar
PREFIJO = "rucklab2/sync"

QUIETO_S = 120
REVISAR_DESDE = 0.1e9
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


def _leer(p):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


def _escribir(p, d):
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(d))
    tmp.replace(p)


def leer_manifiesto():
    return _leer(MANIFIESTO)


def guardar_manifiesto(m):
    _escribir(MANIFIESTO, m)


@contextmanager
def candado(ruta, esperar=True):
    """Candado de archivo; devuelve False si no se espera y ya lo tiene otro."""
    with open(ruta, "w") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | (0 if esperar else fcntl.LOCK_NB))
        except BlockingIOError:
            yield False
            return
        yield True


def _estado(rel):
    try:
        st = (OUT / rel).stat()
        return [st.st_size, st.st_mtime_ns]
    except OSError:
        return None


def pendientes_vivos():
    """Lo que espera revisión, sigue igual en el disco y no se ha subido ni marcado: {rel: [tam, mtime]}."""
    pend = _leer(PENDIENTE) or {}
    m = leer_manifiesto() or {}
    return {rel: v for rel, v in pend.items() if _estado(rel) == v and m.get(rel) != v}


def actualizar_pendiente():
    vivos = pendientes_vivos()
    if vivos:
        _escribir(PENDIENTE, vivos)
    else:
        PENDIENTE.unlink(missing_ok=True)


def marcar(rutas):
    """Da por conocidos (sin subir) los archivos bajo `rutas`. La usa también `r2.py bajar`."""
    n = 0
    with candado(CANDADO_PASADA):
        m = leer_manifiesto() or {}
        for r in rutas:
            r = Path(r).resolve()
            if not r.is_relative_to(OUT.resolve()):
                continue
            for rel, v in recorrer(r if r.is_dir() else r.parent).items():
                if r.is_dir() or (OUT / rel).resolve() == r:
                    m[rel] = list(v)
                    n += 1
        guardar_manifiesto(m)
        actualizar_pendiente()
    return n


def avisar(texto):
    print("AVISO:", texto, flush=True)
    with open(AVISO, "a") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M ") + texto + "\n")


def _grupo(rel):
    partes = Path(rel).parts
    return partes[0] if len(partes) > 1 else "_raiz"


def _destino(rel):
    """Clave en R2 de un archivo suelto (fuera de un tar)."""
    g = _grupo(rel)
    return f"{PREFIJO}/_raiz/{rel}" if g == "_raiz" else f"{PREFIJO}/{rel}"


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


def subir_lista(rels, actual, simular=False):
    """Sube por carpetas de primer nivel y apunta en el manifiesto lo subido. Devuelve las carpetas que fallaron."""
    grupos, fallos = {}, []
    for rel in rels:
        grupos.setdefault(_grupo(rel), []).append(rel)
    for top, rs in sorted(grupos.items()):
        try:
            subir_grupo(top, rs, actual, simular)
        except Exception as e:  # noqa: BLE001 — se reintenta en la siguiente pasada
            print(f"[{top}] FALLO: {e}", flush=True)
            if str(e) != "sin sitio":
                avisar(f"fallo al subir {top}: {str(e)[:200]} (se reintenta en la siguiente pasada)")
            fallos.append(top)
            continue
        if not simular:
            m = leer_manifiesto() or {}
            for r in rs:
                m[r] = list(actual[r])
            guardar_manifiesto(m)
    return fallos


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
        if not simular:
            PENDIENTE.unlink(missing_ok=True)
        return recientes
    total = sum(actual[r][0] for r in nuevos)
    if total > REVISAR_DESDE:
        print(f"{len(nuevos)} archivos nuevos, {total / 1e9:.2f} GB: más de {REVISAR_DESDE / 1e9:.1f} GB, esperan "
              f"revisión (--revisar y luego --aprobar o --marcar).", flush=True)
        if not simular:
            _escribir(PENDIENTE, {r: list(actual[r]) for r in nuevos})
        else:
            subir_lista(nuevos, actual, simular=True)
        return recientes
    if not subir_lista(nuevos, actual, simular) and not simular:
        PENDIENTE.unlink(missing_ok=True)
    return recientes


def revisar():
    """Enseña lo que espera revisión y busca si ya está en R2. Guarda lo enseñado para --aprobar."""
    pend = pendientes_vivos()
    if not pend:
        print("No hay nada esperando revisión.")
        REVISADO.unlink(missing_ok=True)
        return
    print("Leyendo R2 (lista del bucket e INDICE.json)…", flush=True)
    objs = r2.listar("")
    sha_r2, en_indice = {}, set()
    for k in objs:
        if not k.endswith("INDICE.json"):
            continue
        pre = k[: -len("/INDICE.json")]
        try:
            idx = json.loads(r2._curl([r2._url(k)]))
        except Exception as e:  # noqa: BLE001
            print(f"  (no se pudo leer {k}: {e})")
            continue
        for rel, e in idx.items():
            sha_r2.setdefault(e.get("sha256"), f"{pre}/{rel}")
            en_indice.add(f"{pre}/{rel}")
    nombre_tam, carpetas = {}, {}
    for k, s in objs.items():
        partes = k.split("/")
        nombre_tam.setdefault((partes[-1], s), k)
        for i in range(1, len(partes)):
            carpetas.setdefault(partes[i - 1], set()).add("/".join(partes[:i]))

    filas, copias = {}, []
    for rel in sorted(pend):
        tam = pend[rel][0]
        h = r2.sha256(OUT / rel)
        dest = _destino(rel)
        if h in sha_r2:
            nota = f"COPIA EXACTA de {sha_r2[h]}"
            copias.append(rel)
        elif dest in en_indice or dest in objs:
            nota = "versión nueva de algo ya copiado (lo reemplaza: no ocupa más)"
        elif (Path(rel).name, tam) in nombre_tam:
            nota = f"mismo nombre y tamaño que {nombre_tam[(Path(rel).name, tam)]}"
        else:
            nota = "nuevo"
        filas.setdefault(_grupo(rel), []).append((tam, rel, nota))

    total = sum(v[0] for v in pend.values())
    tam_copias = sum(pend[r][0] for r in copias)
    print(f"\nEsperan revisión: {len(pend)} archivos, {total / 1e9:.2f} GB (umbral {REVISAR_DESDE / 1e9:.1f} GB).")
    for top, fs in sorted(filas.items()):
        tg = sum(f[0] for f in fs)
        mt = max(pend[f[1]][1] for f in fs) / 1e9
        print(f"\n[{top}] {len(fs)} archivos, {tg / 1e9:.3f} GB, el más reciente de "
              f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(mt))}")
        otras = sorted(c for c in carpetas.get(top, ()) if not c.startswith(PREFIJO + "/"))
        if otras:
            print(f"  ojo: en R2 ya hay carpetas con este nombre: {', '.join(otras[:5])}. Si esto vino de un tar de "
                  f"ahí, es copia aunque el SHA no coincida (el índice solo guarda el del tar).")
        destacadas = [f for f in fs if f[2] != "nuevo"]
        grandes = sorted((f for f in fs if f[2] == "nuevo"), reverse=True)[:15]
        for tam, rel, nota in destacadas + grandes:
            print(f"  {tam / 1e6:9.1f} MB  {rel}  [{nota}]")
        resto = len(fs) - len(destacadas) - len(grandes)
        if resto > 0:
            print(f"  … y {resto} archivos nuevos más pequeños")
    print(f"\nCopias exactas: {len(copias)} ({tam_copias / 1e9:.2f} GB): --aprobar solo las marca, no las sube.")
    print(f"Subiría: {len(pend) - len(copias)} archivos, {(total - tam_copias) / 1e9:.2f} GB "
          f"(~{(total - tam_copias) / 1e9 * 0.015:.3f} $/mes en R2).")
    print("Siguiente: --aprobar (todo lo revisado), --aprobar RUTA… (solo eso) o --marcar RUTA… (no subir).")
    _escribir(REVISADO, {"archivos": pend, "copias": copias})


def aprobar(rutas=None):
    """Sube lo que enseñó --revisar (o solo lo que cuelga de `rutas`), si no ha cambiado desde entonces."""
    rev = _leer(REVISADO)
    if not rev:
        print("No hay nada revisado: primero --revisar.")
        return
    sel = rev["archivos"]
    if rutas:
        absr = [Path(r).resolve() for r in rutas]
        sel = {k: v for k, v in sel.items() if any((OUT / k).resolve().is_relative_to(a) for a in absr)}
    with candado(CANDADO_PASADA):
        ok = {k: v for k, v in sel.items() if _estado(k) == v}
        cambiados = sorted(set(sel) - set(ok))
        copias = [k for k in ok if k in rev["copias"]]
        a_subir = [k for k in ok if k not in rev["copias"]]
        if copias:
            m = leer_manifiesto() or {}
            for k in copias:
                m[k] = ok[k]
            guardar_manifiesto(m)
            print(f"{len(copias)} copias exactas de R2 marcadas sin subir.")
        for k in cambiados:
            print(f"cambiado desde la revisión, no se sube: {k}")
        fallos = subir_lista(a_subir, {k: tuple(ok[k]) for k in a_subir})
        actualizar_pendiente()
    hechos = set(copias) | {k for k in a_subir if _grupo(k) not in fallos}
    rest = {k: v for k, v in rev["archivos"].items() if k not in hechos}
    if rest:
        _escribir(REVISADO, {"archivos": rest, "copias": [c for c in rev["copias"] if c in rest]})
    else:
        REVISADO.unlink(missing_ok=True)
    print(f"Subidos {len(a_subir) - sum(1 for k in a_subir if _grupo(k) in fallos)} archivos "
          f"({sum(ok[k][0] for k in a_subir) / 1e9:.2f} GB); fallos: {fallos or 'ninguno'}.")


def hook():
    """Salida JSON del hook Stop: avisos para el usuario y, si hay algo esperando revisión, parar el turno."""
    try:
        entrada = json.loads(sys.stdin.read() or "{}")
    except ValueError:
        entrada = {}
    salida = {}
    if AVISO.exists() and AVISO.stat().st_size:
        salida["systemMessage"] = "Copia en R2: " + AVISO.read_text().strip()[-600:]
        AVISO.replace(AVISO.with_name(AVISO.name + ".visto"))
    pend = pendientes_vivos()
    if pend and not entrada.get("stop_hook_active"):
        gb = sum(v[0] for v in pend.values()) / 1e9
        salida["decision"] = "block"
        salida["reason"] = (
            f"Copia en R2: {len(pend)} archivos nuevos de outputs/ ({gb:.2f} GB) esperan tu revisión antes de subir "
            f"(pasan de {REVISAR_DESDE / 1e9:.1f} GB). Ejecuta `python scripts/r2_sync.py --revisar` (dice si ya "
            f"están en R2), mira qué es cada cosa y decide: `--aprobar` (o `--aprobar RUTA…`) para subir, o "
            f"`--marcar RUTA…` para lo que sea copia de R2 o no haga falta guardar. Luego dile al usuario qué has "
            f"subido y cuánto ocupa.")
        salida["systemMessage"] = (salida.get("systemMessage", "") + f"\nCopia en R2: {gb:.2f} GB nuevos esperan a "
                                   f"que Claude los revise antes de subirlos.").strip()
    if salida:
        print(json.dumps(salida, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--simular", action="store_true")
    ap.add_argument("--revisar", action="store_true")
    ap.add_argument("--aprobar", nargs="*")
    ap.add_argument("--marcar", nargs="+")
    ap.add_argument("--marcar-todo", action="store_true")
    ap.add_argument("--hook", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    if a.hook:
        return hook()
    if a.revisar:
        return revisar()
    if a.aprobar is not None:
        return aprobar(a.aprobar)
    if a.marcar or a.marcar_todo:
        print(f"{marcar(a.marcar or [OUT])} archivos dados por conocidos")
        return
    with candado(CANDADO_BUCLE, esperar=False) as libre:
        if not libre:
            print("Ya hay otra sincronización en marcha.", flush=True)
            return
        print(time.strftime("== %Y-%m-%d %H:%M:%S sincronización"), flush=True)
        for _ in range(MAX_ESPERAS):
            with candado(CANDADO_PASADA):
                recientes = pasada(a.simular)
            if not recientes or a.simular:
                break
            time.sleep(ESPERA_S)
        print(time.strftime("== %H:%M:%S fin"), flush=True)


if __name__ == "__main__":
    main()
