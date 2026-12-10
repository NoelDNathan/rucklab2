"""Copia de seguridad en Cloudflare R2 (bucket `rucklab`) por la API de Cloudflare.

La sesión en la nube solo sale por HTTPS: se usa api.cloudflare.com, cuyo token inyecta el proxy (secreto de
red del entorno; nunca está en el código ni en el chat). La API acepta como mucho unos 100 MB por objeto: los
archivos mayores se trocean en partes de 90 MB (`<clave>.part000`, ...). Cada subida deja un índice
`<prefijo>/INDICE.json` con tamaño y SHA-256 de cada archivo para poder recomponerlo y comprobarlo.

    python scripts/r2.py subir outputs/vast/tanda2/resultados_gpu --prefijo rucklab2/tanda2
    python scripts/r2.py bajar rucklab2/tanda2 --destino outputs/r2/tanda2
    python scripts/r2.py lista rucklab2/
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path

API = "https://api.cloudflare.com/client/v4"
BUCKET = os.environ.get("R2_BUCKET", "rucklab")
PARTE = 90 * 1024 * 1024


def _curl(args, data_file=None, out_file=None, intentos=5):
    cmd = ["curl", "-sS", "--fail-with-body", "--max-time", "900"] + args
    if data_file:
        cmd += ["--data-binary", f"@{data_file}", "-H", "Content-Type: application/octet-stream"]
    if out_file:
        cmd += ["-o", str(out_file)]
    for k in range(intentos):
        r = subprocess.run(cmd, capture_output=True, check=False)
        if r.returncode == 0:
            return r.stdout
        # 429 (límite de peticiones de la API de Cloudflare): esperar de verdad, no 1–16 s
        time.sleep(60 * (k + 1) if b"429" in r.stderr or b'"code":971' in r.stdout else 2 ** k)
    raise RuntimeError(f"curl falló: {r.stderr.decode()[:300]} {r.stdout[:300]!r}")


_ACCOUNT = None


def account():
    global _ACCOUNT
    if _ACCOUNT is None:
        # un token con permisos solo de R2 no ve /accounts: id de la cuenta (no es secreto) por defecto
        _ACCOUNT = os.environ.get("R2_ACCOUNT") or "90ec1c364efc0b09b3f9fdb6c1e3b0f3"
    return _ACCOUNT


def _url(key):
    return f"{API}/accounts/{account()}/r2/buckets/{BUCKET}/objects/{urllib.parse.quote(key, safe='/')}"


def listar(prefijo=""):
    out, cursor = {}, None
    while True:
        q = f"per_page=1000&prefix={urllib.parse.quote(prefijo)}" + (f"&cursor={cursor}" if cursor else "")
        d = json.loads(_curl([f"{API}/accounts/{account()}/r2/buckets/{BUCKET}/objects?{q}"]))
        for o in d["result"]:
            out[o["key"]] = int(o["size"])
        ri = d.get("result_info") or {}
        cursor = ri.get("cursor") if ri.get("is_truncated") else None
        if not cursor:
            return out


def sha256(p: Path):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def subir(rutas, prefijo, base=None, tmp="/tmp/r2_partes"):
    existentes = listar(prefijo + "/")
    idx_key = f"{prefijo}/INDICE.json"
    indice = {}
    if idx_key in existentes:
        Path(tmp).mkdir(parents=True, exist_ok=True)
        _curl([_url(idx_key)], out_file=Path(tmp) / "indice.json")
        indice = json.loads((Path(tmp) / "indice.json").read_text())
    files = []
    for r in rutas:
        r = Path(r)
        files += sorted(p for p in r.rglob("*") if p.is_file()) if r.is_dir() else [r]
    base = Path(base) if base else Path.cwd()
    total = sum(p.stat().st_size for p in files)
    hecho, t0 = 0, time.time()
    for p in files:
        rel = str(p.resolve().relative_to(base.resolve())) if p.resolve().is_relative_to(base.resolve()) else p.name
        key = f"{prefijo}/{rel}"
        size = p.stat().st_size
        prev = indice.get(rel)
        h = sha256(p)
        # igual por contenido, no por tamaño: un .npy reescrito con la misma forma ocupa lo mismo
        if prev and prev["tamano"] == size and prev.get("sha256") == h \
                and all(k in existentes for k in prev["objetos"]):
            hecho += size
            continue
        objetos = []
        if size <= PARTE:
            _curl(["-X", "PUT", _url(key)], data_file=p)
            objetos.append(key)
        else:
            Path(tmp).mkdir(parents=True, exist_ok=True)
            with open(p, "rb") as f:
                for n in range((size + PARTE - 1) // PARTE):
                    k = f"{key}.part{n:03d}"
                    # reanudar solo si el archivo nunca se llegó a subir entero (si no, la parte es de la versión vieja)
                    if prev is None and existentes.get(k) == min(PARTE, size - n * PARTE):
                        f.seek(PARTE, 1)
                    else:
                        tp = Path(tmp) / "parte"
                        tp.write_bytes(f.read(PARTE))
                        _curl(["-X", "PUT", _url(k)], data_file=tp)
                    objetos.append(k)
                    print(f"  {k}", flush=True)
        for k in (prev or {}).get("objetos", []):   # trozos sobrantes de la versión anterior (borrar es gratis)
            if k not in objetos and k in existentes:
                _curl(["-X", "DELETE", _url(k)])
        indice[rel] = {"tamano": size, "sha256": h, "objetos": objetos}
        hecho += size
        v = hecho / max(time.time() - t0, 1) / 1e6
        print(f"{hecho / 1e9:6.2f}/{total / 1e9:.2f} GB  {v:5.1f} MB/s  {rel}", flush=True)
        Path(tmp).mkdir(parents=True, exist_ok=True)
        (Path(tmp) / "indice.json").write_text(json.dumps(indice, indent=1))
        _curl(["-X", "PUT", _url(idx_key)], data_file=Path(tmp) / "indice.json")
    print(f"Hecho: {len(files)} archivos, índice en {idx_key}")


def bajar(prefijo, destino):
    destino = Path(destino)
    destino.mkdir(parents=True, exist_ok=True)
    _curl([_url(f"{prefijo}/INDICE.json")], out_file=destino / "INDICE.json")
    indice = json.loads((destino / "INDICE.json").read_text())
    for rel, e in indice.items():
        out = destino / rel
        if out.exists() and out.stat().st_size == e["tamano"] and sha256(out) == e["sha256"]:
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "wb") as f:
            for k in e["objetos"]:
                tp = destino / ".parte"
                _curl([_url(k)], out_file=tp)
                f.write(tp.read_bytes())
                tp.unlink()
        ok = sha256(out) == e["sha256"]
        print(f"{'OK ' if ok else 'MAL'} {rel}", flush=True)
        if not ok:
            sys.exit(1)
    # lo bajado de R2 no se vuelve a subir con la sincronización automática (r2_sync.py)
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import r2_sync
        r2_sync.marcar([destino])
    except Exception as e:  # noqa: BLE001
        print(f"(r2_sync: no se pudo marcar lo bajado: {e})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("subir")
    s.add_argument("rutas", nargs="+")
    s.add_argument("--prefijo", required=True)
    s.add_argument("--base", default=None, help="las claves son relativas a esta carpeta (por defecto, la actual)")
    b = sub.add_parser("bajar")
    b.add_argument("prefijo")
    b.add_argument("--destino", required=True)
    li = sub.add_parser("lista")
    li.add_argument("prefijo", nargs="?", default="")
    a = ap.parse_args()
    if a.cmd == "subir":
        subir(a.rutas, a.prefijo.rstrip("/"), a.base)
    elif a.cmd == "bajar":
        bajar(a.prefijo.rstrip("/"), a.destino)
    else:
        for k, v in listar(a.prefijo).items():
            print(f"{v / 1e6:10.1f} MB  {k}")


if __name__ == "__main__":
    main()
