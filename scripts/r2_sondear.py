"""Comprobar vídeos subidos a R2 sin guardarlos enteros: se bajan en flujo, se calcula su SHA-256 y se guarda solo
el principio y el final en un archivo disperso del mismo tamaño (lo que `ffprobe` necesita para leer duración,
resolución, fps y fecha de grabación, esté el índice `moov` al principio o al final). Útil con poco disco: la API de
R2 no atiende peticiones parciales (Range).

    python scripts/r2_sondear.py fuentes/propios/hospitalet/ --sha256 fuentes/propios/hospitalet/sha256.txt \
        --out outputs/videos_privados/hospitalet_sondeo.json
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r2  # noqa: E402

CABEZA = 32 << 20
COLA = 64 << 20
TROZO = 4 << 20


def sondear(clave: str, tmpdir: Path) -> dict:
    h = hashlib.sha256()
    cabeza = bytearray()
    cola: collections.deque = collections.deque()
    en_cola = total = 0
    p = subprocess.Popen(["curl", "-sS", "--fail", "--max-time", "3600", r2._url(clave)], stdout=subprocess.PIPE)
    while True:
        b = p.stdout.read(TROZO)
        if not b:
            break
        h.update(b)
        total += len(b)
        if len(cabeza) < CABEZA:
            cabeza += b[:CABEZA - len(cabeza)]
        cola.append(b)
        en_cola += len(b)
        while en_cola - len(cola[0]) >= COLA:
            en_cola -= len(cola.popleft())
    if p.wait() != 0:
        return {"clave": clave, "error": f"curl {p.returncode}", "bytes": total}
    f = tmpdir / ("sonda" + Path(clave).suffix.lower())
    with open(f, "wb") as o:
        o.truncate(total)
        o.write(cabeza)
        t = b"".join(cola)
        o.seek(total - len(t))
        o.write(t)
    r = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(f)],
                       capture_output=True, text=True)
    f.unlink()
    info = json.loads(r.stdout or "{}")
    v = next((s for s in info.get("streams", []) if s.get("codec_type") == "video"), {})
    a = next((s for s in info.get("streams", []) if s.get("codec_type") == "audio"), None)
    tags = {**info.get("format", {}).get("tags", {}), **v.get("tags", {})}
    return {"clave": clave, "bytes": total, "sha256": h.hexdigest(),
            "duracion_s": round(float(info.get("format", {}).get("duration", 0) or 0), 2),
            "ancho": v.get("width"), "alto": v.get("height"), "codec": v.get("codec_name"),
            "fps": v.get("avg_frame_rate"), "fps_r": v.get("r_frame_rate"), "frames": v.get("nb_frames"),
            "rotacion": next((d.get("rotation") for d in v.get("side_data_list", []) if "rotation" in d),
                             tags.get("rotate")),
            "audio": a is not None and {"codec": a.get("codec_name"), "hz": a.get("sample_rate")},
            "creacion": tags.get("creation_time"), "equipo": tags.get("com.apple.quicktime.model")
            or tags.get("com.android.manufacturer") or tags.get("make"),
            "error_ffprobe": r.stderr.strip()[:300] or None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prefijo")
    ap.add_argument("--sha256", help="clave en R2 de un sha256.txt (formato sha256sum, rutas relativas al prefijo)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    esperado = {}
    if a.sha256:
        with tempfile.TemporaryDirectory() as td:
            t = Path(td) / "sha.txt"
            r2._curl([r2._url(a.sha256)], out_file=t)
            for linea in t.read_text(encoding="utf-8").splitlines():
                if linea.strip():
                    hs, ruta = linea.split(None, 1)
                    esperado[a.prefijo.rstrip("/") + "/" + ruta.strip().lstrip("*")] = hs.lower()
    claves = [k for k in sorted(r2.listar(a.prefijo)) if Path(k).suffix.lower() in (".mp4", ".mov", ".mkv", ".avi")]
    res = []
    with tempfile.TemporaryDirectory() as td:
        for k in claves:
            r = sondear(k, Path(td))
            if k in esperado:
                r["sha256_ok"] = r.get("sha256") == esperado[k]
            res.append(r)
            print(json.dumps(r, ensure_ascii=False), flush=True)
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
