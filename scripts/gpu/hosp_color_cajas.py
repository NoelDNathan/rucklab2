"""Color del torso de **todas** las cajas de la pasada de la tanda 8 (Hospitalet), para buscar al árbitro en cada frame.

Solo CPU (decodificar + numpy); va en la máquina de GPU porque allí caben los vídeos privados (centro de datos) y hay
muchas vCPU. Usa los mismos trozos que `hosp_pasada.py` (mismo `plan`, mismo `EXCLUIR`: nada del tramo de examen) y
las cajas de `ligeros/<trozo>.npz` (`det`: [frame, x1, y1, x2, y2, conf alineada, …], todas las de conf ≥ 0,1, también
las que el tracker no usó).

Por caja (float16, `COLS`): fracciones de verde, blanco, naranja y oscuro en el torso (25–75 % del ancho, 15–55 % del
alto), perfil vertical de verde y de brillo en 8 franjas (los aros del árbitro), histograma de tono en 12 cajones
(píxeles con color) y S y V medios. Además, una miniatura JPEG de la caja entera (48×96) de las cajas con algo de verde
(≥ `--verde-min`), cada `--cada-mini` frames, para revisar a ojo.

    python scripts/gpu/hosp_color_cajas.py --videos entrada/videos/* --ligeros entrada/ligeros \
        --out outputs/arbitro/color --procesos 24
"""
from __future__ import annotations

import argparse
import io
import json
import multiprocessing as mp
import sys
import tarfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hosp_pasada as hp  # noqa: E402

COLS = (["verde", "blanco", "naranja", "oscuro"] + [f"pv{i}" for i in range(8)] + [f"pb{i}" for i in range(8)]
        + [f"h{i}" for i in range(12)] + ["s_med", "v_med"])


def rasgos(img, cajas):
    import cv2
    H, W = img.shape[:2]
    out = np.zeros((len(cajas), len(COLS)), np.float32)
    for i, (x1, y1, x2, y2) in enumerate(cajas):
        h, w = y2 - y1, x2 - x1
        a, b = int(max(0, y1 + 0.15 * h)), int(min(H, y1 + 0.55 * h))
        c, d = int(max(0, x1 + 0.25 * w)), int(min(W, x1 + 0.75 * w))
        if b - a < 4 or d - c < 3:
            out[i] = np.nan
            continue
        t = cv2.resize(img[a:b, c:d], (16, 32), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(t, cv2.COLOR_BGR2HSV).astype(np.float32)
        hh, ss, vv = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        verde = (hh >= 35) & (hh <= 95) & (ss >= 25) & (vv >= 70)
        blanco = (ss < 45) & (vv >= 150)
        naranja = (hh >= 5) & (hh <= 25) & (ss >= 90) & (vv >= 80)
        oscuro = vv < 60
        col = (ss >= 40) & (vv >= 50)
        hist = np.bincount((hh[col] / 15).astype(int).clip(0, 11), minlength=12) / max(col.sum(), 1)
        out[i] = [verde.mean(), blanco.mean(), naranja.mean(), oscuro.mean(),
                  *verde.reshape(8, -1).mean(1), *(vv.reshape(8, -1).mean(1) / 255), *hist,
                  ss.mean() / 255, vv.mean() / 255]
    return out


def trozo(args):
    tz, pts, tb, lig, out, verde_min, cada_mini = args
    import queue
    import threading

    import cv2
    nombre = f"{tz['stem']}__{tz['f0']:06d}"
    dst = out / "trozos" / f"{nombre}.npz"
    if dst.exists():
        return nombre, 0, 0.0
    t0 = time.time()
    z = np.load(lig / f"{nombre}.npz", allow_pickle=True)
    det = z["det"]
    fr = det[:, 0].astype(int)
    orden = np.argsort(fr, kind="stable")
    R = np.full((len(det), len(COLS)), np.nan, np.float32)
    q: queue.Queue = queue.Queue(maxsize=32)
    th = threading.Thread(target=hp.decodificar, args=(tz, pts, tb, q), daemon=True)
    th.start()
    buf = io.BytesIO()
    tar = tarfile.open(fileobj=buf, mode="w")
    n = 0
    lo = np.searchsorted(fr[orden], np.arange(tz["f1x"] + 1))
    while True:
        x = q.get()
        if x is None:
            break
        k, _, img = x
        if k >= tz["f1x"]:
            continue
        filas = orden[lo[k]:lo[k + 1]] if k + 1 < len(lo) else orden[lo[k]:]
        if not len(filas):
            continue
        R[filas] = rasgos(img, det[filas, 1:5])
        n += 1
        if k % cada_mini == 0:
            for j in filas[R[filas, 0] >= verde_min]:
                x1, y1, x2, y2 = det[j, 1:5].astype(int)
                c = img[max(0, y1):max(y1 + 1, y2), max(0, x1):max(x1 + 1, x2)]
                if c.size == 0:
                    continue
                ok, enc = cv2.imencode(".jpg", cv2.resize(c, (48, 96)), [cv2.IMWRITE_JPEG_QUALITY, 85])
                ti = tarfile.TarInfo(f"{nombre}/{k:06d}_{j}.jpg")
                ti.size = len(enc)
                tar.addfile(ti, io.BytesIO(enc.tobytes()))
    th.join()
    tar.close()
    (out / "mini").mkdir(parents=True, exist_ok=True)
    (out / "mini" / f"{nombre}.tar").write_bytes(buf.getvalue())
    np.savez_compressed(dst, rasgos=R.astype(np.float16), cols=np.array(COLS),
                        meta=json.dumps({**tz, "frames": n, "s": time.time() - t0}))
    return nombre, n, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="+", required=True)
    ap.add_argument("--ligeros", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--indices", help="carpeta con <vídeo>.npz de hosp_pasada (pts); si no, se recalculan")
    ap.add_argument("--procesos", type=int, default=16)
    ap.add_argument("--trozo", type=int, default=1800)
    ap.add_argument("--solape", type=int, default=60)
    ap.add_argument("--verde-min", type=float, default=0.06)
    ap.add_argument("--cada-mini", type=int, default=5)
    a = ap.parse_args()
    out = Path(a.out)
    (out / "trozos").mkdir(parents=True, exist_ok=True)
    if a.indices:
        (out / "indices").mkdir(parents=True, exist_ok=True)
        for f in Path(a.indices).glob("*.npz"):
            d = out / "indices" / f.name
            if not d.exists():
                d.write_bytes(f.read_bytes())
    tzs = hp.plan(a.videos, out, a.trozo, a.solape)
    lig = Path(a.ligeros)
    tareas = []
    for tz in tzs:
        if not (lig / f"{tz['stem']}__{tz['f0']:06d}.npz").exists():
            print("sin ligeros", tz["stem"], tz["f0"], flush=True)
            continue
        z = np.load(out / "indices" / f"{tz['stem']}.npz")
        tareas.append((tz, z["pts"], float(z["tb"]), lig, out, a.verde_min, a.cada_mini))
    print(f"{len(tareas)} trozos", flush=True)
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.procesos) as p:
        for k, (nb, n, s) in enumerate(p.imap_unordered(trozo, tareas)):
            print(f"{k + 1}/{len(tareas)} {nb}: {n} frames en {s:.0f} s ({(time.time() - t0) / 60:.1f} min)", flush=True)
    print("FIN", flush=True)


if __name__ == "__main__":
    main()
