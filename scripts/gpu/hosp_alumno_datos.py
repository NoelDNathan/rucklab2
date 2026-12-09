"""Tanda 9, paso 1 (en la máquina de la tanda 8): conjunto COCO del alumno con las autoetiquetas de Hospitalet.

    python scripts/gpu/hosp_alumno_datos.py --t8 outputs/tanda8 --out outputs/tanda9/datos/hosp

Mismo formato que `tracking_lab/coco_real.py` (jugador 1, árbitro 2; `train/`, `valid/`), para `train_mezcla --real`.

- **Un frame por segundo** (`--paso 30`) de los frames que pasó la tanda 8: frames seguidos son casi iguales. Nada del
  tramo reservado ni de su margen (`hosp_pasada.EXCLUIR`): ni se etiqueta ni se decodifica (se salta con seek por
  trozos, como la pasada).
- **Positivos**: cajas de las pistas de ≥ 1 s (`--min-frames`) con equipo o árbitro. Árbitro (2) = pista que T5 ve
  como árbitro el 60 % de las veces. Los huecos cortos de una pista (≤ `--hueco` frames, un parpadeo del maestro) se
  rellenan interpolando: es lo que el alumno puede aprender que el maestro no sabía.
- **Dudas, tapadas** con la imagen desenfocada (`coco_real.tapar`) para que no cuenten ni como persona ni como fondo:
  cajas de pistas cortas o sin equipo (público, banquillo, jueces de línea…) y detecciones del maestro con confianza
  ≥ `--conf-tapar` que no son ningún positivo. Lo tapado se repinta dentro de los positivos.
- Cajas con el margen de la simulación (`train_mezcla --margen`, en px a 1280 de ancho, escalado al tamaño real): el
  maestro aprendió la convención de los renders, y el alumno se mezcla con renders que llevan ese margen.
- **Validación = el último 20 % de cada vídeo** en el tiempo (`--frac-val`).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def iou(a, b):
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    ar = lambda c: (c[:, 2] - c[:, 0]) * (c[:, 3] - c[:, 1])
    return inter / (ar(a)[:, None] + ar(b)[None] - inter + 1e-9)


def etiquetas(t8, stem, plan, a):
    """{frame: (positivos [x1, y1, x2, y2, cat], dudas [x1, y1, x2, y2])} de los frames elegidos de un vídeo."""
    z = np.load(Path(t8) / "pistas" / f"{stem}.npz")
    C = z["cajas"].astype(np.float64)
    nf, eq, t5 = z["pista_n_frames"], z["pista_equipo"], z["pista_t5"]
    tot = t5.sum(1)
    arb = (tot >= 2) & (t5[:, 1] >= 0.6 * np.maximum(tot, 1e-9))
    from tracking_lab.hosp_cvat import cerca_camara
    pos = (nf >= a.min_frames) & ((eq >= 0) | arb) & ~cerca_camara(z)   # espectadores pegados a la cámara: dudas
    cat = np.where(arb, 2, 1)
    # frames elegidos: múltiplos de `paso` dentro de los trozos que pasó la tanda 8
    trozos = [t for t in plan if t["stem"] == stem]
    S = sorted({f for t in trozos for f in range(-(-t["f0"] // a.paso) * a.paso, t["f1"], a.paso)})
    Sset = set(S)
    P = {s: [] for s in S}
    D = {s: [] for s in S}
    g = C[:, 1].astype(int)
    for t in np.unique(g):
        r = np.flatnonzero(g == t)
        r = r[np.argsort(C[r, 0])]
        ft, bt = C[r, 0].astype(int), C[r, 2:6]
        if not pos[t]:
            for f, b in zip(ft, bt):
                if f in Sset:
                    D[f].append(b)
            continue
        lo, hi = ft[0], ft[-1]
        for s in S[np.searchsorted(S, lo):np.searchsorted(S, hi, side="right")]:
            j = np.searchsorted(ft, s)
            if ft[j] == s:
                P[s].append([*bt[j], cat[t]])
            elif ft[j] - ft[j - 1] - 1 <= a.hueco:
                w = (s - ft[j - 1]) / (ft[j] - ft[j - 1])
                P[s].append([*((1 - w) * bt[j - 1] + w * bt[j]), cat[t]])
    # detecciones del maestro que no son ningún positivo (frames del núcleo de cada trozo: sin repetir el solape)
    malos = set()
    for t in trozos:
        q = np.load(Path(t8) / "pasada" / "trozos" / f"{stem}__{t['f0']:06d}.npz")
        det = q["det"]
        if "danados" in q.files:             # frames con artefactos de un paquete dañado: fuera
            malos.update(int(k) for k in q["danados"])
        malos.update(set(range(t["f0"], t["f1"])) - {int(k) for k in q["idx"]})   # no decodificados
        for s in range(-(-t["f0"] // a.paso) * a.paso, t["f1"], a.paso):
            d = det[(det[:, 0] == s) & (det[:, 5] >= a.conf_tapar), 1:5].astype(np.float64)
            p = np.array([x[:4] for x in P[s]]).reshape(-1, 4)
            if len(d) and len(p):
                d = d[iou(d, p).max(1) < 0.5]
            D[s].extend(d)
    return {s: (np.array(P[s], np.float64).reshape(-1, 5), np.array(D[s], np.float64).reshape(-1, 4)) for s in S
            if s not in malos}


def decodificar_seguro(c, vs, errores):
    """Frames de `vs` saltando los paquetes dañados (bloques del archivo a cero); los frames con artefactos ya están
    fuera de las etiquetas (`danados` de la pasada). Cuenta los paquetes saltados en `errores`."""
    import av
    for pk in c.demux(vs):
        try:
            frames = pk.decode()
        except (av.error.FFmpegError, ValueError):     # ValueError: «cannot decode unknown codec» en un paquete roto
            errores.append(pk.pts)
            continue
        yield from frames


def un_trozo(args):
    """Decodifica el núcleo de un trozo (seek, como la pasada) y escribe las imágenes elegidas."""
    import cv2
    tz, lab, pts, out, margen, calidad = args
    rot = {90: cv2.ROTATE_90_COUNTERCLOCKWISE, 270: cv2.ROTATE_90_CLOCKWISE, -90: cv2.ROTATE_90_CLOCKWISE,
           180: cv2.ROTATE_180}.get(tz["rot"])
    num = {int(p): k for k, p in enumerate(pts[tz["f0"]:tz["f1"]], tz["f0"])}
    res, errores = [], []
    try:
        _decodificar_trozo(tz, lab, pts, out, margen, calidad, rot, num, res, errores)
    except Exception as e:                  # noqa: BLE001  un trozo roto no tumba el conjunto: se queda lo que salió
        print(f"AVISO {tz['stem']} {tz['f0']}: {type(e).__name__}: {e} ({len(res)} imágenes)", flush=True)
    if len(res) < 0.9 * len(lab) or errores:
        print(f"AVISO {tz['stem']} {tz['f0']}: {len(res)} de {len(lab)} imágenes, {len(errores)} paquetes saltados",
              flush=True)
    return tz["stem"], res


def _decodificar_trozo(tz, lab, pts, out, margen, calidad, rot, num, res, errores):
    import av
    import cv2

    from tracking_lab.coco_real import tapar
    with av.open(tz["video"]) as c:
        vs = c.streams.video[0]
        vs.thread_type = "AUTO"
        vs.thread_count = 4         # por defecto, un hilo por núcleo: con muchos procesos se acaban los hilos (EAGAIN)
        c.seek(int(pts[tz["f0"]]), stream=vs, backward=True)
        for fr in decodificar_seguro(c, vs, errores):
            if fr.pts is None or fr.pts < pts[tz["f0"]]:
                continue
            k = num.get(int(fr.pts))
            if k is not None and k in lab:
                try:
                    img = fr.to_ndarray(format="bgr24")
                except av.error.FFmpegError:        # frame roto que el decodificador no pudo disimular
                    continue
                if rot is not None:
                    img = cv2.rotate(img, rot)
                h, w = img.shape[:2]
                Pk, Dk = lab[k]
                if len(Dk):
                    orig = img
                    img = tapar(img, [(x1, y1, x2 - x1, y2 - y1) for x1, y1, x2, y2 in Dk])
                    for x1, y1, x2, y2, _ in Pk:            # lo tapado no entra en los positivos
                        ya, yb, xa, xb = max(int(y1), 0), min(int(y2) + 1, h), max(int(x1), 0), min(int(x2) + 1, w)
                        img[ya:yb, xa:xb] = orig[ya:yb, xa:xb]
                fn = f"hosp_{tz['stem'].replace(' ', '_')}_{k:06d}.jpg"
                cv2.imwrite(str(out / fn), img, [cv2.IMWRITE_JPEG_QUALITY, calidad])
                e = max(w, h) / 1280
                cajas = []
                for x1, y1, x2, y2, ct in Pk:
                    x1, y1 = max(x1 - margen[0] * e, 0.0), max(y1 - margen[1] * e, 0.0)
                    x2, y2 = min(x2 + margen[2] * e, float(w)), min(y2 + margen[3] * e, float(h))
                    if x2 - x1 >= 2 and y2 - y1 >= 2:
                        cajas.append([x1, y1, x2, y2, int(ct)])
                res.append((k, fn, w, h, cajas, len(Dk)))
            if fr.pts >= pts[tz["f1"] - 1]:
                break


def main():
    from hosp_pasada import EXCLUIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--t8", default="outputs/tanda8")
    ap.add_argument("--out", required=True)
    ap.add_argument("--paso", type=int, default=30)
    ap.add_argument("--min-frames", type=int, default=30)
    ap.add_argument("--hueco", type=int, default=5)
    ap.add_argument("--conf-tapar", type=float, default=0.2)
    ap.add_argument("--frac-val", type=float, default=0.2)
    ap.add_argument("--margen", type=float, nargs=4, default=[0.89, 0.9, 0.94, 1.09])
    ap.add_argument("--calidad", type=int, default=92)
    ap.add_argument("--procesos", type=int, default=16)
    a = ap.parse_args()
    t0 = time.time()
    t8, out = Path(a.t8), Path(a.out)
    plan = json.loads((t8 / "pasada" / "plan.json").read_text())
    tmp = out / "img"
    tmp.mkdir(parents=True, exist_ok=True)
    tareas = []
    for stem in sorted({t["stem"] for t in plan}):
        if not (t8 / "pistas" / f"{stem}.npz").exists():
            print("sin pistas:", stem, flush=True)
            continue
        lab = etiquetas(t8, stem, plan, a)
        ix = np.load(t8 / "pasada" / "indices" / f"{stem}.npz")
        t = (ix["pts"] - ix["pts"][0]) * float(ix["tb"])
        for s in list(lab):                                  # comprobación: nada del tramo reservado
            if any(lo <= t[s] <= hi for lo, hi in EXCLUIR.get(stem, [])):
                raise RuntimeError(f"{stem} frame {s} cae en el tramo reservado")
        for tz in (x for x in plan if x["stem"] == stem):
            sub = {k: v for k, v in lab.items() if tz["f0"] <= k < tz["f1"]}
            if sub:
                tareas.append((tz, sub, ix["pts"], tmp, a.margen, a.calidad))
        n_pos = sum(len(p) for p, _ in lab.values())
        print(f"{stem}: {len(lab)} frames, {n_pos} positivos, "
              f"{sum(len(d) for _, d in lab.values())} dudas tapadas", flush=True)
    por: dict = {}
    with get_context("spawn").Pool(a.procesos) as pool:
        for n, (stem, res) in enumerate(pool.imap_unordered(un_trozo, tareas)):
            por.setdefault(stem, []).extend(res)
            if (n + 1) % 20 == 0:
                print(f"{n + 1}/{len(tareas)} trozos ({time.time() - t0:.0f} s)", flush=True)
    from tracking_lab.coco_real import CATEGORIAS
    stats = {}
    partes = {"train": ([], []), "valid": ([], [])}
    for stem, res in sorted(por.items()):
        res.sort()
        corte = round(len(res) * (1 - a.frac_val))
        for i, (_k, fn, w, h, cajas, _nd) in enumerate(res):
            parte = "train" if i < corte else "valid"
            ims, anns = partes[parte]
            (out / parte).mkdir(exist_ok=True)
            (tmp / fn).rename(out / parte / fn)
            iid = len(ims)
            ims.append({"id": iid, "file_name": fn, "width": w, "height": h})
            for x1, y1, x2, y2, ct in cajas:
                anns.append({"id": len(anns), "image_id": iid, "category_id": int(ct),
                             "bbox": [x1, y1, x2 - x1, y2 - y1], "area": (x2 - x1) * (y2 - y1), "iscrowd": 0})
        stats[stem] = {"imagenes": len(res), "cajas": sum(len(r[4]) for r in res),
                       "arbitro": sum(c[4] == 2 for r in res for c in r[4]), "tapadas": sum(r[5] for r in res)}
    for parte, (ims, anns) in partes.items():
        (out / parte).mkdir(exist_ok=True)
        (out / parte / "_annotations.coco.json").write_text(
            json.dumps({"images": ims, "annotations": anns, "categories": CATEGORIAS}))
        stats[parte] = {"imagenes": len(ims), "cajas": len(anns)}
    if not (out / "test").exists():
        (out / "test").symlink_to("valid")
    tmp.rmdir()
    n_lab = sum(len(x[1]) for x in tareas)
    n_img = stats["train"]["imagenes"] + stats["valid"]["imagenes"]
    if n_img < 0.8 * n_lab:
        raise RuntimeError(f"solo {n_img} imágenes de {n_lab} frames elegidos: revisar los AVISO")
    stats["parametros"] = vars(a)
    (out / "conjunto.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps({k: stats[k] for k in ("train", "valid")}), f"en {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
