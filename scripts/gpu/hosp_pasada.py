"""Tanda 8, paso 1 (GPU): una pasada por los vídeos de Hospitalet que deja todo lo que necesita el tracker v3, más el
árbitro y el dorsal. Nada del tramo reservado para el examen final (ni de su margen) se decodifica.

    python scripts/gpu/hosp_pasada.py --videos entrada/videos/* --out outputs/tanda8/pasada \
        --maestro PESOS --umbral UMBRAL.json --t5 PESOS_T5 --dorsal dorsal.pt --procesos 5

- Decodifica con PyAV (hilos; el tiempo de presentación de cada frame da su número exacto, el mismo que en CVAT).
  Gira los vídeos del Nothing (metadato de rotación) como OpenCV.
- Trozos de `--trozo` frames (+ `--solape` al final, para encadenar pistas entre trozos). Varios procesos, cada uno
  con sus modelos en la GPU, cogen trozos de una cola. Un trozo ya hecho no se repite (se puede relanzar).
- Maestro (receta 1, RF-DETR-M a 960 px, umbral bruto 0,1, como en la tanda 7) en todos los frames; confianzas a la
  escala del sistema (`eval_detectores.alinear`). Para cada caja: re-ID `clean`, histogramas, color por zonas; por frame,
  la homografía del fondo (CMC). Lo mismo que `eval_detectores.preparar` + `image_cmc`, sin guardar frames.
- Cada `--cada` frames: T5 (jugador/árbitro) y el lector de dorsales en las cajas grandes. Cada 15 frames guarda el
  recorte del torso de las cajas grandes (para reentrenar el lector y para las dudas), y cada 300 un frame entero.

Salida por trozo: `OUT/trozos/<vídeo>__<f0>.npz` y `OUT/torsos/<vídeo>__<f0>.tar`; `OUT/indices/<vídeo>.npz` (pts de
todos los frames) y `OUT/fotos/`.
"""
from __future__ import annotations

import argparse
import io
import json
import multiprocessing as mp
import os
import queue
import sys
import tarfile
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# tramo reservado 17:46:00–17:46:30 y su margen 17:45:00–17:47:30, en segundos de cada vídeo (+0,5 s de colchón)
EXCLUIR = {"1era parte": [(919.5, 1070.5)], "VID20261114174306": [(113.5, 264.5)]}
MIN_AL = 0.05           # confianza alineada mínima que se guarda (el tracker no usa nada por debajo de 0,1)
LOTE = 16


def indice(path):
    """pts de todos los frames en orden de presentación, base de tiempos y rotación."""
    import av
    # Los paquetes que la lista de edición del MOV descarta (p. ej. tiempos negativos) no salen como frames: contarlos
    # correría la numeración respecto a la de CVAT (que cuenta frames decodificados).
    with av.open(str(path)) as c:
        vs = c.streams.video[0]
        tb = float(vs.time_base)
        pts = np.array(sorted(p.pts for p in c.demux(vs) if p.pts is not None and not p.is_discard), np.int64)
    with av.open(str(path)) as c:
        f0 = next(iter(c.decode(c.streams.video[0])))
    if f0.pts != pts[0]:
        raise RuntimeError(f"{path}: el primer frame decodificado (pts {f0.pts}) no es el primer paquete ({pts[0]})")
    return pts, tb, int(f0.rotation or 0)


def plan(videos, out, trozo, solape):
    trozos = []
    (out / "indices").mkdir(parents=True, exist_ok=True)
    for v in videos:
        stem = Path(v).stem
        ip = out / "indices" / f"{stem}.npz"
        if ip.exists():
            z = np.load(ip)
            pts, tb, rot = z["pts"], float(z["tb"]), int(z["rot"])
        else:
            pts, tb, rot = indice(v)
            np.savez(ip, pts=pts, tb=tb, rot=rot)
        t = (pts - pts[0]) * tb
        ok = np.ones(len(t), bool)
        for a, b in EXCLUIR.get(stem, []):
            ok &= ~((t >= a) & (t <= b))
        # tramos seguidos permitidos → trozos
        edges = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0]))
        for s, e in zip(edges[::2], edges[1::2]):
            for f0 in range(s, e, trozo):
                f1 = min(f0 + trozo, e)
                if f1 - f0 < 30:
                    continue
                trozos.append({"video": str(v), "stem": stem, "f0": int(f0), "f1": int(f1),
                               "f1x": int(min(f1 + solape, e)), "rot": rot})
        print(f"{stem}: {len(t)} frames, {int((~ok).sum())} excluidos, rot {rot}", flush=True)
    return trozos


def decodificar(tz, pts, tb, q, danados=None):
    """Frames [f0, f1x) del trozo, girados, con su número global y su tiempo.

    Un paquete de vídeo dañado (p. ej. un bloque del archivo a cero) no corta el trozo: se salta y se sigue. Los frames
    desde ese paquete hasta el siguiente fotograma clave salen con artefactos (el decodificador los disimula): se apuntan
    en `danados` (números de frame) para no usarlos como etiquetas."""
    import av
    import cv2
    rot = {90: cv2.ROTATE_90_COUNTERCLOCKWISE, 270: cv2.ROTATE_90_CLOCKWISE, -90: cv2.ROTATE_90_CLOCKWISE,
           180: cv2.ROTATE_180}.get(tz["rot"])
    num = {int(p): k for k, p in enumerate(pts[tz["f0"]:tz["f1x"]], tz["f0"])}
    roto = None             # pts del último paquete dañado mientras no llega un fotograma clave
    malos: list = []        # intervalos de pts [desde, hasta) con artefactos
    try:
        with av.open(tz["video"]) as c:
            vs = c.streams.video[0]
            vs.thread_type = "AUTO"
            c.seek(int(pts[tz["f0"]]), stream=vs, backward=True)
            fin = False
            for pk in c.demux(vs):
                if pk.is_keyframe and roto is not None:
                    malos[-1][1] = int(pk.pts)
                    roto = None
                try:
                    frames = pk.decode()
                except av.error.FFmpegError:        # InvalidDataError y parecidos
                    if pk.pts is not None and roto is None:
                        roto = int(pk.pts)
                        malos.append([roto, None])
                    continue
                for fr in frames:
                    if fr.pts is None or fr.pts < pts[tz["f0"]]:
                        continue
                    k = num.get(int(fr.pts))
                    if k is None:
                        if fr.pts >= pts[tz["f1x"] - 1]:
                            fin = True
                            break
                        continue
                    try:
                        img = fr.to_ndarray(format="bgr24")
                    except av.error.FFmpegError:    # frame roto que el decodificador no pudo disimular
                        continue
                    if rot is not None:
                        img = cv2.rotate(img, rot)
                    q.put((k, float((fr.pts - pts[0]) * tb), img))
                    if k >= tz["f1x"] - 1:
                        fin = True
                        break
                if fin:
                    break
    finally:
        if danados is not None and malos:
            paso = int(np.median(np.diff(pts[tz["f0"]:tz["f1x"]]))) if tz["f1x"] - tz["f0"] > 1 else 1
            for lo, hi in malos:            # 3 frames antes: los B-frames que lo usaban de referencia
                hi = int(pts[tz["f1x"] - 1]) + 1 if hi is None else hi
                danados.extend(k for p, k in num.items() if lo - 3 * paso <= p < hi)
        q.put(None)


def jpeg(img, q=90):
    import cv2
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes()


class Modelos:
    def __init__(self, a):
        import rfdetr

        from tracking_lab.dorsal import DorsalNet
        from tracking_lab.reid_rucklab import RucklabReID
        self.dev = a.device
        self.maestro = rfdetr.RFDETRMedium(resolution=960, pretrain_weights=a.maestro)
        self.t5 = rfdetr.RFDETRMedium(resolution=960, pretrain_weights=a.t5) if a.t5 else None
        self.reid = RucklabReID(a.reid, device=a.device)
        self.dorsal = DorsalNet.load(a.dorsal).to(a.device) if a.dorsal else None
        from tracking_lab.eval_detectores import (
            REF,  # lo mismo que `eval_detectores.alinear`, cargado una vez
        )
        u = json.loads(Path(a.umbral).read_text())
        self.al = (np.load(Path(REF) / "dets30_rfdetr_bruto.npy"), np.load(Path(REF) / "dets30_rfdetr.npy"),
                   u["veo"]["mejor"][0], u["coco"]["mejor"][0])

    def alinear(self, raw):
        from tracking_lab.eval_veo import align_scores
        return align_scores(raw, *self.al)

    def detectar(self, model, imgs, thr):
        # El preproceso va en la GPU: un tensor BCHW en [0, 1] (RGB) ya en el dispositivo. RF-DETR lo redimensiona allí
        # igual que una imagen (sin antialias) y no guarda una copia de cada imagen en el resultado. Medido en la GPU:
        # mismas cajas y confianzas que con imágenes numpy y el doble de rápido. Dividir por un tensor (no por el entero
        # 255): CUDA multiplica por el inverso, que redondea distinto en 1 ULP, y eso ya mueve confianzas hasta 0,03.
        import torch
        if not hasattr(self, "_255"):
            self._255 = torch.tensor(255.0, device=self.dev)
        x = torch.from_numpy(np.stack(imgs)).to(self.dev, non_blocking=True)
        x = x.permute(0, 3, 1, 2)[:, [2, 1, 0]].float().div_(self._255)
        preds = model.predict(x, threshold=thr, include_source_image=False)
        return preds if isinstance(preds, list) else [preds]


def procesar(tz, M, a, out):
    import cv2

    from tracking_lab.dorsal import S as DS
    from tracking_lab.dorsal import torso_crop
    from tracking_lab.eval_real import cmc_step
    from tracking_lab.eval_render import crops_img
    from tracking_lab.reid import hist_embed
    from tracking_lab.team_classifier import region_features_img

    ix = np.load(out / "indices" / f"{tz['stem']}.npz")
    q: queue.Queue = queue.Queue(maxsize=3 * LOTE)
    danados: list = []
    th = threading.Thread(target=decodificar, args=(tz, ix["pts"], float(ix["tb"]), q, danados), daemon=True)
    th.start()
    nombre = f"{tz['stem']}__{tz['f0']:06d}"
    idx, ts, Hs, dets, raws, embs, hists, regs, t5s, dors = [], [], [], [], [], [], [], [], [], []
    tar_buf = io.BytesIO()
    tar = tarfile.open(fileobj=tar_buf, mode="w")
    from concurrent.futures import ThreadPoolExecutor

    def f_cmc(im0, im1):
        if im0 is None:        # primer frame del trozo
            return np.eye(3)
        return cmc_step(cv2.cvtColor(im0, cv2.COLOR_BGR2GRAY), cv2.cvtColor(im1, cv2.COLOR_BGR2GRAY))

    def f_rasgos(img, boxes):
        X = crops_img(img, boxes)
        return hist_embed(X).astype(np.float16), region_features_img(img, boxes).astype(np.float16), M.reid.prep(X)

    # La CMC, los colores y el preproceso del re-ID van en hilos (OpenCV suelta el GIL) mientras la GPU detecta.
    pool = ThreadPoolExecutor(a.hilos)
    prev, fin, n_rows, t0 = None, False, 0, time.time()
    TM = {k: 0.0 for k in ("espera", "maestro", "t5", "alinear", "dorsal", "hilos", "reid")}
    reloj = time.perf_counter
    while not fin:
        lote = []
        c = reloj()
        while len(lote) < LOTE:
            it = q.get()
            if it is None:
                fin = True
                break
            lote.append(it)
        TM["espera"] += reloj() - c
        if not lote:
            break
        imgs = [im for _, _, im in lote]
        fc = [pool.submit(f_cmc, i0, i1) for i0, i1 in zip([prev] + imgs[:-1], imgs)]
        prev = imgs[-1]
        c = reloj()
        preds = M.detectar(M.maestro, imgs, 0.1)
        TM["maestro"] += reloj() - c
        c = reloj()
        t5p = {}
        sel = [j for j, (k, _, _) in enumerate(lote) if k % a.cada == 0]
        if M.t5 is not None and sel:
            for j, p in zip(sel, M.detectar(M.t5, [imgs[j] for j in sel], 0.2)):
                t5p[j] = p
        TM["t5"] += reloj() - c
        c = reloj()
        als = []
        for j, (k, t, img) in enumerate(lote):
            idx.append(k)
            ts.append(t)
            p = preds[j]
            raw = np.array([[k, *b, s, -1, 0, 0] for b, s in zip(p.xyxy, p.confidence)], np.float64).reshape(-1, 9)
            al = M.alinear(raw)
            keep = al[:, 5] >= MIN_AL
            als.append((raw[keep], al[keep]))
        fr = [pool.submit(f_rasgos, img, al[:, 1:5]) if len(al) else None for (_, _, img), (_, al) in zip(lote, als)]
        TM["alinear"] += reloj() - c
        c = reloj()
        for j, ((k, t, img), (raw, al)) in enumerate(zip(lote, als)):
            if j in t5p:
                p5 = t5p[j]
                for b, s, cl in zip(p5.xyxy, p5.confidence, p5.class_id):
                    t5s.append([k, *b, s, int(cl)])
            if M.dorsal is not None and k % a.cada == 0 and len(al):
                h = al[:, 4] - al[:, 2]
                gr = np.flatnonzero((al[:, 5] >= 0.4) & (h >= a.dorsal_min_h))
                if len(gr):
                    TC = np.stack([torso_crop(img, al[r, 1:5], size=DS) for r in gr])
                    P = M.dorsal.predict(TC)
                    for r, pp in zip(gr, P):
                        dors.append([n_rows + r, *pp, h[r]])
                    if k % 15 == 0:
                        for r, tc in zip(gr, TC):
                            if h[r] >= a.guardar_min_h:
                                data = jpeg(tc, 92)
                                ti = tarfile.TarInfo(f"{nombre}/{k:06d}_{n_rows + r}.jpg")
                                ti.size = len(data)
                                tar.addfile(ti, io.BytesIO(data))
            if k % 300 == 150:      # no en el primer frame del trozo (el tracker aún no da cajas)
                (out / "fotos" / f"{tz['stem']}_{k:06d}.jpg").write_bytes(jpeg(img, 92))
            n_rows += len(al)
        TM["dorsal"] += reloj() - c
        c = reloj()
        Hs.extend(f.result() for f in fc)
        Pb = []
        for (raw, al), f in zip(als, fr):
            if f is None:
                continue
            hh, rr, pp = f.result()
            hists.append(hh)
            regs.append(rr)
            Pb.append(pp)
            dets.append(al.astype(np.float32))
            raws.append(raw[:, 5].astype(np.float32))
        TM["hilos"] += reloj() - c
        c = reloj()
        if Pb:
            embs.append(M.reid.embed_prep(np.concatenate(Pb), bs=256).astype(np.float16))
        TM["reid"] += reloj() - c
    pool.shutdown()
    th.join()
    tar.close()
    if not idx:
        raise RuntimeError(f"{nombre}: no se decodificó ningún frame")
    det = np.concatenate(dets) if dets else np.zeros((0, 9), np.float32)
    res = dict(idx=np.array(idx, np.int32), t=np.array(ts), H=np.array(Hs, np.float32), det=det,
               raw=np.concatenate(raws) if raws else np.zeros(0, np.float32),
               emb=np.concatenate(embs) if embs else np.zeros((0, 256), np.float16),
               hist=np.concatenate(hists) if hists else np.zeros((0, 512), np.float16),
               reg=np.concatenate(regs) if regs else np.zeros((0, 6), np.float16),
               t5=np.array(t5s, np.float32).reshape(-1, 7), dor=np.array(dors, np.float32).reshape(-1, 5),
               danados=np.array(sorted(set(danados)), np.int32),
               meta=json.dumps({**tz, "s": time.time() - t0, "tiempos": TM, "n_danados": len(set(danados))}))
    if len(res["emb"]) != len(det):
        raise RuntimeError(f"{nombre}: {len(res['emb'])} embeddings para {len(det)} cajas")
    tmp = out / "trozos" / f".{nombre}.npz"
    with open(tmp, "wb") as fh:
        np.savez(fh, **res)
    (out / "torsos" / f"{nombre}.tar").write_bytes(tar_buf.getvalue())
    os.replace(tmp, out / "trozos" / f"{nombre}.npz")
    return len(idx), len(det), time.time() - t0, TM


def trabajador(wid, cola, a, out, hechos):
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    import cv2
    import torch
    torch.set_num_threads(4)
    cv2.setNumThreads(a.hilos_cv)      # por defecto OpenCV usa todos los núcleos en cada proceso: se pisan
    M = Modelos(a)
    while True:
        try:
            tz = cola.get_nowait()
        except queue.Empty:
            return
        try:
            n, nd, s, T = procesar(tz, M, a, out)
            hechos.put((wid, tz["stem"], tz["f0"], n, nd, s, T, None))
        except Exception as e:      # un trozo malo no para a los demás; se apunta y se sigue
            import traceback
            hechos.put((wid, tz["stem"], tz["f0"], 0, 0, 0, {}, traceback.format_exc()))
            print(f"[{wid}] FALLO {tz['stem']} {tz['f0']}: {e}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--maestro", required=True)
    ap.add_argument("--umbral", required=True, help="json de umbral_sim del maestro")
    ap.add_argument("--t5", default=None)
    ap.add_argument("--reid", default="outputs/real/octubre/reid/clean.pt")
    ap.add_argument("--dorsal", default=None)
    ap.add_argument("--procesos", type=int, default=5)
    ap.add_argument("--trozo", type=int, default=1800)
    ap.add_argument("--solape", type=int, default=60)
    ap.add_argument("--cada", type=int, default=3, help="T5 y dorsal cada tantos frames")
    ap.add_argument("--dorsal-min-h", type=float, default=90)
    ap.add_argument("--guardar-min-h", type=float, default=110)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--hilos-cv", type=int, default=2, help="hilos de OpenCV por proceso")
    ap.add_argument("--hilos", type=int, default=6, help="hilos por proceso para CMC, colores y preproceso del re-ID")
    ap.add_argument("--max-trozos", type=int, default=0, help="solo los primeros N (prueba de velocidad)")
    a = ap.parse_args()
    out = Path(a.out)
    for d in ("trozos", "torsos", "fotos"):
        (out / d).mkdir(parents=True, exist_ok=True)
    trozos = plan(sorted(a.videos), out, a.trozo, a.solape)
    hechos_ya = {p.stem for p in (out / "trozos").glob("*.npz")}
    pend = [t for t in trozos if f"{t['stem']}__{t['f0']:06d}" not in hechos_ya]
    pend.sort(key=lambda t: -(t["f1x"] - t["f0"]))
    if a.max_trozos:
        pend = pend[:a.max_trozos]
    total = sum(t["f1x"] - t["f0"] for t in pend)
    print(f"{len(trozos)} trozos, {len(pend)} pendientes, {total} frames", flush=True)
    (out / "plan.json").write_text(json.dumps(trozos, indent=0))
    ctx = mp.get_context("spawn")
    cola, hechos = ctx.Queue(), ctx.Queue()
    for t in pend:
        cola.put(t)
    ps = [ctx.Process(target=trabajador, args=(w, cola, a, out, hechos)) for w in range(a.procesos)]
    for p in ps:
        p.start()
    t0, nf, fallos = time.time(), 0, 0
    for k in range(len(pend)):
        while True:
            try:
                wid, stem, f0, n, nd, s, T, err = hechos.get(timeout=60)
                break
            except queue.Empty:
                if not any(p.is_alive() for p in ps):
                    print("FALLO: todos los procesos han terminado sin acabar la cola", flush=True)
                    sys.exit(1)
        nf += n
        fallos += err is not None
        if err:
            (out / "fallos.txt").open("a").write(f"{stem} {f0}\n{err}\n")
        el = time.time() - t0
        print(f"{k + 1}/{len(pend)} [{wid}] {stem} {f0}: {n} frames, {nd} cajas, {n / max(s, 1e-9):.1f} fps/proc; "
              f"total {nf / el:.1f} fps, faltan ~{(total - nf) / max(nf / el, 1e-9) / 60:.0f} min", flush=True)
        if T:
            print("   ms/frame: " + ", ".join(f"{k} {1000 * v / max(n, 1):.1f}" for k, v in T.items()), flush=True)
    for p in ps:
        p.join()
    print(f"FIN pasada: {nf} frames en {(time.time() - t0) / 60:.1f} min, {fallos} trozos con fallo", flush=True)
    sys.exit(1 if fallos else 0)


if __name__ == "__main__":
    main()
