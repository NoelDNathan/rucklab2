"""Tanda 8, paso 2 (CPU): el tracker v3 en cada trozo de la pasada (`hosp_pasada.py`) y las pistas encadenadas entre
trozos seguidos (solape de 2 s), con el equipo coherente en todo el vídeo.

    python scripts/gpu/hosp_track.py --pasada outputs/tanda8/pasada --out outputs/tanda8/pistas --procesos 60

Por trozo, lo mismo que `eval_detectores.preparar` + `best_pipeline_v3` (equipo por color con k-means del trozo,
re-ID centrado en el trozo, umbral por EER sin etiquetas, CMC). Después, por vídeo:
- encadenar: una pista del trozo i y otra del i+1 son la misma si en el solape comparten cajas (IoU medio ≥ 0,5 en
  ≥ 10 frames), emparejadas con el húngaro; las cajas de cada frame salen del trozo que lo tiene en su parte central;
- equipo: los dos grupos de color de cada trozo se ordenan como los del trozo de referencia (el de más cajas limpias);
- por pista: votos de T5 (jugador/árbitro), lecturas del dorsal, embedding medio y número de frames.

Salida: `OUT/<vídeo>.npz` con `cajas` [frame, pista, x1, y1, x2, y2, conf, equipo, fila], `pistas` (tabla) y `dorsal`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.environ.setdefault("OMP_NUM_THREADS", "1")


def un_trozo(path):
    from tracking_lab.eval_mejoras import best_pipeline_v3
    from tracking_lab.eval_real_reidtrack import eer_threshold, self_pairs
    from tracking_lab.team_classifier import fit_assign
    from tracking_lab.trackers.kalman import iou_matrix
    t0 = time.time()
    z = np.load(path)
    meta = json.loads(str(z["meta"]))
    # Frame local = distancia al primer frame del trozo: si faltan frames (un paquete dañado que no se pudo
    # decodificar), quedan vacíos y el tracker no ve un salto de varios segundos como si fuera un frame.
    idx_dec = z["idx"].astype(np.int64)
    idx = np.arange(idx_dec[0], idx_dec[-1] + 1)
    d = z["det"].astype(np.float64)
    d[:, 0] -= idx[0]
    E = z["emb"].astype(np.float32)
    reg = z["reg"].astype(np.float32)
    d[:, 6], info = fit_assign(d, reg)
    Ec = E - E.mean(0)
    Ec /= np.linalg.norm(Ec, axis=1, keepdims=True) + 1e-9
    thr, _ = eer_threshold(*self_pairs(d, Ec))
    Hs = [np.eye(3) for _ in idx]
    for k, h in zip(idx_dec - idx[0], z["H"]):
        Hs[k] = h.astype(np.float64)
    Hs[0] = None
    c30 = {"T": len(idx), "fps": 30, "frames": None}
    o = best_pipeline_v3(c30, d, Ec, z["hist"].astype(np.float32), thr, Hs)
    # cada caja de salida → su fila de detección (el tracker devuelve la caja detectada)
    fila = np.full(len(o), -1, np.int64)
    by_f: dict = {}
    for n, f in enumerate(d[:, 0].astype(int)):
        by_f.setdefault(f, []).append(n)
    for f in np.unique(o[:, 0]).astype(int):
        io = np.flatnonzero(o[:, 0] == f)
        idd = np.asarray(by_f.get(f, []), int)
        if len(idd):
            M = iou_matrix(o[io, 2:6], d[idd, 1:5])
            j = M.argmax(1)
            ok = M[np.arange(len(io)), j] > 0.99
            fila[io[ok]] = idd[j[ok]]
    # centros de color de los dos equipos del trozo (para ordenarlos igual en todo el vídeo)
    wv = np.repeat(np.array([1.0, 0.5], np.float32), 3)
    F = np.nan_to_num(reg * wv)
    cen = [F[d[:, 6] == t].mean(0) if (d[:, 6] == t).sum() else np.full(6, np.nan) for t in (0, 1)]
    return {"nombre": Path(path).stem, "meta": meta, "idx": idx, "o": o, "fila": fila, "equipo": d[:, 6].astype(np.int8),
            "conf": d[:, 5].astype(np.float32), "cen": np.array(cen), "n_limpias": info["n_limpias"], "thr": thr,
            "s": time.time() - t0}


def encadenar(a, b, min_frames=10, min_iou=0.5):
    """Parejas (pista de a, pista de b) por solape de cajas en los frames que tienen los dos trozos."""
    from scipy.optimize import linear_sum_assignment

    from tracking_lab.trackers.kalman import iou_matrix
    fa = a["idx"][a["o"][:, 0].astype(int)]
    fb = b["idx"][b["o"][:, 0].astype(int)]
    comunes = np.intersect1d(fa, fb)
    if not len(comunes):
        return []
    ia, ib = np.unique(a["o"][:, 1]).astype(int), np.unique(b["o"][:, 1]).astype(int)
    pa, pb = {t: k for k, t in enumerate(ia)}, {t: k for k, t in enumerate(ib)}
    S, N = np.zeros((len(ia), len(ib))), np.zeros((len(ia), len(ib)))
    for f in comunes:
        ra, rb = np.flatnonzero(fa == f), np.flatnonzero(fb == f)
        if not len(ra) or not len(rb):
            continue
        M = iou_matrix(a["o"][ra, 2:6], b["o"][rb, 2:6])
        for x, i in enumerate(ra):
            for y, j in enumerate(rb):
                if M[x, y] > 0.3:
                    S[pa[int(a["o"][i, 1])], pb[int(b["o"][j, 1])]] += M[x, y]
                    N[pa[int(a["o"][i, 1])], pb[int(b["o"][j, 1])]] += 1
    nf = {t: len(np.unique(fa[(a["o"][:, 1] == t) & np.isin(fa, comunes)])) for t in ia}
    mean = S / np.maximum([[max(nf[t], 1)] for t in ia], 1)
    r, c = linear_sum_assignment(-mean)
    return [(int(ia[i]), int(ib[j])) for i, j in zip(r, c) if N[i, j] >= min_frames and mean[i, j] >= min_iou]


def por_video(res, pasada):
    """Junta los trozos de un vídeo (ordenados por f0) en pistas globales."""
    res = sorted(res, key=lambda r: r["meta"]["f0"])
    ref = max(res, key=lambda r: r["n_limpias"])["cen"]
    padre: dict = {}

    def raiz(x):
        while padre.get(x, x) != x:
            x = padre[x]
        return x

    # Frames que da cada trozo: el tracker de un trozo empieza en frío (el primer frame sin cajas, los siguientes con
    # menos), así que el corte entre dos trozos encadenados va a mitad del solape: el anterior, con las pistas ya
    # maduras, da también la primera mitad del solape.
    ini = {r["meta"]["f0"]: r["meta"]["f0"] for r in res}
    fin = {r["meta"]["f0"]: r["meta"]["f1x"] for r in res}
    for a, b in zip(res, res[1:]):
        if b["meta"]["f0"] != a["meta"]["f1"]:
            continue                      # hueco (tramo excluido): no se encadena
        corte = a["meta"]["f1"] + (a["meta"]["f1x"] - a["meta"]["f1"]) // 2
        fin[a["meta"]["f0"]] = ini[b["meta"]["f0"]] = corte
        for ta, tb in encadenar(a, b):
            padre[raiz((b["meta"]["f0"], tb))] = raiz((a["meta"]["f0"], ta))
    gid: dict = {}
    cajas = []
    z_cache = {}
    for r in res:
        f0 = r["meta"]["f0"]
        c0, c1 = ini[f0], fin[f0]
        nombre = r["nombre"]
        # equipo: ¿los grupos 0/1 de este trozo van al revés que los de la referencia?
        c = r["cen"]
        swap = bool(np.all(np.isfinite(c)) and np.all(np.isfinite(ref)) and
                    np.linalg.norm(c[0] - ref[1]) + np.linalg.norm(c[1] - ref[0]) <
                    np.linalg.norm(c[0] - ref[0]) + np.linalg.norm(c[1] - ref[1]))
        eq = r["equipo"].astype(int)
        if swap:
            eq = np.where(eq >= 0, 1 - eq, eq)
        fg = r["idx"][r["o"][:, 0].astype(int)]
        core = (fg >= c0) & (fg < c1)
        for i in np.flatnonzero(core):
            t = (f0, int(r["o"][i, 1]))
            g = gid.setdefault(raiz(t), len(gid))
            k = int(r["fila"][i])
            cajas.append([fg[i], g, *r["o"][i, 2:6], r["conf"][k] if k >= 0 else np.nan, eq[k] if k >= 0 else -1,
                          k, len(z_cache)])
        z_cache[len(z_cache)] = nombre
    cajas = np.array(cajas, np.float64).reshape(-1, 10)
    return cajas, z_cache


def resumen_pistas(cajas, trozos_npz):
    """Por pista global: frames, equipo, votos de T5 y lecturas del dorsal, embedding medio."""
    from tracking_lab.trackers.kalman import iou_matrix
    g = cajas[:, 1].astype(int)
    ng = g.max() + 1 if len(g) else 0
    emb = np.zeros((ng, 256), np.float32)
    n_emb = np.zeros(ng)
    t5 = np.zeros((ng, 3))                 # votos clase 0, clase 1, otras
    dorsal = []
    for zi, nombre in trozos_npz.items():
        z = np.load(nombre)
        m = np.flatnonzero(cajas[:, 9] == zi)
        if not len(m):
            continue
        fila = cajas[m, 8].astype(int)
        ok = fila >= 0
        np.add.at(emb, g[m[ok]], z["emb"][fila[ok]].astype(np.float32))
        np.add.at(n_emb, g[m[ok]], 1)
        f2row = {int(k): int(x) for x, k in zip(m[ok], fila[ok])}
        for row, num, pl, conf, h in z["dor"]:
            x = f2row.get(int(row))
            if x is not None:
                dorsal.append([g[x], cajas[x, 0], num, pl, conf, h])
        T5 = z["t5"]
        for f in np.unique(T5[:, 0]).astype(int):
            mt = m[cajas[m, 0] == f]
            r5 = T5[T5[:, 0] == f]
            if not len(mt) or not len(r5):
                continue
            M = iou_matrix(cajas[mt, 2:6], r5[:, 1:5])
            j = M.argmax(1)
            for x, jj, v in zip(mt, j, M[np.arange(len(mt)), j]):
                if v >= 0.5:
                    t5[g[x], min(int(r5[jj, 6]), 2)] += r5[jj, 5]
    emb /= np.maximum(n_emb, 1)[:, None]
    emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9
    nf = np.bincount(g, minlength=ng)
    eq = np.full(ng, -1)
    for t in range(ng):
        v = cajas[(g == t) & (cajas[:, 7] >= 0), 7].astype(int)
        if len(v) >= 3 and np.bincount(v).max() / len(v) >= 0.7:
            eq[t] = np.bincount(v).argmax()
    return {"n_frames": nf, "equipo": eq, "t5": t5, "emb": emb.astype(np.float16),
            "dorsal": np.array(dorsal, np.float32).reshape(-1, 6)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pasada", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--procesos", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted((Path(a.pasada) / "trozos").glob("*.npz"))
    t0 = time.time()
    res = []
    with get_context("spawn").Pool(a.procesos) as pool:
        for k, r in enumerate(pool.imap_unordered(un_trozo, files)):
            res.append(r)
            print(f"{k + 1}/{len(files)} {r['nombre']}: {len(np.unique(r['o'][:, 1]))} pistas, {r['s']:.0f} s "
                  f"(total {time.time() - t0:.0f} s)", flush=True)
    por: dict = {}
    for r in res:
        por.setdefault(r["meta"]["stem"], []).append(r)
    for stem, rr in por.items():
        cajas, zc = por_video(rr, a.pasada)
        zc_paths = {k: str(Path(a.pasada) / "trozos" / f"{v}.npz") for k, v in zc.items()}
        P = resumen_pistas(cajas, zc_paths)
        np.savez_compressed(out / f"{stem}.npz", cajas=cajas.astype(np.float32), trozos=json.dumps(zc),
                            **{f"pista_{k}": v for k, v in P.items()})
        largas = int((P["n_frames"] >= 30).sum())
        print(f"{stem}: {len(cajas)} cajas, {len(P['n_frames'])} pistas ({largas} de ≥ 1 s), "
              f"{len(P['dorsal'])} lecturas de dorsal", flush=True)
    print(f"FIN pistas en {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
