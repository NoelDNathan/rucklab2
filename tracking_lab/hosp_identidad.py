"""Capa de identidad probabilística (fase 1–2, `identidad_prob`) sobre Hospitalet completo, sin GT.

Entrada: las pistas del tracker (`outputs/tanda8/pistas`), con el árbitro sacado a su propia pista
(`hosp_dorsal_unir.quitar_arbitro`, `outputs/arbitro/v11`) y fuera de todo; las lecturas de Qwen3-VL seguras
(≥ 0,98) y limpias (caja con ≤ 20 % de solape) de `outputs/tanda8/dorsal_vlm`; el equipo de cada caja (columna 7);
el movimiento de cámara (homografías por frame de `ligeros`) para las reapariciones.

Por **ventanas** de `--ventana` s (3 min): las etiquetas son la plantilla (equipo × dorsal 1–23, árbitro, otra), así
que los nombres valen igual en todas las ventanas y no hace falta enlazarlas. En cada ventana: pistas cortadas en
tramos al entrar y salir de grupos (`grupos.GRUPO_ELEGIDO`), enlaces blandos (`candidatos_todos`, apariencia = el
embedding medio de la pista del tracker, que es lo que hay guardado), pruebas de dorsal y color y `inferir` en modo
`--modo` (suavizado: el mejor de la fase 2 con errores repetidos del lector).

Lo que no viene del render: η de una lectura segura de Qwen3-VL = `--eta` (0,95; la revisión a ojo dio ~97 %), en vez
del modelo de lectura del lector de renders. τ, β, λ, n_col, n_dor y la amortiguación son los del render
(`outputs/ident/fase1/render_modelos.pkl`). Nada se ajusta con Hospitalet.

Salida por vídeo: `<out>/<video>.npz` con, por caja (mismo orden que `pistas`), la etiqueta, su probabilidad y el
tramo; `resumen.json` con indicadores sin GT: tiempo de jugador con nombre (P ≥ 0,5 / 0,95), nombres distintos,
choques (dos cajas del mismo frame con el mismo nombre a ≥ 0,95) y acuerdo con la cadena de reglas
(`hosp_dorsal_unir`, `--reglas`).

    python -m tracking_lab.hosp_identidad --out outputs/ident/hosp
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

from . import identidad_prob as ip
from .hosp_dorsal_unir import PorFrame, limpias, quitar_arbitro, seguras


def homografias_video(t8: Path, video: str, T: int):
    """Homografía acumulada por frame (G[f] lleva el frame 0 al f), con la de cada trozo (frame t−1 → t)."""
    z = np.load(t8 / "pistas" / f"{video}.npz")
    H = {}
    for nombre in json.loads(str(z["trozos"])).values():
        lz = np.load(t8 / "ligeros" / f"{nombre}.npz", allow_pickle=True)
        for k, h in zip(lz["idx"], lz["H"]):
            H.setdefault(int(k), np.asarray(h, float))
    G = np.empty((T, 3, 3))
    G[0] = np.eye(3)
    for t in range(1, T):
        h = H.get(t)
        g = (h if h is not None else np.eye(3)) @ G[t - 1]
        G[t] = g / g[2, 2]
    return G


def banco_ventana(C, emb, dor, col, G, filas):
    """El diccionario `b` de `identidad_prob` para las filas `filas` de las cajas."""
    from .grupos import GRUPO_ELEGIDO, cortar_grupos, eventos, geometria_eventos, info_tramos
    out = np.c_[C[filas, 0], C[filas, 1], C[filas, 2:6]].astype(float)
    d = np.c_[C[filas, 0], C[filas, 2:6], C[filas, 6], C[filas, 7]].astype(float)
    E = emb[C[filas, 1].astype(int)].astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
    lab = eventos(out, **GRUPO_ELEGIDO)
    geo = geometria_eventos(out, lab)
    o, tr = cortar_grupos(out, lab, geo)
    info_tramos(o, tr, geo, d, E)
    b = {"o": o, "out": out, "d": d, "tr": tr, "G": G, "dorsal": dor[filas], "color": col[filas]}
    b["fd"] = ip.fila_det(o, d)
    b["sol"] = ip.solape_filas(o)
    return b, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t8", default="outputs/tanda8")
    ap.add_argument("--dorsales", default="outputs/tanda8/dorsal_vlm")
    ap.add_argument("--arbitro", default="outputs/arbitro/v11")
    ap.add_argument("--reglas", default="outputs/tanda8/unidas_arb", help="salida de hosp_dorsal_unir para comparar")
    ap.add_argument("--out", default="outputs/ident/hosp")
    ap.add_argument("--videos", nargs="*")
    ap.add_argument("--ventana", type=float, default=180.0)
    ap.add_argument("--modo", default="suavizado")
    ap.add_argument("--eta", type=float, default=0.95)
    ap.add_argument("--pl", type=float, default=0.98)
    ap.add_argument("--conf", type=float, default=0.98)
    a = ap.parse_args()
    sys.modules["__main__"].Calibrador = ip.Calibrador
    with open(ip.OUT / "render_modelos.pkl", "rb") as f:
        M = pickle.load(f)
    cfg = dict(M["cfg"])
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    t8 = Path(a.t8)
    res = {}
    for p in sorted((t8 / "pistas").glob("*.npz")):
        v = p.stem
        if a.videos and v not in a.videos:
            continue
        t0 = time.time()
        z = np.load(p)
        D = np.load(Path(a.dorsales) / f"{v}.npy").astype(np.float64)
        arb_p = Path(a.arbitro) / f"{v}.npz"
        n_arb = 0
        if arb_p.exists():
            z, D, n_arb = quitar_arbitro(z, D, np.load(arb_p))
        C = z["cajas"].astype(np.float64)
        es_arb = np.isin(C[:, 1].astype(int), np.flatnonzero(
            (z["pista_t5"].sum(1) >= 2) & (z["pista_t5"][:, 1] >= 0.6 * np.maximum(z["pista_t5"].sum(1), 1e-9))))
        # lecturas seguras y limpias → por caja (pista, frame)
        idx = PorFrame(C)
        ok = seguras(D, a.pl, a.conf) & limpias(C, D, idx, 0.2)
        clave = C[:, 1].astype(np.int64) * 10_000_000 + C[:, 0].astype(np.int64)
        kd = D[:, 0].astype(np.int64) * 10_000_000 + D[:, 1].astype(np.int64)
        pos = {int(k): i for i, k in enumerate(clave)}
        dor = np.full((len(C), 2), -1.0)
        for r in np.flatnonzero(ok):
            i = pos.get(int(kd[r]))
            if i is not None:
                dor[i] = [D[r, 2], D[r, 4]]
        tm = C[:, 7]
        col = np.c_[np.where(tm == 1, 0.9, np.where(tm == 0, 0.1, 0.5)), np.full(len(C), 0.01)]
        T = int(C[:, 0].max()) + 1
        G = homografias_video(t8, v, T)
        lab_f = np.full(len(C), ip.OTRO)
        p_f = np.zeros(len(C))
        jug = ~es_arb
        paso = int(a.ventana * 30)
        for w0 in range(0, T, paso):
            filas = np.flatnonzero(jug & (C[:, 0] >= w0) & (C[:, 0] < w0 + paso))
            if len(filas) < 50:
                continue
            b, out = banco_ventana(C, z["pista_emb"], dor, col, G, filas)
            A, B, Cc, n = ip.candidatos_todos(b, cfg["reap_s"], G=b["G"])
            enl = ip.Enlaces.blandos(A, B, Cc, n, cfg["tau"], cfg["beta"])
            L = ip.pruebas(b, None, cfg["n_col"], cfg["lam"], eta_fijo=a.eta, n_dor=cfg.get("n_dor"))
            post, _ = ip.inferir(L, b["tr"], enl, a.modo, cfg["iters"], cfg["amort"], excl=cfg.get("excl", 1.0))
            # de vuelta a las filas de C: el orden de `o` es el de `out` (cortar_grupos solo cambia ids)
            lt = np.full(len(out), ip.OTRO)
            pt = np.zeros(len(out))
            for i, t in enumerate(b["tr"]):
                k = int(post[i].argmax())
                lt[t["filas"]] = k
                pt[t["filas"]] = post[i, k]
            lab_f[filas], p_f[filas] = lt, pt
            print(f"  {v} ventana {w0 // 30:5d} s: {len(b['tr'])} tramos, {int((dor[filas, 0] >= 0).sum())} lecturas",
                  flush=True)
        # indicadores sin GT
        jugador = jug & (lab_f < 2 * ip.NUM)
        r = {"cajas_jugador": int(jug.sum()), "cajas_arbitro_quitadas": n_arb,
             "con_nombre_050": round(float((jugador & (p_f >= 0.5)).sum() / max(jug.sum(), 1)), 4),
             "con_nombre_095": round(float((jugador & (p_f >= 0.95)).sum() / max(jug.sum(), 1)), 4),
             "nombres_095": int(len(np.unique(lab_f[jugador & (p_f >= 0.95)])))}
        # choques: mismo frame, mismo nombre, las dos a ≥ 0,95
        s = jugador & (p_f >= 0.95)
        kk = C[s, 0].astype(np.int64) * 100 + lab_f[s]
        _, cnt = np.unique(kk, return_counts=True)
        r["choques_095"] = round(float((cnt - 1).clip(0).sum() / max(s.sum(), 1)), 4)
        rp = Path(a.reglas) / f"{v}.npz"
        if rp.exists():
            zr = np.load(rp)
            num = zr["pista_numero"]
            g = zr["cajas"][:, 1].astype(int)
            eq = zr["pista_equipo"]
            lab_rr = np.where(num[g] >= 1, ip.etiqueta(eq[g], num[g]), ip.OTRO)
            # la unión quita cajas repetidas: emparejar por (frame, x1, y1) y no por posición
            def clave_caja(X):
                return (X[:, 0].astype(np.int64) * 10_000_000_000 + np.round(X[:, 2]).astype(np.int64) * 100_000
                        + np.round(X[:, 3]).astype(np.int64))
            kr = clave_caja(zr["cajas"].astype(np.float64))
            o_r = np.argsort(kr)
            kc = clave_caja(C)
            pos_r = np.clip(np.searchsorted(kr[o_r], kc), 0, len(kr) - 1)
            hay = kr[o_r][pos_r] == kc
            lab_r = np.where(hay, lab_rr[o_r][pos_r], ip.OTRO)
            ambas = s & (lab_r < 2 * ip.NUM)
            r["reglas_con_nombre"] = round(float((jug & (lab_r < 2 * ip.NUM)).sum() / max(jug.sum(), 1)), 4)
            r["acuerdo_con_reglas_095"] = round(float((lab_f[ambas] == lab_r[ambas]).mean()), 4) if ambas.any() else None
        res[v] = r
        np.savez_compressed(out_dir / f"{v}.npz", etiqueta=lab_f.astype(np.int16), prob=p_f.astype(np.float32),
                            es_arbitro=es_arb)
        print(v, json.dumps(r), f"{time.time() - t0:.0f} s", flush=True)
        (out_dir / "resumen.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
