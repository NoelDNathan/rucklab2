"""Filtro de calidad de las detecciones aprendido en la simulación.

El diagnóstico (`diag_cajas.py`) dice que las detecciones sin pareja (duplicados, cajas que juntan a dos, mal
colocadas) son las que más cambios de id provocan: quitarlas todas baja los cambios un 30 %. Aquí se aprende, con
rasgos que no usan el GT (confianza, tamaño frente al esperado en esa fila de la imagen, solapes con otras cajas,
estabilidad entre frames), la probabilidad de que una detección sea la caja buena de una persona, y se quitan las
dudosas antes del tracker.

- Etiqueta: IoU ≥ 0,5 con la caja visible de alguna persona del render (jugador, árbitro o juez de línea: el filtro
  juzga la caja, no el papel).
- Modelo: gradient boosting, entrenado en los clips ELEGIR; umbral elegido en ELEGIR con el sistema v3 entero;
  comprobado en COMPROBAR. El clip real solo se mide una vez, si en COMPROBAR mejora.

    python -m tracking_lab.calidad_det sim --out docs/tracking/sim_calidad_det.json
    python -m tracking_lab.calidad_det real --sim docs/tracking/sim_calidad_det.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .asociacion import COMPROBAR, ELEGIR, SIM, T6, cargar_sim
from .trackers.kalman import iou_matrix

RASGOS = ("conf", "log_h", "aspecto", "y_pie", "x_c", "h_rel", "iou_max", "n_solapes", "cubierta", "cubre",
          "rango_conf", "iou_prev", "iou_next", "h_rel_vecinos")


def _cubre(a, b):
    """Fracción de cada caja de `b` dentro de cada caja de `a` (a × b)."""
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    return inter / np.maximum(((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))[None, :], 1)


def rasgos(d, W=1280, H=720):
    """Rasgos por detección (sin GT). `d`: [frame, x1, y1, x2, y2, conf, ...]."""
    n = len(d)
    B = d[:, 1:5]
    h = np.maximum(B[:, 3] - B[:, 1], 1)
    w = np.maximum(B[:, 2] - B[:, 0], 1)
    y = B[:, 3] / H
    # alto esperado según la fila del pie: ajuste robusto log h ~ y (cámara fija o casi) con las cajas seguras
    seg = d[:, 5] >= np.quantile(d[:, 5], 0.5)
    A = np.c_[np.ones(seg.sum()), y[seg], y[seg] ** 2]
    coef = np.linalg.lstsq(A, np.log(h[seg]), rcond=None)[0]
    for _ in range(3):                                # quitar lo que se aleja mucho y reajustar
        r = np.log(h[seg]) - A @ coef
        ok = np.abs(r) < 2.5 * np.median(np.abs(r)) + 1e-6
        coef = np.linalg.lstsq(A[ok], np.log(h[seg])[ok], rcond=None)[0]
    h_esp = np.exp(np.c_[np.ones(n), y, y ** 2] @ coef)
    F = np.zeros((n, len(RASGOS)), np.float32)
    F[:, 0] = d[:, 5]
    F[:, 1] = np.log(h)
    F[:, 2] = w / h
    F[:, 3] = y
    F[:, 4] = (B[:, 0] + B[:, 2]) / 2 / W
    F[:, 5] = np.log(h / h_esp)
    fr = d[:, 0].astype(int)
    por_f = {f: np.nonzero(fr == f)[0] for f in np.unique(fr)}
    for f, k in por_f.items():
        Bk = B[k]
        io = iou_matrix(Bk, Bk)
        np.fill_diagonal(io, 0)
        cv = _cubre(Bk, Bk)                            # cv[a, b]: parte de b dentro de a
        np.fill_diagonal(cv, 0)
        F[k, 6] = io.max(1) if len(k) > 1 else 0
        F[k, 7] = (io > 0.1).sum(1)
        F[k, 8] = cv.max(0) if len(k) > 1 else 0       # cuánto de esta caja está dentro de otra
        F[k, 9] = cv.max(1) if len(k) > 1 else 0       # cuánto de otra caja está dentro de esta
        conf = d[k, 5]
        F[k, 10] = [(conf[(io[a] > 0.3)] > conf[a]).sum() for a in range(len(k))]
        # alto relativo a los vecinos de la misma fila (otra estimación de escala)
        for a in range(len(k)):
            v = np.abs(Bk[:, 3] - Bk[a, 3]) < 0.05 * H
            v[a] = False
            F[k[a], 13] = np.log(h[k[a]] / np.median(h[k[v]])) if v.any() else 0
        for col, g in ((11, f - 1), (12, f + 1)):
            j = por_f.get(g)
            if j is not None and len(j):
                F[k, col] = iou_matrix(Bk, B[j]).max(1)
    return F


def etiquetas(n, d):
    """1 si la detección tiene IoU ≥ 0,5 con la caja visible de alguna persona del render (húngaro por frame)."""
    from scipy.optimize import linear_sum_assignment

    from rucksim.boxsim.render import BoxGT
    gt = BoxGT.load(SIM / n / "boxes.npz")
    y = np.zeros(len(d), int)
    for f in range(gt.visible.shape[0]):
        k = np.nonzero(d[:, 0] == f)[0]
        p = np.nonzero((gt.vis[f] > 0.1) & (gt.area[f] >= 40))[0]
        if not len(k) or not len(p):
            continue
        io = iou_matrix(d[k, 1:5], gt.visible[f, p])
        r, c = linear_sum_assignment(-io)
        y[k[r[io[r, c] >= 0.5]]] = 1
    return y


def correr(c, d, Ec, Hh, Hs, keep):
    from .eval_mejoras import best_pipeline_v3
    from .eval_real import track_quality
    from .eval_real_reidtrack import eer_threshold, self_pairs
    dk, Ek, Hk = d[keep], Ec[keep], Hh[keep]
    thr, _ = eer_threshold(*self_pairs(dk, Ek))
    out = np.asarray(best_pipeline_v3(c, dk, Ek, Hk, thr, Hs), float)[:, :6]
    r = track_quality(c, out)
    return {k: float(r[k]) for k in ("HOTA", "DetA", "AssA", "IDF1", "cambios_id_por_jugador")}


UMBRALES = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)


def cmd_sim(a):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    datos = {}
    for n in ELEGIR + COMPROBAR:
        c, d, Ec, Hh, thr, Hs = cargar_sim(SIM / n, a.emb)
        datos[n] = (c, d, Ec, Hh, Hs, rasgos(d), etiquetas(n, d))
        print("cargado", n, f"buenas {datos[n][6].mean():.3f}", flush=True)
    X = np.concatenate([datos[n][5] for n in ELEGIR])
    y = np.concatenate([datos[n][6] for n in ELEGIR])
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                         l2_regularization=1.0, random_state=0).fit(X, y)
    res = {"rasgos": list(RASGOS), "auc": {}, "rejilla": {}, "clips": {}}
    prob = {n: clf.predict_proba(datos[n][5])[:, 1] for n in datos}
    for n in datos:
        res["auc"][n] = float(roc_auc_score(datos[n][6], prob[n]))
    print("AUC", {n: round(v, 3) for n, v in res["auc"].items()}, flush=True)
    # umbral con el sistema v3 en ELEGIR (detecciones con p < u fuera; u = 0: sin filtro)
    for u in UMBRALES:
        q = [correr(*[datos[n][i] for i in (0, 1, 2, 3, 4)], prob[n] >= u) for n in ELEGIR]
        res["rejilla"][str(u)] = {k: float(np.mean([x[k] for x in q])) for k in q[0]}
        print("ELEGIR u", u, {k: round(v, 3) for k, v in res["rejilla"][str(u)].items()}, flush=True)
    base = res["rejilla"]["0.0"]
    best = max(UMBRALES, key=lambda u: res["rejilla"][str(u)]["HOTA"] + res["rejilla"][str(u)]["IDF1"])
    res["umbral"] = best
    for n in COMPROBAR:
        res["clips"][n] = {"v3": correr(*[datos[n][i] for i in (0, 1, 2, 3, 4)], np.ones(len(datos[n][1]), bool)),
                           "filtro": correr(*[datos[n][i] for i in (0, 1, 2, 3, 4)], prob[n] >= best),
                           "quitadas": float((prob[n] < best).mean())}
    for k in ("v3", "filtro"):
        res[f"comprobar_{k}"] = {m: float(np.mean([res["clips"][n][k][m] for n in COMPROBAR]))
                                 for m in base}
        print("COMPROBAR", k, {m: round(v, 3) for m, v in res[f"comprobar_{k}"].items()}, flush=True)
    import pickle
    Path(a.modelo).parent.mkdir(parents=True, exist_ok=True)
    Path(a.modelo).write_bytes(pickle.dumps(clf))
    Path(a.out).write_text(json.dumps(res, indent=1))


def cmd_real(a):
    """Medida ÚNICA en el clip real con el modelo y el umbral elegidos en la simulación."""
    import pickle

    from .eval_real import image_cmc, load_real, track_quality
    from .eval_real30 import to10
    from .eval_real_octubre import band_filter
    from .eval_real_reidtrack import eer_threshold, self_pairs
    from .eval_mejoras import best_pipeline_v3
    from .eval_render import crops_for
    from .hota_por_iou import hota_curves
    from .reid import hist_embed
    from .team_classifier import fit_assign, region_features
    sel = json.loads(Path(a.sim).read_text())
    clf = pickle.loads(Path(a.modelo).read_bytes())
    src = Path("outputs/real/prueba1-corte")
    c10 = load_real(Path("outputs/real/prueba1-80s"))
    fr = sorted((src / "frames30").glob("*.jpg"))
    c30 = {"T": len(fr), "frames": fr, "fps": 30}
    Hs = image_cmc(fr)
    d = band_filter(np.load(src / "dets30_rfdetr.npy")[:, :9],
                    json.loads(Path("outputs/real/prueba1-corte-equipos/lines.json").read_text()))
    d[:, 6], _ = fit_assign(d, region_features(src / "frames30", d))
    Hh = hist_embed(crops_for(src / "frames30", d))
    E = np.load(T6 / "emb" / "real_clean.npy").astype(np.float32)
    Ec = E - E.mean(0)
    Ec /= np.linalg.norm(Ec, axis=1, keepdims=True) + 1e-9
    p = clf.predict_proba(rasgos(d))[:, 1]
    res = {"umbral": sel["umbral"]}
    for nombre, keep in (("v3", np.ones(len(d), bool)), ("filtro", p >= sel["umbral"])):
        dk, Ek, Hk = d[keep], Ec[keep], Hh[keep]
        thr, _ = eer_threshold(*self_pairs(dk, Ek))
        o10 = to10(np.asarray(best_pipeline_v3(c30, dk, Ek, Hk, thr, Hs), float)[:, :6])
        r = track_quality(c10, o10)
        h = hota_curves(c10, o10)
        r = {k: float(r[k]) for k in ("HOTA", "DetA", "AssA", "IDF1", "cambios_id_por_jugador")}
        r["HOTA@0.5"] = float(h["HOTA"][9]) if isinstance(h, dict) else None
        r["quitadas"] = float((~keep).mean())
        res[nombre] = r
        print(nombre, {k: round(v, 3) for k, v in r.items() if v is not None}, flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sim")
    s.add_argument("--emb", default="clean")
    s.add_argument("--modelo", default="outputs/modelos/calidad_det/gbm.pkl")
    s.add_argument("--out", default="docs/tracking/sim_calidad_det.json")
    s = sub.add_parser("real")
    s.add_argument("--sim", default="docs/tracking/sim_calidad_det.json")
    s.add_argument("--modelo", default="outputs/modelos/calidad_det/gbm.pkl")
    s.add_argument("--out", default="docs/tracking/real_prueba1_calidad_det.json")
    a = ap.parse_args()
    cmd_sim(a) if a.cmd == "sim" else cmd_real(a)


if __name__ == "__main__":
    main()
