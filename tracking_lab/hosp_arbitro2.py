"""Árbitro de Hospitalet frame a frame (plan `docs/plan_arbitro_tramos.md`, parte 1). Sin GT, solo CPU.

Entradas (tanda 8): `ligeros/<trozo>.npz` (todas las cajas del maestro con conf ≥ 0,1 y los votos de T5),
`pistas/<vídeo>.npz` (pistas del tracker), `dorsal_vlm/<vídeo>.npy` (lecturas del dorsal) y el color del torso de
cada caja (`scripts/gpu/hosp_color_cajas.py`, `outputs/arbitro/color/trozos`).

1. **Color del árbitro, sin etiquetas** (por vídeo): regresión logística sobre los rasgos de color. Positivos: cajas
   que T5 llama árbitro **y** con verde en el torso. Negativos: cajas de pistas con dorsal leído (seguro que son
   jugadores) y cajas al azar sin nada de verde.
2. **Pruebas por caja**: logit del color + media del color de su pista (acumular el patrón por toda la pista) + voto
   de T5. Una caja de una pista con **dorsal leído** no puede ser el árbitro.
3. **Un solo árbitro por frame, con continuidad** (la regla del usuario: árbitro detectado y con su color; si no, un
   jugador con su color y sin dorsal; y cerca de la última posición conocida): camino de Viterbi sobre «qué caja es
   el árbitro, o ninguna», hacia delante y hacia atrás a la vez. Saltar lejos entre frames cuesta (en alturas de caja,
   con el movimiento de la cámara corregido por la homografía de cada frame); aparecer y desaparecer, también. Entran
   también las cajas que el tracker no usó (conf baja, paso 1.4 del plan).

Salida: `<out>/<vídeo>.npz` con `frame`, `caja` (x1, y1, x2, y2; NaN sin árbitro), `pista` (del tracker, −1 si
ninguna), `logit`, y `resumen.json`.

    python -m tracking_lab.hosp_arbitro2 --out outputs/arbitro/v2
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from .hosp_cvat import dorsal_pista


def iou(a, b):
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    ar = lambda c: (c[:, 2] - c[:, 0]) * (c[:, 3] - c[:, 1])
    return inter / (ar(a)[:, None] + ar(b)[None] - inter + 1e-9)


def cargar(video, t8: Path, color: Path, dorsales: Path):
    """Todas las cajas del vídeo (sin repetir las del solape entre trozos) con color, T5, pista y H por frame."""
    z = np.load(t8 / "pistas" / f"{video}.npz")
    C = z["cajas"]
    trozos = {v: int(k) for k, v in json.loads(str(z["trozos"])).items()}
    # pista del tracker de cada (trozo, fila)
    pista_de = {(int(t), int(f)): int(g) for t, f, g in zip(C[:, 9], C[:, 8], C[:, 1])}
    D = np.load(dorsales / f"{video}.npy")
    num = dorsal_pista(D, pl=0.98, conf=0.98)
    filas, Hs = [], {}
    for nombre in sorted(trozos, key=lambda n: int(n.rsplit("__", 1)[1])):
        lz = np.load(t8 / "ligeros" / f"{nombre}.npz", allow_pickle=True)
        meta = json.loads(str(lz["meta"]))
        det = lz["det"]
        cz = color / "trozos" / f"{nombre}.npz"
        if not cz.exists():
            continue
        R = np.load(cz)["rasgos"].astype(np.float32)
        ok = det[:, 0] < meta["f1"]
        for k, H in zip(lz["idx"], lz["H"]):
            Hs.setdefault(int(k), H)
        t5 = lz["t5"]
        ref = np.zeros(len(det), bool)
        t5r = t5[t5[:, 6] == 1]
        for fr in np.unique(t5r[:, 0]):
            m = np.flatnonzero(det[:, 0] == fr)
            if len(m):
                M = iou(det[m, 1:5], t5r[t5r[:, 0] == fr, 1:5])
                ref[m[M.max(1) >= 0.5]] = True
        zi = trozos[nombre]
        pista = np.array([pista_de.get((zi, j), -1) for j in range(len(det))])
        for j in np.flatnonzero(ok):
            filas.append((det[j, 0], *det[j, 1:6], ref[j], pista[j], *R[j]))
    X = np.array(filas, np.float32)
    return {"frame": X[:, 0].astype(int), "caja": X[:, 1:5], "conf": X[:, 5], "t5": X[:, 6] > 0,
            "pista": X[:, 7].astype(int), "rasgos": X[:, 8:], "numerada": set(num), "H": Hs}


def manchas(video, t8: Path, color: Path):
    """Manchas verdes con forma de torso (`scripts/gpu/hosp_manchas_verdes.py`) de todos los trozos del vídeo, sin
    repetir las del solape: [frame, x1, y1, x2, y2, alto_ref, area_frac, blanco_frac, w, h]."""
    z = np.load(t8 / "pistas" / f"{video}.npz")
    out = []
    for nombre in json.loads(str(z["trozos"])).values():
        p = color / "manchas" / f"{nombre}.npz"
        if not p.exists():
            continue
        f1 = json.loads(str(np.load(t8 / "ligeros" / f"{nombre}.npz", allow_pickle=True)["meta"]))["f1"]
        m = np.load(p)["m"]
        out.append(m[m[:, 0] < f1])
    return np.concatenate(out) if out else np.zeros((0, 11), np.float32)


def caja_mancha(M):
    """Caja de persona a partir de la mancha del torso (más ajustada que la de `hosp_manchas_verdes`, que salía
    grande: revisión del usuario). Torso ≈ 45 % del ancho y 1/3 del alto de la persona; empieza al 18 % del alto."""
    H, w, hh = M[:, 5], M[:, 8], M[:, 9]
    y_top = M[:, 2] + 0.15 * H                     # arriba de la mancha
    cx = np.where(M[:, 1] > 0, (M[:, 1] + M[:, 3]) / 2, M[:, 3] - 0.2 * H)
    # la altura sale sobre todo de la de los jugadores cercanos (f17850: con la mancha sola quedaba sin piernas)
    alto = np.clip(hh / 0.33, 0.85 * H, 1.1 * H)
    ancho = np.clip(w / 0.45, 0.2 * alto, 0.45 * alto)
    y1 = y_top - 0.18 * alto
    return np.c_[cx - ancho / 2, y1, cx + ancho / 2, y1 + alto].astype(np.float32)


def rellenar(caja, fr, Hs, hueco_max):
    """Huecos cortos sin árbitro entre dos apariciones cercanas (tapado, montón): interpolar la caja. Los extremos se
    comparan llevando el primero con la homografía de la cámara de cada frame."""
    ok = ~np.isnan(caja[:, 0])
    interp = np.zeros(len(fr), bool)
    idx = np.flatnonzero(ok)
    for a, b in itertools.pairwise(idx):
        if 1 < b - a <= hueco_max:
            # puntos de pie llevados con la cámara: hacia delante desde a y hacia atrás desde b
            def pie(c):
                return np.array([(c[0] + c[2]) / 2, c[3], 1.0])
            fa = [pie(caja[a])]
            for t in range(fr[a] + 1, fr[b] + 1):
                H = Hs.get(int(t))
                q = fa[-1] if H is None else np.asarray(H, float) @ fa[-1]
                fa.append(q / q[2])
            fb = [pie(caja[b])]
            for t in range(fr[b], fr[a], -1):
                H = Hs.get(int(t))
                q = fb[-1] if H is None else np.linalg.solve(np.asarray(H, float), fb[-1])
                fb.append(q / q[2])
            fb = fb[::-1]
            alto_a, alto_b = caja[a, 3] - caja[a, 1], caja[b, 3] - caja[b, 1]
            ancho_a, ancho_b = caja[a, 2] - caja[a, 0], caja[b, 2] - caja[b, 0]
            if np.hypot(*(fa[-1][:2] - fb[-1][:2])) > 1.5 * alto_b:
                continue
            for k in range(a + 1, b):
                j = fr[k] - fr[a]
                w = j / (fr[b] - fr[a])
                p = (1 - w) * fa[j][:2] + w * fb[j][:2]
                al, an = (1 - w) * alto_a + w * alto_b, (1 - w) * ancho_a + w * ancho_b
                caja[k] = [p[0] - an / 2, p[1] - al, p[0] + an / 2, p[1]]
                interp[k] = True
    return caja, interp


def seguir(caja, fr, Hs, cand_f, cand_c, max_frames):
    """Seguir al árbitro en el tiempo (petición del usuario): desde su última caja, llevar el punto de los pies con la
    cámara y aceptar en cada frame sin árbitro el candidato más cercano a lo previsto (manchas verdes sueltas o cajas
    del detector con color dudoso), con tamaño parecido. Hacia delante y hacia atrás, como mucho `max_frames` desde
    una caja elegida por Viterbi (no se encadena sin fin)."""
    from collections import defaultdict
    por = defaultdict(list)
    for f, c in zip(cand_f, cand_c):
        por[int(f)].append(c)
    seg = np.zeros(len(fr), bool)
    orig = ~np.isnan(caja[:, 0])
    for sentido in (1, -1):
        orden = range(len(fr)) if sentido == 1 else range(len(fr) - 1, -1, -1)
        ult, edad, prev_f = None, 0, None
        for k in orden:
            f = int(fr[k])
            if ult is not None and prev_f is not None:
                for t in (range(prev_f + 1, f + 1) if sentido == 1 else range(prev_f, f, -1)):
                    H = Hs.get(int(t))
                    if H is not None:
                        q = np.asarray(H, float) @ ult[0] if sentido == 1 else np.linalg.solve(np.asarray(H, float), ult[0])
                        q = q / q[2]
                        # homografías rotas (1era parte f723: 200 px en un frame): no fiarse de un salto imposible
                        if np.hypot(*(q[:2] - ult[0][:2])) < 0.5 * ult[1]:
                            ult = (q, ult[1], ult[2])
                edad += abs(f - prev_f)
            prev_f = f
            if orig[k]:
                c = caja[k]
                ult, edad = (np.array([(c[0] + c[2]) / 2, c[3], 1.0]), c[3] - c[1], c[2] - c[0]), 0
                continue
            if ult is None or edad > max_frames or not np.isnan(caja[k, 0]) and not seg[k]:
                continue
            C = np.array(por.get(f, []))
            if not len(C):
                continue
            pie = np.c_[(C[:, 0] + C[:, 2]) / 2, C[:, 3]]
            al = C[:, 3] - C[:, 1]
            d = np.hypot(*(pie - ult[0][:2]).T)
            ok = (d < 0.4 * ult[1]) & (al > 0.6 * ult[1]) & (al < 1.6 * ult[1])
            if not ok.any():
                continue
            j = np.flatnonzero(ok)[np.argmin(d[ok])]
            if seg[k] and np.isnan(caja[k, 0]) is False:
                pass
            caja[k] = C[j]
            seg[k] = True
            ult = (np.array([pie[j, 0], pie[j, 1], 1.0]), al[j], C[j, 2] - C[j, 0])
    return caja, seg


def modelo_color(V, rng):
    from sklearn.linear_model import LogisticRegression
    R = np.nan_to_num(V["rasgos"])
    verde = R[:, 0]
    pos = np.flatnonzero(V["t5"] & (verde >= 0.1))
    con_num = np.isin(V["pista"], list(V["numerada"]))
    neg1 = np.flatnonzero(con_num)
    neg2 = np.flatnonzero(~con_num & (verde < 0.02))
    neg = np.r_[rng.choice(neg1, min(len(neg1), 20 * len(pos) + 1000), replace=False),
                rng.choice(neg2, min(len(neg2), 20 * len(pos) + 1000), replace=False)]
    X = np.r_[R[pos], R[neg]]
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    m = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit(X, y)
    return m, len(pos), len(neg)


def viterbi(V, logit, k_max=6, c_on=4.0, c_off=4.0, w_dist=1.0, salto_max=1.5, umbral=0.0):
    """Camino de mínimo coste: estado = una caja candidata del frame o «ninguna» (índice −1).
    Coste de emitir una caja = −logit; «ninguna» = 0. Pasar de una caja a otra = w_dist·(d/alto)², con d entre el
    centro anterior llevado por la homografía de la cámara y el centro nuevo; más de `salto_max` alturas: prohibido
    (tiene que pasar por «ninguna»)."""
    fr = V["frame"]
    T0, T1 = fr.min(), fr.max()
    orden = np.argsort(fr, kind="stable")
    cortes = np.searchsorted(fr[orden], np.arange(T0, T1 + 2))
    cen = np.c_[(V["caja"][:, 0] + V["caja"][:, 2]) / 2, (V["caja"][:, 1] + V["caja"][:, 3]) / 2]
    alto = V["caja"][:, 3] - V["caja"][:, 1]
    prev_c = np.array([-1])
    prev_cost = np.array([0.0])
    back = []
    for t in range(T0, T1 + 1):
        filas = orden[cortes[t - T0]:cortes[t - T0 + 1]]
        filas = filas[logit[filas] > umbral]
        if len(filas) > k_max:
            filas = filas[np.argsort(-logit[filas])[:k_max]]
        cand = np.r_[-1, filas]
        em = np.r_[0.0, -logit[filas]]
        # transiciones
        tr = np.full((len(prev_c), len(cand)), np.inf)
        tr[:, 0] = np.where(prev_c >= 0, c_off, 0.0)
        tr[0, 1:] = c_on
        if len(prev_c) > 1 and len(filas):
            H = V["H"].get(t)
            p = cen[prev_c[1:]]
            if H is not None:
                ph = np.c_[p, np.ones(len(p))] @ np.asarray(H, float).T
                p = ph[:, :2] / ph[:, 2:3]
            d = np.hypot(p[:, None, 0] - cen[filas][None, :, 0], p[:, None, 1] - cen[filas][None, :, 1])
            h = np.maximum(alto[filas][None, :], 20)
            r = d / h
            tr[1:, 1:] = np.where(r <= salto_max, w_dist * r ** 2, np.inf)
        tot = prev_cost[:, None] + tr
        arg = tot.argmin(0)
        prev_cost = tot[arg, np.arange(len(cand))] + em
        back.append((cand, arg))
        prev_c = cand
    # vuelta atrás
    k = int(prev_cost.argmin())
    sel = np.full(T1 - T0 + 1, -1)
    for t in range(T1 - T0, -1, -1):
        cand, arg = back[t]
        sel[t] = cand[k]
        k = arg[k]
    return np.arange(T0, T1 + 1), sel


def sin_teletransporte(sel, fr, V, logit, vel_max=0.15, hueco=30):
    """El árbitro no puede saltar lejos en pocos frames (revisión del usuario, 1era parte f750: tras perderlo un frame,
    Viterbi reentraba en un jugador a 8 alturas). Entre dos tramos elegidos separados por <= `hueco` frames, si la
    distancia (llevada con la cámara) supera `vel_max` alturas por frame (+1 altura), se quita el tramo de menor
    suma de logit; se repite hasta que no quede ninguno incompatible."""
    sel = sel.copy()
    cen = lambda c: np.array([(c[0] + c[2]) / 2, c[3], 1.0])
    while True:
        con = sel >= 0
        idx = np.flatnonzero(con)
        if len(idx) < 2:
            return sel
        cortes = np.flatnonzero(np.diff(idx) > 1)
        ini = np.r_[idx[0], idx[cortes + 1]]
        fin = np.r_[idx[cortes], idx[-1]]
        peor = None
        for i in range(len(ini) - 1):
            a, b = fin[i], ini[i + 1]
            if b - a > hueco:
                continue
            ca, cb = V["caja"][sel[a]], V["caja"][sel[b]]
            q = cen(ca)
            for t in range(int(fr[a]) + 1, int(fr[b]) + 1):
                H = V["H"].get(t)
                if H is not None:
                    q = np.asarray(H, float) @ q
                    q = q / q[2]
            al = max(cb[3] - cb[1], ca[3] - ca[1], 10)
            if np.hypot(q[0] - (cb[0] + cb[2]) / 2, q[1] - cb[3]) > al * (1 + vel_max * (b - a)):
                sa = logit[sel[ini[i]:fin[i] + 1]].sum()
                sb = logit[sel[ini[i + 1]:fin[i + 1] + 1]].sum()
                peor = (ini[i], fin[i]) if sa < sb else (ini[i + 1], fin[i + 1])
                break
        if peor is None:
            return sel
        sel[peor[0]:peor[1] + 1] = -1


def coherente(caja, fr, Hs, peso, vel_max=0.15, hueco=30):
    """Lo mismo que `sin_teletransporte`, pero sobre las cajas finales (tras seguir): dos tramos cercanos en el tiempo
    y lejos en la imagen no pueden ser los dos el árbitro; se quita el de menos evidencia (suma de `peso`). Un tramo se
    corta también donde la caja salta entre dos frames seguidos (1era parte f723)."""
    caja = caja.copy()

    def salta(a, b):
        ca, cb = caja[a], caja[b]
        q = np.array([(ca[0] + ca[2]) / 2, ca[3], 1.0])
        for t in range(int(fr[a]) + 1, int(fr[b]) + 1):
            H = Hs.get(t)
            if H is not None:
                q2 = np.asarray(H, float) @ q
                q2 = q2 / q2[2]
                if np.hypot(*(q2[:2] - q[:2])) < 0.5 * (ca[3] - ca[1]):
                    q = q2
        al = max(cb[3] - cb[1], ca[3] - ca[1], 10)
        return np.hypot(q[0] - (cb[0] + cb[2]) / 2, q[1] - cb[3]) > al * (1 + vel_max * (b - a))

    while True:
        idx = np.flatnonzero(~np.isnan(caja[:, 0]))
        if len(idx) < 2:
            return caja
        rot = np.array([idx[k + 1] - idx[k] > 1 or salta(idx[k], idx[k + 1]) for k in range(len(idx) - 1)])
        cortes = np.flatnonzero(rot)
        ini, fin = np.r_[idx[0], idx[cortes + 1]], np.r_[idx[cortes], idx[-1]]
        # todos los conflictos de una pasada (quitando el más débil de cada par, sin tocar un tramo dos veces)
        quitado = np.zeros(len(ini), bool)
        hubo = False
        for i in range(len(ini) - 1):
            if quitado[i] or quitado[i + 1]:
                continue
            a, b = fin[i], ini[i + 1]
            if b - a <= hueco and salta(a, b):
                sa, sb = peso[ini[i]:fin[i] + 1].sum(), peso[ini[i + 1]:fin[i + 1] + 1].sum()
                k = i if sa < sb else i + 1
                caja[ini[k]:fin[k] + 1] = np.nan
                quitado[k] = hubo = True
        if not hubo:
            return caja


def estrechar(caja, fr, M, ancho_max=0.5, ancho_nuevo=0.4):
    """Cajas del detector que meten a medio jugador vecino (revisión del usuario: 16, f150, f17850): solo si la caja es
    más ancha que `ancho_max`·alto y hay una mancha verde dentro, se estrecha a `ancho_nuevo`·alto centrada en la
    mancha. La altura no se toca (el usuario temía cajas pequeñas o deformadas si se ajustaba todo al verde)."""
    caja = caja.copy()
    if not len(M):
        return caja, np.zeros(len(fr), bool)
    mcx = (M[:, 1] + M[:, 3]) / 2
    mcy = M[:, 2] + 0.15 * M[:, 5] + M[:, 9] / 2
    orden = np.argsort(M[:, 0], kind="stable")
    Mf = M[orden, 0].astype(int)
    tocado = np.zeros(len(fr), bool)
    for k in np.flatnonzero(~np.isnan(caja[:, 0])):
        x1, y1, x2, y2 = caja[k]
        al, an = y2 - y1, x2 - x1
        if an <= ancho_max * al:
            continue
        lo, hi = np.searchsorted(Mf, fr[k]), np.searchsorted(Mf, fr[k], "right")
        j = orden[lo:hi]
        j = j[(mcx[j] >= x1) & (mcx[j] <= x2) & (mcy[j] >= y1) & (mcy[j] <= y2)]
        if not len(j):
            continue
        cx = float(np.clip(mcx[j[np.argmax(M[j, 8] * M[j, 9])]], x1 + ancho_nuevo * al / 2, x2 - ancho_nuevo * al / 2))
        caja[k, 0], caja[k, 2] = cx - ancho_nuevo * al / 2, cx + ancho_nuevo * al / 2
        tocado[k] = True
    return caja, tocado


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t8", default="outputs/tanda8")
    ap.add_argument("--color", default="outputs/arbitro/color")
    ap.add_argument("--dorsales", default="outputs/tanda8/dorsal_vlm")
    ap.add_argument("--out", default="outputs/arbitro/v2")
    ap.add_argument("--videos", nargs="*")
    ap.add_argument("--w-pista", type=float, default=0.5)
    ap.add_argument("--w-t5", type=float, default=2.0)
    ap.add_argument("--c-on", type=float, default=4.0)
    ap.add_argument("--veto-lc", type=float, default=1.0, help="el veto por dorsal no se aplica si el color es >= esto")
    ap.add_argument("--seguir", type=int, default=60, help="frames que se sigue al árbitro desde su última caja")
    ap.add_argument("--seguir-logit", type=float, default=0.0, help="cajas del detector que valen al seguir")
    ap.add_argument("--hueco-max", type=int, default=45, help="frames sin árbitro que se rellenan interpolando")
    ap.add_argument("--w-mancha", type=float, default=1.0,
                    help="logit base de una mancha verde sin caja (hosp_manchas_verdes.py); sin manchas: no pasar")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    res = {}
    modelos = {}
    videos = a.videos or sorted(p.stem for p in (Path(a.t8) / "pistas").glob("*.npz"))
    for v in videos:
        V = cargar(v, Path(a.t8), Path(a.color), Path(a.dorsales))
        cam = "B" if v.startswith("VID") or "Parte B" in v else "A"
        npos_v = int((V["t5"] & (np.nan_to_num(V["rasgos"])[:, 0] >= 0.1)).sum())
        if npos_v < 30 and cam in modelos:  # clip corto sin ejemplos: modelo del clip anterior de la cámara
            m, npos, nneg = modelos[cam]
        else:
            m, npos, nneg = modelo_color(V, rng)
            modelos[cam] = (m, npos, nneg)
        lc = m.decision_function(np.nan_to_num(V["rasgos"]))
        # media del color por pista (las cajas sin pista solo cuentan por sí mismas)
        g = V["pista"]
        lp = np.zeros(len(lc))
        ok = g >= 0
        if ok.any():
            s = np.bincount(g[ok], weights=np.clip(lc[ok], -6, 6))
            n = np.bincount(g[ok])
            lp[ok] = (s / np.maximum(n, 1))[g[ok]]
        logit = lc + a.w_pista * lp + a.w_t5 * V["t5"]
        # la media de la pista solo suma si la caja misma tiene algo del color (una pista que pasa del árbitro a un
        # jugador pegado no debe arrastrar al jugador: revisión del usuario, 1era parte f17850)
        logit = np.where(lc < 0, np.minimum(logit, lc), logit)
        # con dorsal leído no es el árbitro... salvo que la caja misma tenga su color (lecturas de dorsal erróneas o
        # pistas que mezclan al árbitro con un jugador: revisión del usuario, 1era parte f47250)
        logit[np.isin(g, list(V["numerada"])) & (lc < a.veto_lc)] = -10
        nd = len(logit)
        Mfuera = np.zeros((0, 11), np.float32)
        M = manchas(v, Path(a.t8), Path(a.color)) if a.w_mancha is not None else np.zeros((0, 11), np.float32)
        Mraw = M
        if len(M):
            # quitar las manchas que ya cubre una caja del detector con color de árbitro
            keep = np.ones(len(M), bool)
            buenas = logit >= 0
            for f in np.unique(M[:, 0]).astype(int):
                im = np.flatnonzero(M[:, 0] == f)
                idd = np.flatnonzero((V["frame"] == f) & buenas)
                if len(idd):
                    keep[im[iou(M[im, 1:5], V["caja"][idd]).max(1) >= 0.3]] = False
            M = M[keep]
            # la mancha debe caer dentro de alguna caja del detector (cualquier confianza): las manchas sueltas eran
            # árboles y césped (revisión del usuario, fotos 11 y 15 de hojas_v6)
            dentro = np.zeros(len(M), bool)
            cx, cy = (M[:, 1] + M[:, 3]) / 2, M[:, 2] + 0.15 * M[:, 5] + M[:, 9] / 2
            for f in np.unique(M[:, 0]).astype(int):
                im = np.flatnonzero(M[:, 0] == f)
                B = V["caja"][V["frame"] == f]
                if len(B):
                    dentro[im] = ((cx[im, None] >= B[None, :, 0]) & (cx[im, None] <= B[None, :, 2]) &
                                  (cy[im, None] >= B[None, :, 1]) & (cy[im, None] <= B[None, :, 3])).any(1)
            Mfuera = M[~dentro]
            M = M[dentro]
            V = {**V, "frame": np.r_[V["frame"], M[:, 0].astype(int)], "caja": np.r_[V["caja"], caja_mancha(M)],
                 "pista": np.r_[V["pista"], np.full(len(M), -1)], "t5": np.r_[V["t5"], np.zeros(len(M), bool)]}
            # el pantalón oscuro solo se puede medir si la mancha es grande; lejos (< 15 px) no se exige
            pant = np.where(M[:, 9] >= 15, 4.0 * (M[:, 10] - 0.5), -0.5)
            logit = np.r_[logit, a.w_mancha + pant]
        fr, sel = viterbi(V, logit, c_on=a.c_on, c_off=a.c_on)
        sel = sin_teletransporte(sel, fr, V, logit)
        con = sel >= 0
        caja = np.full((len(fr), 4), np.nan, np.float32)
        caja[con] = V["caja"][sel[con]]
        seg = np.zeros(len(fr), bool)
        if a.seguir > 0:
            cf = caja_mancha(Mfuera) if len(Mfuera) else np.zeros((0, 4), np.float32)
            md = (logit > a.seguir_logit) & (np.arange(len(logit)) < nd)
            cand_f = np.r_[V["frame"][:nd][md[:nd]], Mfuera[:, 0].astype(int)]
            cand_c = np.r_[V["caja"][:nd][md[:nd]], cf]
            caja, seg = seguir(caja, fr, V["H"], cand_f, cand_c, a.seguir)
            peso = np.where(con, np.maximum(logit[np.maximum(sel, 0)], 0), np.where(seg, 0.3, 0.0))
            caja = coherente(caja, fr, V["H"], peso)
            seg &= ~np.isnan(caja[:, 0])
            con &= ~np.isnan(caja[:, 0])
        caja, interp = rellenar(caja, fr, V["H"], a.hueco_max)
        caja, estrechada = estrechar(caja, fr, Mraw)
        pista = np.where(con, V["pista"][np.maximum(sel, 0)], -1)
        lg = np.where(con, logit[np.maximum(sel, 0)], np.nan)
        de_mancha = con & (sel >= nd)
        np.savez_compressed(out / f"{v}.npz", frame=fr, caja=caja, pista=pista, logit=lg,
                            t5=np.where(con, V["t5"][np.maximum(sel, 0)], False),
                            sin_pista=con & (pista < 0), mancha=de_mancha, interpolado=interp, estrechada=estrechada,
                            seguido=seg)
        frames_vid = len(np.unique(V["frame"]))
        res[v] = {"frames": frames_vid, "frames_con_arbitro": int(con.sum()),
                  "frac_con_arbitro": round(float(con.sum() / max(frames_vid, 1)), 3),
                  "frac_con_relleno": round(float((con | interp | seg).sum() / max(frames_vid, 1)), 3),
                  "seguidos": int(seg.sum()),
                  "de_cajas_sin_pista": int((con & (pista < 0)).sum()), "con_voto_t5": int(V["t5"][sel[con]].sum()),
                  "positivos_color": npos, "negativos_color": nneg, "pistas_distintas": len(np.unique(pista[con])),
                  "de_manchas": int(de_mancha.sum()), "manchas_candidatas": len(M)}
        print(v, json.dumps(res[v]), flush=True)
    (out / "resumen.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
