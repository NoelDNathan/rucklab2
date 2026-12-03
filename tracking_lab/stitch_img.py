"""Unión de trozos de pista en el plano de la imagen estabilizado (sin calibrar la cámara).

Cada caja se lleva a las coordenadas del frame 0 con las homografías entre frames (CMC por flujo óptico),
así una persona quieta queda quieta aunque la cámara gire o haga zoom. Después, el final de cada pista se
empareja (húngaro, uno a uno) con el comienzo de otra posterior si:

- el hueco es de 0 a `max_gap_s` segundos;
- la posición prevista (final + velocidad × hueco) está a menos de (1 + `vmax_h` × hueco) alturas de caja
  del comienzo: un jugador corre como mucho unas 3 alturas por segundo (≈ 6 m/s);
- el equipo no es contradictorio (si los dos tienen equipo decidido);
- la apariencia (histograma de color, centrado) se parece al menos `min_sim`.

Todos los umbrales se fijan a priori y se comprueban en la simulación; el etiquetado real solo mide.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from .trackers.kalman import iou_matrix


def cumulative(Hs):
    """G[f]: homografía imagen(f) → imagen(0)."""
    G = [np.eye(3)]
    for f in range(1, len(Hs)):
        H = Hs[f] if Hs[f] is not None else np.eye(3)
        G.append(G[-1] @ np.linalg.inv(H))
    return G


def _to_ref(G, f, pts):
    p = np.c_[pts, np.ones(len(pts))] @ G[f].T
    return p[:, :2] / p[:, 2:3]


def row_features(out, dets, E):
    """Equipo y apariencia de la detección que corresponde a cada fila de `out` (IoU ≥ 0,6)."""
    team = np.full(len(out), -1)
    F = np.zeros((len(out), E.shape[1]), np.float32)
    has = np.zeros(len(out), bool)
    by_f: dict = {}
    for n, f in enumerate(dets[:, 0].astype(int)):
        by_f.setdefault(f, []).append(n)
    for f in np.unique(out[:, 0]).astype(int):
        io = np.nonzero(out[:, 0] == f)[0]
        idd = np.asarray(by_f.get(f, []))
        if not len(idd):
            continue
        iou = iou_matrix(out[io, 2:6], dets[idd, 1:5])
        j = iou.argmax(1)
        ok = iou[np.arange(len(io)), j] >= 0.6
        team[io[ok]] = dets[idd[j[ok]], 6]
        F[io[ok]] = E[idd[j[ok]]]
        has[io[ok]] = True
    return team, F, has


def stitch(out, dets, E, Hs, fps, max_gap_s=3.0, vmax_h=3.0, min_sim=0.3, n_vel=None):
    """Devuelve `out` con las pistas unidas (nuevas identidades = la de la pista inicial de cada cadena)."""
    if not len(out):
        return out
    G = cumulative(Hs)
    team, F, has = row_features(out, dets, E)
    n_vel = n_vel or max(3, int(0.5 * fps))
    ids = np.unique(out[:, 1]).astype(int)
    info = {}
    for t in ids:
        m = np.nonzero(out[:, 1] == t)[0]
        m = m[np.argsort(out[m, 0])]
        fr = out[m, 0].astype(int)
        foot = np.c_[(out[m, 2] + out[m, 4]) / 2, out[m, 5]]
        ref = np.array([_to_ref(G, f, p[None])[0] for f, p in zip(fr, foot)])
        h = out[m, 5] - out[m, 3]
        tv = team[m][team[m] >= 0]
        tm = int(np.bincount(tv).argmax()) if len(tv) >= 3 and np.bincount(tv).max() / len(tv) >= 0.7 else -1
        app = F[m][has[m]]
        app = app.mean(0) if len(app) else None
        k = min(n_vel, len(m))
        v_end = (ref[-1] - ref[-k]) / max(fr[-1] - fr[-k], 1) if k > 1 else np.zeros(2)
        v_start = (ref[k - 1] - ref[0]) / max(fr[k - 1] - fr[0], 1) if k > 1 else np.zeros(2)
        info[t] = dict(f0=fr[0], f1=fr[-1], p0=ref[0], p1=ref[-1], v0=v_start, v1=v_end,
                       h0=float(np.median(h[:k])), h1=float(np.median(h[-k:])), team=tm, app=app)
    # apariencia centrada (media de todas las pistas)
    apps = [i["app"] for i in info.values() if i["app"] is not None]
    mu = np.mean(apps, 0) if apps else 0
    for i in info.values():
        if i["app"] is not None:
            a = i["app"] - mu
            i["app"] = a / (np.linalg.norm(a) + 1e-9)
    ends, starts = list(ids), list(ids)
    BIG = 1e6
    C = np.full((len(ends), len(starts)), BIG)
    for x, a in enumerate(ends):
        A = info[a]
        for y, b in enumerate(starts):
            B = info[b]
            gap = B["f0"] - A["f1"]
            if a == b or gap <= 0 or gap > max_gap_s * fps:
                continue
            if A["team"] >= 0 and B["team"] >= 0 and A["team"] != B["team"]:
                continue
            g = gap / fps
            pred = A["p1"] + A["v1"] * gap
            h = (A["h1"] + B["h0"]) / 2
            d = np.linalg.norm(pred - B["p0"]) / max(h, 1)
            lim = 1.0 + vmax_h * g
            if d > lim:
                continue
            sim = float(A["app"] @ B["app"]) if A["app"] is not None and B["app"] is not None else 0.0
            if sim < min_sim:
                continue
            C[x, y] = d / lim + (1 - sim) + 0.2 * g
    r, c = linear_sum_assignment(C)
    nxt = {ends[i]: starts[j] for i, j in zip(r, c) if C[i, j] < BIG}
    # cadenas
    prev = {v: k for k, v in nxt.items()}
    newid = {}
    for t in ids:
        if t in prev:
            continue
        cur = t
        while cur is not None:
            newid[cur] = t
            cur = nxt.get(cur)
    o = out.copy()
    o[:, 1] = [newid.get(int(t), int(t)) for t in out[:, 1]]
    return o
