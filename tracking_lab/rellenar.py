"""Rellenar huecos cortos dentro de una pista: si un jugador desaparece unos frames y la misma pista lo recupera,
se interpolan sus cajas en coordenadas estabilizadas (sin el movimiento de la cámara).

Hueco máximo fijado a priori (1 s): un jugador tapado en un montón suele reaparecer antes; más allá, la interpolación
lineal ya no sigue su movimiento.
"""
from __future__ import annotations

import numpy as np

from .stitch_img import cumulative


def _warp(H, pts):
    q = np.c_[pts, np.ones(len(pts))] @ H.T
    return q[:, :2] / q[:, 2:3]


def fill_gaps(out, Hs, fps, max_gap_s=1.0, G=None):
    """`out`: filas [frame, id, x1, y1, x2, y2, ...]. Devuelve `out` con las filas interpoladas añadidas."""
    if not len(out):
        return out
    G = G if G is not None else cumulative(Hs)
    Ginv = [np.linalg.inv(g) for g in G]
    max_gap = int(round(max_gap_s * fps))
    new = []
    for t in np.unique(out[:, 1]):
        m = out[out[:, 1] == t]
        m = m[np.argsort(m[:, 0])]
        fr = m[:, 0].astype(int)
        for k in np.nonzero((np.diff(fr) > 1) & (np.diff(fr) <= max_gap))[0]:
            f0, f1 = fr[k], fr[k + 1]
            a = _warp(G[f0], m[k, 2:6].reshape(2, 2)).ravel()
            b = _warp(G[f1], m[k + 1, 2:6].reshape(2, 2)).ravel()
            for f in range(f0 + 1, f1):
                w = (f - f0) / (f1 - f0)
                box = _warp(Ginv[f], ((1 - w) * a + w * b).reshape(2, 2)).ravel()
                row = m[k].copy()
                row[0], row[2:6] = f, box
                new.append(row)
    if not new:
        return out
    o = np.concatenate([out, np.array(new)])
    return o[np.lexsort((o[:, 1], o[:, 0]))]
