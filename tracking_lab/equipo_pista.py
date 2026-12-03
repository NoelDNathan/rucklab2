"""Equipo decidido por pista con recortes limpios.

En los montones el recorte de un jugador mezcla los colores de varios: su equipo por caja es poco fiable. Antes:
(1) la puerta por equipo del tracker podía bloquear el emparejamiento correcto con un equipo mal leído y (2) «sin
pistas sin equipo» tiraba pistas que pasan mucho tiempo en montones (el clasificador dice «no sé»). Con detecciones
perfectas eso bajaba HOTA de 0,837 (equipo perfecto) a 0,455.

Ahora:
- el equipo por caja solo vale en cajas aisladas (IoU < 0,05 con todas las demás del frame); en las demás es −1
  (desconocido: ni bloquea ni vota);
- se quita una pista solo si, entre sus votos de cajas aisladas (≥ 5), la mayoría es «ninguno de los dos equipos».
Umbrales fijados a priori.
"""
from __future__ import annotations

import numpy as np

from .team_classifier import isolation
from .trackers.kalman import iou_matrix


def clean_team(d, max_iou=0.05):
    """Copia de `d` con el equipo (columna 6) a −1 en las cajas que se tocan con otra; y la máscara de aisladas."""
    iso = isolation(d) < max_iou
    o = d.copy()
    o[~iso, 6] = -1
    return o, iso


def drop_non_players_clean(out, dets, iso, max_unknown=0.6, min_votes=5):
    """Como `eval_real.drop_non_players`, pero solo votan las cajas aisladas (`iso`)."""
    vote = np.full(len(out), -9)
    by_f: dict = {}
    for n, f in enumerate(dets[:, 0].astype(int)):
        by_f.setdefault(f, []).append(n)
    for f in np.unique(out[:, 0]).astype(int):
        io = np.nonzero(out[:, 0] == f)[0]
        idd = np.asarray(by_f.get(f, []), int)
        if not len(idd):
            continue
        iou = iou_matrix(out[io, 2:6], dets[idd, 1:5])
        j = iou.argmax(1)
        ok = (iou[np.arange(len(io)), j] >= 0.6) & iso[idd[j]]
        vote[io[ok]] = dets[idd[j[ok]], 6]
    keep = np.ones(len(out), bool)
    for t in np.unique(out[:, 1]):
        m = out[:, 1] == t
        v = vote[m][vote[m] > -9]
        if len(v) >= min_votes and (v < 0).mean() > max_unknown:
            keep[m] = False
    return out[keep]
