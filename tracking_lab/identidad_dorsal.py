"""Identidad global por dorsal: en un partido, equipo + dorsal identifican a un jugador.

Se aplica después del tracker (y de su unión offline), sobre los tracks finales:
  1. A cada caja del track se le asigna la lectura de dorsal de la detección que la originó (IoU).
  2. **Cortes candidatos**: donde las lecturas de un track pasan de forma consistente de un dorsal a
     otro (un intercambio que el tracker no vio). El corte se pone en el frame, entre la última lectura
     de uno y la primera del otro, en que la caja del track más se acerca a otra: el cruce.
  3. **Identidades**: los tramos con el mismo equipo y dorsal se encadenan, empezando por el que más
     lecturas tiene, mientras no se solapen en el tiempo (un jugador no está en dos sitios). Un tramo
     que no cabe en la identidad de su dorsal (otro track lo lleva a la vez) es una mala lectura: su
     corte se deshace y sigue con su track.
  4. Si al final dos tramos con la misma etiqueta coinciden en el tiempo, el de menos prioridad recibe
     una etiqueta nueva.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from .trackers.kalman import iou_matrix


def reads_for_tracks(out: np.ndarray, dets: np.ndarray, min_iou=0.6):
    """Para cada fila de `out` (frame, id, x1, y1, x2, y2): (equipo, dorsal) de la detección con más IoU."""
    team = np.full(len(out), -1)
    num = np.full(len(out), -1)
    by_f: dict[int, list] = {}
    for i, f in enumerate(dets[:, 0].astype(int)):
        by_f.setdefault(f, []).append(i)
    for f in np.unique(out[:, 0]).astype(int):
        io = np.nonzero(out[:, 0] == f)[0]
        idd = by_f.get(f)
        if not idd:
            continue
        idd = np.asarray(idd)
        iou = iou_matrix(out[io, 2:6], dets[idd, 1:5])
        j = iou.argmax(1)
        ok = iou[np.arange(len(io)), j] >= min_iou
        team[io[ok]] = dets[idd[j[ok]], 6].astype(int)
        num[io[ok]] = dets[idd[j[ok]], 7].astype(int)
    return team, num


def _majority(vals, min_n, purity):
    c = Counter(int(v) for v in vals if v >= 0)
    if not c:
        return -1
    v, k = c.most_common(1)[0]
    return v if k >= min_n and k / sum(c.values()) >= purity else -1


def _change_intervals(frames, nums, min_side=3, min_gain=3):
    """Intervalos (último frame leído antes, primer frame leído después) donde cambia el dorsal."""
    r = np.nonzero(nums >= 0)[0]
    if len(r) < 2 * min_side:
        return []
    rn = nums[r]
    whole = Counter(rn.tolist()).most_common(1)[0][1]
    best = None
    for k in range(min_side, len(r) - min_side + 1):
        na, ca = Counter(rn[:k].tolist()).most_common(1)[0]
        nb, cb = Counter(rn[k:].tolist()).most_common(1)[0]
        if na == nb or ca < min_side or cb < min_side:
            continue
        gain = (ca + cb) - whole
        if gain >= min_gain and (best is None or gain > best[0]):
            best = (gain, k)
    if best is None:
        return []
    k = best[1]
    fa, fb = int(frames[r[k - 1]]), int(frames[r[k]])
    left = frames <= fa
    right = frames >= fb
    return (_change_intervals(frames[left], nums[left], min_side, min_gain) + [(fa, fb)] +
            _change_intervals(frames[right], nums[right], min_side, min_gain))


def _crossing_frame(out, rows, fa, fb):
    """Frame de (fa, fb] en que la caja del track más se solapa con la de otro track."""
    best, cut = 0.0, (fa + fb) // 2 + 1
    for i in rows:
        f = int(out[i, 0])
        if not fa < f <= fb:
            continue
        o = np.nonzero((out[:, 0] == f) & (out[:, 1] != out[i, 1]))[0]
        if len(o):
            v = float(iou_matrix(out[i:i + 1, 2:6], out[o, 2:6]).max())
            if v > best:
                best, cut = v, f
    return cut


def relabel_by_numbers(out: np.ndarray, dets: np.ndarray, min_reads=3, purity=0.7, overlap_tol=0,
                       split=True, merge=True):
    """Devuelve una copia de `out` con las identidades corregidas por dorsal."""
    out = out.copy()
    if not len(out):
        return out
    team, num = reads_for_tracks(out, dets)
    # 1) tramos
    piece = np.zeros(len(out), int)
    pieces = []                                   # (id original, filas)
    for tid in np.unique(out[:, 1]):
        m = np.nonzero(out[:, 1] == tid)[0]
        m = m[np.argsort(out[m, 0])]
        cuts = []
        if split:
            for fa, fb in _change_intervals(out[m, 0].astype(int), num[m]):
                cuts.append(_crossing_frame(out, m, fa, fb))
        edges = [-np.inf, *sorted(cuts), np.inf]
        for a, b in zip(edges[:-1], edges[1:]):
            sel = m[(out[m, 0] >= a) & (out[m, 0] < b)]
            if len(sel):
                piece[sel] = len(pieces)
                pieces.append((int(tid), sel))
    info = []
    for k, (tid, sel) in enumerate(pieces):
        # equipo: con las cajas en que se lee el dorsal (de espaldas y más aisladas) y, si no basta, todas
        tm = _majority(team[sel][num[sel] >= 0], 3, 0.7)
        if tm < 0:
            tm = _majority(team[sel], 3, 0.7)
        n = _majority(num[sel], min_reads, purity)
        info.append({"tid": tid, "frames": set(out[sel, 0].astype(int)), "team": tm, "num": n,
                     "reads": int((num[sel] >= 0).sum()), "label": tid, "prio": 0})
    # 2) identidades por (equipo, dorsal)
    if merge or split:
        groups: dict[tuple, list] = {}
        for k, p in enumerate(info):
            if p["num"] >= 0 and p["team"] >= 0:
                groups.setdefault((p["team"], p["num"]), []).append(k)
        for ks in groups.values():
            ks.sort(key=lambda k: -info[k]["reads"])
            owner = info[ks[0]]
            owner["prio"] = 2 + owner["reads"]
            taken = set(owner["frames"])
            for k in ks[1:]:
                p = info[k]
                same_track = p["tid"] == owner["tid"]
                if len(p["frames"] & taken) <= overlap_tol and (merge or same_track):
                    p["label"] = owner["label"]
                    p["prio"] = 1 + p["reads"]
                    taken |= p["frames"]
    # 3) sin choques: dentro de cada etiqueta, el de más prioridad se queda los frames
    next_id = int(out[:, 1].max()) + 1
    by_label: dict[int, list] = {}
    for k, p in enumerate(info):
        by_label.setdefault(p["label"], []).append(k)
    for lab, ks in by_label.items():
        ks.sort(key=lambda k: -info[k]["prio"])
        taken: set = set()
        for k in ks:
            p = info[k]
            if p["frames"] & taken:
                p["label"] = next_id
                next_id += 1
            else:
                taken |= p["frames"]
    for k, (_, sel) in enumerate(pieces):
        out[sel, 1] = info[k]["label"]
    return out
