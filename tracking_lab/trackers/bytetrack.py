"""SORT y ByteTrack (reimplementación compacta), con compensación opcional del movimiento de cámara.

Entrada por frame: detecciones (K, 9) con columnas DET_COLS
(frame, x1, y1, x2, y2, score, team, number, gt_id). gt_id no se usa para trackear.
Contexto opcional: ctx["H_prev2cur"] = homografía imagen(f-1) → imagen(f) (CMC).
"""
from __future__ import annotations

import numpy as np

from .kalman import KalmanXYAH, iou_matrix, linear_assignment, xyah_to_xyxy, xyxy_to_xyah


class _Track:
    _next = 1

    def __init__(self, kf, box, score, frame):
        self.mean, self.cov = kf.initiate(xyxy_to_xyah(box))
        self.id = None
        self.hits = 1
        self.score = score
        self.last_frame = frame
        self.state = "new"   # new | tracked | lost
        self.emb = None      # apariencia (media exponencial), si se usa
        self.team_votes = np.zeros(2)
        self.det_box = np.asarray(box, float)

    @property
    def box(self):
        return xyah_to_xyxy(self.mean)

    def activate(self):
        self.id = _Track._next
        _Track._next += 1
        self.state = "tracked"


def _warp(track, H):
    """Aplica la homografía de cámara al estado del track (centro, escala y velocidad)."""
    cx, cy = track.mean[:2]
    p = H @ np.array([cx, cy, 1.0])
    p = p[:2] / p[2]
    eps = 1.0
    px = H @ np.array([cx + eps, cy, 1.0])
    py = H @ np.array([cx, cy + eps, 1.0])
    J = np.stack([(px[:2] / px[2] - p) / eps, (py[:2] / py[2] - p) / eps], 1)
    s = float(np.sqrt(abs(np.linalg.det(J))))
    track.mean[:2] = p
    track.mean[3] *= s
    track.mean[4:6] = J @ track.mean[4:6]
    track.mean[7] *= s
    track.cov *= s * s


def _warp_box(box, H):
    """Transforma una caja xyxy con una homografía (centro y escala)."""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    w, h = box[2] - box[0], box[3] - box[1]
    p = H @ np.array([cx, cy, 1.0])
    p = p[:2] / p[2]
    q = H @ np.array([cx + 1.0, cy + 1.0, 1.0])
    s = float(np.linalg.norm(q[:2] / q[2] - p) / np.sqrt(2))
    return np.array([p[0] - s * w / 2, p[1] - s * h / 2, p[0] + s * w / 2, p[1] + s * h / 2])


class ByteTrack:
    name = "bytetrack"

    def __init__(self, fps=30, track_thresh=0.5, low_thresh=0.1, new_thresh=0.6, match_iou=0.2,
                 second_iou=0.5, buffer_s=1.0, use_cmc=False, use_low=True, emb_thr=None, proximity=0.5,
                 emb_ema=0.9, team_gate=False, out_det_box=False, emb_gate=None):
        """emb_thr: si no es None, apariencia al estilo BoT-SORT: coste = min(1 − IoU, distancia de apariencia),
        con la apariencia solo cuando está por debajo de `emb_thr` (distancia coseno / 2) y la caja cerca
        (1 − IoU < `proximity`). emb_gate: además, vetar la pareja si la distancia de apariencia supera este valor
        (sirve en los cruces, donde el IoU favorece al equivocado). team_gate: no emparejar con una detección del otro equipo (votos del track)."""
        self.kf = KalmanXYAH()
        self.track_thresh, self.low_thresh, self.new_thresh = track_thresh, low_thresh, new_thresh
        self.match_cost = 1 - match_iou
        self.second_cost = 1 - second_iou
        self.buffer = int(buffer_s * fps)
        self.use_cmc = use_cmc
        self.use_low = use_low
        self.emb_thr, self.proximity, self.emb_ema, self.team_gate = emb_thr, proximity, emb_ema, team_gate
        self.emb_gate = emb_gate
        self.out_det_box = out_det_box   # sacar la caja de la detección emparejada en vez del estado de Kalman
        self.tracks: list[_Track] = []
        self.out = []
        _Track._next = 1

    def update(self, frame, dets, ctx=None):
        ctx = ctx or {}
        for t in self.tracks:
            if self.use_cmc and ctx.get("H_prev2cur") is not None:
                _warp(t, ctx["H_prev2cur"])
            t.mean, t.cov = self.kf.predict(t.mean, t.cov)
        boxes = dets[:, 1:5] if len(dets) else np.zeros((0, 4))
        scores = dets[:, 5] if len(dets) else np.zeros(0)
        self._E = ctx.get("emb") if self.emb_thr is not None else None
        self._team = dets[:, 6].astype(int) if len(dets) else np.zeros(0, int)
        hi = np.nonzero(scores >= self.track_thresh)[0]
        lo = np.nonzero((scores >= self.low_thresh) & (scores < self.track_thresh))[0] if self.use_low else []
        pool = [t for t in self.tracks if t.state in ("tracked", "lost")]
        new = [t for t in self.tracks if t.state == "new"]

        # 1ª asociación: tracks confirmados y perdidos con detecciones de alta confianza
        cost = self._cost(pool, boxes, hi)
        m, ut, ud = linear_assignment(cost, self.match_cost)
        for i, j in m:
            self._upd(pool[i], boxes[hi[j]], scores[hi[j]], frame, hi[j])
        rem_hi = [hi[j] for j in ud]
        # 2ª: tracks que seguían activos con detecciones de baja confianza
        rest = [pool[i] for i in ut if pool[i].state == "tracked"]
        if len(lo):
            cost = self._cost(rest, boxes, lo, app=False)
            m2, ut2, _ = linear_assignment(cost, self.second_cost)
            for i, j in m2:
                self._upd(rest[i], boxes[lo[j]], scores[lo[j]], frame, lo[j])
            unmatched = [rest[i] for i in ut2]
        else:
            unmatched = rest
        for t in unmatched:
            t.state = "lost"
        for i in ut:
            if pool[i].state == "lost" and frame - pool[i].last_frame > self.buffer:
                pool[i].state = "removed"
        # 3ª: tracks nuevos sin confirmar
        cost = 1 - iou_matrix([t.box for t in new], boxes[rem_hi])
        m3, un, ud3 = linear_assignment(cost, 0.3)
        for i, j in m3:
            self._upd(new[i], boxes[rem_hi[j]], scores[rem_hi[j]], frame, rem_hi[j])
            new[i].activate()
        for i in un:
            new[i].state = "removed"
        for j in ud3:
            d = rem_hi[j]
            if scores[d] >= self.new_thresh:
                t = _Track(self.kf, boxes[d], scores[d], frame)
                self._feat(t, d)
                self.tracks.append(t)
        self.tracks = [t for t in self.tracks if t.state != "removed"]
        for t in self.tracks:
            if t.state == "tracked" and t.last_frame == frame and t.id is not None:
                self.out.append([frame, t.id, *(t.det_box if self.out_det_box else t.box)])

    def _cost(self, tracks, boxes, idx, app=True):
        idx = np.asarray(idx, int)
        cost = 1 - iou_matrix([t.box for t in tracks], boxes[idx])
        if not len(tracks) or not len(idx):
            return cost
        if app and self._E is not None:
            T = [k for k, t in enumerate(tracks) if t.emb is not None]
            if T:
                d = (1 - np.stack([tracks[k].emb for k in T]) @ self._E[idx].T) / 2
                veto = d > self.emb_gate if self.emb_gate is not None else None
                d[d > self.emb_thr] = 1.0
                d[cost[T] > self.proximity] = 1.0
                cost[T] = np.minimum(cost[T], d)
                if veto is not None:
                    sub = cost[T]
                    sub[veto] = 1.0
                    cost[T] = sub
        if self.team_gate:
            for k, t in enumerate(tracks):
                if t.team_votes.sum() >= 3:
                    tt = int(t.team_votes.argmax())
                    bad = (self._team[idx] >= 0) & (self._team[idx] != tt)
                    cost[k, bad] = 1.0
        return cost

    def _feat(self, t, d):
        if d is None:
            return
        if self._E is not None:
            e = self._E[d]
            t.emb = e if t.emb is None else self.emb_ema * t.emb + (1 - self.emb_ema) * e
            t.emb = t.emb / (np.linalg.norm(t.emb) + 1e-9)
        if 0 <= self._team[d] <= 1:
            t.team_votes[self._team[d]] += 1

    def _upd(self, t, box, score, frame, d=None):
        self._feat(t, d)
        t.det_box = np.asarray(box, float)
        t.mean, t.cov = self.kf.update(t.mean, t.cov, xyxy_to_xyah(box))
        t.hits += 1
        t.score = score
        t.last_frame = frame
        if t.state == "lost":
            t.state = "tracked"

    def results(self):
        return np.array(self.out, np.float64).reshape(-1, 6)


class Sort(ByteTrack):
    """SORT: una sola asociación por IoU con detecciones de alta confianza."""
    name = "sort"

    def __init__(self, fps=30, **kw):
        kw.setdefault("use_low", False)
        kw.setdefault("match_iou", 0.3)
        kw.setdefault("buffer_s", 1.0)
        super().__init__(fps=fps, **kw)
