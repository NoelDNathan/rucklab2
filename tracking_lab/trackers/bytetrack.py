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
                 second_iou=0.5, buffer_s=1.0, use_cmc=False, use_low=True):
        self.kf = KalmanXYAH()
        self.track_thresh, self.low_thresh, self.new_thresh = track_thresh, low_thresh, new_thresh
        self.match_cost = 1 - match_iou
        self.second_cost = 1 - second_iou
        self.buffer = int(buffer_s * fps)
        self.use_cmc = use_cmc
        self.use_low = use_low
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
        hi = np.nonzero(scores >= self.track_thresh)[0]
        lo = np.nonzero((scores >= self.low_thresh) & (scores < self.track_thresh))[0] if self.use_low else []
        pool = [t for t in self.tracks if t.state in ("tracked", "lost")]
        new = [t for t in self.tracks if t.state == "new"]

        # 1ª asociación: tracks confirmados y perdidos con detecciones de alta confianza
        cost = 1 - iou_matrix([t.box for t in pool], boxes[hi])
        m, ut, ud = linear_assignment(cost, self.match_cost)
        for i, j in m:
            self._upd(pool[i], boxes[hi[j]], scores[hi[j]], frame)
        rem_hi = [hi[j] for j in ud]
        # 2ª: tracks que seguían activos con detecciones de baja confianza
        rest = [pool[i] for i in ut if pool[i].state == "tracked"]
        if len(lo):
            cost = 1 - iou_matrix([t.box for t in rest], boxes[lo])
            m2, ut2, _ = linear_assignment(cost, self.second_cost)
            for i, j in m2:
                self._upd(rest[i], boxes[lo[j]], scores[lo[j]], frame)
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
            self._upd(new[i], boxes[rem_hi[j]], scores[rem_hi[j]], frame)
            new[i].activate()
        for i in un:
            new[i].state = "removed"
        for j in ud3:
            d = rem_hi[j]
            if scores[d] >= self.new_thresh:
                self.tracks.append(_Track(self.kf, boxes[d], scores[d], frame))
        self.tracks = [t for t in self.tracks if t.state != "removed"]
        for t in self.tracks:
            if t.state == "tracked" and t.last_frame == frame and t.id is not None:
                self.out.append([frame, t.id, *t.box])

    def _upd(self, t, box, score, frame):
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
