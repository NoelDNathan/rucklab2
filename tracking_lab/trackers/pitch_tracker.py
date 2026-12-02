"""Tracker en coordenadas del campo (metros), pensado para rugby y para análisis offline.

Ideas clave:
- Cada detección se proyecta al suelo con la homografía imagen↔campo: el paneo y el zoom de la
  cámara dejan de afectar al modelo de movimiento.
- Dos hipótesis de posición por detección: "pies" (borde inferior de la caja sobre el suelo) y
  "cabeza" (borde superior a ~1.75 m de altura). Si la caja es mucho más baja de lo esperado
  (piernas tapadas en un ruck, por ejemplo) se usa la hipótesis que mejor encaja con el track.
- Coste híbrido: Mahalanobis en metros + (1 - IoU) en imagen con la caja anterior compensada
  por el movimiento de cámara.
- Un track perdido conserva su posición (velocidad amortiguada) varios segundos si debería verse
  y mucho más si está fuera de plano (puede volver a entrar).
- Restricción de equipo (votada a lo largo del track) y re-identificación por dorsal.
- Fusión offline: si un track nuevo resulta tener el dorsal de uno perdido, hereda su identidad
  también en los frames ya emitidos (válido para análisis post-partido).
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from .bytetrack import _warp_box
from .kalman import KalmanPitch, iou_matrix, linear_assignment

HEAD_Z = 1.75


class _PTrack:
    cam = 0   # cámara activa durante la asociación (la fija el tracker)

    def __init__(self, tid, mean, cov, frame, box, team, number):
        self.id = tid
        self.mean, self.cov = mean, cov
        self.first = frame
        self.last = frame
        self.hits = 1
        self.state = "tentative"   # tentative | tracked | lost | removed
        self.boxes = {}            # cámara -> última caja (compensada por el movimiento de esa cámara)
        self.seen = {}             # cámara -> último frame con detección en esa cámara
        self.box = np.asarray(box, float)
        self.team_votes = np.zeros(2)
        self.num_votes: Counter = Counter()
        self.emb = None
        self.vote(team, number)

    @property
    def box(self):
        return self.boxes.get(_PTrack.cam, self._any_box())

    @box.setter
    def box(self, b):
        self.boxes[_PTrack.cam] = np.asarray(b, float)

    def _any_box(self):
        return next(iter(self.boxes.values())) if self.boxes else np.zeros(4)

    def vote(self, team, number):
        if team >= 0:
            self.team_votes[int(team)] += 1
        if number >= 0:
            self.num_votes[int(number)] += 1

    @property
    def team(self):
        tot = self.team_votes.sum()
        if tot < 3:
            return -1
        k = int(np.argmax(self.team_votes))
        return k if self.team_votes[k] / tot > 0.7 else -1

    @property
    def number(self):
        if not self.num_votes:
            return -1
        n, c = self.num_votes.most_common(1)[0]
        return n if c >= 2 and c / sum(self.num_votes.values()) > 0.6 else -1


def _apply_h(Hm, uv):
    g = np.c_[uv, np.ones(len(uv))] @ np.asarray(Hm).T
    return g[:, :2] / g[:, 2:3]


class PitchTracker:
    name = "pitch"

    def __init__(self, fps=30, track_thresh=0.5, low_thresh=0.1, new_thresh=0.6, gate=13.8, gate_low=9.2,
                 max_lost_in_s=3.0, max_lost_out_s=20.0, use_team=True, use_numbers=True, n_init=2,
                 q_acc=4.0, lost_damp=0.9, r0=0.35, r_k=0.012, team_penalty=8.0, merge_max_age_s=15.0,
                 iou_weight=6.0, use_head_hypothesis=True, short_ratio=0.65, cascade=False, cascade_iou=0.3,
                 nll_cost=False, lost_std_cap=12.0, stitch=False, stitch_max_gap_s=8.0,
                 stitch_speed=6.0, stitch_margin=2.5, app_weight=0.0, app_alpha=0.9, stitch_app_min=0.0,
                 expected_box_after_s=None, cam_bias_alpha=None, calib_sigma_deg=None, app_clean_iou=None,
                 oc_reupdate=False, oc_vmax=8.0, unmatched_cost=None, app_reid_thr=None):
        self.fps = fps
        self.kf = KalmanPitch(1.0 / fps, q_acc)
        self.track_thresh, self.low_thresh, self.new_thresh = track_thresh, low_thresh, new_thresh
        self.gate, self.gate_low = gate, gate_low
        self.max_lost_in = int(max_lost_in_s * fps)
        self.max_lost_out = int(max_lost_out_s * fps)
        self.use_team, self.use_numbers = use_team, use_numbers
        self.n_init = n_init
        self.lost_damp = lost_damp
        self.r0, self.r_k = r0, r_k
        self.team_penalty = team_penalty
        self.merge_max_age = int(merge_max_age_s * fps)
        self.iou_weight = iou_weight
        self.use_head = use_head_hypothesis
        self.short_ratio = short_ratio
        self.cascade = cascade
        self.cascade_cost = 1.0 - cascade_iou
        self.nll = nll_cost
        self.lost_std_cap = lost_std_cap
        self.stitch = stitch
        self.stitch_max_gap = int(stitch_max_gap_s * fps)
        self.stitch_speed, self.stitch_margin = stitch_speed, stitch_margin
        self.app_weight, self.app_alpha, self.stitch_app_min = app_weight, app_alpha, stitch_app_min
        # apariencia solo con detecciones "limpias" (IoU máxima con otra detección ≤ app_clean_iou):
        # el recorte de un jugador medio tapado mezcla colores de varios
        self.app_clean_iou = app_clean_iou
        self.det_clean = None
        self.expected_box_after = None if expected_box_after_s is None else int(expected_box_after_s * fps)
        # varias cámaras: sesgo en metros de cada cámara respecto a la primera (errores de calibración),
        # estimado en línea con los jugadores que ven ambas; None = sin corrección
        self.cam_bias_alpha = cam_bias_alpha
        self.cam_bias: dict[int, np.ndarray] = {}
        # error angular de calibración (grados): añade a cada medida una covarianza anisótropa, grande en
        # la dirección cámara→jugador (σ·(h²+d²)/h) y pequeña en la transversal (σ·√(h²+d²)).
        self.calib_sigma = None if calib_sigma_deg is None else np.radians(calib_sigma_deg)
        if self.calib_sigma is not None:
            self.kf.joseph = True
        # OC-SORT: al recuperar un track perdido, su velocidad sale del desplazamiento entre la última
        # observación y la nueva (no de la predicción que derivó durante el hueco)
        self.oc_reupdate, self.oc_vmax = oc_reupdate, oc_vmax
        # coste de dejar un track o una detección sin pareja en el húngaro (None = emparejar todo lo posible)
        self.unmatched = unmatched_cost
        # reenganche por apariencia de detecciones sin pareja con tracks perdidos (None = no)
        self.app_reid_thr = app_reid_thr
        self.E = None
        self.hist: dict[int, list] = {}      # id -> [(frame, x, y)]
        self.track_objs: dict[int, _PTrack] = {}
        self.tracks: list[_PTrack] = []
        self.next_id = 1
        self.outs: dict[int, list] = {0: []}
        self.out = self.outs[0]
        self.relabel: dict[int, int] = {}
        self.frame = 0
        self.P_cur = None

    # ------------------------------------------------------------------ geometría
    def _measurements(self, boxes, ctx):
        H = np.asarray(ctx["H_ground"])
        cam_xy = np.asarray(ctx.get("cam_xy", (0.0, -45.0)))
        bottom = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]], 1)
        Zb = _apply_h(np.linalg.inv(H), bottom)
        Zt, short = Zb.copy(), np.zeros(len(boxes), bool)
        P = ctx.get("P")
        if self.use_head and P is not None and len(boxes):
            P = np.asarray(P)
            Ht = np.stack([P[:, 0], P[:, 1], HEAD_Z * P[:, 2] + P[:, 3]], 1)
            top = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 1]], 1)
            Zt = _apply_h(np.linalg.inv(Ht), top)
            X0 = np.c_[Zb, np.zeros(len(Zb)), np.ones(len(Zb))] @ P.T
            X1 = np.c_[Zb, np.full(len(Zb), HEAD_Z), np.ones(len(Zb))] @ P.T
            h_exp = np.abs(X0[:, 1] / X0[:, 2] - X1[:, 1] / X1[:, 2])
            short = (boxes[:, 3] - boxes[:, 1]) < self.short_ratio * h_exp
        R = self.r0 + self.r_k * np.linalg.norm(Zb - cam_xy, axis=1)
        Rm = (R ** 2)[:, None, None] * np.eye(2)[None]
        if self.calib_sigma is not None and len(boxes):
            h = float(ctx.get("cam_h", 6.0))
            v = Zb - cam_xy
            d = np.maximum(np.linalg.norm(v, axis=1), 1.0)
            u = v / d[:, None]
            un = np.stack([-u[:, 1], u[:, 0]], 1)
            s_r = self.calib_sigma * (h ** 2 + d ** 2) / max(h, 0.5)
            s_l = self.calib_sigma * np.sqrt(h ** 2 + d ** 2)
            Rm = Rm + (s_r ** 2)[:, None, None] * np.einsum("ni,nj->nij", u, u) \
                + (s_l ** 2)[:, None, None] * np.einsum("ni,nj->nij", un, un)
        self.Rm = Rm
        return Zb, Zt, short, R

    def _in_view(self, H, xy, size, margin=0.02):
        p = H @ np.array([xy[0], xy[1], 1.0])
        if p[2] <= 0:
            return False
        u, v = p[:2] / p[2]
        W, Hh = size
        return -margin * W < u < (1 + margin) * W and -margin * Hh < v < (1 + margin) * Hh

    def _d2(self, t, Z, Rm):
        """Mahalanobis² de cada medida; Rm (n,2,2) covarianza de la medida. Devuelve también log|S|."""
        P = t.cov[:2, :2]
        A, B, Cc = P[0, 0] + Rm[:, 0, 0], P[0, 1] + Rm[:, 0, 1], P[1, 1] + Rm[:, 1, 1]
        dx, dy = Z[:, 0] - t.mean[0], Z[:, 1] - t.mean[1]
        det = A * Cc - B * B
        return (Cc * dx * dx - 2 * B * dx * dy + A * dy * dy) / det, np.log(det)

    def _box_for(self, t, frame):
        """Caja del track en la cámara activa: la última vista en esa cámara (compensada por su movimiento);
        si nunca se vio en ella, o hace más de `expected_box_after_s`, la esperada proyectando su posición
        en el campo (de pie, 1.8 m, ancho 0.45 × alto)."""
        c = _PTrack.cam
        if c in t.boxes and (self.expected_box_after is None or frame - t.seen.get(c, -10 ** 9) <= self.expected_box_after):
            return t.boxes[c]
        P = self.P_cur
        if P is None:
            return t.box
        X = np.array([[t.mean[0], t.mean[1], 0.0, 1.0], [t.mean[0], t.mean[1], 1.8, 1.0]]) @ np.asarray(P).T
        if (X[:, 2] <= 0).any():
            return t.box
        uv = X[:, :2] / X[:, 2:3]
        h = abs(uv[0, 1] - uv[1, 1])
        return np.array([uv[0, 0] - 0.225 * h, uv[1, 1], uv[0, 0] + 0.225 * h, uv[0, 1]])

    def _cost(self, tracks, idx, gate):
        """Coste (tracks × detecciones idx) y matriz de elección de hipótesis (True = cabeza)."""
        n = len(idx)
        C = np.full((len(tracks), n), 1e6)
        choice = np.zeros((len(tracks), n), bool)
        if n == 0 or not tracks:
            return C, choice
        Zb, Zt, short, Rm = self.Zb[idx], self.Zt[idx], self.short[idx], self.Rm[idx]
        teams = self.teams[idx]
        iou = iou_matrix([self._box_for(t, self.frame) for t in tracks], self.boxes[idx]) if self.iou_weight else None
        for a, t in enumerate(tracks):
            db, logdet = self._d2(t, Zb, Rm)
            dt, _ = self._d2(t, Zt, Rm)
            use_t = short & (dt < db)
            d2 = np.where(use_t, dt, db)
            c = d2.copy()
            if self.nll:   # -log-verosimilitud: penaliza tracks muy inciertos (evita que "roben" detecciones)
                c = c + logdet + 10.0
            if self.use_team and t.team >= 0:
                c += np.where((teams >= 0) & (teams != t.team), self.team_penalty, 0.0)
            if t.state == "lost":
                c += 1.0
            if iou is not None:
                c += self.iou_weight * (1.0 - iou[a])
            if self.E is not None and self.app_weight and t.emb is not None:
                w = self.app_weight if self.det_clean is None else self.app_weight * self.det_clean[idx]
                c += w * (1.0 - self.E[idx] @ t.emb)
            C[a] = np.where(d2 <= gate, c, 1e6)
            choice[a] = use_t
        return C, choice

    # ------------------------------------------------------------------ bucle
    def update(self, frame, dets, ctx):
        """Una cámara: `dets` (M, 9) y su contexto geométrico."""
        self.update_multi(frame, [(dets, ctx)])

    def update_multi(self, frame, views):
        """Varias cámaras sincronizadas: `views` = [(dets, ctx), ...]. Un único conjunto de tracks en
        metros; cada cámara asocia sus detecciones contra todos los tracks (un jugador visto por las
        dos cámaras recibe dos medidas en el mismo frame)."""
        self.frame = frame
        for t in self.tracks:
            for c, (_, ctx) in enumerate(views):
                Hc = ctx.get("H_prev2cur")
                if Hc is not None and c in t.boxes:
                    t.boxes[c] = _warp_box(t.boxes[c], Hc)
            damp = self.lost_damp if t.state == "lost" else 1.0
            t.mean, t.cov = self.kf.predict(t.mean, t.cov, damp)
            if self.calib_sigma is None:
                t.cov[:2, :2] = np.minimum(t.cov[:2, :2], self.lost_std_cap ** 2)
            else:   # tope por congruencia T·P·Tᵀ: conserva la matriz definida positiva (el mínimo elemento
                    # a elemento no lo hace, y menos con las covarianzas cruzadas posición-velocidad)
                c = self.lost_std_cap
                sc = np.ones(4)
                sc[:2] = np.minimum(1.0, c / np.sqrt(np.maximum(np.diag(t.cov)[:2], 1e-12)))
                if sc[0] < 1 or sc[1] < 1:
                    t.cov = t.cov * np.outer(sc, sc)
        self.matched_any: set = set()
        self.matched_cams: dict = {}
        for c, (dets, ctx) in enumerate(views):
            _PTrack.cam = c
            self._associate(frame, dets, ctx, c)
        _PTrack.cam = 0
        # tentativos sin medida en ninguna cámara; perdidos y eliminación
        for t in self.tracks:
            if t.state == "tentative" and id(t) not in self.matched_any:
                t.state = "removed"
            if t.state == "tracked" and id(t) not in self.matched_any:
                t.state = "lost"
            if t.state == "lost":
                in_view = any(self._in_view(np.asarray(ctx["H_ground"]), t.mean[:2], ctx["size"]) for _, ctx in views)
                limit = self.max_lost_in if in_view else self.max_lost_out
                if frame - t.last > limit:
                    t.state = "removed"
        if self.use_numbers:
            self._merge_by_number(frame)
        self.tracks = [t for t in self.tracks if t.state != "removed"]
        for t in self.tracks:
            if t.state == "tracked" and t.last == frame:
                for c in self.matched_cams.get(id(t), ()):
                    self.outs.setdefault(c, []).append([frame, t.id, *t.boxes[c]])
                self.hist.setdefault(t.id, []).append((frame, float(t.mean[0]), float(t.mean[1])))
                self.track_objs[t.id] = t

    def _associate(self, frame, dets, ctx, cam):
        self.P_cur = ctx.get("P")
        self.boxes = dets[:, 1:5].astype(float) if len(dets) else np.zeros((0, 4))
        scores = dets[:, 5] if len(dets) else np.zeros(0)
        self.teams = dets[:, 6].astype(int) if len(dets) else np.zeros(0, int)
        nums = dets[:, 7].astype(int) if len(dets) else np.zeros(0, int)
        self.Zb, self.Zt, self.short, self.R = self._measurements(self.boxes, ctx)
        use_bias = self.cam_bias_alpha is not None and cam > 0
        bias = self.cam_bias.setdefault(cam, np.zeros(2)) if use_bias else np.zeros(2)
        if use_bias:
            self.Zb = self.Zb - bias
            self.Zt = self.Zt - bias
        seen_ref = {id(t) for t in self.tracks if t.seen.get(0) == frame} if use_bias else set()
        resid = []
        self.E = ctx.get("emb") if len(dets) else None
        self.det_clean = None
        if self.E is not None and self.app_clean_iou is not None:
            iou = iou_matrix(self.boxes, self.boxes)
            np.fill_diagonal(iou, 0.0)
            self.det_clean = (iou.max(1) <= self.app_clean_iou).astype(float) if len(iou) else np.zeros(0)
        hi = np.nonzero(scores >= self.track_thresh)[0]
        lo = np.nonzero((scores >= self.low_thresh) & (scores < self.track_thresh))[0]
        conf = [t for t in self.tracks if t.state in ("tracked", "lost")]
        tent = [t for t in self.tracks if t.state == "tentative"]
        matched = set()

        def upd(t, k, use_top=False):
            z = self.Zt[k] if use_top else self.Zb[k]
            gap = frame - t.last
            z_prev = getattr(t, "z_last", None)
            if use_bias and id(t) in seen_ref and not self.short[k] and scores[k] >= self.track_thresh:
                resid.append(self.Zb[k] + bias - t.mean[:2])
            t.mean, t.cov = self.kf.update(t.mean, t.cov, z, self.Rm[k])
            if self.oc_reupdate and t.state == "lost" and gap > 2 and z_prev is not None:
                v = (np.asarray(z) - z_prev) / (gap / self.fps)
                sp = np.linalg.norm(v)
                if sp > self.oc_vmax:
                    v *= self.oc_vmax / sp
                t.mean = t.mean.copy()
                t.mean[2:] = 0.5 * v
                t.cov = t.cov.copy()
                t.cov[2:, 2:] = np.eye(2) * 2.0 ** 2
                t.cov[:2, 2:] = t.cov[2:, :2] = 0.0
            t.z_last = np.asarray(z, float).copy()
            t.box = self.boxes[k].copy()
            t.seen[cam] = frame
            t.last = frame
            t.hits += 1
            t.vote(self.teams[k], nums[k] if self.use_numbers else -1)
            if self.E is not None and scores[k] >= self.track_thresh and not self.short[k] \
                    and (self.det_clean is None or self.det_clean[k] > 0):
                e = self.E[k]
                t.emb = e.copy() if t.emb is None else self.app_alpha * t.emb + (1 - self.app_alpha) * e
                t.emb /= np.linalg.norm(t.emb) + 1e-9
            matched.add(id(t))
            if t.state == "lost":
                t.state = "tracked"

        thr = self.gate + self.team_penalty + self.iou_weight + 1.0 + (30.0 if self.nll else 0.0)
        if self.cascade:
            # 0) cascada: tracks vistos en el frame anterior, asociación por IoU en imagen (con CMC),
            #    vetada si el salto en metros es imposible; los demás pasan a la asociación en metros.
            fresh = [t for t in conf if t.state == "tracked" and t.seen.get(cam) == frame - 1]
            for stage_idx, stage_tracks in ((hi, fresh),):
                if not len(stage_idx) or not stage_tracks:
                    continue
                Ci = 1.0 - iou_matrix([t.box for t in stage_tracks], self.boxes[stage_idx])
                Cp, chp = self._cost(stage_tracks, stage_idx, self.gate)
                for a, t in enumerate(stage_tracks):
                    if self.use_team and t.team >= 0:
                        tm = self.teams[stage_idx]
                        Ci[a] += np.where((tm >= 0) & (tm != t.team), 0.3, 0.0)
                Ci = np.where(Cp < 1e5, Ci, 1e6)
                mc, _, udc = linear_assignment(Ci, self.cascade_cost)
                for i, j in mc:
                    upd(stage_tracks[i], stage_idx[j], chp[i, j])
                hi = np.array([stage_idx[j] for j in udc], int)
            conf = [t for t in conf if id(t) not in matched]
        # 1) confirmados vs alta confianza
        C, ch = self._cost(conf, hi, self.gate)
        m, ut, ud = linear_assignment(C, thr, self.unmatched)
        for i, j in m:
            upd(conf[i], hi[j], ch[i, j])
        rem_hi = [hi[j] for j in ud]
        # 2) los que seguían activos vs baja confianza
        rest = [conf[i] for i in ut if conf[i].state == "tracked"]
        C, ch = self._cost(rest, lo, self.gate_low)
        m2, _, _ = linear_assignment(C, self.gate_low + self.team_penalty + self.iou_weight + 1.0
                                     + (30.0 if self.nll else 0.0), self.unmatched)
        for i, j in m2:
            upd(rest[i], lo[j], ch[i, j])
        # 3) re-identificación por dorsal con tracks perdidos
        if self.use_numbers:
            still = []
            lost = [t for t in self.tracks if t.state == "lost" and id(t) not in matched]
            for k in rem_hi:
                cand = [t for t in lost if nums[k] >= 0 and t.number == nums[k] and t.team in (-1, self.teams[k])
                        and np.linalg.norm(t.mean[:2] - self.Zb[k]) < 30.0]
                if cand:
                    t = min(cand, key=lambda t: np.linalg.norm(t.mean[:2] - self.Zb[k]))
                    t.mean[:2] = self.Zb[k]
                    t.mean[2:] = 0
                    upd(t, k)
                    lost.remove(t)
                else:
                    still.append(k)
            rem_hi = still
        # 3b) re-identificación por apariencia con tracks perdidos (reenganche tras un cruce u oclusión):
        #     parecido ≥ app_reid_thr, equipo compatible y alcanzable corriendo desde donde se perdió
        if self.app_reid_thr is not None and self.E is not None and rem_hi:
            lost = [t for t in self.tracks if t.state == "lost" and id(t) not in matched and t.emb is not None]
            if lost:
                Cr = np.full((len(lost), len(rem_hi)), 1e6)
                for a, t in enumerate(lost):
                    reach = 8.0 * (frame - t.last) / self.fps + 5.0
                    for b, k in enumerate(rem_hi):
                        if t.team >= 0 and self.teams[k] >= 0 and t.team != self.teams[k]:
                            continue
                        if np.linalg.norm(t.mean[:2] - self.Zb[k]) > reach:
                            continue
                        sim = float(self.E[k] @ t.emb)
                        if sim >= self.app_reid_thr:
                            Cr[a, b] = 1.0 - sim
                mr, _, udr = linear_assignment(Cr, 1.0)
                for a, b in mr:
                    t, k = lost[a], rem_hi[b]
                    t.mean = t.mean.copy()
                    t.mean[:2] = self.Zb[k]
                    t.mean[2:] = 0
                    upd(t, k)
                rem_hi = [rem_hi[b] for b in udr]
        # 4) tentativos (los no emparejados se eliminan al final, si ninguna cámara los ve)
        C = np.full((len(tent), len(rem_hi)), 1e6)
        for a, t in enumerate(tent):
            for b, k in enumerate(rem_hi):
                if self.calib_sigma is None:
                    dd = np.linalg.norm(t.mean[:2] - self.Zb[k])
                    if dd < 1.5 + self.R[k]:
                        C[a, b] = dd
                else:   # Mahalanobis con la covarianza anisótropa (varias cámaras)
                    d2, _ = self._d2(t, self.Zb[k:k + 1], self.Rm[k:k + 1])
                    if 0.0 <= d2[0] < 9.21:
                        C[a, b] = float(np.sqrt(d2[0]))
        m4, ut4, ud4 = linear_assignment(C, 1e5)
        for i, j in m4:
            t = tent[i]
            upd(t, rem_hi[j])
            if t.hits >= self.n_init:
                t.state = "tracked"
        for j in ud4:
            k = rem_hi[j]
            if scores[k] >= self.new_thresh:
                z = self.Zt[k] if self.short[k] else self.Zb[k]
                mean, cov = self.kf.initiate(z, self.Rm[k])
                t = _PTrack(self.next_id, mean, cov, frame, self.boxes[k], self.teams[k],
                            nums[k] if self.use_numbers else -1)
                t.seen[cam] = frame
                self.next_id += 1
                self.tracks.append(t)
                matched.add(id(t))
        if use_bias and len(resid) >= 3:
            a = self.cam_bias_alpha
            self.cam_bias[cam] = a * bias + (1 - a) * np.median(np.array(resid), axis=0)
        self.matched_any |= matched
        for t in self.tracks:
            if id(t) in matched:
                self.matched_cams.setdefault(id(t), []).append(cam)

    def _merge_by_number(self, frame):
        """Si un track joven tiene el dorsal de uno perdido del mismo equipo, hereda su identidad."""
        for t in self.tracks:
            if t.state != "tracked" or t.last != frame or frame - t.first > self.merge_max_age or t.number < 0:
                continue
            for o in self.tracks:
                if o is t or o.state != "lost" or o.id > t.id or o.number != t.number:
                    continue
                if o.team >= 0 and t.team >= 0 and o.team != t.team:
                    continue
                if o.last >= t.first:   # coexistieron: no pueden ser el mismo jugador
                    continue
                self.relabel[t.id] = o.id
                t.id = o.id
                t.first = o.first
                t.num_votes.update(o.num_votes)
                t.team_votes += o.team_votes
                o.state = "removed"
                break

    def results(self, cam=0):
        out = np.array(self.outs.get(cam, []), np.float64).reshape(-1, 6)

        def root(i):
            seen = set()
            while i in self.relabel and i not in seen:
                seen.add(i)
                i = self.relabel[i]
            return i

        if len(out):
            out[:, 1] = [root(int(i)) for i in out[:, 1]]
            if self.stitch:
                out = self._stitch(out, root)
        return out

    def ground_tracks(self):
        """Trayectorias en metros {id_final: [(frame, x, y)]} con las mismas fusiones y uniones que results()."""
        def root(i):
            seen = set()
            while i in self.relabel and i not in seen:
                seen.add(i)
                i = self.relabel[i]
            return i
        if self.stitch and not hasattr(self, "_stitch_label"):
            self.results()
        lab = getattr(self, "_stitch_label", {})
        out: dict = {}
        for i, h in self.hist.items():
            r = root(i)
            out.setdefault(lab.get(r, r), []).extend(h)
        return out

    def _stitch(self, out, root):
        """Unión offline de tracklets: encadena fragmentos compatibles (equipo, dorsal, alcance físico)."""
        from scipy.optimize import linear_sum_assignment
        hist: dict[int, list] = {}
        for i, h in self.hist.items():
            hist.setdefault(root(i), []).extend(h)
        info = {}
        for i, h in hist.items():
            h.sort()
            t = self.track_objs.get(i)
            tv = t.team_votes if t is not None else np.zeros(2)
            team = int(np.argmax(tv)) if tv.sum() >= 3 and tv.max() / tv.sum() > 0.7 else -1
            num = t.number if t is not None else -1
            info[i] = {"start": h[0][0], "end": h[-1][0], "p0": np.array(h[0][1:]), "p1": np.array(h[-1][1:]),
                       "team": team, "num": num, "emb": t.emb if t is not None else None}
        ids = sorted(info)
        n = len(ids)
        INF = 1e9
        C = np.full((n, n), INF)
        for a, ia in enumerate(ids):
            A = info[ia]
            for b, ib in enumerate(ids):
                B = info[ib]
                gap = B["start"] - A["end"]
                if gap <= 0 or gap > self.stitch_max_gap:
                    continue
                if A["team"] >= 0 and B["team"] >= 0 and A["team"] != B["team"]:
                    continue
                if A["num"] >= 0 and B["num"] >= 0 and A["num"] != B["num"]:
                    continue
                d = float(np.linalg.norm(B["p0"] - A["p1"]))
                reach = self.stitch_speed * gap / self.fps + self.stitch_margin
                if d > reach:
                    continue
                bonus = -2.0 if (A["num"] >= 0 and A["num"] == B["num"]) else 0.0
                app = 0.0
                if A["emb"] is not None and B["emb"] is not None:
                    sim_ab = float(A["emb"] @ B["emb"])
                    if sim_ab < self.stitch_app_min:
                        continue
                    app = 2.0 * (1.0 - sim_ab)
                C[a, b] = d / reach + gap / self.stitch_max_gap + bonus + app
        r, c = linear_sum_assignment(np.where(C >= INF, 1e6, C))
        nxt = {ids[a]: ids[b] for a, b in zip(r, c) if C[a, b] < INF}
        prev = {v: k for k, v in nxt.items()}
        label = {}
        for i in ids:
            if i in prev:
                continue
            j = i
            seen = set()
            while j is not None and j not in seen:
                seen.add(j)
                label[j] = i
                j = nxt.get(j)
        for i in ids:
            label.setdefault(i, i)
        out[:, 1] = [label.get(int(i), int(i)) for i in out[:, 1]]
        self._stitch_label = label
        return out
