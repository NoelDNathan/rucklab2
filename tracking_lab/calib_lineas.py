"""Calibración automática de la cámara con las líneas del campo.

La cámara del móvil está quieta (trípode o mástil) y solo gira y hace zoom. Por frame se estiman
yaw, tilt, roll y campo de visión, con el centro fijo (medido o estimado una vez), así:
  1. **Líneas blancas**: brillo local alto (top-hat), poca saturación, dentro del césped y fuera de las
     cajas de los jugadores.
  2. **Ajuste**: el modelo de líneas del campo (bandas, ensayo, 22, medio campo, discontinuas) se
     proyecta con los parámetros y se minimiza la distancia de cada punto proyectado a la línea
     detectada más cercana (transformada de distancia truncada, *chamfer*), de grueso a fino.
  3. **Seguimiento**: cada frame parte del anterior con su velocidad (amortiguada).

    python -m tracking_lab.calib_lineas outputs/render/partido_s0_f840 --out docs/lab_v1/calib_lineas.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares

from rucksim.camera.model import CameraTrack, look_rotation


# ----------------------------------------------------------------------------- modelo del campo
LINE_W = 0.1    # anchura de la línea pintada (m)


def model_points(pitch, step=0.25, dash=(2.0, 4.0)):
    """Puntos (N,2) sobre las líneas pintadas (z=0) y la normal de su línea (N,2). Las discontinuas
    solo en sus tramos."""
    pts, normals = [], []
    for sg in pitch.line_segments():
        p0, p1 = sg["p0"], sg["p1"]
        L = float(np.linalg.norm(p1 - p0))
        u = (p1 - p0) / L
        s = np.arange(0.0, L + 1e-6, step)
        if sg["dashed"]:
            s = s[(s % dash[1]) < dash[0]]
        pts.append(p0 + s[:, None] * u)
        normals.append(np.repeat([[-u[1], u[0]]], len(s), 0))
    return np.concatenate(pts), np.concatenate(normals)


def model_polylines(pitch, step=1.0, dash=(2.0, 4.0)):
    """Polilíneas del modelo para dibujarlo: (puntos (M,3), inicio de cada polilínea). Las discontinuas,
    un trozo por tramo pintado."""
    pts, starts = [], []
    n = 0
    for sg in pitch.line_segments():
        p0, p1 = sg["p0"], sg["p1"]
        L = float(np.linalg.norm(p1 - p0))
        u = (p1 - p0) / L
        tramos = [(a, min(a + dash[0], L)) for a in np.arange(0.0, L, dash[1])] if sg["dashed"] else [(0.0, L)]
        for a, b in tramos:
            s = np.r_[np.arange(a, b, step), b]
            starts.append(n)
            pts.append(p0 + s[:, None] * u)
            n += len(s)
    P = np.concatenate(pts)
    return np.concatenate([P, np.zeros((len(P), 1))], 1), np.array(starts)


def line_thickness_px(theta, C, P3, N2, width, height):
    """Grosor aparente (px) de la línea en cada punto: las lejanas miden menos de 1 px y no se ven."""
    off = np.concatenate([N2 * LINE_W / 2, np.zeros((len(N2), 1))], 1)
    a, _ = _project(theta, C, P3 - off, width, height)
    b, _ = _project(theta, C, P3 + off, width, height)
    return np.linalg.norm(a - b, axis=1)


# ----------------------------------------------------------------------------- líneas en la imagen
def line_mask(img, boxes=None, rel_k=1 / 64, box_pad=0.15):
    """Máscara (bool) de píxeles de línea blanca."""
    h, w = img.shape[:2]
    k = max(5, int(round(w * rel_k)) | 1)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    L = lab[..., 0]
    th = cv2.morphologyEx(L, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    grass = ((hsv[..., 0] > 25) & (hsv[..., 0] < 95) & (hsv[..., 1] > 35)).astype(np.uint8)
    grass = cv2.morphologyEx(grass, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3 * k, 3 * k)))
    g = grass.astype(bool)
    vals = th[g]
    thr = max(10.0, float(np.percentile(vals, 98.5)) * 0.8) if vals.size else 20.0
    m = (th > thr) & (hsv[..., 1] < 80) & g
    if boxes is not None:
        for x1, y1, x2, y2 in np.asarray(boxes).reshape(-1, 4):
            if not np.isfinite(x1):
                continue
            px, py = box_pad * (x2 - x1), box_pad * (y2 - y1)
            m[max(int(y1 - py), 0):int(y2 + py) + 1, max(int(x1 - px), 0):int(x2 + px) + 1] = False
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)).astype(bool)
    return m


def distance_map(mask):
    return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 3)


# ----------------------------------------------------------------------------- ajuste
def _project(theta, C, P3, width, height):
    yaw, tilt, roll, logf = theta
    R = look_rotation(yaw, tilt, roll)
    Xc = (P3 - C) @ R.T
    z = Xc[:, 2]
    f = np.exp(logf)
    zz = np.where(z > 1e-3, z, 1e-3)
    return np.stack([f * Xc[:, 0] / zz + width / 2, f * Xc[:, 1] / zz + height / 2], 1), z


def _K(logf, width, height):
    f = np.exp(logf)
    return np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.0]])


def homography_between(th0, th1, width, height):
    """Homografía exacta entre dos frames de una cámara que solo gira y hace zoom sobre su centro."""
    R0, R1 = look_rotation(*th0[:3]), look_rotation(*th1[:3])
    return _K(th1[3], width, height) @ R1 @ R0.T @ np.linalg.inv(_K(th0[3], width, height))


def track_features(prev_gray, gray, boxes_prev=None, max_pts=500, pad=0.2, H_pred=None):
    """Puntos del fondo seguidos entre dos frames (LK con comprobación de ida y vuelta), sin jugadores.
    `H_pred` (homografía prevista) sirve de punto de partida: aguanta paneos rápidos."""
    mask = np.full(prev_gray.shape, 255, np.uint8)
    if boxes_prev is not None:
        for x1, y1, x2, y2 in np.asarray(boxes_prev).reshape(-1, 4):
            if np.isfinite(x1):
                px, py = pad * (x2 - x1), pad * (y2 - y1)
                mask[max(int(y1 - py), 0):int(y2 + py) + 1, max(int(x1 - px), 0):int(x2 + px) + 1] = 0
    p0 = cv2.goodFeaturesToTrack(prev_gray, max_pts, 0.005, 7, mask=mask, blockSize=7)
    if p0 is None or len(p0) < 8:
        return np.zeros((0, 2)), np.zeros((0, 2))
    lk = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    if H_pred is not None:
        init = cv2.perspectiveTransform(p0.astype(np.float32), H_pred).astype(np.float32)
        p1, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, p0, init, flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **lk)
    else:
        p1, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, p0, None, **lk)
    p0r, st2, _ = cv2.calcOpticalFlowPyrLK(gray, prev_gray, p1, None, **lk)
    ok = (st[:, 0] == 1) & (st2[:, 0] == 1) & (np.linalg.norm(p0 - p0r, axis=2)[:, 0] < 0.8)
    return p0[ok, 0], p1[ok, 0]


def fit_frame(dt, theta0, C, P3, width, height, boxes=None, N2=None, taus=(24.0, 10.0, 5.0), min_px=2.0,
              flow=None, sigma_flow=1.5, w_lines=1.0, roll_sigma_deg=None, roll_ref=None):
    """Ajusta (yaw, tilt, roll, log f) alineando el modelo con las líneas y, si se da `flow`
    = (theta_prev, x_prev, x_cur), respetando el movimiento de los puntos del fondo entre frames.
    Solo usa los puntos de línea con al menos `min_px` de grosor aparente (las demás no se detectan).
    `roll_sigma_deg`: *prior* suave del roll en torno a `roll_ref` (por defecto, el de partida). Con pocas líneas y casi paralelas
    el roll queda mal fijado, y un móvil en trípode está casi nivelado."""
    uv0, z0 = _project(theta0, C, P3, width, height)
    m = 40
    vis = (z0 > 1.0) & (uv0[:, 0] > -m) & (uv0[:, 0] < width + m) & (uv0[:, 1] > -m) & (uv0[:, 1] < height + m)
    if N2 is not None:
        vis &= line_thickness_px(theta0, C, P3, N2, width, height) >= min_px
    if boxes is not None and len(boxes):
        b = np.asarray(boxes).reshape(-1, 4)
        b = b[np.isfinite(b[:, 0])]
        inside = ((uv0[:, None, 0] >= b[None, :, 0]) & (uv0[:, None, 0] <= b[None, :, 2]) &
                  (uv0[:, None, 1] >= b[None, :, 1]) & (uv0[:, None, 1] <= b[None, :, 3])).any(1)
        vis &= ~inside
    P = P3[vis]
    has_flow = flow is not None and len(flow[1]) >= 8
    if len(P) < 30 and not has_flow:
        return theta0, {"ok": False, "n": int(len(P))}
    if has_flow:
        th_prev, xa, xb = flow
        xa_h = np.concatenate([xa, np.ones((len(xa), 1))], 1)
    wl = w_lines / np.sqrt(max(len(P), 1))
    wf = 1.0 / np.sqrt(max(len(flow[1]), 1)) if has_flow else 0.0
    theta = np.array(theta0, float)
    r_ref = theta0[2] if roll_ref is None else roll_ref
    for tau in taus:
        D = np.minimum(dt, tau)

        def res(th):
            out = []
            if len(P):
                uv, z = _project(th, C, P, width, height)
                r = map_coordinates(D, [uv[:, 1], uv[:, 0]], order=1, mode="constant", cval=tau)
                out.append(wl * np.where(z > 1.0, r, tau) / tau)
            if has_flow:
                q = xa_h @ homography_between(th_prev, th, width, height).T
                out.append(wf * ((q[:, :2] / q[:, 2:3]) - xb).ravel() / sigma_flow)
            if roll_sigma_deg:
                out.append([(th[2] - r_ref) / np.radians(roll_sigma_deg)])
            return np.concatenate(out)

        sol = least_squares(res, theta, x_scale=[0.01, 0.01, 0.01, 0.01], diff_step=[2e-4] * 4,
                            loss="soft_l1", f_scale=0.05, max_nfev=200)
        theta = sol.x
    info = {"ok": True, "n": int(len(P))}
    if len(P):
        uv, z = _project(theta, C, P, width, height)
        r = map_coordinates(dt, [uv[:, 1], uv[:, 0]], order=1, mode="constant", cval=99)
        info.update(inliers=float((r < 2.0).mean()), res_med_px=float(np.median(r)))
    if has_flow:
        q = xa_h @ homography_between(flow[0], theta, width, height).T
        info["flujo_med_px"] = float(np.median(np.linalg.norm(q[:, :2] / q[:, 2:3] - flow[2], axis=1)))
        info["n_flujo"] = int(len(flow[1]))
    return theta, info


def init_search(dt, theta0, C, P3, N2, width, height, boxes=None, step_deg=1.0, step_zoom=0.03, top=4,
                scorer=None, roll_sigma_deg=1.0):
    """Primer frame: el ajuste por líneas tiene mínimos locales (líneas casi periódicas). Se prueban
    81 arranques alrededor de `theta0` y se queda el que más puntos del modelo pone sobre líneas."""
    import itertools
    d, z = np.radians(step_deg), step_zoom
    cands = []
    for dy, dt_, dr, dz in itertools.product((-d, 0, d), (-d, 0, d), (-d, 0, d), (-z, 0, z)):
        th = np.asarray(theta0, float) + [dy, dt_, dr, np.log1p(dz)]
        t1, info = fit_frame(dt, th, C, P3, width, height, boxes, N2, taus=(24.0, 10.0), roll_sigma_deg=roll_sigma_deg,
                             roll_ref=theta0[2])
        if info["ok"]:
            cands.append((info.get("inliers", 0) * info["n"], t1))
    cands.sort(key=lambda c: -c[0])
    best = None
    for _, t1 in cands[:top]:
        t2, info = fit_frame(dt, t1, C, P3, width, height, boxes, N2, taus=(10.0, 5.0), roll_sigma_deg=roll_sigma_deg,
                             roll_ref=theta0[2])
        # «puntos sobre líneas» favorece abrir el zoom (se ven más puntos): con `scorer`, F simétrica
        score = scorer(t2) if scorer is not None else info.get("inliers", 0) * info["n"]
        if best is None or score > best[0]:
            best = (score, t2, info)
    if best is None:
        return np.asarray(theta0, float), {"ok": False, "n": 0}
    return best[1], best[2]


class Scorer:
    """Puntuación global de una pose, sin optimizar: F1 entre «puntos del modelo que caen sobre líneas
    detectadas» (precisión) y «píxeles de línea detectada que caen cerca del modelo dibujado»
    (exhaustividad). La precisión sola premia los zooms cerrados sobre una única línea, y la
    exhaustividad sola los planos abiertos con el modelo comprimido: juntas no."""

    def __init__(self, mask, C, P3, N2, polys, width, height, scale=4, tol=3.0, boxes=None, max_px=3000):
        self.C, self.P3, self.N2, self.w, self.h = C, P3, N2, width, height
        self.s, self.tol = scale, tol
        self.P3m, self.starts = polys
        self.ws, self.hs = int(np.ceil(width / scale)), int(np.ceil(height / scale))
        small = cv2.resize(mask.astype(np.float32), (self.ws, self.hs), interpolation=cv2.INTER_AREA) > 0
        self.dt = np.minimum(distance_map(small), tol)
        ys, xs = np.nonzero(small)
        if len(xs) > max_px:
            k = np.random.default_rng(0).choice(len(xs), max_px, replace=False)
            xs, ys = xs[k], ys[k]
        self.px = (ys, xs)
        self.boxes = None if boxes is None or not len(boxes) else np.asarray(boxes).reshape(-1, 4)

    def precision(self, theta):
        uv, z = _project(theta, self.C, self.P3, self.w, self.h)
        vis = (z > 1.0) & (uv[:, 0] >= 0) & (uv[:, 0] < self.w) & (uv[:, 1] >= 0) & (uv[:, 1] < self.h)
        vis &= line_thickness_px(theta, self.C, self.P3, self.N2, self.w, self.h) >= 2.0
        if self.boxes is not None:
            b = self.boxes
            inside = ((uv[:, None, 0] >= b[None, :, 0]) & (uv[:, None, 0] <= b[None, :, 2]) &
                      (uv[:, None, 1] >= b[None, :, 1]) & (uv[:, None, 1] <= b[None, :, 3])).any(1)
            vis &= ~inside
        if vis.sum() < 30:
            return 0.0, int(vis.sum())
        q = uv[vis] / self.s
        d = map_coordinates(self.dt, [q[:, 1], q[:, 0]], order=1, mode="nearest")
        return float(np.mean(1 - d / self.tol)), int(vis.sum())

    def recall(self, theta):
        if not len(self.px[0]):
            return 0.0
        uv, z = _project(theta, self.C, self.P3m, self.w, self.h)
        ok = z > 1.0
        img = np.zeros((self.hs, self.ws), np.uint8)
        q = np.round(np.clip(uv / self.s, -1e5, 1e5)).astype(np.int32)
        lines = []
        for a, b in zip(self.starts, np.r_[self.starts[1:], len(q)]):
            seg_ok = ok[a:b]
            if seg_ok.all():
                lines.append(q[a:b])
            elif seg_ok.any():
                lines.append(q[a:b][seg_ok])
        cv2.polylines(img, lines, False, 255, 1)
        d = np.minimum(cv2.distanceTransform(255 - img, cv2.DIST_L2, 3)[self.px], self.tol)
        return float(np.mean(1 - d / self.tol))

    def __call__(self, theta):
        p, n = self.precision(theta)
        if p <= 0:
            return 0.0
        r = self.recall(theta)
        return 2 * p * r / (p + r + 1e-9)


def global_search(img_mask, theta_ref, C, P3, N2, polys, width, height, boxes=None, yaw_deg=30.0,
                  tilt_deg=3.0, zoom=(0.6, 1.4), top=12, dt=None, roll_sigma_deg=1.0):
    """Relocalización: rejilla amplia de yaw, tilt y zoom alrededor de `theta_ref` puntuada con `Scorer`
    a 1/8 de resolución, y ajuste fino de los mejores. Para arrancar sin clic o tras perderse."""
    sc = Scorer(img_mask, C, P3, N2, polys, width, height, scale=8, tol=3.0, boxes=boxes)
    f = np.exp(theta_ref[3])
    step = 8 * 3.0 / f                                   # un tol de la rejilla gruesa, en radianes
    yaws = theta_ref[0] + np.arange(-np.radians(yaw_deg), np.radians(yaw_deg) + 1e-9, step)
    tilts = theta_ref[1] + np.arange(-np.radians(tilt_deg), np.radians(tilt_deg) + 1e-9, step)
    zs = theta_ref[3] + np.arange(np.log(zoom[0]), np.log(zoom[1]) + 1e-9, 8 * 3.0 / (width / 2))
    cands = []
    for y in yaws:
        for t in tilts:
            for z in zs:
                th = np.array([y, t, theta_ref[2], z])
                cands.append((sc(th), th))
    cands.sort(key=lambda c: -c[0])
    # diversidad: no refinar dos candidatos casi iguales
    sel = []
    for s, th in cands:
        if s <= 0 or len(sel) >= top:
            break
        if all(np.abs(th[:2] - o[:2]).max() > 2 * step or abs(th[3] - o[3]) > 0.1 for _, o in sel):
            sel.append((s, th))
    if dt is None:
        dt = distance_map(img_mask)
    fine = Scorer(img_mask, C, P3, N2, polys, width, height, scale=2, tol=2.0, boxes=boxes)
    best = None
    for _, th in sel:
        t1, info = fit_frame(dt, th, C, P3, width, height, boxes, N2, taus=(24.0, 10.0, 5.0), roll_sigma_deg=roll_sigma_deg,
                             roll_ref=theta_ref[2])
        if not info["ok"]:
            continue
        F = fine(t1)
        if best is None or F > best[0]:
            best = (F, t1, info)
    if best is None:
        return np.asarray(theta_ref, float), {"ok": False, "n": 0, "F": 0.0, "candidatos": len(cands)}
    best[2].update(F=best[0], candidatos=len(cands))
    return best[1], best[2]


def calibrate_sequence(frames, C, theta_init, pitch, width, height, boxes_per_frame=None, work_width=960,
                       **kw):
    """Calibra a `work_width` px de ancho como mucho (los umbrales en píxeles del ajuste, del flujo y de
    la detección de líneas están pensados para ~960 px) y devuelve la focal a la resolución original."""
    s = min(1.0, work_width / width)
    if s >= 1.0:
        return _calibrate_sequence(frames, C, theta_init, pitch, width, height, boxes_per_frame, **kw)
    ws, hs = int(round(width * s)), int(round(height * s))
    small = (cv2.resize(img, (ws, hs), interpolation=cv2.INTER_AREA) for img in frames)
    boxes = None if boxes_per_frame is None else [np.asarray(b, float) * s for b in boxes_per_frame]
    th0 = np.array(theta_init, float)
    th0[3] += np.log(ws / width)
    thetas, infos = _calibrate_sequence(small, C, th0, pitch, ws, hs, boxes, **kw)
    thetas = thetas.copy()
    thetas[:, 3] -= np.log(ws / width)
    return thetas, infos


def _calibrate_sequence(frames, C, theta_init, pitch, width, height, boxes_per_frame=None, damping=0.6,
                        use_flow=True, w_lines=1.0, lost_inliers=0.12, lost_flow_px=2.0, init="local",
                        relocalize=True, lost_F=0.3, roll_sigma_deg=1.0):
    """Sigue la cámara a lo largo de una secuencia de imágenes. Devuelve thetas (T,4) e info por frame.
    `init="global"`: el primer frame se busca en ±30° de yaw y zoom ×0,6–1,4 (sin clic preciso).
    `relocalize`: si tras la recuperación local la puntuación F sigue por debajo de `lost_F`, búsqueda
    global alrededor de la predicción."""
    P2, N2 = model_points(pitch)
    P3 = np.concatenate([P2, np.zeros((len(P2), 1))], 1)
    polys = model_polylines(pitch)
    thetas, infos = [], []
    prev, prev2, prev_gray, prev_boxes = np.array(theta_init, float), None, None, None
    for t, img in enumerate(frames):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        boxes = boxes_per_frame[t] if boxes_per_frame is not None else None
        pred = prev if prev2 is None else prev + damping * (prev - prev2)
        flow = None
        if use_flow and prev_gray is not None:
            xa, xb = track_features(prev_gray, gray, prev_boxes, H_pred=homography_between(prev, pred, width, height))
            flow = (prev, xa, xb)
        mask = line_mask(img, boxes)
        dt = distance_map(mask)
        scorer = Scorer(mask, C, P3, N2, polys, width, height, scale=2, tol=2.0, boxes=boxes)
        if t == 0:
            if init == "global":
                th, info = global_search(mask, pred, C, P3, N2, polys, width, height, boxes, dt=dt,
                                         roll_sigma_deg=roll_sigma_deg)
                info["relocalizado"] = True
            else:
                # sin prior de roll: el clic de arranque no sabe más del roll que las líneas
                th, info = init_search(dt, pred, C, P3, N2, width, height, boxes, scorer=scorer, roll_sigma_deg=None)
        else:
            th, info = fit_frame(dt, pred, C, P3, width, height, boxes, N2, taus=(10.0, 5.0), flow=flow,
                                 w_lines=w_lines)
            perdido = (info.get("inliers", 0) < lost_inliers and info.get("n", 0) >= 60) or \
                      info.get("flujo_med_px", 0) > lost_flow_px or (use_flow and info.get("n_flujo", 0) < 15)
            if perdido:
                motivo = [k for k, v in (("inliers", info.get("inliers", 0) < lost_inliers and info.get("n", 0) >= 60),
                                         ("flujo", info.get("flujo_med_px", 0) > lost_flow_px),
                                         ("pocos_puntos_flujo", use_flow and info.get("n_flujo", 0) < 15)) if v]
                # recuperación: búsqueda amplia alrededor de la predicción, sin flujo
                th2, info2 = init_search(dt, pred, C, P3, N2, width, height, boxes, step_deg=2.0, step_zoom=0.06,
                                         scorer=scorer, roll_sigma_deg=roll_sigma_deg)
                F_loc = scorer(th) if info["ok"] else 0.0
                F2 = scorer(th2) if info2.get("ok") else 0.0
                if F2 > F_loc:
                    th, info, F_loc = th2, info2, F2
                info["recuperado"] = True
                info["motivo"] = motivo
                if relocalize and F_loc < lost_F:
                    th3, info3 = global_search(mask, pred, C, P3, N2, polys, width, height, boxes, dt=dt,
                                               roll_sigma_deg=roll_sigma_deg)
                    if info3.get("F", 0) > F_loc + 0.05:
                        th, info = th3, info3
                        info["relocalizado"] = True
        if info["ok"]:
            info["F"] = scorer(th)
        if not info["ok"]:
            th = pred
            info["usado"] = "prediccion"
        thetas.append(th)
        infos.append(info)
        prev2, prev, prev_gray, prev_boxes = prev, th, gray, boxes
    return np.array(thetas), infos


def best_start_frame(load, boxes_per_frame, n_max=60, stride=5):
    """Frame de arranque: el de más píxeles de línea entre los primeros `n_max` (cada `stride`). Un
    frame con solo discontinuas paralelas deja la pose casi libre; uno con líneas cruzadas, no."""
    best, k_best = -1, 0
    for k in range(0, n_max, stride):
        img = load(k)
        if img is None:
            break
        b = boxes_per_frame[k] if boxes_per_frame is not None else None
        n = int(line_mask(img, b).sum())
        if n > best:
            best, k_best = n, k
    return k_best


def calibrate_bidirectional(load, T, k0, C, theta_k0, pitch, width, height, boxes_per_frame=None, **kw):
    """Arranca en el frame `k0` (pose aproximada `theta_k0`) y sigue hacia delante y hacia atrás."""
    bx = (lambda idx: None) if boxes_per_frame is None else (lambda idx: [boxes_per_frame[i] for i in idx])
    fwd = list(range(k0, T))
    th_f, inf_f = calibrate_sequence((load(i) for i in fwd), C, theta_k0, pitch, width, height, bx(fwd), **kw)
    if k0 == 0:
        return th_f, inf_f
    bwd = list(range(k0, -1, -1))
    kw_b = {k: v for k, v in kw.items() if k != "init"}
    th_b, inf_b = calibrate_sequence((load(i) for i in bwd), C, th_f[0], pitch, width, height, bx(bwd), **kw_b)
    return np.concatenate([th_b[::-1][:-1], th_f]), inf_b[::-1][:-1] + inf_f


def theta_from_cam(cam: CameraTrack, f):
    fx = (cam.width / 2) / np.tan(cam.hfov[f] / 2)
    return np.array([cam.yaw[f], cam.tilt[f], cam.roll[f], np.log(fx)])


def cam_from_thetas(thetas, C, width, height):
    fx = np.exp(thetas[:, 3])
    return CameraTrack(center=np.asarray(C, float), yaw=thetas[:, 0], tilt=thetas[:, 1], roll=thetas[:, 2],
                       hfov=2 * np.arctan((width / 2) / fx), width=width, height=height)


# ----------------------------------------------------------------------------- evaluación en el render
def ground_error(cam_gt, cam_est, sim, gt, f):
    """Error (m) en el suelo de los pies de los jugadores visibles: imagen (cámara real) → campo (estimada)."""
    ids = np.nonzero(np.isfinite(gt.visible[f, :, 0]))[0]
    if not len(ids):
        return np.zeros(0)
    P = np.concatenate([sim.pos[f, ids, :2], np.zeros((len(ids), 1))], 1)
    uv, z = cam_gt.project(f, P)
    ok = z > 0
    g = cam_est.image_to_ground(f, uv[ok])
    return np.linalg.norm(g - P[ok, :2], axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("render_dir")
    ap.add_argument("--frames", default="frames_movil")
    ap.add_argument("--dets", default=None, help="detecciones (npy) para tapar a los jugadores; por defecto las cajas GT")
    ap.add_argument("--center-err", type=float, default=0.5, help="error (m) del centro de la cámara")
    ap.add_argument("--init-err-deg", type=float, default=1.0, help="error del primer frame (como un clic a mano)")
    ap.add_argument("--init-err-zoom", type=float, default=0.02, help="error relativo del zoom inicial (σ)")
    ap.add_argument("--init-yaw-deg", type=float, default=0.0,
                    help="error extra de yaw (σ) del arranque: hacia dónde apunta el móvil, sin clic")
    ap.add_argument("--init", default="local", choices=["local", "global"],
                    help="global: busca el primer frame en ±30° de yaw y zoom ×0,6–1,4 (sin clic preciso)")
    ap.add_argument("--sin-relocalizar", action="store_true", help="sin búsqueda global al perderse")
    ap.add_argument("--roll-sigma", type=float, default=1.0,
                    help="prior del roll (grados) en recuperaciones y búsquedas globales; 0 = sin prior")
    ap.add_argument("--frame-inicial", default="0",
                    help="frame del clic de arranque: número, o auto = el de más líneas de los primeros 2 s")
    ap.add_argument("--n", type=int, default=None, help="solo los primeros N frames")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    from rucksim.boxsim.render import BoxGT
    from rucksim.tactical.sim import SimResult
    from .run import perturb_camera
    rd = Path(a.render_dir)
    cam = CameraTrack.load(rd / "camera.npz")
    sim = SimResult.load(rd)
    gt = BoxGT.load(rd / "boxes.npz")
    files = sorted((rd / a.frames).glob("*.png"))[: a.n]
    T = len(files)
    rng = np.random.default_rng(0)
    C = np.asarray(cam.center, float) + rng.normal(0, a.center_err, 3) * [1, 1, 0.3]
    err0 = np.r_[np.radians(rng.normal(0, a.init_err_deg, 3)), np.log1p(rng.normal(0, a.init_err_zoom))]
    err0[0] += np.radians(rng.normal(0, a.init_yaw_deg)) if a.init_yaw_deg else 0.0
    if a.dets:
        D = np.load(rd / a.dets)
        boxes = [D[D[:, 0] == f, 1:5] for f in range(T)]
    else:
        boxes = [gt.visible[f][np.isfinite(gt.visible[f, :, 0])] for f in range(T)]

    def load(i):
        return cv2.imread(str(files[i])) if 0 <= i < T else None

    k0 = best_start_frame(load, boxes, n_max=min(T, int(2 * sim.fps))) if a.frame_inicial == "auto" \
        else int(a.frame_inicial)
    th0 = theta_from_cam(cam, k0) + err0
    kw = dict(relocalize=not a.sin_relocalizar, roll_sigma_deg=a.roll_sigma or None)
    thetas, infos = calibrate_bidirectional(load, T, k0, C, th0, sim.pitch, cam.width, cam.height, boxes,
                                            init=a.init, **kw)
    centro = {"error_m": float(np.linalg.norm(C - cam.center)), "error_altura_m": float(C[2] - cam.center[2])}
    est = cam_from_thetas(thetas, C, cam.width, cam.height)
    sim_err = perturb_camera(cam, seed=7)       # lo que suponía el laboratorio (σ 0,25°)
    gt_th = np.stack([theta_from_cam(cam, f) for f in range(T)])
    ang = np.degrees(np.abs(thetas[:, :3] - gt_th[:, :3]))
    zoom = np.abs(np.exp(thetas[:, 3] - gt_th[:, 3]) - 1)
    ge = np.concatenate([ground_error(cam, est, sim, gt, f) for f in range(T)])
    gs = np.concatenate([ground_error(cam, sim_err, sim, gt, f) for f in range(T)])
    res = {"frames": T, "error_angular_deg": {"yaw_mediana": float(np.median(ang[:, 0])),
                                               "tilt_mediana": float(np.median(ang[:, 1])),
                                               "roll_mediana": float(np.median(ang[:, 2])),
                                               "p90_max_ejes": float(np.percentile(ang.max(1), 90))},
           "error_zoom_mediana": float(np.median(zoom)),
           "error_suelo_m": {"mediana": float(np.median(ge)), "p90": float(np.percentile(ge, 90))},
           "error_suelo_m_ruido_simulado_lab": {"mediana": float(np.median(gs)), "p90": float(np.percentile(gs, 90))},
           "frames_con_prediccion": int(sum(i.get("usado") == "prediccion" for i in infos)),
           "frames_recuperados": int(sum(bool(i.get("recuperado")) for i in infos)),
           "frames_relocalizados": int(sum(bool(i.get("relocalizado")) for i in infos)),
           "F_mediana": float(np.median([i.get("F", 0) for i in infos])),
           "frames_bien_1m": float(np.mean([np.median(e) < 1.0 if len(e) else True
                                           for e in (ground_error(cam, est, sim, gt, f) for f in range(T))])),
           "centro": centro,
           "init": a.init, "frame_inicial": int(k0), "error_inicial_deg": float(np.degrees(np.abs(err0[:3]).max())),
           "error_inicial_zoom": float(abs(np.exp(err0[3]) - 1)),
           "inliers_mediana": float(np.median([i.get("inliers", 0) for i in infos]))}
    print(json.dumps(res, indent=1))
    est.save(rd / "camera_lineas.npz")
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
