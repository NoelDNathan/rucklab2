"""Modelo de ruido de un detector de jugadores, aplicado sobre las cajas visibles de verdad.

Reproduce los errores típicos en rugby: fallos con baja visibilidad o jugadores pequeños,
jugadores tumbados, cajas fusionadas en agrupaciones, vibración del borde, falsos positivos
(banquillo, público, árbitros), errores de equipo y lectura parcial de dorsales.
Los fallos están correlacionados en el tiempo (como en un detector real).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields

import numpy as np

from ..camera.model import CameraTrack
from ..tactical.enums import Kind, Pose
from ..tactical.sim import SimResult
from .render import BoxGT

# columnas de la matriz de detecciones
DET_COLS = ["frame", "x1", "y1", "x2", "y2", "score", "team", "number", "gt_id"]


@dataclass
class DetectorNoise:
    level: float = 1.0          # 0 = detector perfecto; 1 = por defecto; >1 más difícil
    vis50: float = 0.35         # visibilidad con 50 % de prob. de detección
    vis_slope: float = 12.0
    h50: float = 16.0           # altura visible (px) con 50 % de detección
    h_slope: float = 0.35
    ground_penalty: float = 0.45  # factor de prob. de detección para jugadores tumbados
    jitter: float = 0.04        # sigma relativa de los bordes de la caja
    merge_iou: float = 0.30     # solapamiento a partir del cual puede fusionar dos jugadores
    fp_rate: float = 0.6        # falsos positivos por frame (media)
    p_ref_detect: float = 0.4   # prob. de detectar a un árbitro como jugador
    team_err: float = 0.04
    p_number_read: float = 0.35
    number_min_h: float = 70.0  # altura (px) mínima para poder leer un dorsal
    number_misread: float = 0.1
    team_unknown: float = 0.0   # fracción de cajas sin equipo (clasificador con rechazo)
    pile_extra: float = 0.0     # cajas sobrantes en los montones (trozo de cuerpo o una caja para dos), por jugador
    #                             solapado y frame; persistentes en el tiempo. 0 = como antes (mismas secuencias)
    seed: int = 0

    @property
    def perfect(self) -> bool:
        return self.level <= 0


# Ajustado (2026-12-02) a YOLO11m a 1280 px sobre el clip de validación a 1080p: recall por visibilidad
# 0.30 / 0.63 / 0.87 / 0.97, precisión 0.98; equipo limpio con rechazo (decide ~74 %, acierta 98 %);
# dorsal leído en ~15 % de las cajas con un 93 % de acierto.
YOLO11M_1080 = dict(vis50=0.55, vis_slope=12.0, h_slope=0.03, fp_rate=0.25, p_ref_detect=0.15, jitter=0.03,
                    team_err=0.0, team_unknown=0.25, p_number_read=0.45, number_misread=0.07)


def noise_from_dict(d: dict) -> DetectorNoise:
    names = {f.name for f in fields(DetectorNoise)}
    return DetectorNoise(**{k: v for k, v in d.items() if k in names})


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def _iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def back_visible(sim: SimResult, cam: CameraTrack, f: int, i: int) -> bool:
    """¿Ve la cámara la espalda (dorsal) del jugador?"""
    to_p = sim.pos[f, i, :2] - cam.C(f)[:2]
    to_p /= np.linalg.norm(to_p) + 1e-9
    h = sim.heading[f, i]
    return float(np.cos(h) * to_p[0] + np.sin(h) * to_p[1]) > 0.3


def simulate_detections(sim: SimResult, cam: CameraTrack, gt: BoxGT, cfg: DetectorNoise,
                        min_vis: float = 0.1, min_area: float = 40.0) -> np.ndarray:
    """Devuelve una matriz (M, 9) con columnas DET_COLS. number=-1 si no se lee el dorsal."""
    rng = np.random.default_rng(cfg.seed)
    T, N = gt.vis.shape
    kinds = np.array([a["kind"] for a in sim.agents])
    teams = np.array([a["team"] for a in sim.agents])
    numbers = np.array([a["number"] for a in sim.agents])
    present = gt.present(min_vis, min_area)
    out = []
    if cfg.perfect:
        for f in range(T):
            for i in np.nonzero(present[f] & (kinds == Kind.PLAYER))[0]:
                b = gt.visible[f, i]
                num = numbers[i] if back_visible(sim, cam, f, i) and (b[3] - b[1]) > cfg.number_min_h else -1
                out.append([f, *b, 1.0, teams[i], num, i])
        return np.array(out, np.float32).reshape(-1, len(DET_COLS))

    L = cfg.level
    # ruido lento por agente (AR(1)): fallos correlacionados en el tiempo
    ar = np.zeros(N)
    alpha = np.exp(-1.0 / (0.5 * sim.fps))
    pair_u = rng.random((N, N))
    rng_x = np.random.default_rng(cfg.seed + 7919)   # generador aparte: con pile_extra = 0 nada cambia
    ar_x = np.zeros(N)
    W, H = gt.width, gt.height
    for f in range(T):
        ar = alpha * ar + np.sqrt(1 - alpha ** 2) * rng.normal(0, 1, N)
        dets = []
        for i in np.nonzero(present[f])[0]:
            b = gt.visible[f, i]
            bh = b[3] - b[1]
            logit = (cfg.vis_slope * (gt.vis[f, i] - cfg.vis50 * L) + cfg.h_slope * (bh - cfg.h50 * L)) / 2
            p = _sig(logit + 0.8 * ar[i] * L)
            if sim.pose[f, i] == Pose.GROUND:
                p *= cfg.ground_penalty ** L
            if kinds[i] != Kind.PLAYER:
                p *= cfg.p_ref_detect
            u = rng.random()
            if u < p:
                score = float(np.clip(0.45 + 0.55 * p + rng.normal(0, 0.08), 0.05, 0.99))
            elif u < p + 0.5 * (1 - p) * gt.vis[f, i]:
                score = float(rng.uniform(0.1, 0.45))   # detección de baja confianza (útil para ByteTrack)
            else:
                continue
            bw = b[2] - b[0]
            jit = rng.normal(0, cfg.jitter * L, 4) * np.array([bw, bh, bw, bh])
            box = b + jit
            if kinds[i] == Kind.PLAYER:
                err = cfg.team_err + 0.3 * (1 - gt.vis[f, i])
                team = teams[i] if rng.random() > err * L else 1 - teams[i]
                if rng.random() < cfg.team_unknown * (1.5 - 0.5 * gt.vis[f, i]):
                    team = -1
            else:
                team = int(rng.integers(0, 2))
            num = -1
            if kinds[i] == Kind.PLAYER and bh > cfg.number_min_h and back_visible(sim, cam, f, i):
                pr = cfg.p_number_read * min(1.0, (bh - cfg.number_min_h) / 60.0 + 0.3) * gt.vis[f, i]
                if rng.random() < pr:
                    num = numbers[i] if rng.random() > cfg.number_misread else int(rng.integers(1, 16))
            dets.append([f, *box, score, team, num, i if kinds[i] == Kind.PLAYER else -1])
        # fusión de jugadores muy solapados (persistente mientras dure el solape)
        merged = set()
        for a in range(len(dets)):
            for b in range(a + 1, len(dets)):
                if a in merged or b in merged:
                    continue
                ia, ib = int(dets[a][8]), int(dets[b][8])
                if ia < 0 or ib < 0:
                    continue
                thr = cfg.merge_iou * (1 + pair_u[min(ia, ib), max(ia, ib)]) / max(L, 1e-3)
                if _iou(dets[a][1:5], dets[b][1:5]) > thr:
                    keep, drop = (a, b) if (dets[a][4] - dets[a][2]) >= (dets[b][4] - dets[b][2]) else (b, a)
                    da, db = dets[keep], dets[drop]
                    da[1:5] = [min(da[1], db[1]), min(da[2], db[2]), max(da[3], db[3]), max(da[4], db[4])]
                    da[5] = max(da[5], db[5])
                    merged.add(drop)
        dets = [d for k, d in enumerate(dets) if k not in merged]
        if cfg.pile_extra > 0:
            dets += _pile_extras(f, gt, present[f], cfg, L, rng_x, ar_x, alpha)
        # falsos positivos: público/banquillo junto a las bandas y objetos sueltos
        for _ in range(rng.poisson(cfg.fp_rate * L)):
            side = rng.choice([-1.0, 1.0])
            p3 = np.array([rng.uniform(-sim.pitch.hl - 5, sim.pitch.hl + 5),
                           side * (sim.pitch.hw + rng.uniform(2.0, 9.0)), 0.0])
            hh = rng.uniform(1.0, 1.8)
            uv, dep = cam.project(f, np.array([p3, p3 + [0, 0, hh]]))
            if (dep < 1).any():
                continue
            hpx = abs(uv[0, 1] - uv[1, 1])
            cx, by = uv[0]
            box = [cx - 0.2 * hpx, by - hpx, cx + 0.2 * hpx, by]
            if box[2] < 0 or box[0] >= W or box[3] < 0 or box[1] >= H:
                continue
            dets.append([f, *box, float(rng.uniform(0.15, 0.7)), int(rng.integers(0, 2)), -1, -1])
        out.extend(dets)
    arr = np.array(out, np.float32).reshape(-1, len(DET_COLS))
    arr[:, [1, 3]] = np.clip(arr[:, [1, 3]], 0, W - 1)
    arr[:, [2, 4]] = np.clip(arr[:, [2, 4]], 0, H - 1)
    keep = (arr[:, 3] - arr[:, 1] > 2) & (arr[:, 4] - arr[:, 2] > 2)
    return arr[keep]


def _pile_extras(f, gt, present_f, cfg, L, rng, ar, alpha):
    """Cajas sobrantes en los montones, como las de un detector real: un trozo del cuerpo (la mitad de arriba o la de
    abajo) o una caja que abarca a dos jugadores solapados. `ar` (AR(1), τ = 0,5 s) las hace persistentes."""
    ar *= alpha
    ar += np.sqrt(1 - alpha ** 2) * rng.normal(0, 1, len(ar))
    idx = np.nonzero(present_f)[0]
    if len(idx) < 2:
        return []
    B = gt.visible[f, idx]
    iw = np.clip(np.minimum(B[:, None, 2], B[None, :, 2]) - np.maximum(B[:, None, 0], B[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(B[:, None, 3], B[None, :, 3]) - np.maximum(B[:, None, 1], B[None, :, 1]), 0, None)
    area = (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1])
    ov = iw * ih / np.maximum(np.minimum(area[:, None], area[None]), 1e-6)
    np.fill_diagonal(ov, 0)
    base = np.log(cfg.pile_extra * L / (1 - min(cfg.pile_extra * L, 0.99)))
    out = []
    for a, i in enumerate(idx):
        j = int(ov[a].argmax())
        if ov[a, j] < 0.2 or rng.random() > _sig(base + 1.5 * ar[i]):
            continue
        b = B[a].copy()
        bw, bh = b[2] - b[0], b[3] - b[1]
        if rng.random() < 0.5:
            fr = rng.uniform(0.4, 0.7)
            box = [b[0], b[1], b[2], b[1] + fr * bh] if rng.random() < 0.6 else [b[0], b[3] - fr * bh, b[2], b[3]]
        else:
            c = B[j]
            box = [min(b[0], c[0]), min(b[1], c[1]), max(b[2], c[2]), max(b[3], c[3])]
        box = np.array(box) + rng.normal(0, cfg.jitter * L, 4) * np.array([bw, bh, bw, bh])
        out.append([f, *box, float(rng.uniform(0.3, 0.85)), int(rng.integers(0, 2)), -1, -1])
    return out


def noise_meta(cfg: DetectorNoise) -> dict:
    return asdict(cfg)
