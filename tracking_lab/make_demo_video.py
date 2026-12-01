"""Vídeo de demostración: izquierda = etiquetas de verdad (CVAT), derecha = tracker con detector real.
Debajo, la vista cenital del campo de cada lado (posiciones en metros).

    python -m tracking_lab.make_demo_video outputs/render/partido_s0_f840 --out demo.mp4

Mejor cadena actual (clip a 1080p):

    python -m tracking_lab.make_demo_video outputs/render_1080/partido_s0_f840 --out demo.mp4 \
        --dets dets_m_gpu_1280.npy --cam lineas --equipo limpio --dorsal-reads dorsal_m_1280.npy
"""
from __future__ import annotations

import argparse
import subprocess
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from rucksim.boxsim.render import BoxGT
from rucksim.camera.model import CameraTrack
from rucksim.tactical.enums import PHASE_NAMES
from rucksim.tactical.sim import SimResult

from .run import perturb_camera, run_tracker
from .trackers.pitch_tracker import PitchTracker

TEAM_BGR = [(60, 60, 230), (230, 170, 40)]


def _palette(n=64, seed=3):
    rng = np.random.default_rng(seed)
    return [tuple(int(c) for c in rng.integers(60, 255, 3)) for _ in range(n)]


def _label(img, text, org, color, scale=0.4):
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = org
    cv2.rectangle(img, (x, y - h - 3), (x + w + 2, y + 1), (0, 0, 0), -1)
    cv2.putText(img, text, (x + 1, y - 1), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


class Minimap:
    """Campo visto desde arriba, con sus líneas."""

    def __init__(self, pitch, width, margin=4.0):
        self.hl, self.hw = pitch.hl + pitch.in_goal + margin, pitch.hw + margin
        self.k = width / (2 * self.hl)
        self.w, self.h = int(width), int(round(2 * self.hw * self.k)) // 2 * 2     # par (yuv420p)
        base = np.full((self.h, self.w, 3), (40, 110, 40), np.uint8)
        for sg in pitch.line_segments():
            p0, p1 = self.px(sg["p0"]), self.px(sg["p1"])
            if sg["dashed"]:
                n = int(np.linalg.norm(np.subtract(p1, p0)) // 8)
                for i in range(0, n, 2):
                    a = np.add(p0, np.subtract(p1, p0) * i / max(n, 1)).astype(int)
                    b = np.add(p0, np.subtract(p1, p0) * (i + 1) / max(n, 1)).astype(int)
                    cv2.line(base, tuple(a), tuple(b), (200, 200, 200), 1, cv2.LINE_AA)
            else:
                cv2.line(base, p0, p1, (230, 230, 230), 1, cv2.LINE_AA)
        self.base = base

    def px(self, xy):
        return int(round((xy[0] + self.hl) * self.k)), int(round((self.hw - xy[1]) * self.k))

    def canvas(self):
        return self.base.copy()

    def footprint(self, img, cam, f, color=(255, 255, 255)):
        poly = cam.ground_footprint(f)
        if poly is None:
            return
        pts = np.array([self.px(p) for p in poly], np.int32)
        over = img.copy()
        cv2.fillPoly(over, [pts], color)
        cv2.addWeighted(over, 0.12, img, 0.88, 0, dst=img)
        cv2.polylines(img, [pts], True, color, 1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("render_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dets", default="dets_yolo11s_frames_movil.npy")
    ap.add_argument("--calib", type=float, default=0.25, help="σ de calibración (tracker v3); negativo = v2")
    ap.add_argument("--cam", default="simulada", choices=["simulada", "lineas", "real"],
                    help="cámara del tracker: real con ruido simulado, estimada por las líneas o real exacta")
    ap.add_argument("--equipo", default="npy", choices=["npy", "limpio"],
                    help="equipo de cada detección: el guardado en el .npy o el clasificador limpio")
    ap.add_argument("--apariencia", action="store_true", help="usar histogramas de color en el tracker")
    ap.add_argument("--dorsal-reads", default=None, help="lecturas de dorsal (npy de `tracking_lab.dorsal read`)")
    ap.add_argument("--dorsal-thr", type=float, default=0.9)
    ap.add_argument("--panel", type=int, default=960, help="ancho de cada panel (px)")
    ap.add_argument("--titulo", default=None)
    a = ap.parse_args()
    rd = Path(a.render_dir)
    gt = BoxGT.load(rd / "boxes.npz")
    sim = SimResult.load(rd)
    cam = CameraTrack.load(rd / "camera.npz")
    cam_est = {"simulada": lambda: perturb_camera(cam, seed=7), "real": lambda: cam,
               "lineas": lambda: CameraTrack.load(rd / "camera_lineas.npz")}[a.cam]()
    T = gt.vis.shape[0]
    dets = np.load(rd / a.dets)
    files = sorted((rd / "frames_movil").glob("*.png"))
    if a.equipo == "limpio":
        from .team_classifier import fit_assign, region_features
        dets[:, 6], _ = fit_assign(dets, region_features(rd / "frames_movil", dets))
    if a.dorsal_reads:
        P = np.load(rd / a.dorsal_reads)
        ok = (P[:, 1] >= 0.5) & (P[:, 2] >= a.dorsal_thr)
        dets[:, 7] = np.where(ok, P[:, 0], -1)
    E = None
    if a.apariencia:
        from .eval_render import crops_for
        from .reid import hist_embed
        E = hist_embed(crops_for(rd / "frames_movil", dets))
    trk = PitchTracker(fps=sim.fps, nll_cost=True, lost_std_cap=4.0, app_weight=4.0 if a.apariencia else 0.0,
                       stitch=True, stitch_max_gap_s=15, stitch_app_min=0.5 if a.apariencia else 0.0,
                       calib_sigma_deg=a.calib if a.calib >= 0 else None)
    tracks = run_tracker(trk, dets, cam_est, T, emb=E)
    if a.dorsal_reads:
        from .identidad_dorsal import relabel_by_numbers
        tracks = relabel_by_numbers(tracks, dets)
    # equipo y dorsal de cada identidad final (mayoría de las lecturas de sus cajas)
    from .identidad_dorsal import reads_for_tracks
    r_team, r_num = reads_for_tracks(tracks, dets)
    ident = {}
    for tid in np.unique(tracks[:, 1]):
        m = tracks[:, 1] == tid
        tt = r_team[m][r_team[m] >= 0]
        team = int(np.bincount(tt).argmax()) if len(tt) and np.bincount(tt).max() / len(tt) > 0.7 else -1
        c = Counter(int(n) for n in r_num[m] if n >= 0)
        num = -1
        if c:
            n, k = c.most_common(1)[0]
            num = n if k >= 3 and k / sum(c.values()) >= 0.7 else -1
        ident[int(tid)] = (team, num)
    present = gt.present(0.1, 40.0 * gt.width * gt.height / (1920 * 1080))
    # el clasificador no sabe cuál es «A» y cuál «B» (en uso real lo dice el usuario): para el vídeo se
    # alinea con la verdad por mayoría
    from .trackers.kalman import iou_matrix
    agree = np.zeros(2)
    for k in range(0, T, 10):
        rows = tracks[tracks[:, 0] == k]
        ids = [i for i, ag in enumerate(sim.agents) if ag["kind"] == 0 and present[k, i]]
        if not len(rows) or not ids:
            continue
        iou = iou_matrix(rows[:, 2:6], gt.visible[k, ids])
        for n, r in enumerate(rows):
            j = int(iou[n].argmax())
            t = ident.get(int(r[1]), (-1, -1))[0]
            if iou[n, j] >= 0.5 and t >= 0:
                agree[int(t == sim.agents[ids[j]]["team"])] += 1
    if agree[0] > agree[1]:
        ident = {i: (1 - t if t >= 0 else t, n) for i, (t, n) in ident.items()}
    pal = _palette()
    s = a.panel / gt.width
    Wd, Hd = a.panel // 2 * 2, int(round(gt.height * s)) // 2 * 2
    mm = Minimap(sim.pitch, Wd)
    Ht = 30 + Hd + mm.h
    titulo = a.titulo or (f"Tracker: {Path(a.dets).stem.replace('dets_', '')} + campo v3 + cámara {a.cam}"
                          + (" + dorsal" if a.dorsal_reads else ""))
    proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                             "-s", f"{2 * Wd}x{Ht}", "-r", f"{sim.fps}", "-i", "-", "-pix_fmt", "yuv420p",
                             "-c:v", "libx264", "-crf", "23", str(a.out)], stdin=subprocess.PIPE)
    for k in range(T):
        img = cv2.resize(cv2.imread(str(files[k])), (Wd, Hd), interpolation=cv2.INTER_AREA)
        left, right = img.copy(), img.copy()
        mL, mR = mm.canvas(), mm.canvas()
        mm.footprint(mL, cam, k)
        mm.footprint(mR, cam_est, k)
        for i, ag in enumerate(sim.agents):
            if ag["kind"] != 0:
                continue
            col = TEAM_BGR[ag["team"]]
            p = mm.px(sim.pos[k, i, :2])
            cv2.circle(mL, p, 4 if present[k, i] else 2, col, -1 if present[k, i] else 1, cv2.LINE_AA)
            if present[k, i]:
                _label(mL, str(ag["number"]), (p[0] + 4, p[1] - 2), col, 0.33)
                x1, y1, x2, y2 = (gt.visible[k, i] * s).astype(int)
                th = 2 if gt.vis[k, i] >= 0.5 else 1
                cv2.rectangle(left, (x1, y1), (x2, y2), col, th)
                occ = "" if gt.vis[k, i] >= 0.5 else " occ"
                _label(left, f"{'AB'[ag['team']]}{ag['number']}{occ}", (x1, y1), col)
        rows = tracks[tracks[:, 0] == k]
        if len(rows):
            feet = np.c_[(rows[:, 2] + rows[:, 4]) / 2, rows[:, 5]]
            g = cam_est.image_to_ground(k, feet)
        for n, r in enumerate(rows):
            tid = int(r[1])
            team, num = ident.get(tid, (-1, -1))
            col = TEAM_BGR[team] if team >= 0 else pal[tid % len(pal)]
            x1, y1, x2, y2 = (r[2:6] * s).astype(int)
            cv2.rectangle(right, (x1, y1), (x2, y2), col, 2)
            txt = f"{'AB'[team] if team >= 0 else '?'}{num}" if num >= 0 else f"id {tid}"
            _label(right, txt, (x1, y1), col)
            if np.all(np.isfinite(g[n])):
                p = mm.px(g[n])
                cv2.circle(mR, p, 4, col, -1, cv2.LINE_AA)
                _label(mR, str(num) if num >= 0 else f"#{tid}", (p[0] + 4, p[1] - 2), col, 0.33)
        bar = np.zeros((30, 2 * Wd, 3), np.uint8)
        ph = PHASE_NAMES[int(sim.phase[k])]
        cv2.putText(bar, f"Verdad (CVAT: jugador + equipo + dorsal) | fase: {ph} | t={k / sim.fps:4.1f}s",
                    (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(bar, titulo, (Wd + 8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        frame = np.vstack([bar, np.hstack([left, right]), np.hstack([mL, mR])])
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    proc.wait()
    print("ok", a.out)


if __name__ == "__main__":
    main()
