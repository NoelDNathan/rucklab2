"""Vídeo de demostración: izquierda = etiquetas de verdad (CVAT), derecha = tracker con detector real.

    python -m tracking_lab.make_demo_video outputs/render/partido_s0_f840 --out demo.mp4
"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import cv2
import numpy as np

from rucksim.boxsim.render import BoxGT
from rucksim.camera.model import CameraTrack
from rucksim.tactical.enums import PHASE_NAMES
from rucksim.tactical.sim import SimResult

from .run import perturb_camera, run_tracker
from .trackers.pitch_tracker import PitchTracker


def _palette(n=64, seed=3):
    rng = np.random.default_rng(seed)
    return [tuple(int(c) for c in rng.integers(60, 255, 3)) for _ in range(n)]


def _label(img, text, org, color, scale=0.4):
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = org
    cv2.rectangle(img, (x, y - h - 3), (x + w + 2, y + 1), (0, 0, 0), -1)
    cv2.putText(img, text, (x + 1, y - 1), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("render_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dets", default="dets_yolo11s_frames_movil.npy")
    ap.add_argument("--calib", type=float, default=0.25, help="σ de calibración (tracker v3); negativo = v2")
    ap.add_argument("--apariencia", action="store_true", help="usar histogramas de color en el tracker")
    ap.add_argument("--titulo", default="Tracker: YOLO11n afinado + tracker de campo v3 + equipo por color")
    a = ap.parse_args()
    rd = Path(a.render_dir)
    gt = BoxGT.load(rd / "boxes.npz")
    sim = SimResult.load(rd)
    cam = CameraTrack.load(rd / "camera.npz")
    T = gt.vis.shape[0]
    dets = np.load(rd / a.dets)
    from .reid import H, W, hist_embed
    files = sorted((rd / "frames_movil").glob("*.png"))
    crops = []
    cache = {}
    for r in (dets if a.apariencia else []):
        f = int(r[0])
        if f not in cache:
            cache = {f: cv2.imread(str(files[f]))}
        x1, y1, x2, y2 = [int(round(v)) for v in r[1:5]]
        c = cache[f][max(y1, 0):max(y2, y1 + 2), max(x1, 0):max(x2, x1 + 2)]
        crops.append(cv2.resize(c, (W, H), interpolation=cv2.INTER_AREA))
    E = hist_embed(np.array(crops)) if a.apariencia else None
    trk = PitchTracker(fps=sim.fps, nll_cost=True, lost_std_cap=4.0, app_weight=4.0 if a.apariencia else 0.0,
                       stitch=True, stitch_max_gap_s=15, stitch_app_min=0.5 if a.apariencia else 0.0,
                       calib_sigma_deg=a.calib if a.calib >= 0 else None)
    tracks = run_tracker(trk, dets, perturb_camera(cam, seed=7), T, emb=E)
    present = gt.present(0.1, 40.0 * gt.width * gt.height / (1920 * 1080))
    team_bgr = [(60, 60, 230), (230, 170, 40)]
    pal = _palette()
    Wd, Hd = gt.width, gt.height
    proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                             "-s", f"{2 * Wd}x{Hd + 30}", "-r", f"{sim.fps}", "-i", "-", "-pix_fmt", "yuv420p",
                             "-c:v", "libx264", "-crf", "23", str(a.out)], stdin=subprocess.PIPE)
    for k in range(T):
        img = cv2.imread(str(files[k]))
        left, right = img.copy(), img.copy()
        for i, ag in enumerate(sim.agents):
            if ag["kind"] != 0 or not present[k, i]:
                continue
            x1, y1, x2, y2 = gt.visible[k, i].astype(int)
            col = team_bgr[ag["team"]]
            th = 2 if gt.vis[k, i] >= 0.5 else 1
            cv2.rectangle(left, (x1, y1), (x2, y2), col, th)
            occ = "" if gt.vis[k, i] >= 0.5 else " occ"
            _label(left, f"{'AB'[ag['team']]}{ag['number']}{occ}", (x1, y1), col)
        for r in tracks[tracks[:, 0] == k]:
            tid = int(r[1])
            x1, y1, x2, y2 = r[2:6].astype(int)
            col = pal[tid % len(pal)]
            cv2.rectangle(right, (x1, y1), (x2, y2), col, 2)
            _label(right, f"id {tid}", (x1, y1), col)
        bar = np.zeros((30, 2 * Wd, 3), np.uint8)
        ph = PHASE_NAMES[int(sim.phase[k])]
        cv2.putText(bar, f"Verdad (CVAT: jugador + equipo + dorsal) | fase: {ph} | t={k / sim.fps:4.1f}s",
                    (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(bar, a.titulo,
                    (Wd + 8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        frame = np.vstack([bar, np.hstack([left, right])])
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    proc.wait()
    print("ok", a.out)


if __name__ == "__main__":
    main()
