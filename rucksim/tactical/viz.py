"""Visualizador cenital (vista desde arriba) de una simulación táctica → mp4."""
from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np

from .enums import PHASE_NAMES, POSE_NAMES, Kind, Pose
from .sim import SimResult

TEAM_COLORS = [(40, 40, 220), (220, 160, 30)]   # BGR
OFFICIAL_COLOR = (30, 30, 30)


def _to_px(xy, pitch, scale, pad):
    x = (np.asarray(xy)[..., 0] + pitch.hl + pitch.in_goal) * scale + pad
    y = (pitch.hw - np.asarray(xy)[..., 1]) * scale + pad
    return np.stack([x, y], -1)


def draw_pitch(pitch, scale=8.0, pad=20):
    W = int((pitch.length + 2 * pitch.in_goal) * scale + 2 * pad) // 2 * 2
    H = int(pitch.width * scale + 2 * pad) // 2 * 2
    img = np.full((H, W, 3), (60, 140, 60), np.uint8)
    for sg in pitch.line_segments():
        p0 = tuple(int(v) for v in _to_px(sg["p0"], pitch, scale, pad))
        p1 = tuple(int(v) for v in _to_px(sg["p1"], pitch, scale, pad))
        cv2.line(img, p0, p1, (230, 230, 230), 1, cv2.LINE_AA)
    return img


def render_topdown(sim: SimResult, out_path: str | Path, scale=8.0, pad=20, every=1, camera=None):
    """Genera un mp4 cenital. `camera` (opcional): CameraTrack para dibujar su campo de visión."""
    out_path = Path(out_path)
    base = draw_pitch(sim.pitch, scale, pad)
    H, W = base.shape[:2]
    fps = sim.fps / every
    proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                             "-s", f"{W}x{H}", "-r", f"{fps}", "-i", "-", "-pix_fmt", "yuv420p",
                             "-c:v", "libx264", "-crf", "23", str(out_path)], stdin=subprocess.PIPE)
    for f in range(0, sim.n_frames, every):
        img = base.copy()
        if camera is not None:
            poly = camera.ground_footprint(f, sim.pitch)
            if poly is not None:
                pts = _to_px(poly, sim.pitch, scale, pad).astype(np.int32)
                ov = img.copy()
                cv2.fillPoly(ov, [pts], (90, 170, 90))
                img = cv2.addWeighted(ov, 0.5, img, 0.5, 0)
        for i, a in enumerate(sim.agents):
            p = _to_px(sim.pos[f, i, :2], sim.pitch, scale, pad)
            c = tuple(int(v) for v in p)
            col = TEAM_COLORS[a["team"]] if a["kind"] == Kind.PLAYER else OFFICIAL_COLOR
            pose = sim.pose[f, i]
            r = 5 if pose != Pose.GROUND else 7
            if pose == Pose.GROUND:
                cv2.ellipse(img, c, (8, 3), -np.degrees(sim.heading[f, i]), 0, 360, col, -1, cv2.LINE_AA)
            else:
                cv2.circle(img, c, r, col, -1, cv2.LINE_AA)
                if pose in (Pose.BENT, Pose.SCRUM, Pose.CROUCH, Pose.LIFTED):
                    cv2.circle(img, c, r + 2, (255, 255, 255), 1, cv2.LINE_AA)
            h = sim.heading[f, i]
            tip = (int(c[0] + 8 * np.cos(h)), int(c[1] - 8 * np.sin(h)))
            cv2.line(img, c, tip, (0, 0, 0), 1, cv2.LINE_AA)
            if a["kind"] == Kind.PLAYER:
                cv2.putText(img, str(a["number"]), (c[0] - 4, c[1] - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.3,
                            (255, 255, 255), 1, cv2.LINE_AA)
        b = _to_px(sim.ball[f, :2], sim.pitch, scale, pad)
        rb = 3 + int(sim.ball[f, 2] / 3)
        cv2.circle(img, (int(b[0]), int(b[1])), rb, (255, 255, 255), -1, cv2.LINE_AA)
        txt = f"t={f / sim.fps:6.1f}s  fase={PHASE_NAMES[int(sim.phase[f])]}  posesion={int(sim.possession[f])}"
        cv2.putText(img, txt, (pad, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        proc.stdin.write(img.tobytes())
    proc.stdin.close()
    proc.wait()
    return out_path
