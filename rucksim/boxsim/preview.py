"""Vídeo de previsualización desde la cámara virtual: líneas del campo, siluetas y cajas."""
from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np

from ..camera.model import CameraTrack
from ..tactical.enums import PHASE_NAMES, Kind
from ..tactical.sim import SimResult
from .bodies import body_boxes
from .render import BoxGT

TEAM_BGR = [(40, 40, 220), (220, 160, 30)]


def _draw_lines(img, cam, f, pitch, scale):
    for sg in pitch.line_segments():
        pts = np.linspace(sg["p0"], sg["p1"], 40)
        P = np.concatenate([pts, np.zeros((len(pts), 1))], 1)
        uv, dep = cam.project(f, P)
        for k in range(len(pts) - 1):
            if sg["dashed"] and k % 2:
                continue
            if dep[k] > 0.5 and dep[k + 1] > 0.5:
                a = tuple(int(v) for v in np.clip(uv[k] * scale, -1e4, 1e4))
                b = tuple(int(v) for v in np.clip(uv[k + 1] * scale, -1e4, 1e4))
                cv2.line(img, a, b, (235, 235, 235), 1, cv2.LINE_AA)


def render_preview(sim: SimResult, cam: CameraTrack, gt: BoxGT, out_path, dets=None, tracks=None,
                   scale=0.5, every=1, frames=None):
    W, H = int(cam.width * scale) // 2 * 2, int(cam.height * scale) // 2 * 2
    fps = sim.fps / every
    proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                             "-s", f"{W}x{H}", "-r", f"{fps}", "-i", "-", "-pix_fmt", "yuv420p",
                             "-c:v", "libx264", "-crf", "24", str(out_path)], stdin=subprocess.PIPE)
    heights = [a["height"] for a in sim.agents]
    builds = [a["build"] for a in sim.agents]
    rng_frames = range(0, sim.n_frames, every) if frames is None else frames
    for f in rng_frames:
        img = np.full((H, W, 3), (70, 135, 70), np.uint8)
        _draw_lines(img, cam, f, sim.pitch, scale)
        order = np.argsort([-np.linalg.norm(sim.pos[f, i] - cam.C(f)) for i in range(sim.n_agents)])
        for i in order:
            a = sim.agents[i]
            col = TEAM_BGR[a["team"]] if a["kind"] == Kind.PLAYER else (20, 20, 20)
            corners = body_boxes(sim.pose[f, i], heights[i], builds[i], sim.speed[f, i], sim.heading[f, i],
                                 sim.pos[f, i])
            uv, dep = cam.project(f, corners.reshape(-1, 3))
            if (dep < 0.5).any():
                continue
            for part in uv.reshape(-1, 8, 2):
                hull = cv2.convexHull(np.clip(part * scale, -1e4, 1e4).astype(np.int32))
                cv2.fillConvexPoly(img, hull, col, cv2.LINE_AA)
        if dets is not None:
            for d in dets[dets[:, 0] == f]:
                x1, y1, x2, y2 = (d[1:5] * scale).astype(int)
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 255) if d[5] >= 0.5 else (0, 140, 255), 1)
        if tracks is not None:
            for tr in tracks[tracks[:, 0] == f]:
                x1, y1, x2, y2 = (tr[2:6] * scale).astype(int)
                cv2.rectangle(img, (x1, y1), (x2, y2), (255, 255, 255), 1)
                cv2.putText(img, str(int(tr[1])), (x1, max(y1 - 2, 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                            (255, 255, 255), 1, cv2.LINE_AA)
        elif dets is None:
            for i in range(sim.n_agents):
                b = gt.visible[f, i]
                if not np.isfinite(b[0]) or gt.vis[f, i] < 0.1:
                    continue
                x1, y1, x2, y2 = (b * scale).astype(int)
                cv2.rectangle(img, (x1, y1), (x2, y2), (255, 255, 255), 1)
        txt = f"t={f / sim.fps:6.1f}s {PHASE_NAMES[int(sim.phase[f])]} hfov={np.degrees(cam.hfov[f]):.0f}"
        cv2.putText(img, txt, (6, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        proc.stdin.write(img.tobytes())
    proc.stdin.close()
    proc.wait()
    return Path(out_path)
