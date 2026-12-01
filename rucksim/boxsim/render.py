"""Proyección y rasterizado de cuerpos aproximados → cajas visibles, completas y visibilidad.

Rasteriza un búfer de identidades (algoritmo del pintor, de lejos a cerca) a escala reducida
y calcula, para cada agente y frame:
  - bbox_amodal: caja del cuerpo completo proyectado (recortada a la imagen)
  - bbox_visible: caja de los píxeles visibles (política "solo parte visible")
  - vis: píxeles visibles / píxeles del cuerpo dentro de la imagen (oclusión)
  - in_frame: fracción de la caja completa que cae dentro de la imagen (truncado)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..camera.model import CameraTrack
from ..tactical.sim import SimResult
from .bodies import body_boxes


@dataclass
class BoxGT:
    amodal: np.ndarray      # (T, N, 4) x1 y1 x2 y2 en píxeles de la imagen completa (nan si no está)
    visible: np.ndarray     # (T, N, 4)
    vis: np.ndarray         # (T, N) 0..1
    in_frame: np.ndarray    # (T, N) 0..1
    area: np.ndarray        # (T, N) píxeles visibles (a resolución completa)
    width: int
    height: int

    def save(self, path: str | Path):
        np.savez_compressed(path, amodal=self.amodal, visible=self.visible, vis=self.vis,
                            in_frame=self.in_frame, area=self.area, size=np.array([self.width, self.height]))

    @classmethod
    def load(cls, path: str | Path) -> "BoxGT":
        z = np.load(path)
        return cls(amodal=z["amodal"], visible=z["visible"], vis=z["vis"], in_frame=z["in_frame"],
                   area=z["area"], width=int(z["size"][0]), height=int(z["size"][1]))

    def present(self, min_vis: float = 0.1, min_area: float = 40.0) -> np.ndarray:
        """Máscara (T, N) de objetos que deben tener caja según la política de etiquetado."""
        return (self.vis >= min_vis) & (self.area >= min_area) & np.isfinite(self.visible[..., 0])


def _clip_pts(pts, lim=1e5):
    return np.clip(pts, -lim, lim)


def render_boxes(sim: SimResult, cam: CameraTrack, scale: float = 0.5) -> BoxGT:
    T, N = sim.n_frames, sim.n_agents
    W, H = cam.width, cam.height
    w, h = int(round(W * scale)), int(round(H * scale))
    amodal = np.full((T, N, 4), np.nan, np.float32)
    visible = np.full((T, N, 4), np.nan, np.float32)
    vis = np.zeros((T, N), np.float32)
    infr = np.zeros((T, N), np.float32)
    area = np.zeros((T, N), np.float32)
    heights = np.array([a["height"] for a in sim.agents])
    builds = np.array([a["build"] for a in sim.agents])
    idbuf = np.zeros((h, w), np.int16)
    for f in range(T):
        idbuf[:] = 0
        polys = {}
        depths = {}
        for i in range(N):
            corners = body_boxes(sim.pose[f, i], heights[i], builds[i], sim.speed[f, i], sim.heading[f, i],
                                 sim.pos[f, i])
            uv, dep = cam.project(f, corners.reshape(-1, 3))
            if (dep < 0.5).any():
                continue
            uv = uv.reshape(corners.shape[0], 8, 2)
            x1, y1 = uv[..., 0].min(), uv[..., 1].min()
            x2, y2 = uv[..., 0].max(), uv[..., 1].max()
            if x2 < 0 or y2 < 0 or x1 >= W or y1 >= H:
                continue
            full_area = (x2 - x1) * (y2 - y1)
            cx1, cy1, cx2, cy2 = max(x1, 0), max(y1, 0), min(x2, W - 1), min(y2, H - 1)
            infr[f, i] = (cx2 - cx1) * (cy2 - cy1) / max(full_area, 1e-6)
            amodal[f, i] = (cx1, cy1, cx2, cy2)
            hulls = [cv2.convexHull(_clip_pts(p * scale).astype(np.int32)) for p in uv]
            polys[i] = hulls
            depths[i] = float(dep.mean())
        order = sorted(polys, key=lambda k: -depths[k])
        for i in order:
            for hull in polys[i]:
                cv2.fillConvexPoly(idbuf, hull, i + 1)
        for i in order:
            bx1, by1, bx2, by2 = amodal[f, i] * scale
            ix1, iy1 = int(np.floor(bx1)), int(np.floor(by1))
            ix2, iy2 = min(int(np.ceil(bx2)) + 1, w), min(int(np.ceil(by2)) + 1, h)
            if ix2 <= ix1 or iy2 <= iy1:
                continue
            own = np.zeros((iy2 - iy1, ix2 - ix1), np.uint8)
            for hull in polys[i]:
                cv2.fillConvexPoly(own, hull - np.array([ix1, iy1], np.int32), 1)
            full = int(own.sum())
            crop = idbuf[iy1:iy2, ix1:ix2] == (i + 1)
            nvis = int(crop.sum())
            if full == 0:
                continue
            vis[f, i] = nvis / full
            area[f, i] = nvis / (scale * scale)
            if nvis > 0:
                ys, xs = np.nonzero(crop)
                visible[f, i] = ((xs.min() + ix1) / scale, (ys.min() + iy1) / scale,
                                 (xs.max() + ix1 + 1) / scale, (ys.max() + iy1 + 1) / scale)
    return BoxGT(amodal=amodal, visible=visible, vis=vis, in_frame=infr, area=area, width=W, height=H)
