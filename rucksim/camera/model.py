"""Modelo de cámara estenopeica (convención OpenCV: x derecha, y abajo, z hacia delante).

Coordenadas del mundo = coordenadas del campo (metros, z arriba).
yaw = 0 mira hacia +y (cruzando el campo desde la banda y<0); yaw > 0 gira hacia +x.
tilt > 0 mira hacia abajo.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


def look_rotation(yaw: float, tilt: float, roll: float = 0.0) -> np.ndarray:
    """Matriz R (mundo → cámara), filas = [derecha, abajo, delante] expresadas en el mundo."""
    f = np.array([np.sin(yaw) * np.cos(tilt), np.cos(yaw) * np.cos(tilt), -np.sin(tilt)])
    r = np.cross(f, [0.0, 0.0, 1.0])
    r /= np.linalg.norm(r)
    d = np.cross(f, r)
    if roll:
        c, s = np.cos(roll), np.sin(roll)
        r, d = c * r + s * d, -s * r + c * d
    return np.stack([r, d, f])


@dataclass
class CameraTrack:
    """Trayectoria de una cámara: centro fijo (trípode) y orientación/zoom por frame."""
    center: np.ndarray      # (3,) o (T,3)
    yaw: np.ndarray         # (T,)
    tilt: np.ndarray        # (T,)
    roll: np.ndarray        # (T,)
    hfov: np.ndarray        # (T,) radianes
    width: int = 1920
    height: int = 1080

    @property
    def n_frames(self) -> int:
        return len(self.yaw)

    def C(self, f: int) -> np.ndarray:
        c = np.asarray(self.center)
        return c if c.ndim == 1 else c[f]

    def K(self, f: int) -> np.ndarray:
        fx = (self.width / 2) / np.tan(self.hfov[f] / 2)
        return np.array([[fx, 0, self.width / 2], [0, fx, self.height / 2], [0, 0, 1.0]])

    def R(self, f: int) -> np.ndarray:
        return look_rotation(self.yaw[f], self.tilt[f], self.roll[f])

    def P(self, f: int) -> np.ndarray:
        R = self.R(f)
        return self.K(f) @ np.hstack([R, (-R @ self.C(f))[:, None]])

    def project(self, f: int, X: np.ndarray):
        """X (...,3) → (uv (...,2), profundidad (...))."""
        X = np.asarray(X, float)
        R = self.R(f)
        Xc = (X - self.C(f)) @ R.T
        depth = Xc[..., 2]
        K = self.K(f)
        z = np.where(np.abs(depth) < 1e-6, 1e-6, depth)
        u = K[0, 0] * Xc[..., 0] / z + K[0, 2]
        v = K[1, 1] * Xc[..., 1] / z + K[1, 2]
        return np.stack([u, v], -1), depth

    def ground_homography(self, f: int) -> np.ndarray:
        """H (3x3) que lleva (x, y, 1) del campo (z=0) a píxeles."""
        P = self.P(f)
        return P[:, [0, 1, 3]]

    def image_to_ground(self, f: int, uv: np.ndarray) -> np.ndarray:
        Hinv = np.linalg.inv(self.ground_homography(f))
        uv = np.asarray(uv, float)
        h = np.concatenate([uv, np.ones(uv.shape[:-1] + (1,))], -1) @ Hinv.T
        return h[..., :2] / h[..., 2:3]

    def image_to_image(self, f0: int, f1: int) -> np.ndarray:
        """Homografía exacta entre frames (la cámara solo rota y hace zoom sobre su centro)."""
        return self.K(f1) @ self.R(f1) @ self.R(f0).T @ np.linalg.inv(self.K(f0))

    def ground_footprint(self, f: int, pitch=None, far: float = 160.0):
        """Polígono del suelo visible (en metros) o None."""
        W, H = self.width, self.height
        pts = []
        K, R, C = self.K(f), self.R(f), self.C(f)
        Kinv = np.linalg.inv(K)
        for u, v in [(0, H), (W, H), (W, 0), (0, 0)]:
            ray = R.T @ (Kinv @ np.array([u, v, 1.0]))
            if ray[2] < -1e-3:
                s = -C[2] / ray[2]
                p = C + s * ray
                if np.linalg.norm(p[:2] - C[:2]) > far:
                    p = C + ray / np.linalg.norm(ray[:2]) * far
            else:
                p = C + ray / max(np.linalg.norm(ray[:2]), 1e-6) * far
            pts.append(p[:2])
        return np.array(pts)

    def save(self, path: str | Path):
        np.savez_compressed(path, center=np.asarray(self.center), yaw=self.yaw, tilt=self.tilt, roll=self.roll,
                            hfov=self.hfov, size=np.array([self.width, self.height]))

    @classmethod
    def load(cls, path: str | Path) -> "CameraTrack":
        z = np.load(path)
        return cls(center=z["center"], yaw=z["yaw"], tilt=z["tilt"], roll=z["roll"], hfov=z["hfov"],
                   width=int(z["size"][0]), height=int(z["size"][1]))

    def per_frame_dict(self, f: int) -> dict:
        return {"K": self.K(f).tolist(), "R": self.R(f).tolist(), "C": self.C(f).tolist(),
                "H_ground": self.ground_homography(f).tolist(),
                "hfov_deg": float(np.degrees(self.hfov[f]))}
