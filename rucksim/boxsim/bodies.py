"""Cuerpos aproximados con cajas 3D según la postura (para proyectar y calcular oclusiones).

Sistema local: x hacia delante (orientación del jugador), y a su izquierda, z hacia arriba.
Medidas para una altura de referencia de 1.85 m; se escalan por altura y complexión.
"""
from __future__ import annotations

import numpy as np

from ..tactical.enums import Pose

REF_H = 1.85
# (xmin, xmax, ymin, ymax, zmin, zmax)
PARTS = {
    Pose.UPRIGHT: [(-0.15, 0.15, -0.19, 0.19, 0.0, 0.88),      # piernas
                   (-0.15, 0.15, -0.25, 0.25, 0.88, 1.55),     # tronco
                   (-0.11, 0.11, -0.10, 0.10, 1.55, 1.85)],    # cabeza
    Pose.BENT: [(-0.25, 0.20, -0.20, 0.20, 0.0, 0.75),
                (0.05, 0.75, -0.25, 0.25, 0.75, 1.25),
                (0.70, 0.95, -0.10, 0.10, 0.95, 1.20)],
    Pose.SCRUM: [(-0.60, 0.10, -0.22, 0.22, 0.0, 0.85),
                 (0.00, 0.75, -0.27, 0.27, 0.70, 1.05),
                 (0.75, 0.95, -0.10, 0.10, 0.70, 0.95)],
    Pose.CROUCH: [(-0.25, 0.25, -0.20, 0.20, 0.0, 0.50),
                  (-0.05, 0.35, -0.25, 0.25, 0.50, 1.10),
                  (0.15, 0.37, -0.10, 0.10, 1.10, 1.35)],
    Pose.GROUND: [(-0.95, 0.75, -0.27, 0.27, 0.0, 0.32),
                  (0.75, 0.97, -0.11, 0.11, 0.0, 0.22)],
    Pose.LIFTED: [(-0.15, 0.15, -0.19, 0.19, 0.0, 0.88),
                  (-0.15, 0.15, -0.25, 0.25, 0.88, 1.55),
                  (-0.11, 0.11, -0.10, 0.10, 1.55, 1.85),
                  (-0.08, 0.08, -0.22, 0.22, 1.55, 2.35)],     # brazos arriba
}
_SIGNS = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])


def body_boxes(pose: int, height: float, build: float, speed: float, heading: float, pos3: np.ndarray):
    """Devuelve (P, 8, 3) esquinas en coordenadas del mundo."""
    s = height / REF_H
    wscale = 1.0 + 0.25 * build
    parts = np.array(PARTS[Pose(int(pose))], dtype=float)
    if pose == Pose.UPRIGHT:
        stride = 0.3 * min(speed / 7.0, 1.0)
        parts[0, 0] -= stride
        parts[0, 1] += stride
    parts[:, 0:2] *= s
    parts[:, 2:4] *= s * wscale
    parts[:, 4:6] *= s
    lo = parts[:, [0, 2, 4]]
    hi = parts[:, [1, 3, 5]]
    corners = lo[:, None, :] + _SIGNS[None, :, :] * (hi - lo)[:, None, :]
    c, sn = np.cos(heading), np.sin(heading)
    R = np.array([[c, -sn, 0], [sn, c, 0], [0, 0, 1.0]])
    return corners @ R.T + np.asarray(pos3)[None, None, :]
