"""Filtros de Kalman: en imagen (cx, cy, aspecto, alto — estilo ByteTrack) y en el campo (x, y, vx, vy)."""
from __future__ import annotations

import numpy as np


class KalmanXYAH:
    """Estado [cx, cy, a, h, vcx, vcy, va, vh], velocidad constante."""
    std_pos = 1.0 / 20
    std_vel = 1.0 / 160

    def __init__(self):
        self.F = np.eye(8)
        self.F[:4, 4:] = np.eye(4)
        self.H = np.eye(4, 8)

    def initiate(self, z):
        mean = np.r_[z, np.zeros(4)]
        h = z[3]
        std = [2 * self.std_pos * h, 2 * self.std_pos * h, 1e-2, 2 * self.std_pos * h,
               10 * self.std_vel * h, 10 * self.std_vel * h, 1e-5, 10 * self.std_vel * h]
        return mean, np.diag(np.square(std))

    def predict(self, mean, cov):
        h = mean[3]
        std = [self.std_pos * h, self.std_pos * h, 1e-2, self.std_pos * h,
               self.std_vel * h, self.std_vel * h, 1e-5, self.std_vel * h]
        mean = self.F @ mean
        cov = self.F @ cov @ self.F.T + np.diag(np.square(std))
        return mean, cov

    def update(self, mean, cov, z):
        h = mean[3]
        R = np.diag(np.square([self.std_pos * h, self.std_pos * h, 1e-1, self.std_pos * h]))
        S = self.H @ cov @ self.H.T + R
        K = np.linalg.solve(S, (cov @ self.H.T).T).T
        mean = mean + K @ (z - self.H @ mean)
        cov = cov - K @ S @ K.T
        return mean, cov


class KalmanPitch:
    """Estado [x, y, vx, vy] en metros; ruido de proceso por aceleración blanca."""

    def __init__(self, dt: float, q_acc: float = 4.0, joseph: bool = False):
        self.dt = dt
        self.joseph = joseph   # actualización de Joseph: conserva la covarianza definida positiva
        self.F = np.eye(4)
        self.F[0, 2] = self.F[1, 3] = dt
        g = np.array([[dt ** 2 / 2, 0], [0, dt ** 2 / 2], [dt, 0], [0, dt]])
        self.Q = g @ g.T * q_acc ** 2
        self.H = np.eye(2, 4)

    @staticmethod
    def _R(r):
        """r escalar (desviación típica isotrópica, m) o matriz 2×2 de covarianza."""
        return np.asarray(r, float) if np.ndim(r) == 2 else np.eye(2) * float(r) ** 2

    def initiate(self, z, r):
        cov = np.diag([0.0, 0.0, 3.0 ** 2, 3.0 ** 2])
        cov[:2, :2] = self._R(r)
        return np.r_[z, 0.0, 0.0], cov

    def predict(self, mean, cov, damp: float = 1.0):
        mean = self.F @ mean
        mean[2:] *= damp
        cov = self.F @ cov @ self.F.T + self.Q
        return mean, cov

    def gating(self, mean, cov, Z, r):
        """Distancia de Mahalanobis al cuadrado de cada medida Z (K,2)."""
        S = cov[:2, :2] + np.eye(2) * r ** 2
        d = Z - mean[:2]
        Si = np.linalg.inv(S)
        return np.einsum("ki,ij,kj->k", d, Si, d)

    def update(self, mean, cov, z, r):
        R = self._R(r)
        S = self.H @ cov @ self.H.T + R
        K = cov @ self.H.T @ np.linalg.inv(S)
        mean = mean + K @ (z - self.H @ mean)
        if self.joseph:
            IKH = np.eye(4) - K @ self.H
            cov = IKH @ cov @ IKH.T + K @ R @ K.T
            cov = (cov + cov.T) / 2
        else:
            cov = (np.eye(4) - K @ self.H) @ cov
        return mean, cov


def xyxy_to_xyah(b):
    w, h = b[2] - b[0], b[3] - b[1]
    return np.array([b[0] + w / 2, b[1] + h / 2, w / max(h, 1e-6), h])


def xyah_to_xyxy(m):
    cx, cy, a, h = m[:4]
    w = a * h
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


def iou_matrix(A, B):
    A = np.asarray(A, float).reshape(-1, 4)
    B = np.asarray(B, float).reshape(-1, 4)
    if len(A) == 0 or len(B) == 0:
        return np.zeros((len(A), len(B)))
    x1 = np.maximum(A[:, None, 0], B[None, :, 0])
    y1 = np.maximum(A[:, None, 1], B[None, :, 1])
    x2 = np.minimum(A[:, None, 2], B[None, :, 2])
    y2 = np.minimum(A[:, None, 3], B[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (A[:, 2] - A[:, 0]) * (A[:, 3] - A[:, 1])
    ab = (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-9)


def linear_assignment(cost, thresh, unmatched=None):
    """Hungarian con umbral: devuelve (matches, filas sin asignar, columnas sin asignar).

    unmatched: coste de dejar una fila o una columna sin pareja (como `lap.lapjv(extend_cost=True,
    cost_limit=2·unmatched)` en ByteTrack). Sin él, el húngaro empareja todo lo que puede, aunque
    sea a base de una cadena de emparejamientos malos (A roba la detección de B y B coge otra peor).
    """
    from scipy.optimize import linear_sum_assignment
    if cost.size == 0:
        return [], list(range(cost.shape[0])), list(range(cost.shape[1]))
    if unmatched is not None:
        n, m = cost.shape
        big = 1e9
        c = np.full((n + m, m + n), big)
        c[:n, :m] = np.where(cost > thresh, big, cost)
        c[:n, m:] = np.where(np.eye(n), unmatched, big)
        c[n:, :m] = np.where(np.eye(m), unmatched, big)
        c[n:, m:] = 0.0
        r, k = linear_sum_assignment(c)
        sel = (r < n) & (k < m)
        r, k = r[sel], k[sel]
    else:
        c = np.where(cost > thresh, thresh + 1e5, cost)
        r, k = linear_sum_assignment(c)
    matches = [(i, j) for i, j in zip(r, k) if cost[i, j] <= thresh]
    mr = {i for i, _ in matches}
    mc = {j for _, j in matches}
    return matches, [i for i in range(cost.shape[0]) if i not in mr], [j for j in range(cost.shape[1]) if j not in mc]
