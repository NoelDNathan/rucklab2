"""Agentes (jugadores y árbitros) con cinemática limitada y *steering* hacia objetivos.

El director (director.py) fija en cada paso el objetivo, la velocidad deseada y la postura
de cada agente; World.step integra el movimiento respetando aceleración y velocidad máximas.
"""
from __future__ import annotations

import numpy as np

from ..pitch import Pitch
from .enums import Kind, Pose

N_PER_TEAM = 15
DIRS = np.array([1.0, -1.0])  # dirección de ataque del equipo 0 y del equipo 1


def wrap_angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class World:
    def __init__(self, pitch: Pitch, rng: np.random.Generator, amateur_factor: float = 0.9,
                 include_officials: bool = True):
        self.pitch = pitch
        self.rng = rng
        n = 2 * N_PER_TEAM + (3 if include_officials else 0)
        self.n = n
        self.team = np.full(n, -1, dtype=int)
        self.team[:N_PER_TEAM] = 0
        self.team[N_PER_TEAM:2 * N_PER_TEAM] = 1
        self.number = np.zeros(n, dtype=int)
        self.number[:2 * N_PER_TEAM] = np.tile(np.arange(1, N_PER_TEAM + 1), 2)
        self.kind = np.full(n, int(Kind.PLAYER), dtype=int)
        if include_officials:
            self.kind[2 * N_PER_TEAM] = Kind.REFEREE
            self.kind[2 * N_PER_TEAM + 1:] = Kind.ASSISTANT
        is_player = self.kind == Kind.PLAYER
        fwd = is_player & (self.number <= 8)

        # Físico (valores por defecto, a calibrar con datos reales)
        self.height = np.where(fwd, rng.uniform(1.80, 1.97, n), rng.uniform(1.70, 1.90, n))
        self.build = np.where(fwd, rng.uniform(0.6, 1.0, n), rng.uniform(0.0, 0.5, n))
        self.vmax = np.where(fwd, rng.uniform(6.3, 7.6, n), rng.uniform(7.4, 9.0, n)) * amateur_factor
        self.amax = np.where(fwd, rng.uniform(3.0, 4.0, n), rng.uniform(3.8, 5.0, n))
        self.vmax[~is_player] = rng.uniform(5.5, 6.8, (~is_player).sum())
        self.amax[~is_player] = 3.0

        self.pos = np.zeros((n, 2))
        self.vel = np.zeros((n, 2))
        self.z = np.zeros(n)
        self.z_target = np.zeros(n)
        self.heading = np.zeros(n)
        # órdenes del director
        self.target = np.zeros((n, 2))
        self.speed_cmd = np.zeros(n)
        self.pose = np.zeros(n, dtype=int)
        self.fixed_heading = np.full(n, np.nan)
        self.sep = np.ones(n, dtype=bool)
        # posturas transitorias (caída tras placaje, levantarse...)
        self.transient_pose = np.full(n, -1, dtype=int)
        self.transient_until = np.zeros(n)

    # ------------------------------------------------------------------ helpers
    def idx(self, team: int, number: int) -> int:
        return team * N_PER_TEAM + number - 1

    def team_idx(self, team: int) -> np.ndarray:
        return np.arange(team * N_PER_TEAM, (team + 1) * N_PER_TEAM)

    def nearest(self, idxs, point, k: int = 1, exclude=()) -> list[int]:
        idxs = [i for i in idxs if i not in set(exclude)]
        if not idxs:
            return []
        d = np.linalg.norm(self.pos[idxs] - np.asarray(point), axis=1)
        order = np.argsort(d)[:k]
        return [int(idxs[o]) for o in order]

    def set_transient(self, i: int, pose: Pose, until: float):
        self.transient_pose[i] = int(pose)
        self.transient_until[i] = until

    def busy(self, i: int, t: float) -> bool:
        return self.transient_pose[i] >= 0 and t < self.transient_until[i]

    # ------------------------------------------------------------------ dinámica
    def apply_transients(self, t: float):
        active = (self.transient_pose >= 0) & (t < self.transient_until)
        self.transient_pose[~active] = -1
        for i in np.nonzero(active)[0]:
            p = self.transient_pose[i]
            self.pose[i] = p
            if p == Pose.GROUND:
                self.speed_cmd[i] = 0.0
                self.sep[i] = False
            elif p in (Pose.CROUCH, Pose.BENT):
                self.speed_cmd[i] = min(self.speed_cmd[i], 1.0)

    def step(self, dt: float, ball_xy: np.ndarray):
        to = self.target - self.pos
        dist = np.linalg.norm(to, axis=1) + 1e-9
        desired_speed = np.minimum(self.speed_cmd, dist / 0.5)
        desired_speed[dist < 0.08] = 0.0
        dv = to / dist[:, None] * desired_speed[:, None]
        acc = (dv - self.vel) / 0.3
        an = np.linalg.norm(acc, axis=1) + 1e-9
        lim = self.amax * 1.5
        acc *= np.minimum(1.0, lim / an)[:, None]

        # separación entre agentes (no entre los que están en contacto)
        d = self.pos[:, None, :] - self.pos[None, :, :]
        dn = np.linalg.norm(d, axis=2) + 1e-9
        r = 0.85
        mask = (dn < r) & self.sep[:, None] & self.sep[None, :]
        np.fill_diagonal(mask, False)
        push = (d / dn[..., None] * ((r - dn) / r * 8.0)[..., None] * mask[..., None]).sum(axis=1)
        acc += push

        self.vel += acc * dt
        sp = np.linalg.norm(self.vel, axis=1) + 1e-9
        self.vel *= np.minimum(1.0, self.vmax * 1.05 / sp)[:, None]
        self.pos += self.vel * dt
        self.pos = self.pitch.clamp(self.pos, margin=-4.0)  # pueden salir un poco por la banda

        # orientación
        sp = np.linalg.norm(self.vel, axis=1)
        to_ball = np.asarray(ball_xy)[None, :] - self.pos
        h_ball = np.arctan2(to_ball[:, 1], to_ball[:, 0])
        h_vel = np.arctan2(self.vel[:, 1], self.vel[:, 0])
        desired_h = np.where(sp > 1.2, h_vel, h_ball)
        fixed = ~np.isnan(self.fixed_heading)
        desired_h[fixed] = self.fixed_heading[fixed]
        diff = wrap_angle(desired_h - self.heading)
        self.heading = wrap_angle(self.heading + np.clip(diff, -7.0 * dt, 7.0 * dt))

        # altura (saltador de touche)
        self.z += np.clip(self.z_target - self.z, -3.0 * dt, 3.0 * dt)
