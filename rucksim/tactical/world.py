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
                 include_officials: bool = True, desorden: float = 0.0, rng_d: np.random.Generator | None = None):
        """desorden: 0 = movimiento de antes (todos reaccionan a la vez, van a su sitio y se paran); 1 = variación
        individual (ver `_init_desorden`). Usa su propio generador `rng_d` para no cambiar el sorteo de `rng`."""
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
        self.desorden = float(desorden)
        if self.desorden > 0:
            self._init_desorden(rng_d if rng_d is not None else np.random.default_rng(12345))

    # ------------------------------------------------------------------ desorden
    def _init_desorden(self, rd: np.random.Generator):
        """Variación individual que rompe el orden de «todos a su sitio a la vez»:
        - reacción: el objetivo efectivo sigue al del director con un retraso propio (0,15–0,5 s);
        - deambular: desvío lento del objetivo (Ornstein-Uhlenbeck, σ 0,4–1,2 m, 4–10 s);
        - zona muerta: quien está a menos de 1–3 m de su sitio se para (vuelve a moverse si se aleja 1 m más); en
          vídeos reales de partidos amateur la mitad de los jugadores está casi quieta en cada momento;
        - esfuerzo: fracción de la velocidad pedida que varía con el tiempo y con la personalidad;
        - solo va a tope quien está cerca del balón (< 6–12 m); a 12 m más se anda o se trota suave (1,3–2,8 m/s);
        - a ritmo bajo, quien tiene el balón de lado o detrás no se gira: se desplaza de lado o de espaldas mirándolo;
        - tras estar en el suelo se queda agachado 1,1–1,7 s (levantarse) casi sin desplazarse.
        El director pone `libre[i] = False` a quien no debe variar (portador, receptor, placador, agrupados)."""
        n, g = self.n, self.desorden
        self.rd = rd
        self.react = rd.uniform(0.15, 0.5, n)
        self.w_sigma = rd.uniform(0.4, 1.2, n) * g
        self.w_tau = rd.uniform(4.0, 10.0, n)
        self.r_stop = rd.uniform(1.0, 3.0, n) * g
        self.parado = np.zeros(n, bool)
        self.wander = rd.normal(0, 1, (n, 2)) * self.w_sigma[:, None]
        self.eff_mu = rd.uniform(0.72, 0.97, n)
        self.effort = self.eff_mu.copy()
        self.jog = rd.uniform(1.3, 2.8, n)            # ritmo de quien está lejos del juego
        self.far = rd.uniform(6.0, 12.0, n)           # a partir de aquí se relaja
        self.v_turn = rd.uniform(2.4, 3.4, n)         # por encima se gira y corre de frente
        self.libre = np.ones(n, bool)
        self.slow_until = np.zeros(n)                 # tras un ruck: volver andando
        self.mira = np.zeros(n, bool)                 # modo «mirar al balón» (de lado o de espaldas)
        self.tgt_eff = None
        self.t = 0.0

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
        if self.desorden > 0:
            # al acabar el suelo, un rato agachado para levantarse (si no le han puesto ya otra postura)
            fin = (self.transient_pose == Pose.GROUND) & (t >= self.transient_until)
            for i in np.nonzero(fin)[0]:
                self.transient_pose[i] = int(Pose.CROUCH)
                self.transient_until[i] = t + float(self.rd.uniform(1.1, 1.7))
        active = (self.transient_pose >= 0) & (t < self.transient_until)
        self.transient_pose[~active] = -1
        for i in np.nonzero(active)[0]:
            p = self.transient_pose[i]
            self.pose[i] = p
            if p == Pose.GROUND:
                self.speed_cmd[i] = 0.0
                self.sep[i] = False
            elif p in (Pose.CROUCH, Pose.BENT):
                self.speed_cmd[i] = min(self.speed_cmd[i], 0.6 if self.desorden > 0 else 1.0)

    def _desorden_objetivos(self, dt: float, ball_xy: np.ndarray):
        """Objetivo y velocidad efectivos con reacción, deambular y esfuerzo individuales."""
        rd, n = self.rd, self.n
        self.t += dt
        a = dt / self.w_tau
        self.wander += -a[:, None] * self.wander + self.w_sigma[:, None] * np.sqrt(2 * a)[:, None] * rd.normal(0, 1, (n, 2))
        ae = dt / 3.0
        self.effort += -ae * (self.effort - self.eff_mu) + 0.12 * np.sqrt(2 * ae) * rd.normal(0, 1, n)
        np.clip(self.effort, 0.5, 1.05, out=self.effort)
        libre = self.libre & self.sep & (self.pose == Pose.UPRIGHT) & (self.kind == Kind.PLAYER)
        tgt = self.target + self.wander * libre[:, None]
        if self.tgt_eff is None:
            self.tgt_eff = tgt.copy()
        k = np.minimum(1.0, dt / self.react)
        self.tgt_eff += (tgt - self.tgt_eff) * k[:, None]
        self.tgt_eff[~libre] = tgt[~libre]
        # zona muerta con histéresis: en su sitio «más o menos», se queda quieto
        dist = np.linalg.norm(self.tgt_eff - self.pos, axis=1)
        vel = np.linalg.norm(self.vel, axis=1)
        self.parado = libre & np.where(self.parado, dist < self.r_stop + 1.0, (dist < 0.5 * self.r_stop) & (vel < 1.5))
        out = np.where(self.parado[:, None], self.pos, self.tgt_eff)
        sp = self.speed_cmd.copy()
        db = np.linalg.norm(self.pos - np.asarray(ball_xy)[None], axis=1)
        relax = np.clip((db - self.far) / 12.0, 0, 1)
        cap = self.vmax * (1 - relax) + self.jog * relax
        cap = np.where(self.t < self.slow_until, np.minimum(cap, 1.8), cap)
        sp[libre] = np.minimum(sp[libre] * self.effort[libre], cap[libre])
        return out, sp

    def step(self, dt: float, ball_xy: np.ndarray):
        if self.desorden > 0:
            target, speed_cmd = self._desorden_objetivos(dt, ball_xy)
        else:
            target, speed_cmd = self.target, self.speed_cmd
        to = target - self.pos
        dist = np.linalg.norm(to, axis=1) + 1e-9
        desired_speed = np.minimum(speed_cmd, dist / 0.5)
        desired_speed[dist < 0.08] = 0.0
        dv = to / dist[:, None] * desired_speed[:, None]
        acc = (dv - self.vel) / 0.3
        an = np.linalg.norm(acc, axis=1) + 1e-9
        lim = self.amax * 1.5
        if self.desorden > 0:
            # en el suelo se frena enseguida (choque y roce con el césped): sin esto el placado se deslizaba 2 m
            lim = np.where(self.pose == Pose.GROUND, 12.0, lim)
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
        if self.desorden > 0:
            # a ritmo bajo, con el balón de lado o detrás: de lado (≤ v_turn) o de espaldas (≤ 2 m/s) mirándolo
            ang = np.abs(wrap_angle(h_vel - h_ball))
            ok = (self.libre & self.sep & (self.pose == Pose.UPRIGHT) & (self.kind == Kind.PLAYER) & (sp > 0.3)
                  & (((ang > 1.0) & (ang < 2.1) & (sp < self.v_turn)) | ((ang >= 2.1) & (sp < 2.0))))
            # histéresis: se sale con algo de margen para no cambiar de modo a cada paso
            sigue = self.mira & self.libre & (ang > 0.8) & (sp < self.v_turn + 0.4)
            self.mira = ok | sigue
            desired_h = np.where(self.mira, h_ball, desired_h)
        fixed = ~np.isnan(self.fixed_heading)
        desired_h[fixed] = self.fixed_heading[fixed]
        diff = wrap_angle(desired_h - self.heading)
        self.heading = wrap_angle(self.heading + np.clip(diff, -7.0 * dt, 7.0 * dt))

        # altura (saltador de touche)
        self.z += np.clip(self.z_target - self.z, -3.0 * dt, 3.0 * dt)
