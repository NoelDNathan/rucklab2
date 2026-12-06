"""Operador virtual: persona grabando con un móvil desde la grada a la altura del medio campo.

Sigue el balón (y el centro del juego cercano) con retraso de reacción, zona muerta,
dinámica amortiguada y límites de velocidad; hace zoom según la fase (se acerca en
rucks y melés y se abre en patadas), con banda muerta (zoom "a saltos") y temblor.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields

import numpy as np

from ..tactical.enums import Phase
from ..tactical.sim import SimResult
from .model import CameraTrack

# ancho de encuadre deseado (m) por fase
DEFAULT_FRAMING = {
    Phase.OPEN_PLAY: 32.0, Phase.RUCK: 22.0, Phase.SCRUM: 18.0, Phase.LINEOUT: 26.0, Phase.MAUL: 20.0,
    Phase.KICK: 55.0, Phase.KICKOFF: 55.0, Phase.TRY: 30.0, Phase.RESET: 45.0, Phase.PENAL: 35.0,
}


@dataclass
class OperatorConfig:
    width: int = 1920
    height: int = 1080
    cam_x: tuple = (-4.0, 4.0)          # posición a lo largo del campo respecto al medio campo
    setback: tuple = (4.0, 15.0)        # distancia desde la banda (m)
    height_m: tuple = (3.0, 8.0)        # altura de la cámara
    hfov_deg: tuple = (10.0, 70.0)      # límites del zoom (tele ... gran angular)
    zoom_style: tuple = (0.8, 1.3)      # >1 = encuadres más abiertos
    reaction_delay: tuple = (0.2, 0.5)  # s
    pan_omega: tuple = (2.0, 3.5)       # rad/s, rapidez del seguimiento
    pan_zeta: tuple = (0.75, 1.0)       # amortiguamiento (<1 permite sobrepasos)
    max_pan_speed: float = 2.5          # rad/s
    zoom_omega: tuple = (0.6, 1.2)
    max_zoom_speed: float = 0.8         # unidades log(hfov)/s
    dead_zone: float = 0.10             # fracción de la mitad del encuadre
    zoom_deadband: float = 0.18         # cambio relativo mínimo para re-encuadrar
    jitter_deg: tuple = (0.02, 0.12)    # temblor (0 = trípode perfecto)
    roll_deg: tuple = (-1.2, 1.2)
    lead_s: float = 0.3                 # anticipación al movimiento del balón
    tilt_bias_deg: tuple = (0.0, 0.0)   # mirar más abajo que el objetivo (Veo encuadra con más campo delante)
    side: str = "lateral"               # lateral | lateral_opuesta | fondo (detrás de una zona de marca)
    seed: int = 0


def operator_config_from_dict(d: dict) -> OperatorConfig:
    names = {f.name for f in fields(OperatorConfig)}
    return OperatorConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items() if k in names})


def _smooth_noise(rng, T, fps, amp, n=4):
    t = np.arange(T) / fps
    out = np.zeros(T)
    for _ in range(n):
        fr = rng.uniform(0.2, 3.0)
        out += np.sin(2 * np.pi * fr * t + rng.uniform(0, 2 * np.pi)) / np.sqrt(n) / (1 + fr)
    return out * amp


def simulate_operator(sim: SimResult, cfg: OperatorConfig | None = None) -> CameraTrack:
    cfg = cfg or OperatorConfig()
    rng = np.random.default_rng(cfg.seed)
    U = lambda r: float(rng.uniform(*r))
    fps = sim.fps
    dt = 1.0 / fps
    T = sim.n_frames
    pitch = sim.pitch
    if cfg.side == "lateral":
        C = np.array([U(cfg.cam_x), -pitch.hw - U(cfg.setback), U(cfg.height_m)])
    elif cfg.side == "lateral_opuesta":
        C = np.array([U(cfg.cam_x), pitch.hw + U(cfg.setback), U(cfg.height_m)])
    elif cfg.side == "fondo":
        # detrás de la zona de marca: x más allá del fondo, y cerca del centro
        C = np.array([pitch.hl + pitch.in_goal + U(cfg.setback), U(cfg.cam_x) * 2, U(cfg.height_m)])
    else:
        raise ValueError(f"posición de cámara desconocida: {cfg.side}")
    style = U(cfg.zoom_style)
    delay = int(round(U(cfg.reaction_delay) * fps))
    w_pan, z_pan = U(cfg.pan_omega), U(cfg.pan_zeta)
    w_zoom = U(cfg.zoom_omega)
    jit = np.radians(U(cfg.jitter_deg))
    roll0 = np.radians(U(cfg.roll_deg))
    hmin, hmax = np.radians(cfg.hfov_deg[0]), np.radians(cfg.hfov_deg[1])

    players = np.array([a["kind"] == 0 for a in sim.agents])
    ball = sim.ball
    bvel = np.gradient(ball[:, :2], axis=0) * fps

    def target_at(f):
        b = ball[f, :2] + bvel[f] * cfg.lead_s
        P = sim.pos[f, players, :2]
        near = P[np.linalg.norm(P - ball[f, :2], axis=1) < 12.0]
        cen = near.mean(0) if len(near) else b
        tgt = 0.65 * b + 0.35 * cen
        spread = np.ptp(near[:, 0]) if len(near) > 2 else 0.0
        width = (DEFAULT_FRAMING[Phase(int(sim.phase[f]))] + 0.3 * spread) * style
        return np.array([tgt[0], tgt[1], 0.8]), width

    def angles_to(p):
        v = p - C
        return np.arctan2(v[0], v[1]), np.arctan2(-v[2], np.hypot(v[0], v[1]))

    yaw = np.zeros(T)
    tilt = np.zeros(T)
    hfov = np.zeros(T)
    p0, w0 = target_at(0)
    y_set, t_set = angles_to(p0)
    d0 = np.linalg.norm(p0 - C)
    lh_set = np.log(np.clip(2 * np.arctan(w0 / 2 / d0), hmin, hmax))
    y, ty, lh = y_set, t_set, lh_set
    vy = vt = vz = 0.0
    for f in range(T):
        fs = max(0, f - delay)
        p, wdes = target_at(fs)
        yd, td = angles_to(p)
        yd = y_set + (yd - y_set + np.pi) % (2 * np.pi) - np.pi    # sin saltos de ±π (cámaras opuestas)
        dist = np.linalg.norm(p - C)
        half = np.exp(lh) / 2
        # zona muerta: solo cambia el punto de mira si el objetivo sale de la zona central
        if abs(yd - y_set) > cfg.dead_zone * half:
            y_set = yd - np.sign(yd - y_set) * cfg.dead_zone * half * 0.5
        vhalf = half * cfg.height / cfg.width
        if abs(td - t_set) > cfg.dead_zone * vhalf:
            t_set = td - np.sign(td - t_set) * cfg.dead_zone * vhalf * 0.5
        lh_des = np.log(np.clip(2 * np.arctan(wdes / 2 / dist), hmin, hmax))
        if abs(lh_des - lh_set) > cfg.zoom_deadband:
            lh_set = lh_des
        # dinámica de segundo orden con límites de velocidad
        ay = w_pan ** 2 * (y_set - y) - 2 * z_pan * w_pan * vy
        at = (1.2 * w_pan) ** 2 * (t_set - ty) - 2 * z_pan * 1.2 * w_pan * vt
        az = w_zoom ** 2 * (lh_set - lh) - 2 * w_zoom * vz
        vy = np.clip(vy + ay * dt, -cfg.max_pan_speed, cfg.max_pan_speed)
        vt = np.clip(vt + at * dt, -cfg.max_pan_speed, cfg.max_pan_speed)
        vz = np.clip(vz + az * dt, -cfg.max_zoom_speed, cfg.max_zoom_speed)
        y += vy * dt
        ty += vt * dt
        lh = np.clip(lh + vz * dt, np.log(hmin), np.log(hmax))
        yaw[f], tilt[f], hfov[f] = y, ty, np.exp(lh)

    yaw += _smooth_noise(rng, T, fps, jit)
    tilt += _smooth_noise(rng, T, fps, jit)
    if any(cfg.tilt_bias_deg):          # sin consumir azar si no hay sesgo (secuencias antiguas reproducibles)
        tilt += np.radians(U(cfg.tilt_bias_deg))
    roll = roll0 + _smooth_noise(rng, T, fps, jit * 0.5)
    return CameraTrack(center=C, yaw=yaw, tilt=tilt, roll=roll, hfov=hfov, width=cfg.width, height=cfg.height)


def operator_meta(cfg: OperatorConfig) -> dict:
    return asdict(cfg)
