"""Bucle de simulación táctica y formato de salida (SimResult)."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np

from ..pitch import Pitch
from .director import Director, TacticalConfig
from .world import World


@dataclass
class SimResult:
    fps: float
    pitch: Pitch
    agents: list[dict]          # id, team, number, kind, height, build
    pos: np.ndarray             # (T, N, 3) x, y, z (z = elevación, p.ej. saltador)
    heading: np.ndarray         # (T, N) rad
    speed: np.ndarray           # (T, N) m/s
    pose: np.ndarray            # (T, N) int (Pose)
    ball: np.ndarray            # (T, 3)
    phase: np.ndarray           # (T,) int (Phase)
    possession: np.ndarray      # (T,) int
    carrier: np.ndarray         # (T,) int (-1 = nadie)
    events: list[dict]
    config: dict

    @property
    def n_frames(self) -> int:
        return self.pos.shape[0]

    @property
    def n_agents(self) -> int:
        return self.pos.shape[1]

    def save(self, out_dir: str | Path):
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / "tactical.npz", pos=self.pos, heading=self.heading, speed=self.speed,
                            pose=self.pose, ball=self.ball, phase=self.phase, possession=self.possession,
                            carrier=self.carrier)
        meta = {"fps": self.fps, "pitch": asdict(self.pitch), "agents": self.agents,
                "events": self.events, "config": self.config}
        (out / "tactical.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))

    @classmethod
    def load(cls, out_dir: str | Path) -> "SimResult":
        out = Path(out_dir)
        z = np.load(out / "tactical.npz")
        meta = json.loads((out / "tactical.json").read_text())
        return cls(fps=meta["fps"], pitch=Pitch(**meta["pitch"]), agents=meta["agents"],
                   pos=z["pos"], heading=z["heading"], speed=z["speed"], pose=z["pose"], ball=z["ball"],
                   phase=z["phase"], possession=z["possession"], carrier=z["carrier"],
                   events=meta["events"], config=meta["config"])


def config_from_dict(d: dict) -> TacticalConfig:
    names = {f.name for f in fields(TacticalConfig)}
    kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items() if k in names}
    return TacticalConfig(**kw)


def run_tactical(cfg: TacticalConfig) -> SimResult:
    rng = np.random.default_rng(cfg.seed)
    pitch = Pitch.random(rng, small=cfg.pitch_small) if cfg.random_pitch else Pitch()
    # el desorden sortea con su propio generador: con desorden=0 las secuencias son las de antes
    world = World(pitch, rng, amateur_factor=cfg.amateur_factor, include_officials=cfg.include_officials,
                  desorden=cfg.desorden, rng_d=np.random.default_rng([cfg.seed, 7919]))
    director = Director(world, cfg, rng)
    director.start()
    dt = 1.0 / cfg.fps
    T = int(round(cfg.duration_s * cfg.fps))
    n = world.n
    pos = np.zeros((T, n, 3), np.float32)
    heading = np.zeros((T, n), np.float32)
    speed = np.zeros((T, n), np.float32)
    pose = np.zeros((T, n), np.int8)
    ball = np.zeros((T, 3), np.float32)
    phase = np.zeros(T, np.int8)
    poss = np.zeros(T, np.int8)
    carrier = np.zeros(T, np.int16)
    for f in range(T):
        director.update(dt)
        pos[f, :, :2] = world.pos
        pos[f, :, 2] = world.z
        heading[f] = world.heading
        speed[f] = np.linalg.norm(world.vel, axis=1)
        pose[f] = world.pose
        ball[f] = director.ball
        phase[f] = int(director.phase)
        poss[f] = director.att
        carrier[f] = director.carrier
    director._ev_end()
    agents = [{"id": i, "team": int(world.team[i]), "number": int(world.number[i]), "kind": int(world.kind[i]),
               "height": float(world.height[i]), "build": float(world.build[i])} for i in range(n)]
    # los eventos se registran con el frame posterior al update: lo alineamos al índice grabado
    for e in director.events:
        e["start_frame"] = max(0, e["start_frame"])
        e["end_frame"] = min(T - 1, e.get("end_frame", T - 1))
    return SimResult(fps=cfg.fps, pitch=pitch, agents=agents, pos=pos, heading=heading, speed=speed, pose=pose,
                     ball=ball, phase=phase, possession=poss, carrier=carrier, events=director.events,
                     config=asdict(cfg))
