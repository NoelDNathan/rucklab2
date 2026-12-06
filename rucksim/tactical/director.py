"""Director del partido: máquina de estados de las fases de juego.

No pretende reproducir la táctica real con fidelidad, sino los *patrones de movimiento*
que rompen el tracking: agrupaciones (ruck, maul, melé), cruces, frenadas, saltos,
jugadores en el suelo y cambios bruscos de juego (patadas).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .enums import Kind, Phase, Pose
from .world import DIRS, World


@dataclass
class TacticalConfig:
    fps: float = 30.0
    duration_s: float = 60.0
    seed: int = 0
    start_phase: str = "kickoff"          # kickoff | open_play | scrum | lineout
    amateur_factor: float = 0.9           # escala de velocidades máximas
    include_officials: bool = True
    random_pitch: bool = True
    pitch_small: bool = False             # campos pequeños (estilo Veo, multideporte)
    desorden: float = 1.0                 # 0 = movimiento de antes (todos a su sitio a la vez); ver World._init_desorden
    # juego abierto
    pass_interval: tuple = (1.2, 3.5)
    p_kick_per_s: float = 0.05
    p_kick_touch: float = 0.45           # fracción de patadas buscando la banda
    p_knock_per_s: float = 0.012
    p_tackle_contact: float = 0.75
    # ruck
    ruck_duration: tuple = (2.0, 5.0)
    ruck_attackers: tuple = (1, 3)
    ruck_defenders: tuple = (0, 2)
    p_jackal: float = 0.25
    p_turnover: float = 0.08
    # con desorden: el primer defensor atado acaba en el suelo (limpiado) / un atacante se tira sobre el balón
    p_limpieza: float = 0.4
    p_sellar: float = 0.15
    # balón parado (con desorden): las esperas de un partido amateur. Sin ellas casi todo era juego vivo y la
    # simulación se movía el doble de rápido que el vídeo real (docs/animaciones.md)
    espera_mele: tuple = (15.0, 35.0)     # del silbato a meter el balón
    espera_touche: tuple = (12.0, 30.0)
    p_penal: float = 0.15                 # por ruck
    espera_penal: tuple = (15.0, 40.0)
    espera_ensayo: tuple = (30.0, 70.0)   # ensayo, conversión y volver a sacar
    # melé
    scrum_push: tuple = (2.0, 6.0)
    # touche / maul
    lineout_setup: tuple = (4.0, 9.0)
    p_maul: float = 0.4
    maul_duration: tuple = (4.0, 9.0)
    p_maul_collapse: float = 0.3
    # patadas y reinicios
    kick_distance: tuple = (20.0, 50.0)
    reset_duration: tuple = (8.0, 14.0)


# Forma de ataque: número -> (profundidad detrás del balón, desplazamiento lateral hacia el lado abierto)
ATT_SHAPE = {
    9: (2.5, 2.0), 10: (5.0, 7.0), 12: (6.5, 12.0), 13: (8.0, 17.0), 14: (9.0, 25.0),
    11: (6.0, -20.0), 15: (14.0, 9.0),
    1: (3.0, -6.0), 2: (3.0, -9.0), 3: (3.5, -12.0),
    4: (3.0, 5.0), 5: (3.5, 8.0), 6: (4.0, 11.0),
    7: (4.0, 1.0), 8: (4.5, -2.0),
}
SCRUM_SLOTS = {1: (-0.55, -0.55), 2: (-0.55, 0.0), 3: (-0.55, 0.55), 4: (-1.45, -0.28),
               5: (-1.45, 0.28), 6: (-1.35, -0.95), 7: (-1.35, 0.95), 8: (-2.3, 0.0)}
RUCK_ATT_SLOTS = [(-0.75, -0.35), (-0.75, 0.35), (-1.45, 0.0), (-1.3, -0.8)]
RUCK_DEF_SLOTS = [(0.75, -0.35), (0.75, 0.35), (1.4, 0.0), (1.3, 0.8)]
MAUL_ATT_SLOTS = [(0.0, -0.55), (0.0, 0.55), (-0.6, -0.95), (-0.6, 0.95), (0.1, -1.1), (0.1, 1.1), (-0.55, 0.0)]
MAUL_DEF_SLOTS = [(0.75, -0.5), (0.75, 0.5), (0.8, 0.0), (0.6, -1.1), (0.6, 1.1), (1.4, 0.0)]
LINEOUT_NUMS = [1, 3, 4, 5, 6, 7, 8]


def _ang(v) -> float:
    return float(np.arctan2(v[1], v[0]))


def _rot(v, a):
    c, s = np.cos(a), np.sin(a)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


class Director:
    def __init__(self, world: World, cfg: TacticalConfig, rng: np.random.Generator):
        self.w = world
        self.cfg = cfg
        self.rng = rng
        self.p = world.pitch
        self.t = 0.0
        self.frame = 0
        self.phase = Phase.KICKOFF
        self.att = int(rng.integers(0, 2))
        self.carrier = -1
        self.ball = np.zeros(3)
        self.flight: dict | None = None
        self.events: list[dict] = []
        self._ev: dict | None = None
        self.st: dict = {}
        self.side = 1.0
        self.lanes = {0: {}, 1: {}}
        self.rd = world.rd if world.desorden > 0 else None      # sorteos del desorden (no tocan self.rng)
        self.dshape = {0: None, 1: None}
        self._new_lanes()

    # ================================================================ utilidades
    def U(self, rng_pair):
        return float(self.rng.uniform(*rng_pair))

    def _new_lanes(self):
        for team in (0, 1):
            self.lanes[team] = {n: (d + self.rng.normal(0, 0.8), l + self.rng.normal(0, 1.8))
                                for n, (d, l) in ATT_SHAPE.items()}
        b = self.ball[1]
        self.side = -np.sign(b) if abs(b) > 8 else float(self.rng.choice([-1.0, 1.0]))
        if self.rd is not None:
            # forma de la defensa en esta fase: huecos desiguales, ancho variable, jugadores retrasados o adelantados
            rd, g = self.rd, self.w.desorden
            for team in (0, 1):
                self.dshape[team] = {
                    "jit": rd.normal(0, 0.18 * g, 15),                       # en unidades de u ∈ [−1, 1]
                    "ancho": rd.uniform(18.0, 28.0),
                    "prof": {n: float(np.clip(rd.gamma(1.5, 0.7 * g) - 0.4 * g, -0.6, 4.0)) for n in range(1, 16)},
                    "atras": {n: rd.normal(0, 3.0 * g, 2) for n in (11, 14, 15)},
                }

    def _fijo(self, *ids):
        """Estos agentes siguen al director al pie de la letra (sin deambular ni retraso)."""
        if self.rd is not None:
            for i in ids:
                if isinstance(i, (list, tuple, np.ndarray)):
                    self.w.libre[list(i)] = False
                elif i is not None and i >= 0:
                    self.w.libre[int(i)] = False

    def _despacio(self, ids, T=(1.0, 4.0)):
        """Tras una agrupación: vuelven a su sitio andando un rato."""
        if self.rd is not None:
            for i in ids:
                self.w.slow_until[int(i)] = self.t + float(self.rd.uniform(*T))

    def _respiro(self, T=(0.0, 6.0), p=0.7):
        """Al pitar (melé, touche, penalti, ensayo): la mayoría se queda unos segundos de pie, recuperando, antes de
        ir a su sitio."""
        if self.rd is None:
            return
        w = self.w
        m = (w.kind == Kind.PLAYER) & (self.rd.random(w.n) < p)
        w.quieto_until[m] = self.t + self.rd.uniform(T[0], T[1], int(m.sum()))

    def _anda(self, i, extra=0.0):
        """Velocidad para ir andando a su sitio en balón parado: la de antes sin desorden, el paso propio con él."""
        return None if self.rd is None else float(self.w.anda[i]) + extra

    def _ev_start(self, typ, participants, pos):
        self._ev_end()
        self._ev = {"type": typ, "start_frame": self.frame,
                    "participants": sorted({int(i) for i in participants}),
                    "pos": [float(pos[0]), float(pos[1])]}

    def _ev_end(self):
        if self._ev is not None:
            self._ev["end_frame"] = self.frame
            self.events.append(self._ev)
            self._ev = None

    def _fit_offsets(self, ref_y: float, offs: np.ndarray, margin: float = 2.0) -> np.ndarray:
        """Comprime los desplazamientos laterales para que la línea quepa en el campo."""
        offs = np.array(offs, dtype=float)
        hw = self.p.hw - margin
        room_pos, room_neg = hw - ref_y, hw + ref_y
        if room_pos < 6:
            offs[offs > 0] *= -0.5
        if room_neg < 6:
            offs[offs < 0] *= -0.5
        pmax, nmax = offs.max(initial=0), -offs.min(initial=0)
        if pmax > room_pos > 0:
            offs[offs > 0] *= room_pos / pmax
        if nmax > room_neg > 0:
            offs[offs < 0] *= room_neg / nmax
        return offs

    def _attack_targets(self, team, ref_xy, exclude=(), depth_add=0.0, speed_frac=0.9):
        w = self.w
        s = DIRS[team]
        ex = set(exclude)
        idxs = [i for i in w.team_idx(team) if i not in ex]
        if not idxs:
            return
        lanes = self.lanes[team]
        deps = np.array([lanes[w.number[i]][0] for i in idxs]) + depth_add
        offs = self._fit_offsets(ref_xy[1], np.array([self.side * lanes[w.number[i]][1] for i in idxs]))
        tg = np.stack([ref_xy[0] - s * deps, ref_xy[1] + offs], axis=1)
        w.target[idxs] = self.p.clamp(tg, margin=1.0)
        w.speed_cmd[idxs] = w.vmax[idxs] * speed_frac

    def _defense_targets(self, team, ref_xy, gap=2.5, exclude=(), rushers=(), speed_frac=0.8):
        w = self.w
        sd = DIRS[team]
        ex = set(exclude) | set(rushers)
        back3 = [w.idx(team, n) for n in (11, 14, 15)]
        line = [i for i in w.team_idx(team) if i not in ex and i not in back3]
        ds = self.dshape[team]
        if line:
            u = np.linspace(-1, 1, len(line))
            ancho = 24.0
            if ds is not None:
                u = np.sort(np.clip(u + ds["jit"][:len(line)], -1.1, 1.1))
                ancho = ds["ancho"]
            offs = np.sign(u) * np.abs(u) ** 1.3 * ancho
            offs = self._fit_offsets(ref_xy[1], offs)
            order = np.argsort(w.pos[line, 1])
            tg = np.zeros((len(line), 2))
            for rank, li in enumerate(order):
                prof = ds["prof"][int(w.number[line[li]])] if ds is not None else 0.0
                tg[li] = (ref_xy[0] - sd * (gap + prof), ref_xy[1] + offs[rank])
            w.target[line] = self.p.clamp(tg, margin=1.0)
            w.speed_cmd[line] = w.vmax[line] * speed_frac
        for n, (dx, y) in {15: (gap + 20, ref_xy[1] * 0.4), 11: (gap + 9, -22.0), 14: (gap + 9, 22.0)}.items():
            i = w.idx(team, n)
            if i in ex:
                continue
            if ds is not None:
                dx, y = dx + ds["atras"][n][0], y + ds["atras"][n][1]
            w.target[i] = self.p.clamp(np.array([ref_xy[0] - sd * dx, y]), margin=1.0)
            w.speed_cmd[i] = w.vmax[i] * speed_frac
        for i in rushers:
            self._fijo(i)
            if self.carrier >= 0:
                c = self.carrier
                w.target[i] = w.pos[c] + w.vel[c] * 0.35
            w.speed_cmd[i] = w.vmax[i]

    def _start_flight(self, p0, p1, T, apex, on_land, receiver=-1, kind="pass"):
        self.flight = {"p0": np.array(p0, float), "p1": np.array(p1, float), "t0": self.t,
                       "T": float(T), "apex": float(apex), "on_land": on_land,
                       "receiver": int(receiver), "kind": kind}
        self.carrier = -1

    def _pass_to(self, receiver, z0=1.0):
        w = self.w
        d = np.linalg.norm(w.pos[receiver] - self.ball[:2])
        T = max(0.25, d / 14.0)
        p1 = w.pos[receiver] + w.vel[receiver] * T
        self._start_flight((self.ball[0], self.ball[1], z0), (p1[0], p1[1], 1.0), T, 0.3,
                           on_land=lambda r=receiver: self._catch(r), receiver=receiver, kind="pass")

    def _catch(self, r):
        self.carrier = int(r)
        self.att = int(self.w.team[r])
        self.st["carrier_speed"] = self.U((0.65, 1.0)) * self.w.vmax[r]
        self.st["drift"] = 0.0

    # ================================================================ bucle
    def start(self):
        name = self.cfg.start_phase
        w = self.w
        if name == "kickoff":
            self._enter_kickoff(self.att, setup_T=self.U((1.0, 2.5)), teleport=True)
        else:
            # colocación inicial cerca del centro y entrada directa en la fase pedida
            self.ball[:] = (self.rng.uniform(-25, 25), self.rng.uniform(-15, 15), 1.0)
            self._new_lanes()
            self._attack_targets(self.att, self.ball[:2])
            self._defense_targets(1 - self.att, self.ball[:2])
            w.pos[:30] = w.target[:30] + self.rng.normal(0, 0.5, (30, 2))
            if name == "scrum":
                self._enter_scrum(self.att, teleport=True)
            elif name == "lineout":
                side = float(self.rng.choice([-1.0, 1.0]))
                self._enter_lineout(self.att, self.ball[0], side, teleport=True)
            else:
                c = w.idx(self.att, int(self.rng.choice([10, 12, 13, 8])))
                self._enter_open_play(carrier=c)
        if w.n > 30:
            w.pos[30] = self.ball[:2] + np.array([-6.0, 6.0])
            w.pos[31] = (self.ball[0], -self.p.hw - 1.5)
            w.pos[32] = (self.ball[0], self.p.hw + 1.5)
        w.target[:] = w.pos

    def update(self, dt: float):
        w = self.w
        w.pose[:] = Pose.UPRIGHT
        if self.rd is not None:
            w.libre[:] = True
        w.fixed_heading[:] = np.nan
        w.sep[:] = True
        w.z_target[:] = 0.0
        getattr(self, f"_upd_{self.phase.name.lower()}")(dt)
        self._update_ball()
        self._officials()
        w.apply_transients(self.t)
        w.step(dt, self.ball[:2])
        self.t += dt
        self.frame += 1

    def _update_ball(self):
        w = self.w
        if self.flight is not None:
            f = self.flight
            u = (self.t - f["t0"]) / f["T"]
            if u >= 1.0:
                self.ball[:] = f["p1"]
                self.flight = None
                f["on_land"]()
            else:
                p = f["p0"] + (f["p1"] - f["p0"]) * u
                p[2] += 4 * f["apex"] * u * (1 - u)
                self.ball[:] = p
        elif self.carrier >= 0:
            c = self.carrier
            h = w.heading[c]
            self.ball[:2] = w.pos[c] + 0.3 * np.array([np.cos(h), np.sin(h)])
            self.ball[2] = 1.0 + w.z[c] if w.pose[c] in (Pose.UPRIGHT, Pose.LIFTED) else 0.3

    def _officials(self):
        w = self.w
        if w.n <= 30:
            return
        b = self.ball[:2]
        s = DIRS[self.att]
        if self.phase == Phase.SCRUM:
            m = self.st["m"]
            ref_t = m + np.array([0.0, 2.6 * (1 if m[1] < 0 else -1)])
        elif self.phase == Phase.LINEOUT:
            ref_t = np.array([self.st["xm"] + 4.0, self.st["sig"] * (self.p.hw - 10)])
        else:
            y_off = -np.sign(b[1]) * 6 if abs(b[1]) > 5 else 6.0
            ref_t = b + np.array([-s * 6.0, y_off])
        w.target[30] = self.p.clamp(ref_t, margin=1.0)
        w.speed_cmd[30] = 5.5
        bx = float(np.clip(b[0], -self.p.hl, self.p.hl))
        w.target[31] = (bx, -self.p.hw - 1.5)
        w.target[32] = (bx, self.p.hw + 1.5)
        w.speed_cmd[31:33] = 6.0
        w.fixed_heading[31] = np.pi / 2
        w.fixed_heading[32] = -np.pi / 2

    # ================================================================ juego abierto
    def _enter_open_play(self, carrier=-1):
        self._ev_end()
        self.phase = Phase.OPEN_PLAY
        if carrier >= 0:
            self.carrier = int(carrier)
            self.att = int(self.w.team[carrier])
        self.st = {"t0": self.t, "next_pass": self.t + self.U(self.cfg.pass_interval),
                   "drift": 0.0, "drift_t": self.t, "tackle_cd": self.t + 0.8,
                   "carrier_speed": self.U((0.65, 1.0)) * self.w.vmax[max(self.carrier, 0)]}
        self._new_lanes()

    def _upd_open_play(self, dt):
        w, st, cfg = self.w, self.st, self.cfg
        a, d = self.att, 1 - self.att
        s = DIRS[a]
        c = self.carrier
        t = self.t
        excl = []
        ref = self.ball[:2].copy()
        if c >= 0:
            if t >= st["drift_t"]:
                st["drift"] = float(np.clip(st["drift"] + self.rng.normal(0, 3.0), -8, 8))
                st["drift_t"] = t + 0.5
            if abs(w.pos[c, 1]) > self.p.hw - 8:
                st["drift"] = -np.sign(w.pos[c, 1]) * 5.0
            w.target[c] = w.pos[c] + np.array([s * 12.0, st["drift"]])
            w.speed_cmd[c] = st["carrier_speed"]
            self._fijo(c)
            excl.append(c)
            ref = w.pos[c].copy()
        self._attack_targets(a, ref, exclude=excl)
        if self.flight is not None and self.flight["receiver"] >= 0:
            r = self.flight["receiver"]
            w.target[r] = self.flight["p1"][:2]
            w.speed_cmd[r] = w.vmax[r]
            self._fijo(r)
        rushers = []
        if c >= 0:
            cand = [i for i in w.team_idx(d) if not w.busy(i, t)]
            near = w.nearest(cand, w.pos[c], k=2)
            rushers = [i for i in near if np.linalg.norm(w.pos[i] - w.pos[c]) < 15]
        self._defense_targets(d, ref, gap=2.5, rushers=rushers)

        if c < 0 or self.flight is not None:
            return
        # placaje
        dd = np.linalg.norm(w.pos[w.team_idx(d)] - w.pos[c], axis=1)
        j = int(np.argmin(dd))
        tackler = int(w.team_idx(d)[j])
        if dd[j] < 1.0 and t > st["tackle_cd"] and not w.busy(tackler, t):
            if self.rng.random() < cfg.p_tackle_contact:
                self._enter_ruck(tackler)
                return
            w.set_transient(tackler, Pose.GROUND, t + 0.9)   # placaje fallado
            st["tackle_cd"] = t + 1.0
        if t >= st["next_pass"]:
            self._try_pass()
            return
        if self.rng.random() < cfg.p_kick_per_s * dt and s * w.pos[c, 0] < self.p.hl - 25:
            self._enter_kick()
            return
        if self.rng.random() < cfg.p_knock_per_s * dt:
            self._enter_scrum(put_in=d)
            return
        if abs(w.pos[c, 1]) > self.p.hw:
            self._enter_lineout(d, w.pos[c, 0], float(np.sign(w.pos[c, 1])))
            return
        if s * w.pos[c, 0] > self.p.hl + 1.0:
            self._enter_try(c)

    def _try_pass(self):
        w, st = self.w, self.st
        c, a = self.carrier, self.att
        s = DIRS[a]
        cands = np.array([i for i in w.team_idx(a) if i != c and not w.busy(i, self.t)])
        if len(cands) == 0:
            st["next_pass"] = self.t + 0.5
            return
        rel = w.pos[cands] - w.pos[c]
        lat = np.abs(rel[:, 1])
        ok = (s * rel[:, 0] < 0.5) & (lat > 2) & (lat < 16)
        if not ok.any():
            st["next_pass"] = self.t + 0.5
            return
        wts = 1.0 / (1.0 + np.abs(lat[ok] - 7.0))
        r = int(self.rng.choice(cands[ok], p=wts / wts.sum()))
        self._pass_to(r)
        st["next_pass"] = self.t + self.U(self.cfg.pass_interval) + 0.8

    # ================================================================ ruck
    def _enter_ruck(self, tackler, tackled=None):
        w, cfg, t = self.w, self.cfg, self.t
        a, d = self.att, 1 - self.att
        s = DIRS[a]
        c = self.carrier if tackled is None else tackled
        p = w.pos[c].copy()
        D = self.U(cfg.ruck_duration)
        w.set_transient(c, Pose.GROUND, t + D + 0.2)
        jackal = self.rng.random() < cfg.p_jackal
        w.set_transient(tackler, Pose.GROUND, t + (0.4 if jackal else self.U((0.6, 1.5))))
        ka = int(self.rng.integers(cfg.ruck_attackers[0], cfg.ruck_attackers[1] + 1))
        kd = int(self.rng.integers(cfg.ruck_defenders[0], cfg.ruck_defenders[1] + 1))
        # el medio de melé no entra al ruck
        sh = w.idx(a, 9)
        if sh == c:
            sh = w.nearest([w.idx(a, n) for n in (10, 12, 13, 15)], p, 1)[0]
        pool = [i for i in w.team_idx(a) if i not in (c, sh) and not w.busy(i, t)]
        # preferencia por delanteros: distancia penalizada para los tres cuartos
        dist = np.linalg.norm(w.pos[pool] - p, axis=1) * np.where(w.number[pool] <= 8, 1.0, 1.6)
        att_join = [int(pool[k]) for k in np.argsort(dist)[:ka]]
        dpool = [i for i in w.team_idx(d) if i != tackler and not w.busy(i, t)]
        def_join = w.nearest(dpool, p, kd)
        if jackal:
            def_join = [tackler] + def_join
        def_join = def_join[:len(RUCK_DEF_SLOTS)]
        self.carrier = -1
        self.flight = None
        self.phase = Phase.RUCK
        self.st = {"p": p, "D": D, "t0": t, "att_join": att_join, "def_join": def_join, "sh": int(sh),
                   "tackled": int(c), "tackler": int(tackler), "jackal": bool(jackal), "limpio": False}
        if self.rd is not None:
            # choque: los dos siguen juntos con la velocidad media (antes se cruzaban y cada uno caía al otro lado)
            v = 0.5 * (w.vel[c] + w.vel[tackler])
            w.vel[c] = v
            w.vel[tackler] = v
        self._ev_start("ruck", [c, tackler] + att_join + def_join, p)

    def _bind(self, i, slot, heading, pose=Pose.BENT, near=1.2):
        w = self.w
        w.target[i] = slot
        w.speed_cmd[i] = w.vmax[i]
        if np.linalg.norm(w.pos[i] - slot) < near:
            w.pose[i] = pose
            w.fixed_heading[i] = heading
            w.sep[i] = False
            w.speed_cmd[i] = 1.5

    def _upd_ruck(self, dt):
        w, st, t = self.w, self.st, self.t
        a, d = self.att, 1 - self.att
        s = DIRS[a]
        tin = t - st["t0"]
        if self.rd is not None and tin < 0.8:
            st["p"] = w.pos[st["tackled"]].copy()         # el ruck se forma donde queda el placado
        p = st["p"]
        self._fijo(st["att_join"], st["def_join"], st["tackled"], st["tackler"], st["sh"])
        if self.rd is None:
            self.ball[:] = (p[0] + s * 0.4, p[1], 0.15)
        else:
            self.ball[:] = (p[0] - s * 0.6, p[1], 0.15)    # el placado lo deja hacia los suyos
        w.target[st["tackled"]] = p
        for k, i in enumerate(st["att_join"]):
            dx, dy = RUCK_ATT_SLOTS[k]
            self._bind(i, p + np.array([s * dx, dy]), _ang((s, 0)))
        for k, i in enumerate(st["def_join"]):
            dx, dy = RUCK_DEF_SLOTS[k]
            if self.rd is not None and k == 0 and st["jackal"] and not st["limpio"]:
                dx, dy = 0.25, 0.25                       # jackal: junto al placado, a por el balón
            self._bind(i, p + np.array([s * dx, dy]), _ang((-s, 0)))
        if self.rd is not None:
            self._limpieza(st, s, t)
        sh = st["sh"]
        w.target[sh] = p - np.array([s * 1.7, 0.0])
        w.speed_cmd[sh] = w.vmax[sh]
        if tin > st["D"] - 0.8 and np.linalg.norm(w.pos[sh] - w.target[sh]) < 1.0:
            w.pose[sh] = Pose.CROUCH
        busy_att = st["att_join"] + [st["tackled"], sh]
        self._attack_targets(a, p - np.array([s * 1.7, 0.0]), exclude=busy_att, depth_add=1.0)
        self._defense_targets(d, p, gap=2.3, exclude=st["def_join"])
        if st["tackler"] not in st["def_join"] and w.busy(st["tackler"], t):
            # el placador se aparta rodando
            w.target[st["tackler"]] = p + np.array([s * 1.2, 1.0])
        if tin >= st["D"]:
            self._end_ruck()

    def _limpieza(self, st, s, t):
        """Con desorden: cuando chocan el primer atacante y el primer defensor atados, el defensor puede acabar en el
        suelo, empujado hacia su lado (limpieza; más a menudo si hacía jackal), y a veces el atacante se va al suelo
        encima del balón. Una vez por ruck; el limpiado vuelve a su línea al levantarse."""
        w, rd, cfg = self.w, self.rd, self.cfg
        if st["limpio"] or not st["att_join"] or not st["def_join"]:
            return
        i, j = st["att_join"][0], st["def_join"][0]
        if not (w.pose[i] == Pose.BENT and w.pose[j] == Pose.BENT) or w.busy(j, t):
            return
        st["limpio"] = True
        if rd.random() < cfg.p_limpieza + (0.25 if st["jackal"] else 0.0):
            w.set_transient(j, Pose.GROUND, t + float(rd.uniform(0.8, 1.8)))
            w.vel[j] = np.array([s * 3.5, float(rd.normal(0, 1.0))])
            st["def_join"] = st["def_join"][1:]
        if rd.random() < cfg.p_sellar:
            w.set_transient(i, Pose.GROUND, t + float(rd.uniform(0.5, 1.2)))

    def _end_ruck(self):
        w, st, t = self.w, self.st, self.t
        a, d = self.att, 1 - self.att
        self._ev_end()
        w.set_transient(st["tackled"], Pose.CROUCH, t + (0.7 if self.rd is None else float(self.rd.uniform(1.1, 1.7))))
        self._despacio(st["att_join"] + st["def_join"] + [st["tackled"], st["tackler"]])
        p = st["p"]
        if self.rd is not None and self.rd.random() < self.cfg.p_penal:
            self._enter_penal(a if self.rd.random() < 0.6 else d, p)
            return
        if self.rng.random() < self.cfg.p_turnover:
            cands = [i for i in w.team_idx(d) if not w.busy(i, t)]
            c = w.nearest(cands, p, 1)[0]
            self._enter_open_play(carrier=c)
            return
        sh = st["sh"]
        self.ball[:2] = w.pos[sh]
        self._enter_open_play(carrier=-1)
        r = self._first_receiver(a, exclude=st["att_join"] + [st["tackled"], sh])
        self._pass_to(r, z0=0.3)

    def _first_receiver(self, team, exclude=()):
        w = self.w
        s = DIRS[team]
        ex = set(exclude)
        cands = [i for i in w.team_idx(team) if i not in ex and not w.busy(i, self.t)]
        rel = w.pos[cands] - self.ball[:2]
        dist = np.linalg.norm(rel, axis=1)
        score = np.abs(dist - 6.0) + np.where(s * rel[:, 0] > 0, 20.0, 0.0)
        return int(cands[int(np.argmin(score))])

    # ================================================================ melé
    def _enter_scrum(self, put_in, teleport=False):
        w = self.w
        m = np.array([np.clip(self.ball[0], -self.p.hl + 5, self.p.hl - 5),
                      np.clip(self.ball[1], -self.p.hw + 5, self.p.hw - 5)])
        self.phase = Phase.SCRUM
        self.att = int(put_in)
        self.carrier = -1
        self.flight = None
        winner = put_in if self.rng.random() < 0.7 else 1 - put_in
        self.st = {"m": m.copy(), "t0": self.t, "sub": "gather", "sub_t": self.t, "put_in": int(put_in),
                   "push_T": self.U(self.cfg.scrum_push), "angle": 0.0, "wheel": self.rng.normal(0, 0.08),
                   "push_dir": DIRS[winner], "push_v": self.U((0.1, 0.35))}
        if self.rd is not None:
            # escenario que empieza en la melé (ya colocados): lo de andar y esperar ya ha pasado
            self.st["espera"] = float(self.rd.uniform(*((2.0, 6.0) if teleport else self.cfg.espera_mele)))
            if not teleport:
                self._respiro()
        self._new_lanes()
        fwds = [w.idx(tm, n) for tm in (0, 1) for n in range(1, 9)]
        if teleport:
            for tm in (0, 1):
                for n, slot in self._scrum_slots(tm).items():
                    w.pos[w.idx(tm, n)] = slot + self.rng.normal(0, 0.8, 2)
        self._ev_start("scrum", fwds, m)

    def _scrum_slots(self, team, pull_back=0.0):
        s = DIRS[team]
        st = self.st
        out = {}
        for n, (fx, fy) in SCRUM_SLOTS.items():
            off = _rot(np.array([s * (fx - pull_back), s * fy]), st["angle"])
            out[n] = st["m"] + off
        return out

    def _upd_scrum(self, dt):
        w, st, t = self.w, self.st, self.t
        sub = st["sub"]
        tin = t - st["sub_t"]
        pi = st["put_in"]
        sp = DIRS[pi]
        self._fijo([w.idx(tm, n) for tm in (0, 1) for n in range(1, 10)])
        if sub == "push":
            st["m"][0] += st["push_dir"] * st["push_v"] * dt
            st["angle"] += st["wheel"] * dt
        all_close = True
        for tm in (0, 1):
            s = DIRS[tm]
            slots = self._scrum_slots(tm, pull_back=0.3 if sub == "crouch" else 0.0)
            for n, slot in slots.items():
                i = w.idx(tm, n)
                w.target[i] = slot
                dist = np.linalg.norm(w.pos[i] - slot)
                if sub == "gather":
                    w.speed_cmd[i] = 3.0 if self.rd is None else self._anda(i, 0.4 * (dist > 6))
                    all_close &= dist < 1.0
                    if dist < 1.5:
                        w.fixed_heading[i] = _ang((s, 0)) + st["angle"]
                        w.sep[i] = False
                else:
                    w.speed_cmd[i] = 1.5
                    w.fixed_heading[i] = _ang((s, 0)) + st["angle"]
                    w.sep[i] = False
                    w.pose[i] = Pose.CROUCH if sub == "crouch" else Pose.SCRUM
        # medios de melé
        sh = w.idx(pi, 9)
        osh = w.idx(1 - pi, 9)
        m = st["m"]
        if sub == "out":
            w.target[sh] = m + np.array([-sp * 3.0, 0.0])
            w.pose[sh] = Pose.CROUCH if np.linalg.norm(w.pos[sh] - w.target[sh]) < 1.0 else Pose.UPRIGHT
        else:
            w.target[sh] = m + np.array([-sp * 0.3, -sp * 1.4])
        w.target[osh] = m + np.array([sp * 0.6, -sp * 1.7])
        w.speed_cmd[[sh, osh]] = 4.0
        self.ball[:] = (w.pos[sh][0], w.pos[sh][1], 0.6)
        for tm in (0, 1):
            s = DIRS[tm]
            excl = [w.idx(tm, n) for n in range(1, 10)]
            self._attack_targets(tm, m - np.array([s * 4.0, 0.0]), exclude=excl, speed_frac=0.6)
        if self.rd is not None and sub == "gather":
            w.slow_until[:] = np.maximum(w.slow_until, t + 0.2)       # juego parado: nadie corre
        # transición de subfases
        if self.rd is not None:
            listo = (all_close and tin > st["espera"]) or tin > st["espera"] + 15.0
        else:
            listo = all_close or tin > 12.0
        if sub == "gather" and listo:
            st["sub"], st["sub_t"] = "crouch", t
        elif sub == "crouch" and tin > 1.2:
            st["sub"], st["sub_t"] = "set", t
        elif sub == "set" and tin > 0.8:
            st["sub"], st["sub_t"] = "push", t
        elif sub == "push" and tin > st["push_T"]:
            st["sub"], st["sub_t"] = "out", t
        elif sub == "out" and tin > 1.0:
            for tm in (0, 1):
                for n in (1, 2, 3):
                    w.set_transient(w.idx(tm, n), Pose.CROUCH, t + 0.4)
            self._despacio([w.idx(tm, n) for tm in (0, 1) for n in range(1, 9)], T=(1.5, 5.0))
            self.ball[:2] = w.pos[sh]
            self._enter_open_play(carrier=-1)
            self.att = pi
            r = self._first_receiver(pi, exclude=[w.idx(pi, n) for n in range(1, 10)])
            self._pass_to(r, z0=0.3)

    # ================================================================ touche y maul
    def _enter_lineout(self, throw, x, side, teleport=False):
        w = self.w
        xm = float(np.clip(x, -self.p.hl + 5, self.p.hl - 5))
        self.phase = Phase.LINEOUT
        self.att = int(throw)
        self.carrier = -1
        self.flight = None
        k = int(self.rng.integers(1, 5))
        contest = self.rng.random() < 0.5
        self.st = {"xm": xm, "sig": float(side), "t0": self.t, "sub": "setup", "sub_t": self.t,
                   "setup_T": self.U(self.cfg.lineout_setup), "jk": k, "contest": contest,
                   "jumper": w.idx(throw, LINEOUT_NUMS[k])}
        if self.rd is not None:
            # escenario que empieza en la touche (ya colocados): saque enseguida
            self.st["setup_T"] = float(self.rd.uniform(*((2.0, 5.0) if teleport else self.cfg.espera_touche)))
            if not teleport:
                self._respiro()
        self._new_lanes()
        self.side = -float(side)
        parts = [w.idx(tm, n) for tm in (0, 1) for n in LINEOUT_NUMS + [2]]
        if teleport:
            self._lineout_targets()
            w.pos[parts] = w.target[parts] + self.rng.normal(0, 0.6, (len(parts), 2))
        self._ev_start("lineout", parts, (xm, side * self.p.hw))

    def _lineout_targets(self):
        w, st = self.w, self.st
        xm, sig, hw = st["xm"], st["sig"], self.p.hw
        thr = self.att
        n = len(LINEOUT_NUMS)
        for tm in (0, 1):
            s = DIRS[tm]
            for k, num in enumerate(LINEOUT_NUMS):
                i = w.idx(tm, num)
                w.target[i] = (xm - s * 0.5, sig * (hw - 5 - k * 10 / (n - 1)))
                w.speed_cmd[i] = 3.5 if self.rd is None else self._anda(i)
                w.fixed_heading[i] = _ang((0, sig)) if np.linalg.norm(w.pos[i] - w.target[i]) < 1.5 else np.nan
            i9 = w.idx(tm, 9)
            w.target[i9] = (xm - s * 1.5, sig * (hw - 17))
            w.speed_cmd[i9] = 4.0 if self.rd is None else self._anda(i9, 0.3)
            for k, num in enumerate((10, 12, 13, 15, 14, 11)):
                i = w.idx(tm, num)
                depth = 10 + (k * 1.2 if tm == thr else 0.0)
                y = sig * (hw - 18 - k * 7)
                w.target[i] = self.p.clamp(np.array([xm - s * depth, y]), margin=1.0)
                w.speed_cmd[i] = 4.0 if self.rd is None else self._anda(i, 0.3)
        h = w.idx(thr, 2)
        w.target[h] = (xm, sig * (hw + 0.4))
        w.fixed_heading[h] = _ang((0, -sig))
        oh = w.idx(1 - thr, 2)
        w.target[oh] = (xm - DIRS[1 - thr] * 1.0, sig * (hw - 2.5))
        for i in (h, oh):
            w.speed_cmd[i] = 3.5 if self.rd is None else self._anda(i)

    def _upd_lineout(self, dt):
        w, st, t = self.w, self.st, self.t
        self._lineout_targets()
        sub = st["sub"]
        tin = t - st["sub_t"]
        thr = self.att
        jumper = st["jumper"]
        jk = st["jk"]
        lifters = [w.idx(thr, LINEOUT_NUMS[q]) for q in (jk - 1, jk + 1) if 0 <= q < len(LINEOUT_NUMS)]
        opp_j = w.idx(1 - thr, LINEOUT_NUMS[jk])
        h = w.idx(thr, 2)
        self._fijo([w.idx(tm, n) for tm in (0, 1) for n in LINEOUT_NUMS + [2, 9]])
        if sub == "setup":
            self.ball[:] = (w.pos[h][0], w.pos[h][1], 1.0)
            listos = True
            if self.rd is not None:
                w.slow_until[:] = np.maximum(w.slow_until, t + 0.2)   # juego parado: nadie corre
                # el saque espera a que la fila esté formada y luego unos segundos (cantar la jugada); 45 s como mucho
                fila = [w.idx(tm, n) for tm in (0, 1) for n in LINEOUT_NUMS] + [h]
                if "t_fila" not in st and np.all(np.linalg.norm(w.pos[fila] - w.target[fila], axis=1) < 1.5):
                    st["t_fila"] = t + float(self.rd.uniform(3.0, 10.0))
                listos = t > st.get("t_fila", np.inf) or tin > 45.0
            if tin > st["setup_T"] and listos:
                st["sub"], st["sub_t"] = "throw", t
                p1 = np.array([w.target[jumper][0], w.target[jumper][1], 3.0])
                self._start_flight((w.pos[h][0], w.pos[h][1], 2.2), p1, 0.75, 0.6,
                                   on_land=self._lineout_catch, kind="throw")
        if sub in ("throw", "hold"):
            for i in [jumper] + ([opp_j] if st["contest"] else []):
                w.z_target[i] = 1.1
                w.pose[i] = Pose.LIFTED
            for i in lifters:
                w.fixed_heading[i] = _ang(w.pos[jumper] - w.pos[i])
            if sub == "hold":
                self.carrier = jumper
                if tin > 0.8:
                    st["sub"], st["sub_t"] = "land", t
        if sub == "land":
            self.carrier = jumper
            if tin > 0.6:
                if self.rng.random() < self.cfg.p_maul:
                    self._enter_maul(jumper)
                else:
                    self.ball[:2] = w.pos[jumper]
                    self._enter_open_play(carrier=-1)
                    self._pass_to(w.idx(thr, 9))

    def _lineout_catch(self):
        self.st["sub"], self.st["sub_t"] = "hold", self.t
        self.carrier = self.st["jumper"]

    def _enter_maul(self, carrier):
        w, cfg = self.w, self.cfg
        a, d = self.att, 1 - self.att
        s = DIRS[a]
        c = int(carrier)
        center = w.pos[c] + np.array([s * 0.8, 0.0])
        ka = int(self.rng.integers(4, len(MAUL_ATT_SLOTS) + 1))
        kd = int(self.rng.integers(3, len(MAUL_DEF_SLOTS) + 1))
        apool = [i for i in w.team_idx(a) if i != c and w.number[i] <= 8]
        att_join = w.nearest(apool, center, ka)
        def_join = w.nearest(list(w.team_idx(d)), center, kd)
        self.phase = Phase.MAUL
        self.carrier = c
        self.flight = None
        self.st = {"center": center, "t0": self.t, "D": self.U(cfg.maul_duration), "v": self.U((0.3, 1.2)),
                   "drift": self.rng.normal(0, 0.15), "att_join": att_join, "def_join": def_join, "carrier": c}
        self._ev_start("maul", [c] + att_join + def_join, center)

    def _upd_maul(self, dt):
        w, st, t = self.w, self.st, self.t
        a, d = self.att, 1 - self.att
        s = DIRS[a]
        st["center"] = st["center"] + np.array([s * st["v"], st["drift"]]) * dt
        cen = st["center"]
        c = st["carrier"]
        self._fijo(st["att_join"], st["def_join"], c)
        self._bind(c, cen + np.array([-s * 1.1, 0.0]), _ang((s, 0)), near=1.5)
        for k, i in enumerate(st["att_join"]):
            fx, fy = MAUL_ATT_SLOTS[k]
            self._bind(i, cen + np.array([s * fx, fy]), _ang((s, 0)), near=1.5)
        for k, i in enumerate(st["def_join"]):
            fx, fy = MAUL_DEF_SLOTS[k]
            self._bind(i, cen + np.array([s * fx, fy]), _ang((-s, 0)), near=1.5)
        self.carrier = -1
        self.ball[:] = (w.pos[c][0], w.pos[c][1], 0.9)
        self._attack_targets(a, cen - np.array([s * 2.5, 0.0]), exclude=st["att_join"] + [c], speed_frac=0.7)
        self._defense_targets(d, cen, gap=2.2, exclude=st["def_join"])
        if t - st["t0"] > st["D"]:
            self._ev_end()
            self._despacio(st["att_join"] + st["def_join"])
            if self.rng.random() < self.cfg.p_maul_collapse:
                self.carrier = c
                tackler = st["def_join"][0]
                self._enter_ruck(tackler, tackled=c)
            else:
                self.ball[:2] = w.pos[c]
                self._enter_open_play(carrier=-1)
                self._pass_to(w.idx(a, 9), z0=0.6)

    # ================================================================ patadas
    def _enter_kick(self):
        w = self.w
        a, d = self.att, 1 - self.att
        s = DIRS[a]
        c = self.carrier
        dist = self.U(self.cfg.kick_distance)
        land = w.pos[c] + np.array([s * dist, self.rng.normal(0, 12)])
        if self.rng.random() < self.cfg.p_kick_touch:   # patada a la banda
            sy = np.sign(w.pos[c, 1]) or 1.0
            land[1] = sy * (self.p.hw + self.U((1.0, 6.0)))
        land[0] = np.clip(land[0], -self.p.hl + 3, self.p.hl - 3)
        T = self.U((2.2, 3.8))
        self._kick(c, land, T, self.U((8, 22)), chasers=[i for i in w.team_idx(a) if s * (w.pos[i, 0] - w.pos[c, 0]) <= 0.5])

    def _kick(self, kicker, land, T, apex, chasers):
        w = self.w
        d = 1 - self.att
        self.phase = Phase.KICK
        recv = w.nearest(list(w.team_idx(d)), land, 2)
        self.st = {"land": np.array(land, float), "kicker": int(kicker), "t0": self.t,
                   "out": abs(land[1]) > self.p.hw, "receivers": recv, "chasers": list(chasers),
                   "kick_x": float(w.pos[kicker][0])}
        self._start_flight((self.ball[0], self.ball[1], 0.6), (land[0], land[1], 1.2), T, apex,
                           on_land=self._kick_land, kind="kick")
        self._ev_start("kick", [kicker] + recv, land)

    def _upd_kick(self, dt):
        w, st = self.w, self.st
        a, d = self.att, 1 - self.att
        s = DIRS[a]
        land = self.p.clamp(st["land"], margin=0.5)
        self._attack_targets(a, w.pos[st["kicker"]], speed_frac=0.5)
        for k, i in enumerate(st["chasers"]):
            w.target[i] = land - np.array([s * (3 + 2 * (k % 4)), (k - len(st["chasers"]) / 2) * 3.0])
            w.speed_cmd[i] = w.vmax[i] * 0.9
        self._defense_targets(d, land + np.array([s * 4.0, 0.0]), gap=3.0, exclude=st["receivers"], speed_frac=0.85)
        for i in st["receivers"]:
            w.target[i] = land
            w.speed_cmd[i] = w.vmax[i]
        self._fijo(st["receivers"])

    def _kick_land(self):
        w, st = self.w, self.st
        d = 1 - self.att
        land = st["land"]
        if st["out"]:
            self._ev_end()
            self._enter_lineout(self.att if st.get("penal") else d, land[0], float(np.sign(land[1])))
            return
        dpl = list(w.team_idx(d))
        catcher = w.nearest(dpl, land, 1)[0]
        if np.linalg.norm(w.pos[catcher] - land[:2]) > 5.0:
            catcher = w.nearest(list(range(30)), land, 1)[0]
        self._enter_open_play(carrier=catcher)

    # ================================================================ penalti
    def _enter_penal(self, team, mark):
        """Penalti a favor de `team` (solo con desorden): el juego se para; el infractor recula 10 m andando, el
        pateador va a la marca y, tras la espera, patea a la banda (saca su equipo) o juega rápido."""
        w, rd = self.w, self.rd
        self.phase = Phase.PENAL
        self.att = int(team)
        self.carrier = -1
        self.flight = None
        kicker = w.idx(team, int(rd.choice([10, 10, 9, 15])))
        mark = self.p.clamp(np.asarray(mark, float), margin=3.0)
        self.st = {"t0": self.t, "D": float(rd.uniform(*self.cfg.espera_penal)), "mark": mark, "kicker": kicker,
                   "banda": bool(rd.random() < 0.75)}
        self._respiro()
        w.quieto_until[kicker] = 0.0
        self._ev_start("penal", [kicker], mark)

    def _upd_penal(self, dt):
        w, st, t = self.w, self.st, self.t
        a, o = self.att, 1 - self.att
        mark, kicker = st["mark"], st["kicker"]
        so = DIRS[o]
        w.slow_until[:] = np.maximum(w.slow_until, t + 0.2)           # juego parado: nadie corre
        # el infractor, a 10 m por detrás de la marca (en su sentido de ataque)
        for i in w.team_idx(o):
            dx = so * (w.pos[i, 0] - mark[0])
            w.target[i] = w.pos[i] if dx < -10.0 else (mark[0] - so * 10.5, w.pos[i, 1])
            w.speed_cmd[i] = 1.6
        self._attack_targets(a, mark, exclude=[kicker], speed_frac=0.3)
        w.target[kicker] = mark
        w.speed_cmd[kicker] = 1.5
        self._fijo(kicker)
        self.ball[:] = (w.pos[kicker][0], w.pos[kicker][1], 1.0)
        if t - st["t0"] < st["D"] or np.linalg.norm(w.pos[kicker] - mark) > 1.0:
            return
        self._ev_end()
        self.carrier = kicker
        if not st["banda"]:                                          # juega rápido
            self._enter_open_play(carrier=kicker)
            return
        s = DIRS[a]
        sy = np.sign(mark[1]) or 1.0
        land = np.array([np.clip(mark[0] + s * self.U((10.0, 30.0)), -self.p.hl + 5, self.p.hl - 5),
                         sy * (self.p.hw + self.U((1.0, 5.0)))])
        self._kick(kicker, land, self.U((2.0, 3.0)), self.U((8, 16)), chasers=[])
        self.st["penal"] = True

    # ================================================================ ensayo y saque
    def _enter_try(self, scorer):
        w = self.w
        self.phase = Phase.TRY
        self.st = {"t0": self.t, "scorer": int(scorer)}
        w.set_transient(scorer, Pose.GROUND, self.t + 1.2)
        self._ev_start("try", [scorer], w.pos[scorer])

    def _upd_try(self, dt):
        w = self.w
        w.target[:30] = w.pos[:30]
        w.speed_cmd[:30] = 1.0
        if self.t - self.st["t0"] > 2.5:
            self._ev_end()
            self.phase = Phase.RESET
            k = 1 - self.att
            self.st = {"t0": self.t, "D": self.U(self.cfg.reset_duration), "kick_team": k,
                       "form": self._kickoff_formation(k)}
            if self.rd is not None:
                self.st["D"] = float(self.rd.uniform(*self.cfg.espera_ensayo))
                self._respiro(T=(2.0, 10.0), p=0.8)
            self.carrier = -1

    def _upd_reset(self, dt):
        w, st = self.w, self.st
        w.target[:30] = st["form"]
        w.speed_cmd[:30] = 1.8
        if self.rd is not None:
            w.slow_until[:] = np.maximum(w.slow_until, self.t + 0.2)
        self.ball[2] = 1.0
        if self.t - st["t0"] > st["D"]:
            self._enter_kickoff(st["kick_team"], setup_T=self.U((2.0, 4.0)))

    def _kickoff_formation(self, k):
        w, rng = self.w, self.rng
        r = 1 - k
        hw = self.p.hw
        form = np.zeros((30, 2))
        ys = rng.permutation(np.linspace(-hw + 3, hw - 3, 14))
        q = 0
        for num in range(1, 16):
            i = w.idx(k, num)
            if num == 10:
                form[i] = (-DIRS[k] * 2.0, 0.0)
            else:
                form[i] = (-DIRS[k] * rng.uniform(0.5, 4.0), ys[q])
                q += 1
        for num in range(1, 16):
            i = w.idx(r, num)
            if num <= 8:
                form[i] = (DIRS[k] * rng.uniform(11, 18), rng.uniform(-20, 20))
            else:
                form[i] = (DIRS[k] * rng.uniform(25, 45), rng.uniform(-hw + 5, hw - 5))
        return form

    def _enter_kickoff(self, k, setup_T=3.0, teleport=False):
        w = self.w
        self.phase = Phase.KICKOFF
        self.att = int(k)
        self.carrier = -1
        self.flight = None
        form = self._kickoff_formation(k)
        if teleport:
            w.pos[:30] = form + self.rng.normal(0, 0.3, (30, 2))
        self.ball[:] = (0.0, 0.0, 0.2)
        self.st = {"t0": self.t, "setup_T": setup_T, "form": form, "k": int(k)}

    def _upd_kickoff(self, dt):
        w, st = self.w, self.st
        k = st["k"]
        w.target[:30] = st["form"]
        w.speed_cmd[:30] = 2.5
        kicker = w.idx(k, 10)
        self._fijo(kicker)
        if self.t - st["t0"] > st["setup_T"]:
            w.target[kicker] = (0.0, 0.0)
            w.speed_cmd[kicker] = 4.0
            if np.linalg.norm(w.pos[kicker]) < 0.7:
                land = np.array([DIRS[k] * self.U((12, 32)), self.U((-22, 22))])
                self._kick(kicker, land, self.U((2.5, 3.3)), self.U((13, 20)), chasers=list(w.team_idx(k)))
