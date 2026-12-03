"""Geometría del campo de rugby (coordenadas en metros, origen en el centro).

Eje x: a lo largo del campo (de línea de ensayo a línea de ensayo).
Eje y: a lo ancho (de banda a banda). z: hacia arriba.
El equipo 0 ataca hacia +x y el equipo 1 hacia -x.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Pitch:
    length: float = 100.0      # campo de juego (entre líneas de ensayo)
    width: float = 70.0
    in_goal: float = 10.0      # profundidad de la zona de marca

    @property
    def hl(self) -> float:
        return self.length / 2

    @property
    def hw(self) -> float:
        return self.width / 2

    @classmethod
    def random(cls, rng: np.random.Generator, small: bool = False) -> "Pitch":
        """small: campos municipales y multideporte (p. ej. el del vídeo real: ~90 × 62,6 m)."""
        if small:
            return cls(length=float(rng.uniform(84, 100)), width=float(rng.uniform(58, 70)),
                       in_goal=float(rng.uniform(5, 10)))
        return cls(length=float(rng.uniform(94, 100)), width=float(rng.uniform(66, 70)),
                   in_goal=float(rng.uniform(6, 12)))

    def clamp(self, p: np.ndarray, margin: float = 0.5, allow_in_goal: bool = True) -> np.ndarray:
        lx = self.hl + (self.in_goal if allow_in_goal else 0.0) - margin
        out = np.array(p, dtype=float, copy=True)
        out[..., 0] = np.clip(out[..., 0], -lx, lx)
        out[..., 1] = np.clip(out[..., 1], -self.hw + margin, self.hw - margin)
        return out

    def line_segments(self) -> list[dict]:
        """Líneas pintadas: lista de {'p0','p1','dashed'} en metros (z=0)."""
        hl, hw, ig = self.hl, self.hw, self.in_goal
        segs: list[dict] = []

        def seg(p0, p1, dashed=False, kind="line"):
            segs.append({"p0": np.array(p0, float), "p1": np.array(p1, float), "dashed": dashed, "kind": kind})

        # bandas y líneas de balón muerto
        seg((-hl - ig, -hw), (hl + ig, -hw), kind="touch")
        seg((-hl - ig, hw), (hl + ig, hw), kind="touch")
        seg((-hl - ig, -hw), (-hl - ig, hw), kind="dead")
        seg((hl + ig, -hw), (hl + ig, hw), kind="dead")
        # líneas de ensayo, 22 m, medio campo, 10 m (discontinua)
        for s in (-1, 1):
            seg((s * hl, -hw), (s * hl, hw), kind="try")
            seg((s * (hl - 22), -hw), (s * (hl - 22), hw), kind="22")
            seg((s * 10, -hw), (s * 10, hw), dashed=True, kind="10")
        seg((0, -hw), (0, hw), kind="half")
        # líneas de 5 m y 15 m paralelas a la banda (discontinuas)
        for s in (-1, 1):
            for d in (5, 15):
                seg((-hl, s * (hw - d)), (hl, s * (hw - d)), dashed=True, kind=f"{d}m")
            # 5 m paralelas a la línea de ensayo
            seg((s * (hl - 5), -hw), (s * (hl - 5), hw), dashed=True, kind="5m_try")
        return segs

    def posts(self) -> list[dict]:
        """Palos en H: centro (x), separación 5.6 m, larguero a 3 m."""
        return [{"x": s * self.hl, "half_gap": 2.8, "crossbar": 3.0, "height": 11.0} for s in (-1, 1)]
