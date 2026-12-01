"""Esquema de etiquetas y política de oclusión (debe coincidir con tu etiquetado real en CVAT)."""
from __future__ import annotations

from dataclasses import dataclass, field, fields


@dataclass
class LabelSchema:
    label: str = "jugador"
    team_attr: str = "equipo"
    team_values: list = field(default_factory=lambda: ["A", "B"])
    number_attr: str = "dorsal"
    referee_label: str | None = None     # p.ej. "arbitro" para exportar también a los árbitros
    # política de oclusión: caja de la parte visible
    box: str = "visible"                 # "visible" | "amodal"
    min_vis: float = 0.10                # por debajo: sin caja (outside en CVAT)
    min_area: float = 40.0               # píxeles visibles mínimos (resolución completa)
    occluded_below: float = 0.50         # por debajo: occluded=1 en CVAT


def schema_from_dict(d: dict) -> LabelSchema:
    names = {f.name for f in fields(LabelSchema)}
    return LabelSchema(**{k: v for k, v in d.items() if k in names})
