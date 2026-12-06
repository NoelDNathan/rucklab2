"""Códigos enteros compartidos por el simulador, el render y las métricas."""
from enum import IntEnum


class Pose(IntEnum):
    """Postura geométrica del cuerpo (lo que ve la cámara)."""
    UPRIGHT = 0   # de pie / caminando / corriendo
    BENT = 1      # inclinado (ruck, maul)
    SCRUM = 2     # tronco casi horizontal (melé)
    CROUCH = 3    # agachado (medio de melé, levantándose)
    GROUND = 4    # tumbado en el suelo
    LIFTED = 5    # levantado en el aire (saltador de touche)


class Phase(IntEnum):
    KICKOFF = 0
    OPEN_PLAY = 1
    RUCK = 2
    SCRUM = 3
    LINEOUT = 4
    MAUL = 5
    KICK = 6
    TRY = 7
    RESET = 8
    PENAL = 9     # penalti: juego parado hasta que el equipo patea a la banda o juega rápido


class Kind(IntEnum):
    PLAYER = 0
    REFEREE = 1
    ASSISTANT = 2   # juez de línea


PHASE_NAMES = {p.value: p.name.lower() for p in Phase}
POSE_NAMES = {p.value: p.name.lower() for p in Pose}
