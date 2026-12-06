"""Lector mínimo de BVH (numpy): jerarquía, offsets y matrices de cada articulación por frame.

Pensado para LaFAN1 (Ubisoft La Forge, CC BY-NC-ND 4.0: los datos y lo que se saca de ellos se quedan fuera de git):
Y arriba y centímetros; aquí se pasa a Z arriba y metros (x, y, z) → (x, −z, y)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

YUP_A_ZUP = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])


def _rot(eje, ang):
    c, s = np.cos(ang), np.sin(ang)
    R = np.zeros(ang.shape + (3, 3))
    i = "XYZ".index(eje)
    j, k = [(1, 2), (2, 0), (0, 1)][i]
    R[..., i, i] = 1
    R[..., j, j] = c
    R[..., k, k] = c
    R[..., j, k] = -s
    R[..., k, j] = s
    return R


def leer(path: str | Path, escala=0.01):
    """→ (nombres, padres, offsets (J, 3), matrices globales (F, J, 4, 4) en Z arriba y metros, fps)."""
    toks = Path(path).read_text().split()
    nombres, padres, offs, canales = [], [], [], []
    pila, i = [], 0
    while toks[i] != "MOTION":
        t = toks[i]
        if t in ("ROOT", "JOINT"):
            nombres.append(toks[i + 1])
            padres.append(pila[-1] if pila else -1)
            i += 2
        elif t == "End":
            # End Site: se salta (no hay datos)
            depth = 0
            while True:
                i += 1
                if toks[i] == "{":
                    depth += 1
                elif toks[i] == "}":
                    depth -= 1
                    if depth == 0:
                        i += 1
                        break
        elif t == "{":
            pila.append(len(nombres) - 1)
            i += 1
        elif t == "}":
            pila.pop()
            i += 1
        elif t == "OFFSET":
            offs.append([float(x) for x in toks[i + 1:i + 4]])
            i += 4
        elif t == "CHANNELS":
            n = int(toks[i + 1])
            canales.append(toks[i + 2:i + 2 + n])
            i += 2 + n
        else:
            i += 1
    i += 1
    nf = int(toks[i + 1])
    dt = float(toks[i + 4])
    datos = np.array(toks[i + 5:], float).reshape(nf, -1)
    J = len(nombres)
    offs = np.array(offs) * escala
    G = np.zeros((nf, J, 4, 4))
    col = 0
    for j in range(J):
        L = np.tile(np.eye(4), (nf, 1, 1))
        L[:, :3, 3] = offs[j]
        R = np.tile(np.eye(3), (nf, 1, 1))
        for c in canales[j]:
            v = datos[:, col]
            col += 1
            if c.endswith("position"):
                L[:, "XYZ".index(c[0]), 3] = v * escala
            else:
                R = R @ _rot(c[0], np.radians(v))
        L[:, :3, :3] = R
        G[:, j] = L if padres[j] < 0 else G[:, padres[j]] @ L
    M = np.eye(4)
    M[:3, :3] = YUP_A_ZUP
    G = M @ G
    return nombres, padres, offs, G, 1.0 / dt
