"""Caídas y levantarse de LaFAN1 (Ubisoft La Forge) para las personas realistas.

**Datos:** LaFAN1, de *Harvey, Yurick, Nowrouzezahrai y Pal, «Robust Motion In-betweening», SIGGRAPH 2020*
(https://github.com/ubisoft/ubisoft-laforge-animation-dataset). Licencia CC BY-NC-ND 4.0: uso no comercial y sin
redistribuir. Ni los BVH ni lo que se saca de ellos van a git: el zip y `lafan_caidas.npz` están en
`outputs/assets/lafan1/` y en R2 `rucklab2/lafan1/`. Sin ese archivo el render usa solo CMU.

**Extracción** (numpy, sin bpy):

    python -m rucksim.blender.lafan preparar      # → outputs/assets/lafan1/lafan_caidas.npz

1. Cada toma empieza en postura T, igual que el reposo del esqueleto de CMU de la biblioteca (`mocap.py`). La
   rotación de cada hueso se expresa respecto a esa postura T y se pasa al reposo de CMU, así que el retarget de
   siempre (`mocap.Retarget`) sirve tal cual. Antes, cada hueso se alinea con la dirección del de CMU en su postura
   T (diferencias pequeñas de las dos posturas).
2. En cada toma se buscan las **caídas**: de pie a tumbado en menos de 1,5 s, un rato en el suelo y levantarse
   hasta quedar de pie. Se guarda el tramo entero, con dos marcas: cuándo queda quieto en el suelo y cuándo empieza
   a levantarse.
3. De cada caída se anota cómo queda tumbado (boca abajo, de lado, boca arriba), hacia dónde queda la cabeza
   respecto a hacia dónde miraba al empezar, y a qué velocidad iba.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from . import mocap as MC
from .bvh import leer

ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT / "outputs/assets/lafan1"
NPZ = DIR / "lafan_caidas.npz"
FPS = 30
# hueso de la biblioteca ← articulación de LaFAN1
MAPA = {"pelvis": "Hips", "spine_01": "Spine", "spine_02": "Spine1", "spine_03": "Spine2", "neck_01": "Neck",
        "head": "Head", "clavicle_l": "LeftShoulder", "upperarm_l": "LeftArm", "lowerarm_l": "LeftForeArm",
        "hand_l": "LeftHand", "clavicle_r": "RightShoulder", "upperarm_r": "RightArm", "lowerarm_r": "RightForeArm",
        "hand_r": "RightHand", "thigh_l": "LeftUpLeg", "calf_l": "LeftLeg", "foot_l": "LeftFoot", "ball_l": "LeftToe",
        "thigh_r": "RightUpLeg", "calf_r": "RightLeg", "foot_r": "RightFoot", "ball_r": "RightToe"}
# hijo que da la dirección de cada hueso (los extremos se quedan con la del padre)
HIJO = {"pelvis": "spine_01", "spine_01": "spine_02", "spine_02": "spine_03", "spine_03": "neck_01",
        "neck_01": "head", "clavicle_l": "upperarm_l", "upperarm_l": "lowerarm_l", "lowerarm_l": "hand_l",
        "clavicle_r": "upperarm_r", "upperarm_r": "lowerarm_r", "lowerarm_r": "hand_r", "thigh_l": "calf_l",
        "calf_l": "foot_l", "foot_l": "ball_l", "thigh_r": "calf_r", "calf_r": "foot_r", "foot_r": "ball_r"}
# tomas con caídas (las de pelear o esquivar también se tiran al suelo a veces)
# Las de arrastrarse por el suelo (`ground`) y las de obstáculos se tumban despacio: no son caídas. En las de peleas,
# deportes y varias acciones se levantan con acrobacias (saltando hacia delante como en una salida).
TOMAS = ["fallAndGetUp", "pushAndFall", "pushAndStumble"]


def _yaw(a):
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])


def cargar(path, lib=None):
    """BVH de LaFAN1 → (rest, P) con el formato de `mocap._sample_clip`: matrices (1 + B, 4, 4) del reposo (el de
    CMU de la biblioteca) y (F, 1 + B, 4, 4) por frame, a 30 fps, en metros y con el tamaño de CMU."""
    lib = lib or MC.load_library()
    nombres, _, _, G, fps = leer(path)
    if abs(fps - FPS) > 0.1:
        raise ValueError(f"{fps} fps")
    J = {n: i for i, n in enumerate(nombres)}
    B = MC.BONES
    Rc = lib["rest"][:, :3, :3]
    pc = lib["rest"][:, :3, 3]
    # postura T (frame 0) mirando como la de CMU: giro en z para que la línea de caderas coincida
    p0 = G[0, :, :3, 3]
    hl = p0[J["LeftUpLeg"]] - p0[J["RightUpLeg"]]
    hc = pc[B.index("thigh_l")] - pc[B.index("thigh_r")]
    Yf = _yaw(np.arctan2(hc[1], hc[0]) - np.arctan2(hl[1], hl[0]))
    G = G.copy()
    G[:, :, :3, :3] = Yf @ G[:, :, :3, :3]
    G[:, :, :3, 3] = G[:, :, :3, 3] @ Yf.T
    k = float(lib["hip_h"]) / float(G[0, J["LeftUpLeg"], 2, 3])
    G[:, :, :3, 3] *= k
    idx = [J[MAPA[b]] for b in B]
    RT = G[0, idx, :3, :3]                                  # postura T de LaFAN
    pT = G[0, idx, :3, 3]
    S = np.tile(np.eye(3), (len(B), 1, 1))
    for b, h in HIJO.items():
        i, j = B.index(b), B.index(h)
        S[i] = MC.swing(pc[j] - pc[i], pT[j] - pT[i])      # dirección de CMU → la de LaFAN en postura T
    for b in ("head", "hand_l", "hand_r", "ball_l", "ball_r"):
        padre = next(a for a, h in HIJO.items() if h == b)
        S[B.index(b)] = S[B.index(padre)]
    F = len(G)
    P = np.tile(np.eye(4), (F, 1 + len(B), 1, 1))
    Rt = G[:, idx, :3, :3]
    # Δ(t) = R(t)·R_Tᵀ (giro desde la postura T); en el reposo de CMU: Δ·S·R_CMU
    P[:, 1:, :3, :3] = np.einsum("tbij,bkj,bkl,blm->tbim", Rt, RT, S, Rc)
    P[:, 1:, :3, 3] = G[:, idx][:, :, :3, 3]
    P[:, 0, :2, 3] = G[:, J["Hips"], :2, 3]
    rest = np.tile(np.eye(4), (1 + len(B), 1, 1))
    rest[1:] = lib["rest"]
    return rest, P


def _frente(P, k):
    """Hacia dónde mira el pecho (vector unitario) en los frames k: línea de caderas × columna."""
    B = MC.BONES
    l = P[k, 1 + B.index("thigh_l"), :3, 3] - P[k, 1 + B.index("thigh_r"), :3, 3]
    u = P[k, 1 + B.index("neck_01"), :3, 3] - P[k, 1, :3, 3]
    f = np.cross(l, u)
    return f / (np.linalg.norm(f, axis=-1, keepdims=True) + 1e-9)


def caidas(P, fps=FPS):
    """Caídas de una toma: [(k0, k_llega, k_quieto, k_sube, k1, tipo, cabeza respecto a la cara inicial, velocidad)]:
    empieza de pie, llega al suelo, queda quieto (lo que se congela si sigue en el suelo), empieza a levantarse y
    acaba de pie."""
    z = P[:, 1, 2, 3]
    B = MC.BONES
    hz = P[:, 1 + B.index("head"), 2, 3]
    de_pie = float(z[0])                                       # la toma empieza de pie, en postura T
    abajo = z < 0.35
    out = []
    k = 0
    n = len(z)
    while k < n:
        if not abajo[k]:
            k += 1
            continue
        a = k
        while k < n and abajo[k]:
            k += 1
        b = k                                                  # [a, b): tumbado
        if b - a < int(0.3 * fps):
            continue
        # de pie justo antes: una caída va del 90 % de la altura al suelo en 1 s como mucho
        arr = np.nonzero(z[:a] >= 0.9 * de_pie)[0]
        if len(arr) == 0 or a - arr[-1] > 1.0 * fps:
            continue
        k0 = max(0, int(arr[-1]) - int(0.1 * fps))
        # de pie después (menos de 4 s desde que empieza a subir) y quieto 0,3 s
        w = int(0.3 * fps)
        k1 = None
        for j in range(b, min(n - w, b + int(4 * fps))):
            if (z[j:j + w] >= 0.9 * de_pie).all():
                k1 = min(n - 1, j + int(0.2 * fps))
                break
        if k1 is None:
            continue
        # se asienta en el suelo: la pelvis va despacio (si no, 0,3 s después de llegar)
        v = np.linalg.norm(np.diff(P[a:b, 1, :3, 3], axis=0), axis=1) * fps
        v = np.convolve(v, np.ones(5) / 5, "same")
        quieto = np.nonzero(v < 0.6)[0]
        kq = a + (int(quieto[0]) if len(quieto) else min(b - a - 1, int(0.3 * fps)))
        # empieza a subir: la cabeza o la pelvis (como en mocap._levantarse)
        z_lie = float(np.median(z[kq:b])) if b > kq else float(z[a])
        h_lie = float(np.median(hz[kq:b])) if b > kq else float(hz[a])
        sube = [j for j in range(kq, k1) if z[j] > z_lie + 0.15 * (de_pie - z_lie) or hz[j] > h_lie + 0.2]
        ks = max(kq, (sube[0] if sube else b) - int(0.25 * fps))
        if k1 - ks > 3.0 * fps:                                # en un partido se levantan deprisa
            continue
        # si entre asentarse y empezar a subir cambia mucho de postura (se revuelca), ese tramo va con la caída
        Rr = np.einsum("bij,bkj->bik", P[kq, 1:, :3, :3], P[ks, 1:, :3, :3])
        ang = np.degrees(np.arccos(np.clip((np.trace(Rr, axis1=1, axis2=2) - 1) / 2, -1, 1))).mean()
        if ang > 30 or np.linalg.norm(P[ks, 1, :2, 3] - P[kq, 1, :2, 3]) > 0.5:
            kq = ks
        if kq - k0 > 4.0 * fps:
            continue
        f = _frente(P, slice(kq, ks + 1)).mean(0)
        tipo = "abajo" if f[2] < -0.5 else ("arriba" if f[2] > 0.5 else "lado")
        u = P[kq, 1 + B.index("neck_01"), :2, 3] - P[kq, 1, :2, 3]
        cara0 = MC._cara(P, slice(k0, k0 + 5))
        cab = float(MC._wrap(np.arctan2(u[1], u[0]) - cara0))
        vel = float(np.linalg.norm(P[min(k0 + int(0.3 * fps), a), 0, :2, 3] - P[k0, 0, :2, 3]) / 0.3)
        out.append((k0, a, kq, ks, k1, tipo, cab, vel))
    return out


def tramo(rest, P, k0, k1):
    """Deltas (N, B, 4) y pelvis (N, 3) del tramo [k0, k1], con el cuerpo mirando a −y al empezar y el punto
    medio de los pies en el origen (como los ciclos)."""
    B = MC.BONES
    cara = MC._cara(P, slice(k0, k0 + 5))
    Y0 = _yaw(-np.pi / 2 - cara)
    pies = 0.5 * (P[k0, 1 + B.index("foot_l"), :3, 3] + P[k0, 1 + B.index("foot_r"), :3, 3])
    base = np.array([pies[0], pies[1], 0.0])
    win = np.arange(k0, k1 + 1)
    D = np.einsum("ij,tbjk,blk->tbil", Y0, P[win, 1:, :3, :3], rest[1:, :3, :3])
    Q = MC.quat_from_mat(D)
    for t in range(1, len(Q)):
        flip = np.sum(Q[t] * Q[t - 1], -1) < 0
        Q[t, flip] *= -1
    pel = (P[win, 1, :3, 3] - base) @ Y0.T
    return Q.astype(np.float32), pel.astype(np.float32)


def preparar(out=NPZ):
    lib = MC.load_library()
    archivos = sorted(p for p in (DIR / "bvh").glob("*.bvh") if any(p.name.startswith(t) for t in TOMAS))
    if not archivos:
        raise FileNotFoundError(f"faltan los BVH en {DIR / 'bvh'} (descomprimir lafan1.zip)")
    Ds, Ps, info = [], [], []
    for p in archivos:
        rest, P = cargar(p, lib)
        cs = caidas(P)
        for k0, a, kq, ks, k1, tipo, cab, vel in cs:
            D, pel = tramo(rest, P, k0, k1)
            Ds.append(D)
            Ps.append(pel)
            info.append((f"{p.stem}@{k0}", tipo, cab, vel, a - k0, kq - k0, ks - k0, k1 - k0 + 1))
        print(f"  {p.stem:28s} {len(cs)} caídas", flush=True)
    nmax = max(len(d) for d in Ds)
    pad = lambda A: np.stack([np.concatenate([a, np.repeat(a[-1:], nmax - len(a), 0)]) for a in A])
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, caida_D=pad(Ds).astype(np.float16), caida_pelvis=pad(Ps),
                        caida_names=np.array([i[0] for i in info]), caida_tipo=np.array([i[1] for i in info]),
                        caida_cabeza=np.array([i[2] for i in info], np.float32),
                        caida_vel=np.array([i[3] for i in info], np.float32),
                        caida_llega=np.array([i[4] for i in info]), caida_quieto=np.array([i[5] for i in info]),
                        caida_sube=np.array([i[6] for i in info]), caida_n=np.array([i[7] for i in info]))
    tipos, cnt = np.unique([i[1] for i in info], return_counts=True)
    print(f"guardado {out}: {len(info)} caídas ({dict(zip(tipos.tolist(), cnt.tolist()))}), "
          f"{out.stat().st_size / 1e6:.1f} MB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("orden", choices=["preparar"])
    ap.add_argument("--out", default=str(NPZ))
    a = ap.parse_args()
    preparar(a.out)


if __name__ == "__main__":
    main()
