"""Movimiento capturado (CMU) para las personas realistas: extracción de ciclos y retarget.

**Datos:** clips de la base de CMU (mocap.cs.cmu.edu) en GLB, ya pasados a un esqueleto con nombres de
UE (dataset `codepawl/cmu-mocap-glb`, nivel `engine/`). *The data used in this project was obtained
from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217.*

**Extracción** (una vez, dentro de bpy):

    python -m rucksim.blender.mocap preparar          # → rucksim/blender/data/cmu_ciclos.npz

De cada clip de andar, trotar o correr se saca **un ciclo** (dos pasos) en el sitio:
- se quita la trayectoria del hueso `root` y se gira para que avance hacia −y;
- el ciclo empieza con el pie izquierdo en su punto más adelantado (fase común a todos los clips);
- se remuestrea a `N_FASE` muestras y se reparte el desajuste del cierre para que el bucle no salte.

Se guarda, por hueso, la rotación «delta» en el mundo respecto a la postura en T del esqueleto
fuente, y la posición de la pelvis relativa al suelo.

**Retarget** (por cuerpo, en numpy): el hueso destino se alinea primero con la dirección del hueso
fuente en reposo (los cuerpos MPFB están en postura A), y luego recibe la misma rotación delta. La
pelvis se escala por la altura de cadera, y se ajusta al suelo para que el pie más bajo del ciclo pise.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CMU_DIR = ROOT / "outputs/assets/cmu"
CICLOS = Path(__file__).resolve().parent / "data/cmu_ciclos.npz"     # 0,4 MB, en el repositorio
HF = "https://huggingface.co/datasets/codepawl/cmu-mocap-glb/resolve/main/engine/{id}/{id}.glb"
N_FASE = 48

BONES = ["pelvis", "spine_01", "spine_02", "spine_03", "neck_01", "head",
         "clavicle_l", "upperarm_l", "lowerarm_l", "hand_l", "clavicle_r", "upperarm_r", "lowerarm_r", "hand_r",
         "thigh_l", "calf_l", "foot_l", "ball_l", "thigh_r", "calf_r", "foot_r", "ball_r"]
SRC_NAME = {"head": "Head"}

# clips candidatos (id del dataset). La clase sale de la velocidad medida (CLASES); cada jugador elige
# un clip por clase: estilos distintos.
CLIPS = ["16_15-walk", "35_01-walk", "07_12-brisk-walk", "08_04-slow-walk",
         "16_35-run-jog", "35_22-run-jog", "104_01-jogthrough", "35_17-run-jog", "16_45-run-jog", "02_03-run-jog",
         "09_01-run", "09_02-run", "09_04-run", "09_05-run", "09_06-run", "09_10-run", "16_55-run", "127_03-run",
         "127_06-run", "127_07-run", "113_07-run", "141_01-run", "141_03-run"]
CLASES = [("andar", 0.0, 2.4), ("trotar", 2.4, 4.2), ("correr", 4.2, 99.0)]


# ----------------------------------------------------------------------------- rotaciones (numpy)


def quat_from_mat(R):
    """Matrices de rotación (..., 3, 3) → cuaterniones (..., 4) en orden w, x, y, z."""
    R = np.asarray(R, float)
    m = R.reshape(-1, 3, 3)
    q = np.empty((len(m), 4))
    for i, r in enumerate(m):
        t = np.trace(r)
        if t > 0:
            s = np.sqrt(t + 1.0) * 2
            q[i] = [0.25 * s, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s]
        else:
            k = int(np.argmax(np.diag(r)))
            if k == 0:
                s = np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2
                q[i] = [(r[2, 1] - r[1, 2]) / s, 0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s]
            elif k == 1:
                s = np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2
                q[i] = [(r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s]
            else:
                s = np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2
                q[i] = [(r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s]
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return q.reshape(R.shape[:-2] + (4,))


def mat_from_quat(q):
    q = np.asarray(q, float)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def qmul(a, b):
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def qinv(q):
    return q * np.array([1, -1, -1, -1])


def nlerp(a, b, w):
    """Interpolación normalizada (vale para pasos pequeños; elige el hemisferio de a)."""
    w = np.asarray(w)[..., None] if np.ndim(w) else w
    s = np.sign(np.sum(a * b, -1, keepdims=True))
    s[s == 0] = 1
    q = (1 - w) * a + w * s * b
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def qpow(q, t):
    """q^t (fracción de una rotación)."""
    q = q * np.sign(q[..., :1] + 1e-12)
    ang = 2 * np.arccos(np.clip(q[..., 0], -1, 1))
    ax = q[..., 1:] / np.maximum(np.linalg.norm(q[..., 1:], axis=-1, keepdims=True), 1e-12)
    a = ang * t
    return np.concatenate([np.cos(a / 2)[..., None], np.sin(a / 2)[..., None] * ax], -1)


def swing(u, v):
    """Rotación mínima (3×3) que lleva el vector u a v."""
    u = u / np.linalg.norm(u)
    v = v / np.linalg.norm(v)
    c = float(u @ v)
    ax = np.cross(u, v)
    s = np.linalg.norm(ax)
    if s < 1e-9:
        if c > 0:
            return np.eye(3)
        p = np.cross(u, [1, 0, 0] if abs(u[0]) < 0.9 else [0, 1, 0])
        ax, s, c = p / np.linalg.norm(p), 0.0, -1.0
        K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
        return np.eye(3) + 2 * K @ K
    ax = ax / s
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + s * K + (1 - c) * K @ K


def euler_world(rx=0.0, ry=0.0, rz=0.0):
    """Rotación en grados alrededor de los ejes del mundo en postura T: primero z, luego y, luego x."""
    a, b, c = np.radians([rx, ry, rz])
    Rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    Ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    Rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    return Rx @ Ry @ Rz


# ----------------------------------------------------------------------------- extracción (bpy)


def _download(cid):
    import urllib.request
    p = CMU_DIR / f"{cid}.glb"
    if not p.exists() or p.stat().st_size == 0:
        CMU_DIR.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(HF.format(id=cid), p)
    return p


def _sample_clip(path):
    """Importa el GLB y devuelve, por frame (60 fps): matrices 4×4 de los huesos (espacio del esqueleto)."""
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.fps = 60
    sc.render.fps_base = 1.0
    bpy.ops.import_scene.gltf(filepath=str(path))
    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    A = np.array(arm.matrix_world)
    act = arm.animation_data.action
    f0, f1 = (int(round(v)) for v in act.frame_range)
    names = ["root"] + [SRC_NAME.get(b, b) for b in BONES]
    rest = np.stack([A @ np.array(arm.data.bones[n].matrix_local) for n in names])
    P = []
    for f in range(f0, f1 + 1):
        sc.frame_set(f)
        P.append(np.stack([A @ np.array(arm.pose.bones[n].matrix) for n in names]))
    return rest, np.stack(P)


def _cycle(rest, P, fps=60):
    """Ciclo de dos pasos en el sitio. Devuelve D (N_FASE, B, 4), pelvis (N_FASE, 3), velocidad, periodo."""
    root = P[:, 0, :3, 3].copy()
    root[:, 2] = 0
    iL, iR = 1 + BONES.index("foot_l"), 1 + BONES.index("foot_r")
    # dirección de avance del clip entero
    d = root[-1] - root[0]
    if np.linalg.norm(d[:2]) < 0.3:
        raise ValueError("el clip no avanza")
    yaw = np.arctan2(d[1], d[0])
    # gira para que el avance sea −y: ángulo −π/2 − yaw
    a = -np.pi / 2 - yaw
    Y0 = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    fwd = (P[:, iL, :3, 3] - P[:, iR, :3, 3]) @ (Y0.T @ np.array([0, -1, 0]))
    # periodo: autocorrelación de la diferencia de pies (zancada = 2 pasos)
    s = fwd - fwd.mean()
    T = len(s)
    ac = np.correlate(s, s, "full")[T - 1:] / (np.arange(T, 0, -1))
    lo, hi = int(0.45 * fps), min(int(1.6 * fps), T - 3)
    if hi <= lo:
        raise ValueError("clip demasiado corto")
    seg = ac[lo:hi]
    peaks = [k for k in range(1, len(seg) - 1) if seg[k] >= seg[k - 1] and seg[k] >= seg[k + 1]
             and seg[k] > 0.5 * seg.max()]
    per = lo + (peaks[0] if peaks else int(np.argmax(seg)))
    # inicio: el tramo de un ciclo que mejor cierra (pose del inicio ≈ pose del final)
    def pose_dist(a, b):
        return float(np.sum((P[a, 1:, :3, :3] - P[b, 1:, :3, :3]) ** 2))
    # solo tramos en marcha: velocidad media ≥ 85 % de la del mejor tramo
    def wspeed(k, p_):
        return np.linalg.norm(root[k + p_] - root[k]) / p_
    vmax = max(wspeed(k, per) for k in range(0, T - per))
    best = None
    for p_ in range(max(lo, per - 4), min(per + 5, T - 1)):
        for k in range(0, T - p_):
            if wspeed(k, p_) < 0.85 * vmax * per / p_:
                continue
            d_ = pose_dist(k, k + p_) + 0.002 * abs(k + p_ / 2 - T / 2)     # a igualdad, el del centro
            if best is None or d_ < best[0]:
                best = (d_, k, p_)
    if best is None:
        raise ValueError("clip demasiado corto")
    _, k0, per = best
    disp = np.linalg.norm(root[k0 + per] - root[k0])
    path = np.sum(np.linalg.norm(np.diff(root[k0:k0 + per + 1], axis=0), axis=1))
    if disp < 0.9 * path:
        raise ValueError(f"trayectoria curva ({disp:.2f} de {path:.2f} m)")
    speed = float(disp / (per / fps))
    # deltas en el mundo respecto al reposo, en el marco que avanza hacia −y
    Rs = rest[1:, :3, :3]
    win = np.arange(k0, k0 + per + 1)
    D = np.einsum("ij,tbjk,blk->tbil", Y0, P[win, 1:, :3, :3], Rs)           # Y0 · P · Rsᵀ
    Q = quat_from_mat(D)
    for t in range(1, len(Q)):                                                # continuidad de signo
        flip = np.sum(Q[t] * Q[t - 1], -1) < 0
        Q[t, flip] *= -1
    pel = (P[win, 1, :3, 3] - root[win]) @ Y0.T
    # remuestreo a N_FASE fases (sin incluir el final, que es el inicio del siguiente ciclo)
    x = np.linspace(0, per, N_FASE, endpoint=False)
    i0 = np.floor(x).astype(int)
    w = x - i0
    Qs = nlerp(Q[i0], Q[i0 + 1], w[:, None])
    pels = (1 - w)[:, None] * pel[i0] + w[:, None] * pel[i0 + 1]
    # cierre del bucle: el desajuste entre el final y el inicio se reparte a lo largo del ciclo
    gap = qmul(Q[0], qinv(Q[per]))                                            # (B, 4)
    frac = np.arange(N_FASE) / N_FASE
    Qs = qmul(qpow(gap[None], frac[:, None]), Qs)
    pels += frac[:, None] * (pel[0] - pel[per])[None]
    # fase 0 = pie izquierdo en su punto más adelantado (común a todos los clips)
    fw = (1 - w) * fwd[k0 + i0] + w * fwd[k0 + i0 + 1]
    sh = int(np.argmax(fw))
    Qs, pels = np.roll(Qs, -sh, 0), np.roll(pels, -sh, 0)
    return Qs.astype(np.float32), pels.astype(np.float32), speed, per / fps


def prepare(out=CICLOS):
    names, cls, Ds, pels, speeds, periods = [], [], [], [], [], []
    rest_ref = None
    for cid in CLIPS:
        rest, P = _sample_clip(_download(cid))
        try:
            D, pel, v, per = _cycle(rest, P)
        except ValueError as e:
            print(f"  {cid}: descartado ({e})", flush=True)
            continue
        if rest_ref is None:
            rest_ref = rest
        c = next(n for n, a, b in CLASES if a <= v < b)
        names.append(cid)
        cls.append(c)
        Ds.append(D)
        pels.append(pel)
        speeds.append(v)
        periods.append(per)
        print(f"  {c:7s} {cid:22s} {v:4.2f} m/s, ciclo {per:.2f} s, zancada {v * per:.2f} m", flush=True)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, names=np.array(names), cls=np.array(cls), D=np.stack(Ds), pelvis=np.stack(pels),
                        speed=np.array(speeds), period=np.array(periods), rest=rest_ref[1:],
                        hip_h=float(rest_ref[1 + BONES.index("thigh_l"), 2, 3]))
    print("guardado", out)


# ----------------------------------------------------------------------------- retarget (numpy)


class Skeleton:
    """Esqueleto destino (MPFB `game_engine`) en reposo, en el espacio del esqueleto sin escalar."""

    def __init__(self, rig):
        self.rest = {b.name: np.array(b.matrix_local) for b in rig.data.bones}
        self.parent = {b.name: (b.parent.name if b.parent else None) for b in rig.data.bones}
        self.hip_h = float(self.rest["thigh_l"][2, 3])
        # puntos de apoyo (talón, metatarso, punta) en el espacio local del hueso que los mueve
        self.contacts = []
        for s in "lr":
            fh = self.rest[f"foot_{s}"][:3, 3]
            bh = self.rest[f"ball_{s}"][:3, 3]
            bt = np.array(rig.data.bones[f"ball_{s}"].tail_local)
            heel = np.array([fh[0], fh[1] + 0.04, 0.0])
            for bone, p in ((f"foot_{s}", heel), (f"ball_{s}", np.r_[bh[:2], 0.0]), (f"ball_{s}", np.r_[bt[:2], 0.0])):
                self.contacts.append((bone, np.linalg.inv(self.rest[bone]) @ np.r_[p, 1.0]))

    def basis_from_world(self, Mt: dict) -> dict:
        """Rotaciones locales (3×3) de cada hueso a partir de sus orientaciones en el espacio del esqueleto."""
        out = {}
        for b in BONES:
            p = self.parent[b]
            Rb = self.rest[b][:3, :3]
            Rp = self.rest[p][:3, :3]
            Mp = Mt.get(p, Rp)
            out[b] = Rb.T @ Rp @ Mp.T @ Mt[b]
        return out

    def fk(self, basis: dict, pelvis_t=np.zeros(3)):
        """Matrices de pose 4×4 (espacio del esqueleto) de los huesos animados y sus padres."""
        pose = {}

        def get(b):
            if b in pose:
                return pose[b]
            p = self.parent[b]
            B4 = np.eye(4)
            if b in basis:
                B4[:3, :3] = basis[b]
            if b == "pelvis":
                B4[:3, 3] = pelvis_t
            if p is None:
                pose[b] = self.rest[b] @ B4
            else:
                pose[b] = get(p) @ np.linalg.inv(self.rest[p]) @ self.rest[b] @ B4
            return pose[b]

        for b in BONES:
            get(b)
        return pose

    def lowest(self, pose):
        return min(float((pose[b] @ p)[2]) for b, p in self.contacts)


class Retarget:
    """Ciclos y poses de un cuerpo concreto: cuaterniones locales por hueso, listos para Blender."""

    def __init__(self, rig, lib=None, sole=0.008, keep=()):
        """keep: huesos que conservan su reposo propio en vez de alinearse con el del fuente (el tronco de una malla
        externa: sus huesos cortos salen inclinados del ajuste y alinearlos doblaría la pelvis y la columna)."""
        self.sk = Skeleton(rig)
        self.sole = sole
        lib = lib or load_library()
        self.lib = lib
        Rs = lib["rest"][:, :3, :3]
        # alineación: el hueso destino apunta como el fuente en su reposo (postura T)
        self.T0 = {}
        for i, b in enumerate(BONES):
            Rt = self.sk.rest[b][:3, :3]
            self.T0[b] = Rt if b in keep else swing(Rt[:, 1], Rs[i][:, 1]) @ Rt
        self.ratio = self.sk.hip_h / float(lib["hip_h"])

    def from_deltas(self, D):
        """D: (B, 3, 3) rotaciones delta en el mundo → (cuaterniones locales (B, 4), orientaciones)."""
        Mt = {b: D[i] @ self.T0[b] for i, b in enumerate(BONES)}
        bas = self.sk.basis_from_world(Mt)
        return np.stack([quat_from_mat(bas[b]) for b in BONES]), bas

    def pelvis_t(self, head):
        """Traslación local de la pelvis para que su cabeza quede en `head` (espacio del esqueleto)."""
        R = self.sk.rest["pelvis"]
        return R[:3, :3].T @ (np.asarray(head) - R[:3, 3])

    def cycle(self, c):
        """Ciclo c del catálogo: (Q (N, B, 4), traslación de pelvis (N, 3), velocidad, zancada) en este cuerpo."""
        D = mat_from_quat(self.lib["D"][c])
        pel = self.lib["pelvis"][c] * self.ratio
        Q = np.empty((len(D), len(BONES), 4))
        T = np.empty((len(D), 3))
        low = []
        for n in range(len(D)):
            Q[n], bas = self.from_deltas(D[n])
            T[n] = self.pelvis_t(pel[n])
            low.append(self.sk.lowest(self.sk.fk(bas, T[n])))
        # al suelo: el apoyo más bajo del ciclo pisa (con la suela)
        dz = -min(low) - self.sole
        Rp = self.sk.rest["pelvis"][:3, :3]
        T += (Rp.T @ np.array([0, 0, dz]))[None]
        v = float(self.lib["speed"][c]) * self.ratio
        return Q, T, v, v * float(self.lib["period"][c])

    def static(self, spec: dict, lift=0.0, ground=True):
        """Pose procedural: spec hueso → (rx, ry, rz) en grados, rotaciones locales en ejes de postura T."""
        D = {}
        for b in BONES:
            p = self.sk.parent[b]
            L = euler_world(*spec.get(b, (0, 0, 0)))
            D[b] = (D[p] if p in D else np.eye(3)) @ L
        Dm = np.stack([D[b] for b in BONES])
        Q, bas = self.from_deltas(Dm)
        T = self.pelvis_t(self.sk.rest["pelvis"][:3, 3])
        dz = (-self.sk.lowest(self.sk.fk(bas, T)) - self.sole if ground else 0.0) + lift
        T = T + self.sk.rest["pelvis"][:3, :3].T @ np.array([0, 0, dz])
        return Q, T


_LIB = None


def load_library(path=CICLOS):
    global _LIB
    if _LIB is None:
        if not Path(path).exists():
            raise FileNotFoundError(f"falta {path}: python -m rucksim.blender.mocap preparar")
        z = np.load(path)
        _LIB = {k: z[k] for k in z.files}
    return _LIB


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("orden", choices=["preparar"])
    ap.add_argument("--out", default=str(CICLOS))
    a = ap.parse_args()
    prepare(a.out)


if __name__ == "__main__":
    main()
