"""Jugadores de rugby con cuerpo SMPL-X y piel escaneada de BEDLAM, para la opción `--personas bedlam`.

    python scripts/bedlam_cuerpos.py --n 16 --out outputs/assets/bedlam/glb

Licencia: SMPL-X y las texturas de BEDLAM son para uso no comercial y no se pueden redistribuir. Se leen de
`outputs/assets/bedlam/` (bajados del R2 privado, `rucklab2/bedlam/`) y los GLB generados se quedan allí: nunca en git.

Para cada jugador:
1. Forma: altura y peso de un jugador (el regresor medidas → betas del *add-on*) más algo de ruido en las betas.
   Las articulaciones se recolocan con el regresor betas → articulaciones, como hace el *add-on*.
2. Postura A (hombros a ~50°, manos relajadas) con las correcciones de pose de SMPL-X.
3. Textura: piel de BEDLAM (hombres, 7 orígenes). Encima se pinta en blanco la equipación (camiseta, manga corta,
   pantalón a medio muslo, medias), las botas en negro, el cuero cabelludo y a veces barba de pocos días. El 95 %
   lleva además pelo por hebras (rapado, corto o afro; ver `hebras`). Las zonas salen de la posición en
   reposo de cada píxel (rasterizando la malla en el espacio UV), así los bordes son limpios.
4. GLB en postura A con los pies en el suelo. El resto (esqueleto `game_engine`, pesos, color del equipo, dorsal,
   movimiento CMU) es lo mismo que la opción IA: `rucksim/blender/externo.py`.
"""
import argparse
import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Quaternion, Vector
from PIL import Image
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

BASE = Path("outputs/assets/bedlam")
ADDON = BASE / "smplx_blender_addon/data"
PIELES = BASE / "bedlam_body_textures_meshcapade/smpl/MC_texture_skintones/male/skin"
NOMBRES = [
    'pelvis', 'left_hip', 'right_hip', 'spine1', 'left_knee', 'right_knee', 'spine2', 'left_ankle', 'right_ankle',
    'spine3', 'left_foot', 'right_foot', 'neck', 'left_collar', 'right_collar', 'head', 'left_shoulder',
    'right_shoulder', 'left_elbow', 'right_elbow', 'left_wrist', 'right_wrist', 'jaw', 'left_eye_smplhf',
    'right_eye_smplhf'] + [f"{s}_{d}{k}" for s in ("left", "right")
                           for d in ("index", "middle", "pinky", "ring", "thumb") for k in (1, 2, 3)]
ROOT = Path(__file__).resolve().parents[1]
RES = 2048
BLANCO = np.array([0.86, 0.86, 0.85])          # sRGB: la máscara de `externo.kit_material` lo toma por tela blanca
BOTA = np.array([0.05, 0.05, 0.055])

# grupos de huesos dominantes
TRONCO = {"pelvis", "spine1", "spine2", "spine3", "left_collar", "right_collar", "neck"}
CABEZA = {"head"}


def _rodrigues(r):
    r = np.asarray(r, float)
    t = np.linalg.norm(r)
    if t < 1e-9:
        return np.eye(3)
    k = r / t
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.cos(t) * np.eye(3) + (1 - np.cos(t)) * np.outer(k, k) + np.sin(t) * K


def _verts(obj):
    me = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    V = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", V)
    obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh_clear()
    return V.reshape(-1, 3)


def cargar():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    with bpy.data.libraries.load(str(ADDON / "smplx_model_300_20220615.blend")) as (_, dst):
        dst.objects = ["SMPLX-male", "SMPLX-mesh-male"]
    for o in dst.objects:
        bpy.context.scene.collection.objects.link(o)
    arm = next(o for o in dst.objects if o.type == "ARMATURE")
    obj = next(o for o in dst.objects if o.type == "MESH")
    return arm, obj


def forma(arm, obj, rng):
    """Betas de un jugador: altura 1,74–1,96 m e IMC 25–33 (de ala a pilier; las betas de SMPL-X ganan peso
    como grasa, no como músculo: más allá de ~30 salen obesos), más ruido en las betas altas."""
    d = json.loads((ADDON / "smplx_measurements_to_betas_male.json").read_text())
    A, B = np.asarray(d["A"]).reshape(-1, 2), np.asarray(d["B"]).reshape(-1)
    h = rng.uniform(1.74, 1.96)
    imc = rng.uniform(24, 30)
    w = imc * h * h
    betas = A @ np.array([h * 100, w ** (1 / 3)]) + B
    betas[2:] += rng.normal(0, 0.35, len(betas) - 2)
    kb = obj.data.shape_keys.key_blocks
    for i, b in enumerate(betas):
        k = kb[f"Shape{i:03d}"]
        k.slider_min, k.slider_max = min(k.slider_min, b), max(k.slider_max, b)
        k.value = float(b)
    r = json.loads((ADDON / "smplx_betas_to_joints_male.json").read_text())
    J = np.asarray(r["betasJ_regr"]) @ betas + np.asarray(r["template_J"])
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    for i, n in enumerate(NOMBRES):
        eb = arm.data.edit_bones[n]
        p = Vector((J[i, 0], -J[i, 2], J[i, 1]))
        eb.head, eb.tail = p, p + Vector((0, 0, 0.1))
    bpy.ops.object.mode_set(mode="OBJECT")
    return dict(altura=h, peso=w, betas=betas.round(3).tolist())


def postura(arm, obj, hombro_deg):
    """Postura A con las correcciones de pose de SMPL-X (rotaciones de Rodrigues en los ejes de SMPL)."""
    pose = np.zeros((len(NOMBRES), 3))
    a = np.radians(hombro_deg)
    pose[NOMBRES.index("left_shoulder")] = (0, 0, -a)
    pose[NOMBRES.index("right_shoulder")] = (0, 0, a)
    hp = np.load(ADDON / "smplx_handposes.npz", allow_pickle=True)["hand_poses"].item()["relaxed"]
    pose[25:] = np.concatenate(hp).reshape(-1, 3)
    for n, r in zip(NOMBRES, pose):
        pb = arm.pose.bones[n]
        pb.rotation_mode = "QUATERNION"
        t = float(np.linalg.norm(r))
        pb.rotation_quaternion = Quaternion(Vector(r / t), t) if t > 1e-9 else Quaternion()
    w = np.concatenate([(_rodrigues(r) - np.eye(3)).ravel() for r in pose[1:]])
    kb = obj.data.shape_keys.key_blocks
    for i, v in enumerate(w):
        kb[f"Pose{i:03d}"].value = float(v)
    bpy.context.view_layer.update()


def rasterizar(obj):
    """Por píxel del mapa UV: triángulo y coordenadas baricéntricas (−1 fuera de la malla)."""
    me = obj.data
    me.calc_loop_triangles()
    T = len(me.loop_triangles)
    tl = np.empty(T * 3, int)
    me.loop_triangles.foreach_get("loops", tl)
    tv = np.empty(T * 3, int)
    me.loop_triangles.foreach_get("vertices", tv)
    uv = np.empty(len(me.loops) * 2)
    me.uv_layers[0].data.foreach_get("uv", uv)
    uv = uv.reshape(-1, 2)[tl].reshape(T, 3, 2) * RES
    uv[..., 1] = RES - uv[..., 1]
    tri = np.full((RES, RES), -1, int)
    bar = np.zeros((RES, RES, 3), np.float32)
    for t in range(T):
        p = uv[t]
        x0, y0 = np.floor(p.min(0)).astype(int)
        x1, y1 = np.ceil(p.max(0)).astype(int)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, RES - 1), min(y1, RES - 1)
        if x1 < x0 or y1 < y0:
            continue
        X, Y = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        a, b, c = p
        den = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(den) < 1e-12:
            continue
        l0 = ((b[1] - c[1]) * (X - c[0]) + (c[0] - b[0]) * (Y - c[1])) / den
        l1 = ((c[1] - a[1]) * (X - c[0]) + (a[0] - c[0]) * (Y - c[1])) / den
        l2 = 1 - l0 - l1
        ok = (l0 >= -1e-4) & (l1 >= -1e-4) & (l2 >= -1e-4)
        ys, xs = np.nonzero(ok)
        tri[ys + y0, xs + x0] = t
        bar[ys + y0, xs + x0] = np.stack([l0[ok], l1[ok], l2[ok]], 1)
    return tri, bar, tv.reshape(T, 3)


def zonas(obj, arm, V, dom, rng):
    """Zonas pintadas, como campos continuos de la posición en reposo (postura T) de cada píxel o vértice.
    Devuelve una función (P, grupo dominante) → (blanco, bota, pelo, barba) y el estilo de pelo.

    El hueso dominante solo separa extremidades y cabeza. Los bordes del escote salen de la geometría: el hueso
    dominante salta de triángulo en triángulo en el cuello y los hombros y dejaba dientes de piel."""
    B = {n: np.array(arm.data.bones[n].head_local) for n in NOMBRES[:25]}
    cuello = B["neck"][2]
    ojo = (B["left_eye_smplhf"][2] + B["right_eye_smplhf"][2]) / 2
    rod, tob = B["left_knee"][2], B["left_ankle"][2]
    cad = B["left_hip"][2]
    hom, cod = abs(B["left_shoulder"][0]), abs(B["left_elbow"][0])
    cab = V[:, 2] > cuello
    yf, yb = V[cab, 1].min(), V[cab, 1].max()
    # sección del cuello a 3 cm por encima de su articulación: centro y radio
    sec = (dom == "neck") & (np.abs(V[:, 2] - cuello - 0.03) < 0.012)
    cx, cy = V[sec, 0].mean(), V[sec, 1].mean()
    rc = float(np.median(np.hypot(V[sec, 0] - cx, V[sec, 1] - cy))) + rng.uniform(0.010, 0.022)
    corto = rng.uniform(0.40, 0.55)                 # largo del pantalón (fracción del muslo desde la rodilla)
    manga = rng.uniform(0.35, 0.55)                 # largo de la manga (fracción del brazo)
    estilo = rng.choice(["calvo", "rapado", "corto", "largo"], p=[0.05, 0.35, 0.45, 0.15])
    barba = rng.random() < 0.35
    sin_cabeza = ["head", "jaw", "left_eye_smplhf", "right_eye_smplhf"]

    def f(P, g):
        x, y, z = P[..., 0], P[..., 1], P[..., 2]
        front = np.clip((y - yf) / (yb - yf), 0, 1)                    # 0 delante, 1 detrás
        tronco = np.isin(g, list(TRONCO))
        brazo = np.isin(g, ["left_shoulder", "right_shoulder"])
        cabeza = np.isin(g, sin_cabeza)
        r = np.hypot(x - cx, y - cy)
        # cuello redondo en U: el radio del escote se cierra hacia abajo (más hondo por delante que por detrás);
        # fuera de él es camiseta hasta lo alto de los hombros
        zc, hondo = cuello + 0.01, 0.055 - 0.035 * front
        u = np.clip((zc - z) / hondo, 0, 1)
        escote = (r > rc * np.sqrt(1 - u ** 2)) & (z < cuello + 0.06)
        blanco = (tronco | brazo) & ~cabeza & escote
        blanco &= ~brazo | (np.abs(x) < hom + manga * (cod - hom))
        muslo = np.isin(g, ["left_hip", "right_hip"])
        blanco |= muslo & (z > rod + corto * (cad - rod))
        pierna = np.isin(g, ["left_knee", "right_knee", "left_ankle", "right_ankle", "left_foot", "right_foot"])
        bota = pierna & (z < tob + 0.035)
        blanco |= pierna & (z < rod - 0.07) & ~bota
        pelo = np.zeros(blanco.shape)
        if True:                                  # el cuero cabelludo siempre (un calvo no se pinta: `textura`)
            linea = ojo + 0.06 - 0.12 * front ** 1.6                    # frente → sienes → nuca
            pelo = np.clip((z - linea) / 0.012, 0, 1) * (np.isin(g, ["head"]) & (z > cuello + 0.02))
        pb = np.zeros(blanco.shape)
        if barba:
            # mejillas y mandíbula, sin labios ni cuello
            labios = (np.abs(x - cx) < 0.028) & (z > ojo - 0.10) & (z < ojo - 0.045)
            zona = cabeza & (front < 0.6) & (z > cuello + 0.03) & ~labios
            pb = zona * np.clip((ojo - 0.045 - z) / 0.015, 0, 1)
        return blanco, bota, pelo, pb
    return f, estilo


def _dominante(obj):
    G = {g.index: g.name for g in obj.vertex_groups}
    W = np.zeros((len(obj.data.vertices), len(G)), np.float32)
    for v in obj.data.vertices:
        for e in v.groups:
            W[v.index, e.group] = e.weight
    return np.array([G[i] for i in range(len(G))])[W.argmax(1)]


def _vecinos(obj):
    from scipy.sparse import coo_matrix
    E = np.empty(len(obj.data.edges) * 2, int)
    obj.data.edges.foreach_get("vertices", E)
    E = E.reshape(-1, 2)
    n = len(obj.data.vertices)
    A = coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (n, n)).tocsr()
    return A, np.maximum(np.asarray(A.sum(1)).ravel(), 1)


def _suave(A, deg, x, it, sel=None, taubin=False):
    """Suavizado de Laplace (`sel`: solo esos vértices se mueven). `taubin`: alterna un paso hacia dentro y otro
    hacia fuera, para no encoger (las botas quedaban finas y en punta)."""
    for i in range(it):
        lam = (0.5 if i % 2 == 0 else -0.53) if taubin else 0.5
        y = x + lam * ((A @ x) / (deg[:, None] if x.ndim == 2 else deg) - x)
        x = y if sel is None else np.where(sel[:, None] if x.ndim == 2 else sel, y, x)
    return x


def _normales(obj, P):
    """Normales por vértice de la malla con posiciones P (media de las de sus triángulos, por área)."""
    me = obj.data
    me.calc_loop_triangles()
    T = np.empty(len(me.loop_triangles) * 3, int)
    me.loop_triangles.foreach_get("vertices", T)
    T = T.reshape(-1, 3)
    fn = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    N = np.zeros_like(P)
    for k in range(3):
        np.add.at(N, T[:, k], fn)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)


def _sin_dedos(A, deg, P, dedos):
    """Puntera de bota en lugar de los dedos: la zona de los dedos pasa a ser una membrana (armónica, L x = 0, con
    el resto del pie fijo), que no se pliega, abombada hacia delante hasta el largo que tenían los dedos.
    (Con la envolvente convexa salían garras; con el bilaplaciano, las paredes entre dedos se plegaban.)"""
    from scipy.sparse import diags, identity
    from scipy.sparse.linalg import spsolve
    n = len(P)
    L = (identity(n, format="csr") - diags(1 / deg) @ A).tocsr()
    t = np.nonzero(dedos)[0]
    f = np.nonzero(~dedos)[0]
    M = L[t][:, t].tocsc()
    R = -(L[t][:, f] @ P[f])
    Q = P.copy()
    for k in range(3):
        Q[t, k] = spsolve(M, R[:, k])
    # abombado: burbuja (L u = 1, 0 en el borde), hacia delante (−y)
    u = spsolve(M, np.ones(len(t)))
    u = np.sqrt(np.clip(u / u.max(), 0, 1))
    largo = max(float(Q[t, 1].min() - P[t, 1].min()), 0.0)
    Q[t, 1] -= largo * u
    return Q


def prendas(arm, Vt, dom, fz):
    """Prenda de cada vértice: 0 piel, 1 camiseta, 2 pantalón, 3 medias, 4 botas; y alturas del bajo y de las medias."""
    B = {n: np.array(arm.data.bones[n].head_local) for n in NOMBRES[:25]}
    blanco, bota, _, _ = fz(Vt, dom)
    bajo = B["left_hip"][2] + 0.07
    z = Vt[:, 2]
    pr = np.zeros(len(Vt), int)
    pr[blanco & (z >= bajo)] = 1
    pr[blanco & (z < bajo)] = 2
    pr[blanco & (z < B["left_knee"][2])] = 3
    pr[bota] = 4
    return pr, bajo, B["left_knee"][2]


def volumen(obj, arm, Vt, dom, pr, pelo, estilo, ojo, rng):
    """Volumen en una *shape key* (va antes del esqueleto, en reposo):
    - camiseta: 0,6–2 cm por fuera, más suelta hacia la cintura y en el bajo de la manga; rellena los huecos del
      cuerpo (bajo el pecho, la espalda baja), como una tela que no se pega; queda por encima del pantalón;
    - pantalón: 1 cm en la cadera y vuelo de ~2–3 cm en el bajo; la entrepierna queda rellena;
    - bajos marcados (escalón de un par de centímetros, no un degradado), pliegues suaves de ruido;
    - medias: 3 mm, con la vuelta de arriba más gruesa; botas: los dedos se cambian por una superficie lisa (bilaplaciano) y todo crece 1 cm;
    - pelo: según el estilo, de 2 mm (rapado) a 2,4 cm arriba (largo), con algo de ondulación."""
    ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    N = np.empty(len(ev.vertices) * 3)
    ev.vertices.foreach_get("normal", N)
    obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh_clear()
    N = N.reshape(-1, 3)
    A, deg = _vecinos(obj)
    n = len(Vt)
    B = {k: np.array(arm.data.bones[k].head_local) for k in NOMBRES[:25]}
    z = Vt[:, 2]
    hg = rng.uniform(0.7, 1.2)                                             # holgura del jugador
    off = np.zeros(n)
    cam, pan, med, bot = (pr == 1), (pr == 2), (pr == 3), (pr == 4)
    pecho, bajo = B["spine3"][2], B["left_hip"][2] + 0.07
    off[cam] = 0.006 * hg + 0.014 * hg * np.clip((pecho - z[cam]) / (pecho - bajo), 0, 1)
    for s in ("left", "right"):
        a, c = B[f"{s}_shoulder"], B[f"{s}_elbow"]
        t = np.clip((Vt - a) @ (c - a) / ((c - a) @ (c - a)), 0, 1)
        m = cam & (dom == f"{s}_shoulder")
        off[m] = 0.005 * hg + 0.012 * hg * t[m]
        a, c = B[f"{s}_hip"], B[f"{s}_knee"]
        t = np.clip((Vt - a) @ (c - a) / ((c - a) @ (c - a)), 0, 1)
        m = pan & np.isin(dom, [f"{s}_hip"])
        off[m] = 0.010 * hg + 0.022 * hg * np.clip(t[m] / 0.5, 0, 1)
    off[pan & ~np.isin(dom, ["left_hip", "right_hip"])] = 0.010 * hg
    # la tela no entra en los huecos: se rellenan las concavidades (solo hacia fuera)
    tela = cam | pan
    P = Vt + N * off[:, None]
    for _ in range(60):
        lap = (A @ P) / deg[:, None] - P
        sube = np.maximum((lap * N).sum(1), 0) * 0.6
        off = np.where(tela, off + sube, off)
        P = Vt + N * off[:, None]
    # pliegues: ruido suave en reposo (3–5 mm), más en la cintura y el bajo
    k = rng.normal(0, 1, (8, 3)) * np.array([18, 18, 10])
    ruido = np.sin(Vt @ k.T + rng.uniform(0, 6.3, 8)).mean(1)
    off[tela] += 0.004 * hg * ruido[tela]
    # medias con vuelta; botas
    off[med] = 0.003 + 0.004 * (z[med] > B["left_knee"][2] - 0.09)
    # transición: un anillo suavizado en cada borde (el bajo se nota, pero sin caras rotas)
    off = _suave(A, deg, off, 2)
    # botas: cada pie va a su envolvente convexa (rellena los huecos entre los dedos; el suavizado no podía) y
    # crece 1 cm; el borde de arriba se funde con la media
    dlt = N * off[:, None]
    tob = B["left_ankle"][2]
    # sin dedos y 1 cm más grande, por las normales de la superficie nueva
    dedos = np.isin(dom, ["left_foot", "right_foot"])
    dedos |= (A @ dedos.astype(float) > 0) & bot                           # y su primer anillo
    Pb = _sin_dedos(A, deg, Vt, dedos)
    Pb = Pb + _normales(obj, Pb) * 0.010
    w = np.clip((tob + 0.035 - z) / 0.025, 0, 1)[:, None]
    dlt[bot] = (w * (Pb - Vt) + (1 - w) * dlt)[bot]
    # pelo
    h = pelo.astype(float) ** 2                                             # sin escalón en el borde del pelo
    h = _suave(A, deg, h, 6)
    arriba = np.clip((z - ojo - 0.02) / 0.07, 0, 1)                         # más volumen arriba que en los lados
    grosor = {"calvo": (0, 0), "mpfb": (0.0, 0.001), "rapado": (0.002, 0.004), "corto": (0.004, rng.uniform(0.008, 0.014)),
              "largo": (0.007, rng.uniform(0.016, 0.024))}[estilo]
    kh = rng.normal(0, 1, (4, 3)) * 25
    ond = 1 + 0.25 * np.sin(Vt @ kh.T + rng.uniform(0, 6.3, 4)).mean(1)    # ondulación suave
    dlt += N * (h * (grosor[0] + (grosor[1] - grosor[0]) * arriba) * ond)[:, None]
    sk = obj.shape_key_add(name="ropa", from_mix=False)
    base = np.empty(n * 3)
    obj.data.shape_keys.key_blocks[0].data.foreach_get("co", base)
    # la shape key es relativa a la base: desplazamiento en reposo (la forma ya está en las otras claves)
    sk.data.foreach_set("co", (base.reshape(-1, 3) + dlt).ravel())
    sk.value = 1.0


def pliegues(P, pr_px, B, rng):
    """Sombra de pliegues en la tela blanca (el *shader* de la equipación multiplica por la luminancia): arrugas
    horizontales en la cintura y el bajo, diagonales en las axilas y la entrepierna, y la vuelta de las medias."""
    z = P[:, 2]
    k = rng.normal(0, 1, (5, 3)) * 14
    def ondas(eje, f, fase):
        w = np.sin(P @ k.T).sum(1) * 1.5                                   # deforma las ondas
        return np.abs(np.sin((P @ eje) * f + w + fase)) ** 6
    som = np.zeros(len(P))
    cam, pan, med = pr_px == 1, pr_px == 2, pr_px == 3
    cintura = np.clip(1 - np.abs(z - B["pelvis"][2] - 0.10) / 0.12, 0, 1)
    som += cam * cintura * ondas(np.array([0.1, 0, 1.0]), 55, 0.0) * 0.06
    for s, sg in (("left", 1), ("right", -1)):
        ax = np.clip(1 - np.linalg.norm(P - B[f"{s}_shoulder"] - np.array([-0.04 * sg, 0, -0.05]), axis=1) / 0.12, 0, 1)
        som += cam * ax * ondas(np.array([sg * 0.7, 0, 0.7]), 80, 1.0) * 0.08
        en = np.clip(1 - np.linalg.norm(P - B[f"{s}_hip"] + np.array([0.03 * sg, 0, 0.06]), axis=1) / 0.12, 0, 1)
        som += pan * en * ondas(np.array([-sg * 0.6, 0, 0.8]), 70, 2.0) * 0.08
    som += (cam | pan) * ondas(np.array([0.3, 0.2, 0.9]), 25, 0.5) * 0.04       # arrugas grandes y suaves
    vuelta = med & (np.abs(z - (B["left_knee"][2] - 0.09)) < 0.006)
    som += vuelta * 0.18
    return 1 - np.clip(som, 0, 0.35)


def textura(obj, arm, Vt, piel: Path, rng, fz, estilo, tono=None):
    """Piel de BEDLAM con la equipación blanca, las botas, el pelo y la barba pintados encima."""
    tri, bar, TV = rasterizar(obj)
    dom = _dominante(obj)
    dentro = tri >= 0
    t = tri[dentro]
    b = bar[dentro]
    P = (Vt[TV[t]] * b[..., None]).sum(1)
    # grupo dominante del píxel: el del vértice con más peso baricéntrico
    g = dom[TV[t, b.argmax(1)]]
    blanco, bota, pelo, barba = fz(P, g)
    if estilo == "calvo":
        pelo = pelo * 0
    B = {n: np.array(arm.data.bones[n].head_local) for n in NOMBRES[:25]}
    bajo = B["left_hip"][2] + 0.07
    pr_px = np.where(blanco, np.where(P[:, 2] >= bajo, 1, np.where(P[:, 2] < B["left_knee"][2], 3, 2)), 0)
    img = np.asarray(Image.open(piel).convert("RGB").resize((RES, RES), Image.LANCZOS), np.float32) / 255
    px = img[dentro]
    px[blanco] = BLANCO * (pliegues(P, pr_px, B, rng)[blanco, None]) * (1 + rng.normal(0, 0.01, (blanco.sum(), 1)))
    px[bota] = BOTA
    suela = bota & (P[:, 2] < Vt[:, 2].min() + 0.015)
    px[suela] = rng.choice([np.array([0.22, 0.22, 0.22]), np.array([0.6, 0.6, 0.58]), BOTA * 2])
    t0 = rng.choice([np.array([0.035, 0.028, 0.024]), np.array([0.08, 0.055, 0.04]),
                     np.array([0.17, 0.12, 0.07]), np.array([0.35, 0.25, 0.13])], p=[0.55, 0.3, 0.1, 0.05])
    tono = t0 if tono is None else np.clip(np.asarray(tono) * 2.2, 0, 1) ** (1 / 2.2) * 0.8
    # variación lenta (mechones) y grano fino
    kf = rng.normal(0, 1, (6, 3)) * 60
    for m, dens in ((pelo, {"rapado": rng.uniform(0.6, 0.8), "mpfb": 0.85}.get(str(estilo), rng.uniform(0.9, 0.97))),
                    (barba, rng.uniform(0.3, 0.6))):
        k = m > 0
        if not k.any():
            continue
        lento = 0.85 + 0.3 * np.sin(P[k] @ kf.T + rng.uniform(0, 6.3, 6)).mean(1)
        d = np.clip(m[k] * dens * (rng.random(k.sum()) * 0.3 + 0.85), 0, 1)[:, None]
        ruido = (rng.random(k.sum()) * 0.5 + 0.75) * lento
        px[k] = px[k] * (1 - d) + tono * ruido[:, None] * d
    img[dentro] = px
    # márgenes de las islas UV: el píxel más cercano de dentro (sin hilos de piel en las costuras)
    _, (iy, ix) = ndimage.distance_transform_edt(~dentro, return_indices=True)
    img = img[iy, ix]
    return Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))


# ----------------------------------------------------------------------------- pelo por hebras

PEINADOS = {"rapado": 0.3, "corto": 0.5, "afro": 0.2}
# melanina (0 rubio claro … 1 negro), rojez
COLORES_PELO = [(0.95, 0.15), (0.85, 0.25), (0.7, 0.3), (0.55, 0.35), (0.35, 0.3), (0.2, 0.4)]
# color (lineal, aproximado) del cuero cabelludo y la barba pintados debajo, para cada color de hebras
TONOS_PELO = [(0.012, 0.010, 0.009), (0.025, 0.017, 0.012), (0.06, 0.035, 0.02), (0.11, 0.065, 0.035),
              (0.22, 0.14, 0.07), (0.33, 0.2, 0.09)]


def hebras(obj, Vt, pelo_v, peinado, rng, ojo_z):
    """Hebras de pelo sobre el cuero cabelludo (en reposo, coordenadas de Vt): (S, K, 3) puntos y radio por punto.
    - raíces repartidas por área, más ralas en el nacimiento del pelo (campo `pelo_v` de 0 a 1);
    - rapado: 3–8 mm, casi de punta; corto: 1,5–4 cm arriba y la mitad en los lados, peinado desde la coronilla
      hacia delante arriba y hacia abajo en los lados y la nuca; afro: 3–5 cm, de punta y rizado en hélice;
    - cada hebra se separa del cráneo según avanza (no lo atraviesa) y lleva algo de ruido y de mechón."""
    me = obj.data
    me.calc_loop_triangles()
    T = np.empty(len(me.loop_triangles) * 3, int)
    me.loop_triangles.foreach_get("vertices", T)
    T = T.reshape(-1, 3)
    N = _normales(obj, Vt)
    w = pelo_v[T].mean(1)
    area = 0.5 * np.linalg.norm(np.cross(Vt[T[:, 1]] - Vt[T[:, 0]], Vt[T[:, 2]] - Vt[T[:, 0]]), axis=1)
    pw = area * np.clip(w, 0, 1) ** 2
    if pw.sum() <= 0:
        return None
    n_hebras = {"rapado": 30000, "corto": 40000, "afro": 30000}[peinado]
    K = {"rapado": 3, "corto": 7, "afro": 12}[peinado]
    t = rng.choice(len(T), n_hebras, p=pw / pw.sum())
    b = rng.dirichlet((1, 1, 1), n_hebras)
    r = (Vt[T[t]] * b[..., None]).sum(1)
    n = (N[T[t]] * b[..., None]).sum(1)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    sel = pelo_v > 0.5
    centro = Vt[sel].mean(0)
    corona = centro + np.array([0, 0.04, 0.05])                              # coronilla: arriba y atrás
    arriba = np.clip((r[:, 2] - ojo_z - 0.02) / 0.07, 0, 1)
    def tang(v):
        v = v - (v * n).sum(1, keepdims=True) * n
        return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
    # dirección de peinado: desde la coronilla (arriba, hacia delante) y hacia abajo en lados y nuca
    desde = tang(r - corona)
    abajo = tang(np.tile([0.0, 0.0, -1.0], (n_hebras, 1)))
    f = tang(arriba[:, None] * desde + (1 - arriba[:, None]) * abajo + rng.normal(0, 0.25, (n_hebras, 3)))
    # mechones: las puntas tiran hacia la de una raíz vecina
    s = np.linspace(0, 1, K)
    if peinado == "rapado":
        L = rng.uniform(0.003, 0.008) * rng.uniform(0.8, 1.2, n_hebras)
        d = n * 0.6 + f * 0.8
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        P = r[:, None] + d[:, None] * (L[:, None, None] * s[None, :, None])
    elif peinado == "corto":
        # corte de jugador: lados y nuca cortos (degradado), arriba 2–5 cm; delante, hacia arriba y atrás (sin flequillo
        # de casco): con el flujo desde la coronilla las puntas de la frente caían sobre ella
        Lb = rng.uniform(0.02, 0.05)
        lado = rng.uniform(0.1, 0.3)                                         # largo relativo de los lados
        L = Lb * (lado + (1 - lado) * arriba ** 1.5) * rng.uniform(0.7, 1.3, n_hebras)
        frente = np.clip((centro[1] - r[:, 1] - 0.03) / 0.04, 0, 1) * arriba  # zona de la frente (delante es −y)
        atras = tang(np.tile([0.0, 0.6, 0.8], (n_hebras, 1)))
        f = tang((1 - frente[:, None]) * f + frente[:, None] * (atras + rng.normal(0, 0.35, (n_hebras, 3))))
        sube = 0.12 + 0.35 * frente + rng.uniform(0, 0.1)                    # cuánto se levanta de la cabeza
        lift = 0.001 + sube[:, None] * L[:, None] * np.sin(np.pi * 0.5 * s)[None]
        P = r[:, None] + n[:, None] * lift[..., None] + f[:, None] * (L[:, None, None] * s[None, :, None])
        # mechones: las puntas se juntan con las de sus vecinas
        from scipy.spatial import cKDTree
        jm = cKDTree(r).query(r, k=6)[1][:, rng.integers(1, 6)]
        P += (P[jm] - P) * (0.35 * s ** 2)[None, :, None]
        P += rng.normal(0, 0.0005, P.shape) * s[None, :, None]
    else:                                                                    # afro
        L = rng.uniform(0.03, 0.05) * (0.7 + 0.3 * arriba) * rng.uniform(0.8, 1.2, n_hebras)
        e1 = f
        e2 = np.cross(n, e1)
        rad = rng.uniform(0.002, 0.004, n_hebras)
        vueltas = rng.uniform(2, 3.5, n_hebras)
        fase = rng.uniform(0, 2 * np.pi, n_hebras)
        ang = fase[:, None] + 2 * np.pi * vueltas[:, None] * s[None]
        hel = (np.cos(ang)[..., None] * e1[:, None] + np.sin(ang)[..., None] * e2[:, None]) * rad[:, None, None]
        P = r[:, None] + n[:, None] * (L[:, None, None] * s[None, :, None] + 0.001) + hel * np.minimum(s * 4, 1)[None, :, None]
    radio = np.broadcast_to((0.00007 * (1 - 0.7 * s))[None], (n_hebras, K)).copy()
    return P.astype(np.float32), radio.astype(np.float32)


def curvas_pelo(nombre, P, radio):
    from rucksim.blender.externo import hair_curves
    return hair_curves(nombre, P, radio)


def material_pelo(melanina, rojez, rng=None):
    from rucksim.blender.externo import hair_material
    return hair_material(melanina, rojez)


def elegir_peinado(rng, piel: Path):
    """Peinado y color de las hebras. El afro y el pelo claro, según lo oscura que sea la piel (aproximado)."""
    lum = float((np.asarray(Image.open(piel).convert("RGB").resize((64, 64)), np.float32) / 255).mean())
    oscura = lum < 0.33
    p = dict(PEINADOS)
    p["afro"] = 0.45 if oscura else 0.05
    nombres = list(p)
    w = np.array([p[n] for n in nombres])
    peinado = nombres[int(rng.choice(len(nombres), p=w / w.sum()))]
    wc = np.array([1, 1, 0.2, 0.05, 0.02, 0.01]) if oscura else np.array([1, 1.2, 1.2, 0.7, 0.35, 0.25])
    c = int(rng.choice(len(COLORES_PELO), p=wc / wc.sum()))
    return peinado, c


def exportar(obj, im: Image.Image, out: Path, extras=None):
    ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    me = bpy.data.meshes.new_from_object(ev)
    me.transform(obj.matrix_world)
    V = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", V)
    T = __import__("mathutils").Matrix.Translation((0, 0, -V.reshape(-1, 3)[:, 2].min()))
    me.transform(T)
    nuevo = bpy.data.objects.new(out.stem, me)
    bpy.context.scene.collection.objects.link(nuevo)
    for k, v in (extras or {}).items():
        nuevo[k] = v
    png = out.with_suffix(".png")
    im.save(png)
    mat = bpy.data.materials.new(out.stem)
    mat.use_nodes = True
    nt = mat.node_tree
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bpy.data.images.load(str(png.resolve()))
    bsdf = nt.nodes["Principled BSDF"]
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.6
    me.materials.clear()
    me.materials.append(mat)
    for o in bpy.context.scene.objects:
        o.select_set(o == nuevo)
    bpy.context.view_layer.objects.active = nuevo
    bpy.ops.export_scene.gltf(filepath=str(out), export_format="GLB", use_selection=True, export_apply=True,
                              export_extras=True)
    png.unlink()
    return float(T.translation.z)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--out", default=str(BASE / "glb"))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pieles = sorted(PIELES.glob("skin_m_*_ALB.png"))
    meta = {}
    orden = np.random.default_rng(a.seed).permutation(len(pieles))     # sin repetir piel (hay 50)
    for i in range(a.n):
        rng = np.random.default_rng(a.seed * 1000 + i)
        arm, obj = cargar()
        info = forma(arm, obj, rng)
        bpy.context.view_layer.update()
        Vt = _verts(obj)                                  # postura T con la forma: para las zonas
        piel = pieles[orden[i % len(pieles)]]
        dom = _dominante(obj)
        fz, estilo = zonas(obj, arm, Vt, dom, rng)
        peinado = elegir_peinado(rng, piel) if estilo != "calvo" else None
        if peinado is not None:                   # hebras encima; debajo, el cuero cabelludo de su color
            estilo = "rapado" if peinado[0] == "rapado" else "mpfb"
        tono = TONOS_PELO[peinado[1]] if peinado else None
        im = textura(obj, arm, Vt, piel, rng, fz, estilo, tono=tono)
        _, _, pe, _ = fz(Vt, dom)
        pr, bajo, rodilla = prendas(arm, Vt, dom, fz)
        ojo = (np.array(arm.data.bones["left_eye_smplhf"].head_local)[2]
               + np.array(arm.data.bones["right_eye_smplhf"].head_local)[2]) / 2
        volumen(obj, arm, Vt, dom, pr, pe, "mpfb" if peinado else estilo, ojo, rng)
        heb = hebras(obj, Vt, pe, peinado[0], rng, ojo) if peinado else None
        # alturas en fracción de la altura en reposo (pies en el suelo), para `externo.py`
        z0, z1 = Vt[:, 2].min(), Vt[:, 2].max()
        alturas = {"rucksim_bajo": float((bajo - z0) / (z1 - z0)), "rucksim_rodilla": float((rodilla - z0) / (z1 - z0))}
        postura(arm, obj, rng.uniform(45, 55))
        f = out / f"b{i:02d}.glb"
        dz = exportar(obj, im, f, alturas)
        hf = f.with_suffix(".pelo.npz")
        if heb is not None:                       # el glTF no guarda curvas: van aparte, en coordenadas del GLB
            P, radio = heb
            np.savez_compressed(hf, P=P + np.float32([0, 0, dz]), radio=radio,
                                melanina=COLORES_PELO[peinado[1]][0], rojez=COLORES_PELO[peinado[1]][1])
        elif hf.exists():
            hf.unlink()
        meta[f.name] = {**info, "piel": piel.name, "pelo": f"{peinado[0]}/{peinado[1]}" if peinado else str(estilo)}
        print(f"{f}  {info['altura']:.2f} m  {info['peso']:.0f} kg  {piel.name}", flush=True)
    (out / "bedlam_cuerpos.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
