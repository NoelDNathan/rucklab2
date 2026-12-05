"""Jugadores de rugby con cuerpo SMPL-X y piel escaneada de BEDLAM, para la opción `--personas bedlam`.

    python scripts/bedlam_cuerpos.py --n 16 --out outputs/assets/bedlam/glb

Licencia: SMPL-X y las texturas de BEDLAM son para uso no comercial y no se pueden redistribuir. Se leen de
`outputs/assets/bedlam/` (bajados del R2 privado, `rucklab2/bedlam/`) y los GLB generados se quedan allí: nunca en git.

Para cada jugador:
1. Forma: altura y peso de un jugador (el regresor medidas → betas del *add-on*) más algo de ruido en las betas.
   Las articulaciones se recolocan con el regresor betas → articulaciones, como hace el *add-on*.
2. Postura A (hombros a ~50°, manos relajadas) con las correcciones de pose de SMPL-X.
3. Textura: piel de BEDLAM (hombres, 7 orígenes). Encima se pinta en blanco la equipación (camiseta, manga corta,
   pantalón a medio muslo, medias), las botas en negro, el pelo (rapado, corto o algo largo, con volumen) y a veces
   barba de pocos días. Las zonas salen de la posición en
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

BASE = Path("outputs/assets/bedlam")
ADDON = BASE / "smplx_blender_addon/data"
PIELES = BASE / "bedlam_body_textures_meshcapade/smpl/MC_texture_skintones/male/skin"
NOMBRES = [
    'pelvis', 'left_hip', 'right_hip', 'spine1', 'left_knee', 'right_knee', 'spine2', 'left_ankle', 'right_ankle',
    'spine3', 'left_foot', 'right_foot', 'neck', 'left_collar', 'right_collar', 'head', 'left_shoulder',
    'right_shoulder', 'left_elbow', 'right_elbow', 'left_wrist', 'right_wrist', 'jaw', 'left_eye_smplhf',
    'right_eye_smplhf'] + [f"{s}_{d}{k}" for s in ("left", "right")
                           for d in ("index", "middle", "pinky", "ring", "thumb") for k in (1, 2, 3)]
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
        if estilo != "calvo":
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


def volumen(obj, Vt, blanco, pelo, estilo, ojo, rng):
    """Volumen en una *shape key* (va antes del esqueleto), con los bordes suavizados para que no hagan escalón:
    - ropa: los vértices de la equipación salen 0,5–1,5 cm por la normal;
    - pelo: según el estilo, de 2 mm (rapado) a 2,4 cm arriba (largo), con algo de ondulación."""
    ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    N = np.empty(len(ev.vertices) * 3)
    ev.vertices.foreach_get("normal", N)
    E = np.empty(len(ev.edges) * 2, int)
    ev.edges.foreach_get("vertices", E)
    obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh_clear()
    N, E = N.reshape(-1, 3), E.reshape(-1, 2)
    m = blanco.astype(float)
    from scipy.sparse import coo_matrix
    n = len(m)
    A = coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (n, n)).tocsr()
    deg = np.asarray(A.sum(1)).ravel()
    for _ in range(6):
        m = 0.5 * m + 0.5 * (A @ m) / np.maximum(deg, 1)
    d = rng.uniform(0.005, 0.015) * m
    h = pelo.astype(float)
    h = h ** 2                                                         # sin escalón en el borde del pelo
    for _ in range(6):
        h = 0.5 * h + 0.5 * (A @ h) / np.maximum(deg, 1)
    arriba = np.clip((Vt[:, 2] - ojo - 0.02) / 0.07, 0, 1)            # más volumen arriba que en los lados
    grosor = {"calvo": (0, 0), "rapado": (0.002, 0.004), "corto": (0.004, rng.uniform(0.008, 0.014)),
              "largo": (0.007, rng.uniform(0.016, 0.024))}[estilo]
    k = rng.normal(0, 1, (4, 3)) * 25
    ond = 1 + 0.25 * np.sin(Vt @ k.T + rng.uniform(0, 6.3, 4)).mean(1)   # ondulación suave
    d += h * (grosor[0] + (grosor[1] - grosor[0]) * arriba) * ond
    sk = obj.shape_key_add(name="ropa", from_mix=False)
    base = np.empty(n * 3)
    obj.data.shape_keys.key_blocks[0].data.foreach_get(
        "co", base)
    # la shape key es relativa a la base: desplazamiento en reposo (la forma ya está en las otras claves)
    sk.data.foreach_set("co", (base.reshape(-1, 3) + N * d[:, None]).ravel())
    sk.value = 1.0


def textura(obj, arm, Vt, piel: Path, rng, fz, estilo):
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
    img = np.asarray(Image.open(piel).convert("RGB").resize((RES, RES), Image.LANCZOS), np.float32) / 255
    px = img[dentro]
    px[blanco] = BLANCO * (1 + rng.normal(0, 0.01, (blanco.sum(), 1)))
    px[bota] = BOTA
    tono = rng.choice([np.array([0.035, 0.028, 0.024]), np.array([0.08, 0.055, 0.04]),
                       np.array([0.17, 0.12, 0.07]), np.array([0.35, 0.25, 0.13])], p=[0.55, 0.3, 0.1, 0.05])
    # variación lenta (mechones) y grano fino
    kf = rng.normal(0, 1, (6, 3)) * 60
    for m, dens in ((pelo, {"rapado": rng.uniform(0.6, 0.8)}.get(str(estilo), rng.uniform(0.9, 0.97))),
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


def exportar(obj, im: Image.Image, out: Path):
    ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    me = bpy.data.meshes.new_from_object(ev)
    me.transform(obj.matrix_world)
    V = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", V)
    me.transform(__import__("mathutils").Matrix.Translation((0, 0, -V.reshape(-1, 3)[:, 2].min())))
    nuevo = bpy.data.objects.new(out.stem, me)
    bpy.context.scene.collection.objects.link(nuevo)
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
    bpy.ops.export_scene.gltf(filepath=str(out), export_format="GLB", use_selection=True, export_apply=True)
    png.unlink()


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
        im = textura(obj, arm, Vt, piel, rng, fz, estilo)
        bl, _, pe, _ = fz(Vt, dom)
        ojo = (np.array(arm.data.bones["left_eye_smplhf"].head_local)[2]
               + np.array(arm.data.bones["right_eye_smplhf"].head_local)[2]) / 2
        volumen(obj, Vt, bl, pe, estilo, ojo, rng)
        postura(arm, obj, rng.uniform(45, 55))
        f = out / f"b{i:02d}.glb"
        exportar(obj, im, f)
        meta[f.name] = {**info, "piel": piel.name, "pelo": str(estilo)}
        print(f"{f}  {info['altura']:.2f} m  {info['peso']:.0f} kg  {piel.name}", flush=True)
    (out / "bedlam_cuerpos.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
