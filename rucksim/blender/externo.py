"""Personas de malla externa (generadas con IA, escaneos, …) con el esqueleto y las animaciones de las MPFB.

Una malla con textura en postura A (un GLB) se convierte en un cuerpo animable igual que los de `humans.Body`:

1. se importa, se une en un objeto y se pone de pie, mirando a −y (el frente se elige con un detector de pose
   sobre cuatro vistas renderizadas);
2. las articulaciones salen del mismo detector (vista frontal ortográfica: x y z) y de la propia malla (y = centro
   de la sección del miembro en ese punto); las que no da el detector (columna, clavículas, pie) se colocan con las
   proporciones de una persona MPFB de referencia;
3. el esqueleto `game_engine` de esa persona MPFB se ajusta a esas articulaciones (los huesos que no se ajustan,
   como los dedos, siguen a su padre);
4. los pesos: la malla MPFB se deforma con el mismo ajuste (skinning lineal en numpy) hasta quedar encima de la
   externa, y cada vértice externo toma los pesos de sus vecinos MPFB más cercanos;
5. la equipación: las caras de camiseta, pantalón y medias (zona por hueso dominante y color claro en la textura)
   toman el material del equipo multiplicado por la luminancia de la textura, que conserva pliegues y sombras.

    python -m rucksim.blender.externo prueba GLB SALIDA      # vistas en reposo y en movimiento para revisar
"""
from __future__ import annotations

import math
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

from ..tactical.enums import Kind
from . import humans as HU
from .mocap import BONES, swing

ROOT = Path(__file__).resolve().parents[2]
POSE_W = ROOT / "outputs/pose/yolo11m-pose.pt"
# COCO-17 → hueso cuya cabeza es esa articulación
COCO = {5: "upperarm_l", 6: "upperarm_r", 7: "lowerarm_l", 8: "lowerarm_r", 9: "hand_l", 10: "hand_r",
        11: "thigh_l", 12: "thigh_r", 13: "calf_l", 14: "calf_r", 15: "foot_l", 16: "foot_r"}
CHAIN = ["pelvis", "spine_01", "spine_02", "spine_03", "neck_01", "head"]


# ----------------------------------------------------------------------------- importar y orientar

def import_glb(path, coll=None):
    """Importa un GLB y lo deja en un único objeto malla con las transformaciones aplicadas. glTF guarda la UV por
    vértice y parte la malla en cada costura de la textura (la de TRELLIS llega en cientos de trozos): se unen los
    vértices que coinciden, o el suavizado de etiquetas y la limpieza de islas sueltas destrozan la malla."""
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(path), merge_vertices=True)
    new = [o for o in bpy.data.objects if o not in before]
    meshes = [o for o in new if o.type == "MESH"]
    for o in meshes:
        M = o.matrix_world.copy()
        o.parent = None
        o.data.transform(M)
        o.matrix_world = Matrix.Identity(4)
    obj = meshes[0]
    if len(meshes) > 1:
        with bpy.context.temp_override(active_object=obj, object=obj, selected_objects=meshes,
                                       selected_editable_objects=meshes):
            bpy.ops.object.join()
    for o in new:
        if o.name in bpy.data.objects and o is not obj:
            bpy.data.objects.remove(o)
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    (coll or bpy.context.scene.collection).objects.link(obj)
    for m in obj.data.materials:
        b = m.node_tree.nodes.get("Principled BSDF") if m and m.use_nodes else None
        if b is not None:                                     # los GLB generados traen valores raros
            b.inputs["Metallic"].default_value = 0.0
            if not b.inputs["Roughness"].is_linked:
                b.inputs["Roughness"].default_value = 0.65
    return obj


def _verts_material(obj):
    """Material de cada vértice (el mayor de sus caras)."""
    me = obj.data
    mi = np.empty(len(me.polygons), int)
    me.polygons.foreach_get("material_index", mi)
    out = np.zeros(len(me.vertices), int)
    for p, m in zip(me.polygons, mi):
        if m:
            out[list(p.vertices)] = np.maximum(out[list(p.vertices)], m)
    return out


def _verts(obj):
    V = np.empty(len(obj.data.vertices) * 3)
    obj.data.vertices.foreach_get("co", V)
    return V.reshape(-1, 3)


def _set_verts(obj, V):
    obj.data.vertices.foreach_set("co", np.asarray(V, float).ravel())
    obj.data.update()


class _Views:
    """Render ortográfico de una malla en una escena aparte (para el detector de pose)."""

    def __init__(self, obj, w=512, h=1024):
        self.obj, self.w, self.h = obj, w, h
        self.sc = bpy.data.scenes.new("_vistas")
        self.sc.collection.objects.link(obj)
        self.sc.render.engine = "CYCLES"
        self.sc.cycles.samples = 12
        self.sc.cycles.use_denoising = False
        self.sc.render.resolution_x, self.sc.render.resolution_y = w, h
        self.sc.render.film_transparent = False
        wd = bpy.data.worlds.new("_vistas")
        wd.use_nodes = True
        wd.node_tree.nodes["Background"].inputs[0].default_value = (0.6, 0.6, 0.6, 1)
        wd.node_tree.nodes["Background"].inputs[1].default_value = 1.5
        self.sc.world = wd
        self.cam = bpy.data.objects.new("_cam", bpy.data.cameras.new("_cam"))
        self.sc.collection.objects.link(self.cam)
        self.sc.camera = self.cam
        self.cam.data.type = "ORTHO"

    def render(self, az_deg, path):
        V = _verts(self.obj)
        lo, hi = V.min(0), V.max(0)
        c = (lo + hi) / 2
        H = float(hi[2] - lo[2])
        self.scale = H * 1.08
        self.c = c
        self.cam.data.ortho_scale = self.scale
        a = math.radians(az_deg)
        d = 3 * H
        self.cam.location = Vector((c[0] + d * math.sin(a), c[1] - d * math.cos(a), c[2]))
        self.cam.rotation_euler = (math.pi / 2, 0, a)
        self.sc.render.filepath = str(path)
        bpy.ops.render.render(write_still=True, scene=self.sc.name)

    def to_world_front(self, u, v):
        """Píxel (u, v) de la vista frontal (az 0) → (x, z) del mundo."""
        ps = self.scale / max(self.w, self.h)
        return self.c[0] + (u - self.w / 2) * ps, self.c[2] + (self.h / 2 - v) * ps

    def close(self):
        self.sc.collection.objects.unlink(self.obj)
        cam = self.cam.data
        bpy.data.objects.remove(self.cam)
        bpy.data.cameras.remove(cam)
        w = self.sc.world
        bpy.data.scenes.remove(self.sc)
        bpy.data.worlds.remove(w)


_POSE = None


def _pose_model():
    global _POSE
    if _POSE is None:
        from ultralytics import YOLO
        _POSE = YOLO(str(POSE_W))
    return _POSE


def _keypoints(path):
    """(17, 3) x, y, confianza de la persona más grande, o None."""
    r = _pose_model()(str(path), verbose=False)[0]
    if r.keypoints is None or len(r.keypoints) == 0:
        return None
    b = r.boxes.xyxy.cpu().numpy()
    i = int(np.argmax((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])))
    xy = r.keypoints.xy[i].cpu().numpy()
    cf = r.keypoints.conf[i].cpu().numpy()
    return np.c_[xy, cf]


def _rot_z(obj, az_deg):
    a = -math.radians(az_deg)
    R = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    _set_verts(obj, _verts(obj) @ R.T)


def orient(obj, tmp: Path, cache: Path | None = None):
    """De pie (pies en z = 0, centrado) y mirando a −y. Devuelve los keypoints de la vista frontal (x, z, conf).
    cache: JSON con el giro y los keypoints de esta malla (se calcula una vez; render y detector son lentos)."""
    import json
    V = _verts(obj)
    lo, hi = V.min(0), V.max(0)
    _set_verts(obj, V - np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]]))
    if cache is not None and cache.exists():
        c = json.loads(cache.read_text())
        _rot_z(obj, c["az"])
        return np.array(c["kp"])
    kp, az = _orient(obj, tmp)
    if cache is not None:
        cache.write_text(json.dumps({"az": az, "kp": kp.round(5).tolist()}))
    return kp


def _orient(obj, tmp: Path):
    vw = _Views(obj)
    try:
        best, best_az = -1e9, 0
        for az in (0, 90, 180, 270):
            p = tmp / f"az{az}.png"
            vw.render(az, p)
            k = _keypoints(p)
            if k is None:
                continue
            # de frente: cara visible y su izquierda (keypoint 5) a la derecha de la imagen
            s = k[0, 2] + k[1, 2] + k[2, 2] + (1.0 if k[5, 0] > k[6, 0] else -2.0)
            if s > best:
                best, best_az = s, az
        _rot_z(obj, best_az)
        p = tmp / "frente.png"
        vw.render(0, p)
        k = _keypoints(p)
        if k is None:
            raise RuntimeError("no se detecta la persona de frente")
        xz = np.array([vw.to_world_front(u, v) for u, v in k[:, :2]])
        return np.c_[xz, k[:, 2]], best_az
    finally:
        vw.close()


# ----------------------------------------------------------------------------- articulaciones

def _section_y(V, x, z, r):
    """Centro en profundidad (y) de la sección de la malla alrededor de (x, z)."""
    m = (np.abs(V[:, 0] - x) < r) & (np.abs(V[:, 2] - z) < r)
    if m.sum() < 5:
        m = (np.abs(V[:, 0] - x) < 2 * r) & (np.abs(V[:, 2] - z) < 2 * r)
    if not m.any():
        return 0.0
    return float((V[m, 1].min() + V[m, 1].max()) / 2)


def mpfb_joints(rig, V_body, eye=None):
    """Articulaciones de la persona MPFB de referencia (cabezas de hueso y algunos extremos; eye: centro de los ojos)."""
    B = rig.data.bones
    J = {b.name: np.array(b.head_local) for b in B}
    if eye is not None:
        J["eye"] = np.asarray(eye, float)
    J["head_top"] = np.array([0.0, J["head"][1], V_body[:, 2].max()])
    J["hand_l_tip"] = np.array(B["hand_l"].tail_local)
    J["hand_r_tip"] = np.array(B["hand_r"].tail_local)
    J["ball_l_tip"] = np.array(B["ball_l"].tail_local)
    J["ball_r_tip"] = np.array(B["ball_r"].tail_local)
    return J


def ext_joints(V, kp, Jm, Vm):
    """Articulaciones de la malla externa: (x, z) del detector y lo demás con las proporciones MPFB."""
    H = float(V[:, 2].max())
    Hm = float(Vm[:, 2].max())
    r = 0.025 * H
    J = {}
    # profundidad: la del centro de la sección más el desfase que tiene la MPFB respecto a su sección
    def depth(name, x, z, xm, zm):
        return _section_y(V, x, z, r) + (Jm[name][1] - _section_y(Vm, xm, zm, 0.025 * Hm)) * H / Hm
    for k, b in COCO.items():
        x, z = kp[k, :2]
        J[b] = np.array([x, depth(b, x, z, *Jm[b][[0, 2]]), z])
    # simetría en profundidad (el detector solo da x, z)
    for a, b in (("upperarm_l", "upperarm_r"), ("thigh_l", "thigh_r")):
        y = (J[a][1] + J[b][1]) / 2
        J[a][1] = J[b][1] = y
    MH, MS = (J["thigh_l"] + J["thigh_r"]) / 2, (J["upperarm_l"] + J["upperarm_r"]) / 2
    MHm, MSm = (Jm["thigh_l"] + Jm["thigh_r"]) / 2, (Jm["upperarm_l"] + Jm["upperarm_r"]) / 2
    sw = (J["upperarm_l"][0] - J["upperarm_r"][0]) / (Jm["upperarm_l"][0] - Jm["upperarm_r"][0])
    # columna, cuello y cabeza: altura relativa entre caderas y hombros; por encima, entre hombros y ojos (con la
    # coronilla, el pelo largo o rizado subiría la cabeza y la mandíbula quedaría en el cuello)
    top = np.array([MS[0], 0.0, H])
    eye_ok = "eye" in Jm and min(kp[1, 2], kp[2, 2]) > 0.5
    eye_z = (kp[1, 1] + kp[2, 1]) / 2
    for b in CHAIN + ["clavicle_l", "clavicle_r"]:
        p = Jm[b]
        if p[2] <= MSm[2]:
            t = (p[2] - MHm[2]) / (MSm[2] - MHm[2])
            z = MH[2] + t * (MS[2] - MH[2])
            x0 = MH[0] + t * (MS[0] - MH[0])
        elif eye_ok:
            z = MS[2] + (p[2] - MSm[2]) * (eye_z - MS[2]) / (Jm["eye"][2] - MSm[2])
            x0 = MS[0]
        else:
            t = (p[2] - MSm[2]) / (Hm - MSm[2])
            z = MS[2] + t * (H - MS[2])
            x0 = MS[0]
        x = x0 + (p[0] - (MHm[0] + MSm[0]) / 2) * sw
        J[b] = np.array([x, depth(b, x, z, p[0], p[2]), z])
    J["head_top"] = np.array([top[0], J["head"][1], H])
    # manos: prolongan el antebrazo; pies: hasta la punta más adelantada de la malla
    for s in "lr":
        fa = J[f"hand_{s}"] - J[f"lowerarm_{s}"]
        fam = Jm[f"hand_{s}"] - Jm[f"lowerarm_{s}"]
        hl = np.linalg.norm(Jm[f"hand_{s}_tip"] - Jm[f"hand_{s}"]) * np.linalg.norm(fa) / np.linalg.norm(fam)
        J[f"hand_{s}_tip"] = J[f"hand_{s}"] + fa / np.linalg.norm(fa) * hl
        a = J[f"foot_{s}"]
        m = (V[:, 2] < a[2] + 0.02 * H) & (np.abs(V[:, 0] - a[0]) < 0.07 * H)
        toe = V[m][np.argmin(V[m, 1])] if m.any() else a + np.array([0, -0.15, -a[2]])
        am, bm, tm = Jm[f"foot_{s}"], Jm[f"ball_{s}"], Jm[f"ball_{s}_tip"]
        f = np.linalg.norm((bm - am)[:2]) / max(np.linalg.norm((tm - am)[:2]), 1e-6)
        ball = a + f * (toe - a)
        ball[2] = bm[2] * H / Hm
        J[f"ball_{s}"] = ball
        J[f"ball_{s}_tip"] = np.array([toe[0], toe[1], tm[2] * H / Hm])
    return J


# ----------------------------------------------------------------------------- esqueleto y pesos

def _tail_of(name, J):
    """Cola deseada de un hueso ajustado (None si no se ajusta)."""
    nxt = {"pelvis": "spine_01", "spine_01": "spine_02", "spine_02": "spine_03", "spine_03": "neck_01",
           "neck_01": "head", "head": "head_top"}
    if name in nxt:
        return J[nxt[name]]
    for s in "lr":
        t = {f"clavicle_{s}": f"upperarm_{s}", f"upperarm_{s}": f"lowerarm_{s}", f"lowerarm_{s}": f"hand_{s}",
             f"hand_{s}": f"hand_{s}_tip", f"thigh_{s}": f"calf_{s}", f"calf_{s}": f"foot_{s}",
             f"foot_{s}": f"ball_{s}", f"ball_{s}": f"ball_{s}_tip"}.get(name)
        if t:
            return J[t]
    return None


def fit_rig(rig, J):
    """Ajusta el esqueleto a las articulaciones J. Devuelve la transformación 4×4 de cada hueso (de su reposo
    antiguo al nuevo, con el estiramiento a lo largo del hueso) para deformar la malla de referencia."""
    old = {b.name: (np.array(b.matrix_local), b.length) for b in rig.data.bones}
    parent = {b.name: (b.parent.name if b.parent else None) for b in rig.data.bones}
    order, seen = [], set()

    def visit(n):
        if n in seen:
            return
        if parent[n]:
            visit(parent[n])
        seen.add(n)
        order.append(n)
    for n in old:
        visit(n)
    T, new = {}, {}
    for n in order:
        M0, L0 = old[n]
        tail = _tail_of(n, J)
        if n in J and tail is not None:
            head = J[n]
            d = tail - head
            L = float(np.linalg.norm(d))
            R = swing(M0[:3, 1], d / L)
            M1 = np.eye(4)
            M1[:3, :3] = R @ M0[:3, :3]
            M1[:3, 3] = head
            S = np.diag([1.0, L / L0, 1.0, 1.0])
            T[n] = M1 @ S @ np.linalg.inv(M0)
            new[n] = (head, tail, M1[:3, 2])
        else:
            Tp = T.get(parent[n], np.eye(4)) if parent[n] else np.eye(4)
            T[n] = Tp
            h = (Tp @ np.r_[M0[:3, 3], 1])[:3]
            t = (Tp @ np.r_[M0[:3, 3] + M0[:3, 1] * L0, 1])[:3]
            z = Tp[:3, :3] @ M0[:3, 2]
            new[n] = (h, t, z / np.linalg.norm(z))
    vl = bpy.context.view_layer
    prev = vl.objects.active
    for o in vl.objects:
        if o.mode != "OBJECT":
            vl.objects.active = o
            bpy.ops.object.mode_set(mode="OBJECT")
    vl.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    eb = rig.data.edit_bones
    for n in order:
        h, t, z = new[n]
        e = eb[n]
        e.use_connect = False
        e.head = Vector(h)
        e.tail = Vector(t)
        e.align_roll(Vector(z))
    bpy.ops.object.mode_set(mode="OBJECT")
    vl.objects.active = prev
    return T


def lbs(V, G, T):
    """Skinning lineal: vértices V con pesos G (dict hueso → (n,)) por las transformaciones T."""
    acc = np.zeros_like(V)
    wsum = np.zeros(len(V))
    Vh = np.c_[V, np.ones(len(V))]
    for b, w in G.items():
        if b not in T or not w.any():
            continue
        m = w > 0
        acc[m] += w[m, None] * (Vh[m] @ T[b].T)[:, :3]
        wsum[m] += w[m]
    out = V.copy()
    ok = wsum > 0
    out[ok] = acc[ok] / wsum[ok, None]
    return out


def _limb(name):
    """0 tronco y cuello, 1/2 brazo izq./der., 3/4 pierna izq./der., 5/6 antebrazo y mano izq./der., 7 cabeza."""
    if name == "head":
        return 7
    side = 0 if name.endswith("_l") else 1 if name.endswith("_r") else None
    if side is None:
        return 0
    if name.startswith(("lowerarm", "hand", "index", "middle", "ring", "pinky", "thumb")):
        return 5 + side
    if name.startswith("upperarm"):
        return 1 + side
    if name.startswith(("thigh", "calf", "foot", "ball")):
        return 3 + side
    return 0


# de qué partes de la referencia puede tomar pesos cada parte de la malla externa
_ALLOWED = {0: (0, 1, 2, 3, 4, 7), 1: (0, 1, 5), 2: (0, 2, 6), 3: (0, 3), 4: (0, 4), 5: (1, 5), 6: (2, 6), 7: (7,)}


def _seg_dist(P, a, b):
    d = b - a
    t = np.clip((P - a) @ d / max(d @ d, 1e-9), 0, 1)
    return np.linalg.norm(P - (a + t[:, None] * d), axis=1)


def _cut_bridges(obj, lab):
    """Borra las caras que unen partes que se mueven por separado (mano o antebrazo pegados a la cadera o al muslo,
    brazo pegado a la pierna): con la malla fundida se estirarían como una sábana."""
    import bmesh
    groups = [(np.isin(lab, (5, 6)), np.isin(lab, (0, 3, 4))), (np.isin(lab, (1, 2, 5, 6)), np.isin(lab, (3, 4))),
              (lab == 5, lab == 6), (lab == 3, lab == 4)]
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bad = [f for f in bm.faces
           if any(any(a[v.index] for v in f.verts) and any(c[v.index] for v in f.verts) for a, c in groups)]
    if bad:
        bmesh.ops.delete(bm, geom=bad, context="FACES_ONLY")
    # islas pequeñas que quedan sueltas (trozos de dedos pegados al muslo)
    bm.verts.ensure_lookup_table()
    seen = np.zeros(len(bm.verts), bool)
    small = []
    for v0 in bm.verts:
        if seen[v0.index] or not v0.link_faces:
            continue
        comp, stack = [], [v0]
        seen[v0.index] = True
        while stack:
            v = stack.pop()
            comp.append(v)
            for e in v.link_edges:
                w = e.other_vert(v)
                if not seen[w.index] and w.link_faces:
                    seen[w.index] = True
                    stack.append(w)
        fs = {f for v in comp for f in v.link_faces}
        # piezas sueltas de otro material (mechones de pelo) se quedan
        if len(comp) < 0.01 * len(bm.verts) and any(f.material_index == 0 for f in fs):
            small.extend(fs)
    if small:
        bmesh.ops.delete(bm, geom=list(set(small)), context="FACES_ONLY")
    bm.to_mesh(obj.data)
    bm.free()
    return len(bad) + len(set(small))


def _smooth_labels(obj, lab, iters=4):
    """Voto de la mayoría entre vecinos de la malla (las puntas de los dedos junto al muslo vuelven a la mano)."""
    me = obj.data
    E = np.empty(len(me.edges) * 2, int)
    me.edges.foreach_get("vertices", E)
    E = E.reshape(-1, 2)
    n = len(lab)
    for _ in range(iters):
        C = np.zeros((n, 8))
        np.add.at(C, (E[:, 0], lab[E[:, 1]]), 1)
        np.add.at(C, (E[:, 1], lab[E[:, 0]]), 1)
        C[np.arange(n), lab] += 1.5                     # el propio voto pesa algo más
        lab = C.argmax(1)
    return lab


def _geo_fill(obj, lab, sure):
    """Cada vértice dudoso toma la etiqueta del vértice seguro más cercano por la superficie (Dijkstra con
    varias fuentes): una etiqueta no salta de la mano al muslo por el aire, solo por donde la malla los une."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    if not sure.any():
        return lab
    V = _verts(obj)
    E = np.empty(len(obj.data.edges) * 2, int)
    obj.data.edges.foreach_get("vertices", E)
    E = E.reshape(-1, 2)
    w = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1) + 1e-9
    n = len(V)
    A = coo_matrix((np.r_[w, w], (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(n, n)).tocsr()
    d, _, src = dijkstra(A, directed=False, indices=np.nonzero(sure)[0], return_predecessors=True, min_only=True)
    out = lab.copy()
    ok = np.isfinite(d) & (src >= 0)
    out[ok] = lab[src[ok]]
    return out


def transfer_weights(dst, Vd, Gsrc, rig, k=6, cabeza=None):
    """Pesos de dst a partir de los vértices de referencia Vd (ya encima de dst), por los k vecinos más cercanos de la
    misma extremidad (la extremidad de cada vértice es la del hueso ajustado más cercano): así una mano pegada al
    muslo no toma pesos del muslo."""
    import os
    from scipy.spatial import cKDTree
    names = [b for b, w in Gsrc.items() if w.any()]
    W = np.stack([Gsrc[b] for b in names], 1)
    V = _verts(dst)
    lab_src = np.array([_limb(n) for n in names])[W.argmax(1)]
    segs = [(np.array(b.head_local), np.array(b.tail_local), _limb(b.name), b.name) for b in rig.data.bones
            if b.use_deform and b.name in names]
    # distancia relativa al grosor de cada hueso (radio típico de sus vértices en la referencia): un punto del
    # pantalón junto a la mano está más «dentro» del muslo que de la mano
    dom_src = np.array(names)[W.argmax(1)]
    rad = []
    for a, c, _, n in segs:
        m = dom_src == n
        rad.append(np.median(_seg_dist(Vd[m], a, c)) if m.sum() > 10 else 0.03)
    rad = np.maximum(np.array(rad), 0.015)
    D = np.stack([_seg_dist(V, a, c) for a, c, _, _ in segs], 1) / rad[None]
    lab_seg = np.array([l for _, _, l, _ in segs])[D.argmin(1)]
    # etiqueta de la plantilla: la de los vecinos MPFB (ya encima de la malla). Es buena en el tronco y los brazos
    # (la distancia a los huesos se los da al tronco, que es ancho); en manos y piernas, donde la mano toca el
    # muslo, solo vale si coincide con la de la distancia a los huesos. Lo dudoso toma la etiqueta de la zona
    # segura más cercana por la superficie.
    _, nn = cKDTree(Vd).query(V, k=8)
    votes = lab_src[nn]
    lab_knn = np.array([np.bincount(r, minlength=8).argmax() for r in votes])
    unan = (votes == lab_knn[:, None]).all(1)
    sure = unan & ~((lab_knn == 0) & np.isin(lab_seg, (1, 2, 5, 6))) \
        & ~(np.isin(lab_knn, (3, 4, 5, 6)) & (lab_seg != lab_knn))
    # cabeza / cuello: el mismo corte que en la plantilla (inclinado: por delante baja hasta la barbilla), aprendido
    # en (y, z) respecto a la articulación de la cabeza. Con una cabeza más grande que la de la MPFB (pelo, cara
    # ancha) la cara quedaba dudosa y se rellenaba desde el cuello: se estiraba al girar la cabeza.
    B = rig.data.bones
    hd, nk = np.array(B["head"].head_local), np.array(B["neck_01"].head_local)

    def band(P):
        return (np.abs(P[:, 0] - nk[0]) < 0.12) & (P[:, 2] > nk[2] - 0.04) & (P[:, 2] < hd[2] + 0.12)
    ms = band(Vd) & np.isin(lab_src, (0, 7))
    md = band(V) & np.isin(lab_knn, (0, 7))
    if ms.sum() > 50 and md.any() and 0 < (lab_src[ms] == 7).mean() < 1:
        A = np.c_[Vd[ms, 1:] - hd[1:], np.ones(ms.sum())]
        y = (lab_src[ms] == 7).astype(float)
        w = np.zeros(3)
        for _ in range(3000):                       # regresión logística (3 parámetros)
            w -= 25.0 * A.T @ (1 / (1 + np.exp(-A @ w)) - y) / len(y)
        p = 1 / (1 + np.exp(-np.c_[V[md, 1:] - hd[1:], np.ones(md.sum())] @ w))
        lab_knn[md] = np.where(p > 0.5, 7, 0)
        sure[md] = np.abs(p - 0.5) > 0.2
    lab_dst = _smooth_labels(dst, _geo_fill(dst, lab_knn, sure))
    if cabeza is not None:                          # pelo (otro material): solo se mueve con la cabeza
        lab_dst[cabeza] = 7
    if os.environ.get("EXTERNO_DEBUG"):
        print("ETIQ dst", np.bincount(lab_dst, minlength=8), "src", np.bincount(lab_src, minlength=8),
              "seguras", int(sure.sum()), "de", len(sure))
        np.savez(os.environ["EXTERNO_DEBUG"], V=V, lab=lab_dst, Vd=Vd, labs=lab_src, seg=lab_seg, knn=lab_knn,
                 sure=sure)
    Wd = np.zeros((len(V), len(names)))
    for lab, ok in _ALLOWED.items():
        m, ms = lab_dst == lab, np.isin(lab_src, ok)
        if not m.any():
            continue
        if not ms.any():
            ms = np.ones(len(Vd), bool)
        idx = np.nonzero(ms)[0]
        d, i = cKDTree(Vd[idx]).query(V[m], k=min(k, len(idx)))
        d, i = d.reshape(m.sum(), -1), i.reshape(m.sum(), -1)
        w = 1.0 / np.maximum(d, 1e-4) ** 2
        Wd[m] = (W[idx][i] * w[..., None]).sum(1) / w.sum(1, keepdims=True)
    # caras que unen un brazo con una pierna (mano pegada al muslo en la malla): fuera, se estirarían al moverse
    nb = _cut_bridges(dst, lab_dst)
    if os.environ.get("EXTERNO_DEBUG"):
        print("PUENTES", nb, "de", len(dst.data.polygons) + nb)
    V = _verts(dst)
    # pie: pesos suavizados por la superficie. Una bota se dobla entera; con los dedos de SMPL-X metidos en la
    # bota, cada antiguo dedo tomaba un peso distinto del hueso de la punta y al correr salían garras
    pie = [j for j, b in enumerate(names) if b.startswith(("foot_", "ball_"))]
    if pie:
        from scipy.sparse import coo_matrix
        E = np.empty(len(dst.data.edges) * 2, int)
        dst.data.edges.foreach_get("vertices", E)
        E = E.reshape(-1, 2)
        n = len(V)
        A = coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (n, n)).tocsr()
        deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1)
        sel = Wd[:, pie].sum(1) > 0.3 * Wd.sum(1)
        for _ in range(10):
            Wd[sel] = (0.5 * Wd + 0.5 * (A @ Wd) / deg[:, None])[sel]
    # como mucho 4 huesos por vértice
    top = np.argsort(-Wd, 1)[:, :4]
    for b in names:
        dst.vertex_groups.new(name=b)
    vg = {b: dst.vertex_groups[b] for b in names}
    for v in range(len(V)):
        ws = Wd[v, top[v]]
        s = ws.sum()
        for j, wv in zip(top[v], ws):
            if wv > 0.02 * s:
                vg[names[j]].add([v], float(wv / s), "REPLACE")
    return lab_dst


# ----------------------------------------------------------------------------- equipación

def _base_image(mat):
    if mat is None or not mat.use_nodes:
        return None
    b = mat.node_tree.nodes.get("Principled BSDF")
    if b is None or not b.inputs["Base Color"].is_linked:
        return None
    n = b.inputs["Base Color"].links[0].from_node
    return n.image if n.type == "TEX_IMAGE" else None


def face_colors(obj):
    """Color de la textura en el centro (UV) de cada cara: (P, 3)."""
    me = obj.data
    img = _base_image(me.materials[0]) if me.materials else None
    P = len(me.polygons)
    if img is None or not me.uv_layers:
        return np.full((P, 3), 0.5)
    w, h = img.size
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    px = px.reshape(h, w, 4)[..., :3]
    uv = np.empty(len(me.loops) * 2)
    me.uv_layers.active.data.foreach_get("uv", uv)
    uv = uv.reshape(-1, 2)
    ls = np.empty(P, int)
    me.polygons.foreach_get("loop_start", ls)
    lt = np.empty(P, int)
    me.polygons.foreach_get("loop_total", lt)
    c = np.add.reduceat(uv, ls, axis=0) / lt[:, None]
    x = np.clip((c[:, 0] % 1) * w, 0, w - 1).astype(int)
    y = np.clip((c[:, 1] % 1) * h, 0, h - 1).astype(int)
    return px[y, x]


def _n(nt, kind, **kw):
    n = nt.nodes.new(kind)
    for k, v in kw.items():
        setattr(n, k, v)
    return n


def _maprange(nt, src, a, b):
    """0 en a, 1 en b (lineal, recortado)."""
    m = _n(nt, "ShaderNodeMapRange", clamp=True)
    nt.links.new(src, m.inputs["Value"])
    m.inputs["From Min"].default_value = a
    m.inputs["From Max"].default_value = b
    return m.outputs["Result"]


def _mul(nt, a, b):
    m = _n(nt, "ShaderNodeMath", operation="MULTIPLY")
    nt.links.new(a, m.inputs[0])
    if isinstance(b, float):
        m.inputs[1].default_value = b
    else:
        nt.links.new(b, m.inputs[1])
    return m.outputs[0]


def kit_material(kit, img, uv_name, mean_lum, hem_z, knee_z, name):
    """Equipación sobre la textura de la malla, píxel a píxel: donde la textura es blanca (poco saturada y clara) se
    pone el color del equipo (camiseta con su dibujo, pantalón por debajo del bajo, medias por debajo de la rodilla;
    alturas en metros, atributo `rest`) multiplicado por la luminancia (pliegues y sombras); el resto, la textura."""
    m = kit.mats.get("shirt_r", kit.mats["shirt"]).copy()
    m.name = name
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    src = b.inputs["Base Color"].links[0].from_socket if b.inputs["Base Color"].is_linked else None
    uv = _n(nt, "ShaderNodeUVMap", uv_map=uv_name)
    tex = _n(nt, "ShaderNodeTexImage", image=img)
    nt.links.new(uv.outputs["UV"], tex.inputs["Vector"])
    hsv = _n(nt, "ShaderNodeSeparateColor", mode="HSV")
    nt.links.new(tex.outputs["Color"], hsv.inputs[0])
    # colores lineales: S es relativa ((máx − mín) / máx); la piel pasa de 0,4 y el blanco en sombra baja de V 0,1
    mask = _mul(nt, _maprange(nt, hsv.outputs[1], 0.30, 0.18), _maprange(nt, hsv.outputs[2], 0.05, 0.10))
    # donde la geometría dice que hay tela (tronco y pantalón, atributo `tela`), todo lo que no sea claramente piel:
    # así no quedan manchas grises o marrones de la textura en el hombro o en el pantalón
    tela = _n(nt, "ShaderNodeAttribute", attribute_name="tela")
    mx = _n(nt, "ShaderNodeMath", operation="MAXIMUM")
    nt.links.new(mask, mx.inputs[0])
    # (sin lo muy oscuro: pelo negro largo sobre los hombros)
    tm = _mul(nt, _maprange(nt, hsv.outputs[1], 0.50, 0.40), _maprange(nt, hsv.outputs[2], 0.02, 0.05))
    nt.links.new(_mul(nt, tela.outputs["Fac"], tm), mx.inputs[1])
    mask = mx.outputs[0]
    # luminancia relativa (pliegues)
    bw = _n(nt, "ShaderNodeRGBToBW")
    nt.links.new(tex.outputs["Color"], bw.inputs[0])
    div = _n(nt, "ShaderNodeMath", operation="DIVIDE")
    div.inputs[1].default_value = max(mean_lum, 0.05)
    nt.links.new(bw.outputs[0], div.inputs[0])
    mn = _n(nt, "ShaderNodeMath", operation="MINIMUM")
    mn.inputs[1].default_value = 1.15
    nt.links.new(div.outputs[0], mn.inputs[0])
    # camiseta → pantalón → medias según la altura en reposo
    at = _n(nt, "ShaderNodeAttribute", attribute_name="rest")
    xyz = _n(nt, "ShaderNodeSeparateXYZ")
    nt.links.new(at.outputs["Vector"], xyz.inputs[0])
    z = xyz.outputs["Z"]

    def mix_rgb(fac, a, c, blend="MIX"):
        mx = _n(nt, "ShaderNodeMix", data_type="RGBA", blend_type=blend)
        if isinstance(fac, float):
            mx.inputs["Factor"].default_value = fac
        else:
            nt.links.new(fac, mx.inputs["Factor"])
        for sock, v in ((mx.inputs[6], a), (mx.inputs[7], c)):
            if isinstance(v, tuple):
                sock.default_value = (*v[:3], 1.0)
            else:
                nt.links.new(v, sock)
        return mx.outputs[2]
    shirt = src if src is not None else tuple(b.inputs["Base Color"].default_value)
    col = mix_rgb(_maprange(nt, z, hem_z + 0.01, hem_z - 0.01), shirt, tuple(kit.shorts))
    col = mix_rgb(_maprange(nt, z, knee_z - 0.04, knee_z - 0.07), col, tuple(kit.socks))
    col = mix_rgb(1.0, col, mn.outputs[0], "MULTIPLY")
    out = mix_rgb(mask, tex.outputs["Color"], col)
    nt.links.new(out, b.inputs["Base Color"])
    # brillo de tejido solo en la tela
    for k in ("Sheen Weight",):
        if k in b.inputs:
            nt.links.new(_mul(nt, mask, float(b.inputs[k].default_value)), b.inputs[k])
    return m


# ----------------------------------------------------------------------------- cuerpo


# ----------------------------------------------------------------------------- pelo por hebras

def hair_curves(name, P, radius, coll=None):
    """Objeto de curvas de pelo (Cycles las pinta como hebras): P (S, K, 3) puntos, radius (S, K)."""
    S, K = P.shape[:2]
    cv = bpy.data.hair_curves.new(name)
    cv.add_curves([K] * S)
    cv.position_data.foreach_set("vector", np.asarray(P, np.float32).reshape(-1))
    at = cv.attributes.new("radius", "FLOAT", "POINT")
    at.data.foreach_set("value", np.asarray(radius, np.float32).reshape(-1))
    o = bpy.data.objects.new(name, cv)
    (coll or bpy.context.scene.collection).objects.link(o)
    return o


def hair_material(melanin, redness, name="pelo_hebras"):
    """Principled Hair por melanina (0 rubio claro … 1 negro)."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    for nd in list(nt.nodes):
        if nd.type != "OUTPUT_MATERIAL":
            nt.nodes.remove(nd)
    h = nt.nodes.new("ShaderNodeBsdfHairPrincipled")
    h.parametrization = "MELANIN"
    h.inputs["Melanin"].default_value = float(melanin)
    h.inputs["Melanin Redness"].default_value = float(redness)
    h.inputs["Roughness"].default_value = 0.35
    h.inputs["Radial Roughness"].default_value = 0.4
    if "Random Roughness" in h.inputs:
        h.inputs["Random Roughness"].default_value = 0.2
    nt.links.new(h.outputs[0], nt.nodes["Material Output"].inputs["Surface"])
    return m


def _similarity(A, B):
    """Transformación afín (3×4) que lleva los puntos A a B (exacta si es un giro, escala y traslación)."""
    X = np.c_[A, np.ones(len(A))]
    M, *_ = np.linalg.lstsq(X, B, rcond=None)
    return M


class ExtBody:
    """Cuerpo a partir de una malla externa, con la interfaz de `humans.Body` (mesh, rig, scale, extras…)."""

    # el tronco conserva su postura de reposo al animar (ver `mocap.Retarget`)
    keep_rest = (*CHAIN, "clavicle_l", "clavicle_r")

    def __init__(self, HS, agent: dict, rng, coll, kit, glb: Path, tmp: Path, ref_md=None):
        self.id = agent["id"]
        self.extras, self.shirt_obj, self.style = [], None, {}
        tmp.mkdir(parents=True, exist_ok=True)
        # persona MPFB de referencia (esqueleto y pesos)
        md = ref_md or HU.macro_for({**agent, "kind": Kind.PLAYER}, rng)
        md.pop("_tone", None)
        ref = HS.create_human(macro_detail_dict=md)
        rig = HS.add_builtin_rig(ref, "game_engine")
        HU._apply_shape_keys(ref)
        G = HU._groups(ref)
        keep = G["body"] > 0.5
        Vm = _verts(ref)
        ojo = np.zeros(len(Vm), bool)
        for g in ("helper-l-eye", "helper-r-eye"):
            if g in G:
                ojo |= G[g] > 0.5
        eye = Vm[ojo].mean(0) if ojo.any() else None
        Gb = {b: G[b][keep] for b in rig.data.bones.keys() if b in G}
        Vm = Vm[keep]
        Jm = mpfb_joints(rig, Vm, eye)
        Hm = float(Vm[:, 2].max())
        # malla externa, de pie y a la altura de la referencia (unidades del esqueleto)
        obj = import_glb(glb, coll)
        V0 = _verts(obj)
        kp = orient(obj, tmp, cache=Path(glb).with_suffix(".orient.json"))
        V = _verts(obj)
        # piezas de otro material (pelo de MakeHuman en los cuerpos BEDLAM): fuera de la altura y solo con la cabeza
        cabeza = _verts_material(obj) > 0
        s = Hm / float(V[~cabeza, 2].max())
        _set_verts(obj, V * s)
        kp[:, :2] *= s
        V = _verts(obj)
        M = _similarity(V0, V)                         # GLB → malla (para el pelo por hebras)
        J = ext_joints(V, kp, Jm, Vm)
        T = fit_rig(rig, J)
        Vd = lbs(Vm, Gb, T)
        self._lab = transfer_weights(obj, Vd, Gb, rig, cabeza=cabeza if cabeza.any() else None)
        # fuera la persona de referencia; la malla externa pasa al esqueleto
        bpy.data.objects.remove(ref)
        obj.parent = rig
        mod = obj.modifiers.new("esqueleto", "ARMATURE")
        mod.object = rig
        k = agent["height"] / Hm
        rig.scale = (k, k, k)
        self.scale = k
        self.mesh, self.rig = obj, rig
        self.joints = J
        self._kit(kit, rng)
        for o in (obj, rig):
            for c in o.users_collection:
                c.objects.unlink(o)
            coll.objects.link(o)
        nm = f"p{self.id}"
        obj.name, rig.name = f"{nm}_body", f"{nm}_rig"
        obj.pass_index = self.id + 1
        self._hebras(Path(glb), M, coll)
        V = _verts(obj)
        tor = self.regions == HU.SHIRT
        self.front = float(-V[tor, 1].min() * k) if tor.any() else 0.13

    def _hebras(self, glb: Path, M, coll):
        """Pelo por hebras (`bXX.pelo.npz` junto al GLB, en sus coordenadas): se lleva a las de la malla con la misma
        transformación que ella (orientación y escala) y va rígido con el hueso de la cabeza."""
        f = glb.with_suffix(".pelo.npz")
        if not f.exists():
            return
        d = np.load(f)
        P = d["P"].reshape(-1, 3)
        P = (np.c_[P, np.ones(len(P))] @ M).reshape(d["P"].shape)
        sc = float(np.linalg.norm(M[:3], axis=0).mean())
        o = hair_curves(f"p{self.id}_pelo", P, d["radio"] * sc, coll)
        o.data.materials.append(hair_material(float(d["melanina"]), float(d["rojez"]), f"pelo{self.id}"))
        rig = self.rig
        bpy.context.view_layer.update()
        o.parent = rig
        o.parent_type = "BONE"
        o.parent_bone = "head"
        bpy.context.view_layer.update()
        o.matrix_world = rig.matrix_world.copy()       # puntos en coordenadas del esqueleto, como la malla
        o.pass_index = self.id + 1
        self.extras.append(o)

    def _kit(self, kit, rng):
        """Equipación del equipo sobre la ropa blanca de la malla (ver `kit_material`); la cabeza y las manos
        conservan su material."""
        obj, rig = self.mesh, self.rig
        me = obj.data
        k = self.scale
        self.regions = HU.regions(obj, rig, sleeve=1.0, shorts=1.0, sock_top=0.0)
        G = HU._groups(obj)
        bones = [b for b in rig.data.bones.keys() if b in G]
        W = np.stack([G[b] for b in bones], 1)
        dom = np.array(bones)[W.argmax(1)]
        L = np.empty(len(me.loops), int)
        me.loops.foreach_get("vertex_index", L)
        P = len(me.polygons)
        ls = np.empty(P, int)
        me.polygons.foreach_get("loop_start", ls)
        fd = dom[L[ls]]
        # fuera de la equipación: lo que queda a más de 4 cm por encima de la base del cuello (cabeza, pelo largo:
        # sus reflejos grises pasarían por tela blanca) y las manos. El cuello de la camiseta, que por delante cae
        # en la zona de la cabeza, lo decide la máscara de color.
        nk = np.array(rig.data.bones["neck_01"].head_local) * k
        Fv = _verts(obj)[L[ls]] * k
        fz = Fv[:, 2]
        # los hombros (a los lados de la cabeza) pueden subir más: el trapecio de SMPL-X queda por encima
        hombro = (np.abs(Fv[:, 0] - nk[0]) > 0.09) & (fz < nk[2] + 0.07)
        zone = (((fz < nk[2] + 0.04) | hombro) & ~np.isin(fd, ["hand_l", "hand_r"]) & ~np.char.startswith(fd.astype(str), "index")
                & ~np.char.startswith(fd.astype(str), "middle") & ~np.char.startswith(fd.astype(str), "ring")
                & ~np.char.startswith(fd.astype(str), "pinky") & ~np.char.startswith(fd.astype(str), "thumb"))
        img = _base_image(me.materials[0]) if me.materials else None
        if img is None or not me.uv_layers:
            return
        col = face_colors(obj)                                  # sRGB
        lin = np.where(col <= 0.04045, col / 12.92, ((col + 0.055) / 1.055) ** 2.4)
        lum = lin @ np.array([0.2126, 0.7152, 0.0722])
        sat = (lin.max(1) - lin.min(1)) / np.maximum(lin.max(1), 1e-6)
        white = zone & (sat < 0.2) & (lin.max(1) > 0.1)
        ml = float(np.percentile(lum[white], 75)) if white.any() else 0.6
        B = rig.data.bones
        hem_z = (B["thigh_l"].head_local[2] + 0.07) * k
        knee_z = B["calf_l"].head_local[2] * k
        # la malla puede traer sus alturas (fracción de la altura en reposo; `scripts/bedlam_cuerpos.py`): así el
        # cambio de color cae justo en el bajo de la camiseta y en la vuelta de las medias que lleva su geometría
        if "rucksim_bajo" in obj:
            zr = _verts(obj)[:, 2] * k
            z0, z1 = float(zr.min()), float(zr.max())
            hem_z = z0 + float(obj["rucksim_bajo"]) * (z1 - z0)
            knee_z = z0 + float(obj["rucksim_rodilla"]) * (z1 - z0)
        mi = np.empty(len(me.polygons), int)
        me.polygons.foreach_get("material_index", mi)
        zone &= mi == 0                                         # la equipación, solo sobre el material del cuerpo
        kidx = len(me.materials)
        me.materials.append(kit_material(kit, img, me.uv_layers.active.name, ml, hem_z, knee_z, f"p{self.id}_kit"))
        me.polygons.foreach_set("material_index", np.where(zone, kidx, mi))
        Vr = _verts(obj) * k
        at = me.attributes.new("rest", "FLOAT_VECTOR", "POINT")
        at.data.foreach_set("vector", Vr.ravel())
        # tela segura por la geometría: tronco (menos el cuello), hombros, manga (el primer tercio del brazo) y muslo
        # por encima del bajo del pantalón
        neck = np.array(B["neck_01"].head_local) * k
        lab = self._lab
        tela = (lab == 0) & ((Vr[:, 2] < neck[2] - 0.06)
                             | ((np.abs(Vr[:, 0] - neck[0]) > 0.09) & (Vr[:, 2] < neck[2] + 0.03)))   # hombros, no pelo
        tela |= np.isin(lab, (3, 4)) & (Vr[:, 2] > hem_z + 0.01)
        for s, l in (("l", 1), ("r", 2)):
            a, c = np.array(B[f"upperarm_{s}"].head_local) * k, np.array(B[f"upperarm_{s}"].tail_local) * k
            t = (Vr - a) @ (c - a) / max(float((c - a) @ (c - a)), 1e-9)
            tela |= (lab == l) & (t < 0.33)
        at = me.attributes.new("tela", "FLOAT", "POINT")
        at.data.foreach_set("value", tela.astype(float))
        me.update()


# ----------------------------------------------------------------------------- prueba


def prueba(glb, out):
    """Malla externa con esqueleto: vistas en reposo, andando y corriendo (para revisar)."""
    from . import build as BD
    from . import mocap as MC
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    HS = HU.ensure_mpfb()
    rng = np.random.default_rng(0)
    kits = BD.random_kits(rng, estilo="real")
    HU.kit_materials_rest(kits)
    coll = bpy.data.collections.new("prueba")
    bpy.context.scene.collection.children.link(coll)
    ag = {"id": 0, "kind": Kind.PLAYER, "team": 0, "height": 1.85, "build": 0.6, "number": 7}
    if str(glb) == "mpfb":                    # la persona MPFB actual, para comparar
        from . import aspecto as A
        if A.disponible():
            for z in ("shirt_r", "shirt", "shorts", "socks"):
                A.fabric(kits[0].mats.get(z))
                A.dirty(kits[0].mats.get(z))
        skin = [HU.skin_material(f"skin_r{k}", c) for k, c in enumerate(HU.SKIN_TONES)]
        hair = [BD.new_material(f"hair_r{k}", c, 0.75) for k, c in enumerate(HU.HAIR)]
        body = HU.Body(HS, ag, rng, coll, kits[0], skin, hair, BD.new_material("eye", (0.5, 0.45, 0.4), 0.3),
                       detalle=True)
    else:
        body = ExtBody(HS, ag, rng, coll, kits[0], Path(glb), out / "tmp")
    HU.add_number(body, ag, kits[0], coll, size=0.24)
    rt = MC.Retarget(body.rig, keep=getattr(body, "keep_rest", ()))
    lib = rt.lib
    pbs = [body.rig.pose.bones[b] for b in BONES]
    for pb in pbs:
        pb.rotation_mode = "QUATERNION"
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.samples = 32
    sc.render.resolution_x, sc.render.resolution_y = 480, 720
    from . import entorno as E, hdri as HD
    hs = [h for h in HD.lista() if h["luz"] == "nublado"] or HD.lista()
    if hs and HD.ruta(hs[0]).exists():                  # luz exterior suave, como en el estilo veo2
        E.setup_world_hdri(sc, np.random.default_rng(3), hs[0], rot_deg=0)
    else:
        w = bpy.data.worlds.new("w")
        w.use_nodes = True
        w.node_tree.nodes["Background"].inputs[0].default_value = (0.55, 0.6, 0.65, 1)
        sc.world = w
    ground = bpy.data.objects.new("suelo", bpy.data.meshes.new("suelo"))
    ground.data.from_pydata([(-20, -20, 0), (20, -20, 0), (20, 20, 0), (-20, 20, 0)], [], [(0, 1, 2, 3)])
    ground.data.materials.append(BD.new_material("cesped", (0.05, 0.12, 0.05), 0.9))
    coll.objects.link(ground)
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    coll.objects.link(cam)
    sc.camera = cam
    cam.data.lens = 50
    clases = sorted(set(lib["cls"].tolist()))
    poses = [("quieto", None, 0)] + [(f"ciclo{c}", int(np.nonzero(lib["cls"] == c)[0][0]), 0.3)
                                     for c in (clases[0], clases[-1])]
    idle = rt.static(HU.POSES["idle"])
    for name, ci, ph in poses:
        if ci is None:
            for pb, q in zip(pbs, idle[0]):
                pb.rotation_quaternion = q
            pbs[0].location = idle[1]
        else:
            Q, T, _, _ = rt.cycle(ci)
            n = int(ph * len(Q)) % len(Q)
            for pb, q in zip(pbs, Q[n]):
                pb.rotation_quaternion = q
            pbs[0].location = T[n]
        for k, az in enumerate((0, 60, 180)):
            a = math.radians(az)
            cam.location = (4.2 * math.sin(a), -4.2 * math.cos(a), 1.0)
            cam.rotation_euler = (math.radians(88), 0, a)
            sc.render.filepath = str(out / f"{name}_{k}.png")
            bpy.ops.render.render(write_still=True)
    return body


if __name__ == "__main__":
    import sys
    if sys.argv[1] == "prueba":
        prueba(sys.argv[2], sys.argv[3])
