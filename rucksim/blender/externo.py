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
    """Importa un GLB y lo deja en un único objeto malla con las transformaciones aplicadas."""
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(path))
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


def mpfb_joints(rig, V_body):
    """Articulaciones de la persona MPFB de referencia (cabezas de hueso y algunos extremos)."""
    B = rig.data.bones
    J = {b.name: np.array(b.head_local) for b in B}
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
    # columna, cuello y cabeza: altura relativa entre caderas y hombros (por encima: hasta la coronilla)
    top = np.array([MS[0], 0.0, H])
    for b in CHAIN + ["clavicle_l", "clavicle_r"]:
        p = Jm[b]
        if p[2] <= MSm[2]:
            t = (p[2] - MHm[2]) / (MSm[2] - MHm[2])
            z = MH[2] + t * (MS[2] - MH[2])
            x0 = MH[0] + t * (MS[0] - MH[0])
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


def transfer_weights(dst, Vd, Gsrc, k=6):
    """Pesos de dst a partir de los vértices de referencia Vd (ya encima de dst), por los k vecinos más cercanos."""
    from scipy.spatial import cKDTree
    names = [b for b, w in Gsrc.items() if w.any()]
    W = np.stack([Gsrc[b] for b in names], 1)
    V = _verts(dst)
    d, i = cKDTree(Vd).query(V, k=k)
    w = 1.0 / np.maximum(d, 1e-4) ** 2
    Wd = (W[i] * w[..., None]).sum(1) / w.sum(1, keepdims=True)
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


def kit_tinted(kit_mat, img, mean_lum, name):
    """Material del equipo con la luminancia de la textura (pliegues, sombras horneadas)."""
    m = kit_mat.copy()
    m.name = name
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    src = b.inputs["Base Color"].links[0].from_socket if b.inputs["Base Color"].is_linked else None
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    bw = nt.nodes.new("ShaderNodeRGBToBW")
    nt.links.new(tex.outputs["Color"], bw.inputs[0])
    div = nt.nodes.new("ShaderNodeMath")
    div.operation = "DIVIDE"
    div.inputs[1].default_value = max(mean_lum, 0.05)
    nt.links.new(bw.outputs[0], div.inputs[0])
    mn = nt.nodes.new("ShaderNodeMath")
    mn.operation = "MINIMUM"
    mn.inputs[1].default_value = 1.15
    nt.links.new(div.outputs[0], mn.inputs[0])
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.blend_type = "MULTIPLY"
    mix.inputs["Factor"].default_value = 1.0
    if src is not None:
        nt.links.new(src, mix.inputs[6])
    else:
        mix.inputs[6].default_value = b.inputs["Base Color"].default_value
    nt.links.new(mn.outputs[0], mix.inputs[7])
    nt.links.new(mix.outputs[2], b.inputs["Base Color"])
    return m


# ----------------------------------------------------------------------------- cuerpo


class ExtBody:
    """Cuerpo a partir de una malla externa, con la interfaz de `humans.Body` (mesh, rig, scale, extras…)."""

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
        Gb = {b: G[b][keep] for b in rig.data.bones.keys() if b in G}
        Vm = Vm[keep]
        Jm = mpfb_joints(rig, Vm)
        Hm = float(Vm[:, 2].max())
        # malla externa, de pie y a la altura de la referencia (unidades del esqueleto)
        obj = import_glb(glb, coll)
        kp = orient(obj, tmp, cache=Path(glb).with_suffix(".orient.json"))
        V = _verts(obj)
        s = Hm / float(V[:, 2].max())
        _set_verts(obj, V * s)
        kp[:, :2] *= s
        V = _verts(obj)
        J = ext_joints(V, kp, Jm, Vm)
        T = fit_rig(rig, J)
        Vd = lbs(Vm, Gb, T)
        transfer_weights(obj, Vd, Gb)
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
        V = _verts(obj)
        tor = self.regions == HU.SHIRT
        self.front = float(-V[tor, 1].min() * k) if tor.any() else 0.13

    def _kit(self, kit, rng):
        """Camiseta, pantalón y medias del equipo donde la textura es clara y poco saturada (equipación blanca)."""
        obj, rig = self.mesh, self.rig
        me = obj.data
        reg = HU.regions(obj, rig, sleeve=1.0, shorts=1.0, sock_top=0.0)
        self.regions = reg
        G = HU._groups(obj)
        bones = [b for b in rig.data.bones.keys() if b in G]
        W = np.stack([G[b] for b in bones], 1)
        dom = np.array(bones)[W.argmax(1)]
        L = np.empty(len(me.loops), int)
        me.loops.foreach_get("vertex_index", L)
        P = len(me.polygons)
        ls = np.empty(P, int)
        me.polygons.foreach_get("loop_start", ls)
        lt = np.empty(P, int)
        me.polygons.foreach_get("loop_total", lt)
        fz = np.add.reduceat(np.eye(HU.NZ)[reg[L]], ls, axis=0).argmax(1)
        fd = dom[L[ls]]
        col = face_colors(obj)
        lum = col @ np.array([0.2126, 0.7152, 0.0722])
        sat = col.max(1) - col.min(1)
        clear = (lum > 0.35) & (sat < 0.12)
        zone = np.zeros(P, int)
        zone[np.isin(fz, [HU.SHIRT]) | np.isin(fd, ["upperarm_l", "upperarm_r", "lowerarm_l", "lowerarm_r"])] = 1
        zone[np.isin(fz, [HU.SHORTS]) | np.isin(fd, ["thigh_l", "thigh_r"])] = 2
        zone[np.isin(fd, ["calf_l", "calf_r"])] = 3
        zone[~clear] = 0
        img = _base_image(me.materials[0]) if me.materials else None
        if img is None:
            return
        mats = [me.materials[0]]
        for z, key in ((1, "shirt_r"), (2, "shorts"), (3, "socks")):
            km = kit.mats.get(key) or kit.mats["shirt"]
            ml = float(lum[zone == z].mean()) if (zone == z).any() else 0.8
            mats.append(kit_tinted(km, img, ml, f"p{self.id}_{key}"))
        for m in mats[1:]:
            me.materials.append(m)
        me.polygons.foreach_set("material_index", zone)
        # coordenadas de reposo en metros (dibujos de la camiseta)
        at = me.attributes.new("rest", "FLOAT_VECTOR", "POINT")
        at.data.foreach_set("vector", (_verts(obj) * self.scale).ravel())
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
    body = ExtBody(HS, ag, rng, coll, kits[0], Path(glb), out / "tmp")
    rt = MC.Retarget(body.rig)
    lib = rt.lib
    pbs = [body.rig.pose.bones[b] for b in BONES]
    for pb in pbs:
        pb.rotation_mode = "QUATERNION"
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.samples = 24
    sc.render.resolution_x, sc.render.resolution_y = 640, 800
    w = bpy.data.worlds.new("w")
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs[0].default_value = (0.55, 0.6, 0.65, 1)
    sc.world = w
    sun = bpy.data.objects.new("sol", bpy.data.lights.new("sol", "SUN"))
    sun.data.energy = 3
    sun.rotation_euler = (0.7, 0.2, 0.6)
    coll.objects.link(sun)
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    coll.objects.link(cam)
    sc.camera = cam
    cam.data.lens = 50
    clases = sorted(set(lib["cls"].tolist()))
    poses = [("reposo", None, 0)] + [(f"ciclo{c}", int(np.nonzero(lib["cls"] == c)[0][0]), f)
                                     for c in (clases[0], clases[-1]) for f in (0.0, 0.5)]
    for name, ci, ph in poses:
        if ci is None:
            for pb in pbs:
                pb.rotation_quaternion = (1, 0, 0, 0)
            pbs[0].location = (0, 0, 0)
        else:
            Q, T, _, _ = rt.cycle(ci)
            n = int(ph * len(Q)) % len(Q)
            for pb, q in zip(pbs, Q[n]):
                pb.rotation_quaternion = q
            pbs[0].location = T[n]
        for k, az in enumerate((0, 60, 180)):
            a = math.radians(az)
            cam.location = (5 * math.sin(a), -5 * math.cos(a), 1.0)
            cam.rotation_euler = (math.radians(88), 0, a)
            sc.render.filepath = str(out / f"{name}_{k}.png")
            bpy.ops.render.render(write_still=True)
    return body


if __name__ == "__main__":
    import sys
    if sys.argv[1] == "prueba":
        prueba(sys.argv[2], sys.argv[3])
