"""Personas realistas: cuerpos MPFB2 (MakeHuman) con esqueleto y movimiento capturado (CMU).

Sustituyen a los maniquíes de `build.Character` con la misma interfaz (`set_pose`, `meshes`, `s`,
`id`). Además:

- **Cuerpo:** MPFB2 crea la malla a partir de medidas (sexo, edad, músculo, peso, proporciones), con la
  altura y la complexión del agente. Los delanteros salen más pesados que los tres cuartos. Las mallas
  que genera son CC0; el código de MPFB es GPL y se usa como herramienta, sin copiarlo aquí.
- **Equipación:** se pinta por zonas sobre el propio cuerpo, con la zona sacada del hueso que más
  pesa en cada vértice. Las zonas son camiseta (manga corta), pantalón, medias, botas, piel y pelo
  corto. La ropa se separa unos milímetros de la piel para que tenga volumen. El dorsal es un texto
  pegado a la espalda (*shrinkwrap*) que sigue al hueso `spine_03`.
- **Movimiento:** ciclos de andar, trotar y correr de CMU (`mocap.py`), reproducidos en el sitio, con
  la velocidad y la orientación de la simulación. Las posturas de contacto (ruck, melé, agachado, en
  el suelo, levantado en touche) son poses procedurales sobre el mismo esqueleto.

Requisitos (los instala `scripts/assets_realismo.sh`): la extensión MPFB2 en el bpy del entorno y los
ciclos de CMU procesados.
"""
from __future__ import annotations

import math
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

from ..tactical.enums import Kind, Pose
from .build import HAIR, SKIN_TONES, Kit, new_material

ROOT = Path(__file__).resolve().parents[2]
MPFB_ZIP = ROOT / "outputs/assets/descargas/mpfb-2.0.18.zip"
MPFB_MODULE = "bl_ext.user_default.mpfb"

# zonas de la equipación (índice de material)
SKIN, SHIRT, SHORTS, SOCKS, BOOTS, HAIR_Z, EYES, TAPE = range(8)
NZ = 8
# separación de cada zona respecto a la piel (m)
OFFSET = {SKIN: 0.0, SHIRT: 0.006, SHORTS: 0.014, SOCKS: 0.003, BOOTS: 0.008, HAIR_Z: 0.007, EYES: 0.0, TAPE: 0.006}


def ensure_mpfb():
    """Activa MPFB2 en este bpy; si no está instalado, lo instala desde el zip descargado."""
    import addon_utils
    try:
        mod = addon_utils.enable(MPFB_MODULE, default_set=True)
    except Exception:
        mod = None
    if mod is None:
        if not MPFB_ZIP.exists():
            raise FileNotFoundError(f"falta {MPFB_ZIP}: ejecuta scripts/assets_realismo.sh")
        bpy.ops.extensions.package_install_files(filepath=str(MPFB_ZIP), repo="user_default",
                                                 enable_on_install=True)
        mod = addon_utils.enable(MPFB_MODULE, default_set=True)
    from bl_ext.user_default.mpfb.services.humanservice import HumanService
    return HumanService


# ----------------------------------------------------------------------------- cuerpo


def macro_for(agent: dict, rng, variedad=False) -> dict:
    """Medidas MPFB de un jugador: complexión 0 (tres cuartos ligero) a 1 (pilier). variedad: rangos más amplios
    (pilieres con tripa, alas delgadas)."""
    b = float(agent.get("build", 0.5))
    if variedad and agent["kind"] == Kind.PLAYER:
        tone = int(rng.integers(0, len(SKIN_TONES)))
        african = [0.0, 0.05, 0.3, 0.75, 0.95][tone]
        asian = float(rng.uniform(0, 0.25)) * (1 - african)
        return {"gender": 1.0, "age": float(rng.uniform(0.42, 0.68)),
                "muscle": float(np.clip(0.55 + 0.4 * b + rng.normal(0, 0.08), 0.45, 1.0)),
                "weight": float(np.clip(0.4 + 0.6 * b + rng.normal(0, 0.08), 0.35, 1.0)),
                "proportions": float(rng.uniform(0.6, 0.95)), "height": 0.5, "cupsize": 0.5, "firmness": 0.5,
                "race": {"african": african, "asian": asian, "caucasian": max(0.0, 1 - african - asian)},
                "_tone": tone}
    ref = agent["kind"] != Kind.PLAYER
    tone = int(rng.integers(0, len(SKIN_TONES)))
    african = [0.0, 0.05, 0.3, 0.75, 0.95][tone]
    asian = float(rng.uniform(0, 0.25)) * (1 - african)
    return {"gender": 1.0, "age": float(rng.uniform(0.45, 0.6) if not ref else rng.uniform(0.55, 0.75)),
            "muscle": float(np.clip(0.55 + 0.35 * b + rng.normal(0, 0.05), 0.3, 1.0)) if not ref else 0.5,
            "weight": float(np.clip(0.45 + 0.45 * b + rng.normal(0, 0.05), 0.3, 1.0)) if not ref else 0.5,
            "proportions": float(rng.uniform(0.55, 0.9)), "height": 0.5, "cupsize": 0.5, "firmness": 0.5,
            "race": {"african": african, "asian": asian, "caucasian": max(0.0, 1 - african - asian)},
            "_tone": tone}


def _apply_shape_keys(obj):
    if obj.data.shape_keys is None:
        return
    with bpy.context.temp_override(object=obj, active_object=obj, selected_objects=[obj]):
        bpy.ops.object.shape_key_remove(all=True, apply_mix=True)


def _keep_vertices(obj, keep: np.ndarray):
    """Borra los vértices que no están en `keep` (ayudas de MakeHuman: dientes, pestañas, faldas…)."""
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not keep[v.index]], context="VERTS")
    bm.to_mesh(obj.data)
    bm.free()


def _groups(obj):
    """Peso de cada grupo de vértices: dict nombre → array (n_vértices,)."""
    n = len(obj.data.vertices)
    out = {g.name: np.zeros(n, np.float32) for g in obj.vertex_groups}
    names = {g.index: g.name for g in obj.vertex_groups}
    for v in obj.data.vertices:
        for g in v.groups:
            out[names[g.group]][v.index] = g.weight
    return out


def _seg_t(P, a, b):
    """Posición relativa (0 en a, 1 en b) de los puntos P a lo largo del segmento a-b."""
    d = np.asarray(b) - np.asarray(a)
    return (P - a) @ d / max(d @ d, 1e-9)


def regions(obj, rig, sleeve=0.5, shorts=0.45, sock_top=0.2, long_sleeve=False, tape=False) -> np.ndarray:
    """Zona de cada vértice del cuerpo en reposo (ver constantes SKIN…EYES)."""
    V = np.array([v.co[:] for v in obj.data.vertices])
    G = _groups(obj)
    bones = [b for b in rig.data.bones.keys() if b in G]
    W = np.stack([G[b] for b in bones], 1)
    dom = np.array(bones)[W.argmax(1)]
    dom[W.max(1) <= 0] = ""
    H = {b.name: (np.array(b.head_local), np.array(b.tail_local)) for b in rig.data.bones}
    R = np.full(len(V), SKIN)
    z = V[:, 2]
    hem = H["thigh_l"][0][2] + 0.07                              # bajo de la camiseta
    torso = np.isin(dom, ["pelvis", "spine_01", "spine_02", "spine_03", "clavicle_l", "clavicle_r"])
    R[torso & (z >= hem)] = SHIRT
    R[torso & (z < hem)] = SHORTS
    neck_base = H["neck_01"][0][2] + 0.01
    R[(dom == "spine_03") & (z > neck_base)] = SKIN
    for s in "lr":
        ua = dom == f"upperarm_{s}"
        R[ua & (_seg_t(V, *H[f"upperarm_{s}"]) < sleeve)] = SHIRT
        th = dom == f"thigh_{s}"
        R[th & (_seg_t(V, *H[f"thigh_{s}"]) < shorts)] = SHORTS
        if long_sleeve:
            la = dom == f"lowerarm_{s}"
            R[la & (_seg_t(V, *H[f"lowerarm_{s}"]) < 0.85)] = SHIRT
        if tape:
            tt = _seg_t(V, *H[f"thigh_{s}"])
            R[th & (tt > 0.72) & (tt < 0.84)] = TAPE
        ca = dom == f"calf_{s}"
        R[ca & (_seg_t(V, *H[f"calf_{s}"]) > sock_top)] = SOCKS
        ankle = H[f"foot_{s}"][0][2] + 0.035
        R[np.isin(dom, [f"calf_{s}", f"foot_{s}", f"ball_{s}"]) & (z < ankle)] = BOOTS
        R[np.isin(dom, [f"foot_{s}", f"ball_{s}"])] = BOOTS
    # pelo corto: casquete del cráneo (más alto por delante, más bajo en la nuca)
    hd = dom == "head"
    h0, h1 = H["head"]
    if hd.any():
        top = z[hd].max()
        yc = np.median(V[hd, 1])
        front = np.clip((yc - V[:, 1]) / 0.1, -1, 1)              # la cara mira a −y
        rel = (z - h0[2]) / max(top - h0[2], 1e-6)
        side = np.abs(V[:, 0]) / 0.08
        R[hd & (rel > 0.62 + 0.18 * np.clip(front, 0, 1) - 0.12 * np.clip(-front, 0, 1)
                + 0.08 * np.clip(side - 0.8, 0, 1))] = HAIR_Z
    if "helper-l-eye" in G:
        R[(G["helper-l-eye"] > 0.5) | (G["helper-r-eye"] > 0.5)] = EYES
    return R


def skin_material(name, color):
    m = new_material(name, color, 0.5)
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Subsurface Weight"].default_value = 0.15
    b.inputs["Subsurface Radius"].default_value = (0.9, 0.35, 0.2)
    b.inputs["Subsurface Scale"].default_value = 0.01
    return m


def shirt_material_rest(name, kit: Kit):
    """Camiseta con el dibujo en las coordenadas de reposo (atributo `rest`), que siguen al cuerpo."""
    m = new_material(name, kit.shirt, roughness=0.7)
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Sheen Weight"].default_value = 0.3
    if kit.pattern == "liso":
        return m
    nt = m.node_tree
    at = nt.nodes.new("ShaderNodeAttribute")
    at.attribute_name = "rest"
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(at.outputs["Vector"], sep.inputs[0])
    f = nt.nodes.new("ShaderNodeMath")
    if kit.pattern in ("aros", "rayas"):
        mul = nt.nodes.new("ShaderNodeMath")
        mul.operation = "MULTIPLY"
        mul.inputs[1].default_value = 2 * math.pi / (0.16 if kit.pattern == "aros" else 0.12)
        nt.links.new(sep.outputs["Z" if kit.pattern == "aros" else "X"], mul.inputs[0])
        f.operation = "SINE"
        nt.links.new(mul.outputs[0], f.inputs[0])
    else:                                     # mitades
        f.operation = "SIGN"
        nt.links.new(sep.outputs["X"], f.inputs[0])
    gt = nt.nodes.new("ShaderNodeMath")
    gt.operation = "GREATER_THAN"
    gt.inputs[1].default_value = 0.0
    nt.links.new(f.outputs[0], gt.inputs[0])
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    nt.links.new(gt.outputs[0], mix.inputs["Factor"])
    mix.inputs[6].default_value = (*kit.shirt, 1)
    mix.inputs[7].default_value = (*kit.shirt2, 1)
    nt.links.new(mix.outputs[2], b.inputs["Base Color"])
    return m


def kit_materials_rest(kits):
    """Materiales de las equipaciones para los cuerpos realistas (se guardan en kit.mats['shirt_r'])."""
    for k, kit in enumerate(kits):
        kit.mats["shirt_r"] = shirt_material_rest(f"shirt_r{k}", kit)


class Body:
    """Malla MPFB con esqueleto `game_engine`, escalada a la altura del agente."""

    def __init__(self, HS, agent: dict, rng, coll, kit: Kit, skin_mats, hair_mats, eye_mat, detalle=False):
        """detalle: pelo de MakeHuman y piel con textura (`aspecto.py`)."""
        self.id = agent["id"]
        md = macro_for(agent, rng, variedad=detalle)
        tone = md.pop("_tone")
        mesh = HS.create_human(macro_detail_dict=md)
        rig = HS.add_builtin_rig(mesh, "game_engine")
        self.extras = []
        self.shirt_obj = None
        hair_obj = hair_color = None
        style = {}
        if detalle:
            from . import aspecto as A
            style = A.player_style(agent, rng) if agent["kind"] == Kind.PLAYER else {}
            if agent["kind"] == Kind.PLAYER:
                style["silueta"] = A.rugby_targets(mesh, agent, rng)   # antes del pelo (se ajusta a la forma)
            if not style.get("casco"):
                hair_obj, hair_color = A.add_hair(HS, mesh, rng)  # antes de tocar la malla (se ajusta a ella)
            if hair_obj is not None:
                self.extras.append(hair_obj)
        self.style = style
        _apply_shape_keys(mesh)
        G = _groups(mesh)
        keep = (G["body"] > 0.5) | (G.get("helper-l-eye", 0) > 0.5) | (G.get("helper-r-eye", 0) > 0.5)
        _keep_vertices(mesh, keep)
        for mod in list(mesh.modifiers):
            if mod.type == "MASK":
                mesh.modifiers.remove(mod)
        # escala a la altura pedida (la malla en reposo mide de los pies a la coronilla)
        me = mesh.data
        n = len(me.vertices)
        V = np.empty(n * 3)
        me.vertices.foreach_get("co", V)
        V = V.reshape(n, 3)
        k = agent["height"] / (V[:, 2].max() - V[:, 2].min())
        rig.scale = (k, k, k)
        self.scale = k
        self.mesh, self.rig = mesh, rig
        reg = regions(mesh, rig, sock_top=0.6 if style.get("medias_bajadas") else 0.2, shorts=0.35 if detalle else 0.45,
                      long_sleeve=style.get("manga_larga", False), tape=style.get("cinta", False))
        for g in [g for g in mesh.vertex_groups if g.name not in rig.data.bones]:
            mesh.vertex_groups.remove(g)
        # zona de cada cara: la más frecuente entre sus vértices
        L = np.empty(len(me.loops), int)
        me.loops.foreach_get("vertex_index", L)
        P = len(me.polygons)
        ls = np.empty(P, int)
        me.polygons.foreach_get("loop_start", ls)
        lt = np.empty(P, int)
        me.polygons.foreach_get("loop_total", lt)
        fz = np.add.reduceat(np.eye(NZ)[reg[L]], ls, axis=0).argmax(1)
        me.polygons.foreach_set("material_index", fz)
        me.polygons.foreach_set("use_smooth", np.ones(P, bool))
        # ropa con volumen: cada vértice se separa de la piel lo que pida la más gruesa de sus caras
        N = np.empty(n * 3)
        me.vertices.foreach_get("normal", N)
        N = N.reshape(n, 3)
        off_f = np.array([OFFSET[z] for z in range(NZ)])[fz]
        off = np.zeros(n)
        np.maximum.at(off, L, np.repeat(off_f, lt))
        me.vertices.foreach_set("co", (V + N * (off / k)[:, None]).ravel())
        # atributo de reposo en metros (para los dibujos de la camiseta)
        at = me.attributes.new("rest", "FLOAT_VECTOR", "POINT")
        at.data.foreach_set("vector", (V * k).ravel())
        boots = new_material(f"boots{self.id}", tuple(rng.choice([(0.02, 0.02, 0.02), (0.9, 0.9, 0.9),
                                                                   tuple(rng.uniform(0, 1, 3))])), 0.35)
        skin = skin_mats[tone]
        if detalle:
            skin = A.skin_textured(tone, rng)
            hair = new_material(f"scalp{self.id}", tuple(hair_color), 0.6) if hair_obj is not None else skin
        else:
            hair = hair_mats[int(rng.integers(0, len(hair_mats)))]
            if rng.random() < 0.12:
                hair = skin                                             # rapado
        mats = [skin, kit.mats.get("shirt_r", kit.mats["shirt"]), kit.mats["shorts"],
                kit.mats["socks"], boots, hair, eye_mat]
        if detalle:
            mats.append(new_material(f"tape{self.id}", (0.9, 0.9, 0.88) if rng.random() < 0.7 else (0.03,) * 3, 0.5))
        for m in mats:
            me.materials.append(m)
        me.update()
        if detalle and agent["kind"] == Kind.PLAYER:
            # camiseta y pantalón como prendas sueltas; casco de melé
            gs = A.build_garments(self, coll, rig, reg, fz, style, rng, SHIRT, SHORTS)
            self.shirt_obj = next((g for g in gs if g.name.endswith("_camiseta")), None)
            self.extras += gs
            if style.get("casco"):
                cap = A.scrum_cap(self, coll, rig, new_material(
                    f"casco{self.id}", tuple(rng.choice([(0.02, 0.02, 0.02), (0.6, 0.6, 0.6), (0.05, 0.05, 0.3)])),
                    0.4))
                if cap is not None:
                    self.extras.append(cap)
        for o in (mesh, rig, *self.extras):
            for c in o.users_collection:
                c.objects.unlink(o)
            coll.objects.link(o)
        nm = f"p{self.id}"
        mesh.name, rig.name = f"{nm}_body", f"{nm}_rig"
        mesh.pass_index = self.id + 1
        for o in self.extras:
            o.pass_index = self.id + 1
        self.regions = reg
        # media profundidad del tronco (para tumbarlo boca abajo sin hundirlo en el suelo)
        tor = np.isin(reg, [SHIRT])
        self.front = float(-V[tor, 1].min() * k) if tor.any() else 0.13


# ----------------------------------------------------------------------------- dorsal


def add_number(body: Body, agent: dict, kit: Kit, coll, size=0.2):
    """Dorsal en la espalda: texto hijo del hueso spine_03, pegado a la camiseta."""
    nm = f"p{agent['id']}"
    rig = body.rig
    cu = bpy.data.curves.new(f"{nm}_num", type="FONT")
    cu.body = str(agent["number"])
    cu.size = size / body.scale
    cu.align_x = "CENTER"
    cu.align_y = "CENTER"
    cu.extrude = 0.002 / body.scale
    o = bpy.data.objects.new(f"{nm}_num", cu)
    coll.objects.link(o)
    o.data.materials.append(kit.mats["number"])
    # posición: detrás del tronco, a media espalda (en reposo; coordenadas del esqueleto sin escalar)
    V = np.array([v.co[:] for v in body.mesh.data.vertices])
    b3 = rig.data.bones["spine_03"]
    h, t = np.array(b3.head_local), np.array(b3.tail_local)
    zc = h[2] + 0.35 * (t[2] - h[2])
    band = (np.abs(V[:, 2] - zc) < 0.03) & (np.abs(V[:, 0]) < 0.05)
    yb = V[band, 1].max() if band.any() else h[1] + 0.12
    o.parent = rig
    o.parent_type = "BONE"
    o.parent_bone = "spine_03"
    # matriz de reposo del hueso: el texto se coloca en coordenadas del esqueleto y se pasa a las del hueso
    M_bone = rig.data.bones["spine_03"].matrix_local.copy()
    M_bone.translation = Vector(t)                       # el hijo de hueso cuelga de la cola
    # el texto (plano XY, normal +Z) mira hacia atrás (+y) y se lee de izquierda a derecha desde detrás
    M_txt = Matrix.Translation(Vector((0.0, yb + 0.02, zc))) @ Matrix.Rotation(-math.pi / 2, 4, "X") \
        @ Matrix.Rotation(math.pi, 4, "Z")
    o.matrix_parent_inverse = Matrix.Identity(4)
    o.matrix_basis = M_bone.inverted() @ M_txt
    sw = o.modifiers.new("pegado", "SHRINKWRAP")
    sw.target = getattr(body, "shirt_obj", None) or body.mesh
    sw.wrap_method = "NEAREST_SURFACEPOINT"
    sw.wrap_mode = "OUTSIDE_SURFACE"
    sw.offset = 0.003 / body.scale
    o.pass_index = agent["id"] + 1
    return o


# ----------------------------------------------------------------------------- posturas y movimiento

# Rotaciones locales (grados) en los ejes del mundo con el cuerpo en postura T (mira a −y, izquierda = +x):
#   x: + inclina hacia delante un hueso que sube (tronco); en el muslo, − lo lleva adelante (flexión de
#      cadera); en la pierna, + dobla la rodilla; en el pie, + baja la punta.
#   y: + baja el brazo izquierdo (− el derecho); en el muslo izquierdo, − lo abre (+ el derecho).
#   z: giro horizontal; en el antebrazo izquierdo, − dobla el codo (+ el derecho).
def _legs(thigh_g, shin_g, spread=8.0, pelvis=0.0, asym=(0.0, 0.0)):
    out = {}
    for s, sg, da in (("l", -1, asym[0]), ("r", 1, asym[1])):
        tg = thigh_g + da
        out[f"thigh_{s}"] = (tg - pelvis, sg * spread, 0)
        out[f"calf_{s}"] = (shin_g - tg, 0, 0)
        out[f"foot_{s}"] = (-shin_g, 0, 0)
    return out


def _arms(lower, fwd=0.0, elbow=0.0, swing=0.0):
    return {"upperarm_l": (-fwd, lower, -swing), "upperarm_r": (-fwd, -lower, swing),
            "lowerarm_l": (0, 0, -elbow), "lowerarm_r": (0, 0, elbow)}


def _spine(pelvis, s1, s2, s3, neck, head):
    return {"pelvis": (pelvis, 0, 0), "spine_01": (s1, 0, 0), "spine_02": (s2, 0, 0), "spine_03": (s3, 0, 0),
            "neck_01": (neck, 0, 0), "head": (head, 0, 0)}


POSES = {
    "idle": {**_arms(72, 5, 12), **_legs(0, 0, 4)},
    Pose.BENT: {**_spine(35, 8, 6, 6, -22, -15), **_legs(-45, 25, 9, 35, (5, -8)), **_arms(60, 50, 50)},
    Pose.SCRUM: {**_spine(50, 12, 10, 8, -35, -25), **_legs(-40, 35, 12, 50, (5, -5)), **_arms(15, 0, 30, 10)},
    Pose.CROUCH: {**_spine(25, 5, 5, 5, -20, -10), **_legs(-100, 35, 12, 25, (5, -5)), **_arms(70, 30, 40)},
    Pose.GROUND: {**_spine(0, 0, 0, 0, -10, 0), "head": (-10, 0, 45), **_legs(-12, 10, 6, 0, (-8, 8)),
                  "upperarm_l": (0, -35, 0), "upperarm_r": (0, -70, 0), "lowerarm_l": (0, 0, -40),
                  "lowerarm_r": (0, 0, 30)},
    Pose.LIFTED: {**_arms(-70, 10, 15), **_legs(0, 10, 3), "foot_l": (25, 0, 0), "foot_r": (25, 0, 0)},
}


def _ruck_spec(rol, a):
    """Postura en un ruck según el papel (`render_seq.roles_ruck`); a ∈ [−1, 1] es la fase del pataleo (empujan
    con pasos cortos, alternando las piernas)."""
    if rol == "frente":
        # empuja contra el rival: tronco casi horizontal, cabeza levantada, pies atrás, brazos agarrando
        return {**_spine(55, 15, 12, 8, -45, -25), **_legs(-40, 62, 10, 55, (14 * a, -14 * a)),
                **_arms(35, 70, 80)}
    if rol == "jackal":
        # sobre el balón: piernas abiertas, caderas por encima de las rodillas, manos al suelo
        return {**_spine(85, 15, 10, 5, -50, -25), **_legs(-30, 25, 22, 85, (3 * a, -3 * a)), **_arms(80, 110, 10)}
    # atado detrás de un compañero: más erguido, un brazo sobre su espalda y el otro a la cintura
    return {**_spine(40, 10, 8, 5, -30, -18), **_legs(-38, 50, 10, 40, (10 * a, -10 * a)),
            "upperarm_l": (-65, 45, 0), "upperarm_r": (-45, -60, 0), "lowerarm_l": (0, 0, -30),
            "lowerarm_r": (0, 0, 60)}


#: entrada del placaje (los ángulos nominales del tronco se ven a ~0,7×): pecho adelante y cabeza levantada, pierna de
#: delante doblada y la de atrás estirada, brazos al frente y abiertos con los codos doblados para agarrar
ENTRADA = {**_spine(45, 12, 10, 5, -40, -22), **_legs(-45, 40, 12, 45, (20, -25)), **_arms(30, 75, 45)}


def _descanso_spec(tipo, a):
    """De pie descansando; a ∈ [−1, 1] es la fase de la respiración (después de correr se nota)."""
    r = 2.0 * a
    if tipo == "rodillas":
        # recuperando el aliento: inclinado, rodillas algo dobladas, manos en las rodillas
        return {**_spine(45 + r, 12, 10, 5 + r, -30, -20), **_legs(-25, 20, 9, 45 + r), **_arms(75, 60, 5)}
    # manos en la cadera: codos hacia fuera y algo atrás
    return {**_spine(2, 2 + r, 2, 2 + r, -4, -2), **_legs(0, 0, 7),
            "upperarm_l": (10, 45 - r, 0), "upperarm_r": (10, -45 + r, 0),
            "lowerarm_l": (0, 95, 0), "lowerarm_r": (0, -95, 0)}


def _jitter(spec, rng, deg=4.0):
    """Variación por jugador: ruido aditivo pequeño (multiplicativo descuadraría las sumas de la cadena)."""
    return {b: tuple(float(v) + (rng.normal(0, deg) if v else 0.0) for v in a) for b, a in spec.items()}


def _smooth(w):
    w = min(max(w, 0.0), 1.0)
    return w * w * (3 - 2 * w)


# articulaciones exportadas como etiqueta (nombre, hueso del esqueleto game_engine, extremo)
KEYPOINTS = [("cabeza", "head", "tail"), ("cuello", "neck_01", "head"),
             ("hombro_i", "upperarm_l", "head"), ("hombro_d", "upperarm_r", "head"),
             ("codo_i", "lowerarm_l", "head"), ("codo_d", "lowerarm_r", "head"),
             ("muneca_i", "hand_l", "head"), ("muneca_d", "hand_r", "head"),
             ("cadera_i", "thigh_l", "head"), ("cadera_d", "thigh_r", "head"),
             ("rodilla_i", "calf_l", "head"), ("rodilla_d", "calf_r", "head"),
             ("tobillo_i", "foot_l", "head"), ("tobillo_d", "foot_r", "head")]


class RealCharacter:
    """Jugador realista con la interfaz de `build.Character`: `set_pose(pose, speed, dt, pos3, heading)`."""

    BLEND_S = 0.3

    def __init__(self, HS, coll, agent: dict, kit: Kit, rng, skin_mats, hair_mats, eye_mat, lib=None, detalle=False,
                 glb=None):
        """glb: malla externa (IA, escaneo) en vez de una persona MPFB (`externo.ExtBody`)."""
        from . import mocap as MC
        self.id = agent["id"]
        self.agent = agent
        self.s = agent["height"] / 1.85
        if glb is not None:
            from .externo import ExtBody
            self.body = ExtBody(HS, agent, rng, coll, kit, Path(glb), ROOT / "outputs/tmp_externo")
        else:
            self.body = Body(HS, agent, rng, coll, kit, skin_mats, hair_mats, eye_mat, detalle=detalle)
        self.rig = self.body.rig
        self.meshes = [self.body.mesh, *self.body.extras]
        self.num = None
        if agent["kind"] == Kind.PLAYER:
            self.num = add_number(self.body, agent, kit, coll, size=0.24 * self.s)
            self.meshes.append(self.num)
        rt = MC.Retarget(self.rig, lib, keep=getattr(self.body, "keep_rest", ()))
        lib = rt.lib
        # un ciclo por clase (estilos distintos entre jugadores), ordenados por velocidad
        self.cycles = []
        for c in sorted(set(lib["cls"].tolist()) & {"andar", "trotar", "correr"}):
            idx = np.nonzero(lib["cls"] == c)[0]
            self.cycles.append(rt.cycle(int(rng.choice(idx))))
        self.cycles.sort(key=lambda c: c[2])
        self.static = {k: rt.static(_jitter(spec, rng), ground=(k != Pose.GROUND)) for k, spec in POSES.items()}
        self.phase = float(rng.uniform(0, 1))
        # de lado, de espaldas y de pie (si están en el catálogo): con su propio sorteo, para no cambiar el resto
        rf = np.random.default_rng([int(self.id) % 2 ** 31, int(self.phase * 2 ** 31)])     # ids < 0: público
        self.fams = {"fwd": self.cycles}
        for fam in ("atras", "lado_i"):
            idx = np.nonzero(lib["cls"] == fam)[0]
            if len(idx) == 0:
                continue
            idx = idx[np.argsort(lib["speed"][idx])]
            mitad = max(1, len(idx) // 2)
            elegidos = sorted({int(rf.choice(idx[:mitad])), int(rf.choice(idx[mitad:] if len(idx) > 1 else idx))})
            self.fams[fam] = sorted((rt.cycle(c) for c in elegidos), key=lambda c: c[2])
            if fam == "lado_i":       # el mismo estilo reflejado
                nombres = [str(n) for n in lib["names"]]
                gem = [nombres.index(nombres[c] + "~") for c in elegidos]
                self.fams["lado_d"] = sorted((rt.cycle(c) for c in gem), key=lambda c: c[2])
        self._fam = "fwd"
        self.quieto = None
        if "quieto_D" in lib:
            self.quieto = rt.quieto(int(rf.integers(len(lib["quieto_D"]))))
            self.q_t = float(rf.uniform(0, 4.0))
        # caer y levantarse (si el catálogo trae clips de levantarse): se retargetean al usarlos por primera vez
        self.rt, self.rf = rt, rf
        self._lev = {}
        self._suelo = None
        self.pista = None             # cómo caer en este placaje (render_seq.pistas_caida)
        self.ruck = None              # papel en el ruck (render_seq.roles_ruck); sin papel (maul), "atado"
        self._rk = {}
        self.rr = np.random.default_rng([int(self.id) % 2 ** 31, int(self.phase * 2 ** 31), 17])
        self.f_rk = float(self.rr.uniform(0.9, 1.5))     # pasos por segundo al empujar
        self.ph_rk = float(self.rr.uniform(0, 1))
        self.j_rk = {b: tuple(float(self.rr.normal(0, 4.0)) for _ in range(3)) for b in MC.BONES}
        self.y_rk = float(self.rr.choice([-1, 1]) * self.rr.uniform(0.15, 0.35))   # la cabeza a un lado del rival
        self.v_lev = float(rf.uniform(2.0, 2.6))        # los clips de CMU son pausados; en un partido, más rápido
        self.v_lev_l = float(self.rr.uniform(1.0, 1.25))  # los de LaFAN1 ya van a ritmo de partido
        # de pie: bucle de CMU o descansando (manos en la cadera o en las rodillas), elegido cada vez que se para
        self.parado = False           # juego parado (render_seq: melé, touche, penalti, ensayo)
        self.placa = None             # placador antes del contacto: 0 → 1 (render_seq.ENTRADA_S)
        self._entrada = None
        self._desc = {}
        self._quieto_var = None
        self.f_resp = float(self.rr.uniform(0.35, 0.6))  # respiraciones por segundo
        self.ph_resp = float(self.rr.uniform(0, 1))
        self._caidas = {}
        self._cara = None                                 # hacia dónde miraba el cuerpo en el último frame
        self._pos_sim = np.zeros(3)
        self.pbs = [self.rig.pose.bones[b] for b in MC.BONES]
        for pb in self.pbs:
            pb.rotation_mode = "QUATERNION"
        self.rig.rotation_mode = "QUATERNION"
        self.front = self.body.front
        self._kind = None
        self._last = None
        self._from = None
        self._t = 1e9

    # ------------------------------------------------------------------ ciclos
    def _cycle_at(self, c, ph):
        Q, T, _, _ = c
        n = len(Q)
        x = ph * n
        i = int(np.floor(x)) % n
        w = x - np.floor(x)
        j = (i + 1) % n
        from .mocap import nlerp
        return nlerp(Q[i], Q[j], w), (1 - w) * T[i] + w * T[j]

    # ------------------------------------------------------------------ al suelo y arriba
    def _levanta(self, tipo):
        """Clip de levantarse de este tipo (abajo, lado, arriba) en este cuerpo, con la dirección de la cabeza al
        empezar (ángulo en el marco del esqueleto) y la posición de la pelvis tumbada."""
        if tipo not in self._lev:
            idx = np.nonzero(self.rt.lib["levanta_tipo"] == tipo)[0]
            Q, T, dur = self.rt.levanta(int(self.rf.choice(idx)))
            sk = self.rt.sk
            from .mocap import BONES, mat_from_quat
            bas = {b: mat_from_quat(Q[0][i]) for i, b in enumerate(BONES)}
            pose = sk.fk(bas, T[0])
            pel, cab = pose["pelvis"][:3, 3], pose["head"][:3, 3]
            self._lev[tipo] = (Q, T, dur, float(np.arctan2(cab[1] - pel[1], cab[0] - pel[0])), pel[:2].copy())
        return self._lev[tipo]

    def _a_suelo(self, speed, heading, vel_dir, pos3):
        """Empieza a caer: elige cómo queda tumbado y dónde."""
        d = vel_dir if (vel_dir is not None and speed > 0.8) else heading
        if self.pista is not None:
            tipo = self.pista["tipo"]
            cab = self.pista["cabeza"] + float(self.rf.normal(0, 0.2))
        else:
            tipo = str(self.rf.choice(["abajo", "lado", "arriba"], p=[0.45, 0.35, 0.2]))
            cab = d + (math.pi if tipo == "arriba" else 0.0) + float(self.rf.normal(0, 0.35))
        if "caida_D" in self.rt.lib:
            self._a_suelo_lafan(tipo, cab, d, speed, heading, pos3)
            return
        Q, T, dur, a0, pel0 = self._levanta(tipo)
        yaw = cab - a0
        sc = float(self.rig.matrix_world.to_scale()[0])
        c, s_ = math.cos(yaw), math.sin(yaw)
        p = np.array([float(pos3[0]), float(pos3[1])]) + min(speed, 6.0) * 0.12 * np.array([math.cos(d), math.sin(d)])
        L = p - sc * np.array([c * pel0[0] - s_ * pel0[1], s_ * pel0[0] + c * pel0[1]])
        prev = self._last
        self._suelo = {"Q": Q, "T": T, "dur": dur, "yaw": Quaternion((0, 0, 1), yaw),
                       "loc": Vector((float(L[0]), float(L[1]), float(pos3[2]))), "t": 0.0,
                       "Tf": float(self.rf.uniform(0.4, 0.6)), "prev": prev, "fase": "cae"}

    def _elige_caida(self, tipo, rel, speed, dur=None):
        """Caída de LaFAN1 que mejor encaja: cómo queda tumbado, hacia dónde la cabeza (respecto a hacia dónde mira al
        empezar), velocidad y, si se sabe, cuánto va a estar en el suelo; entre las parecidas, al azar."""
        L = self.rt.lib
        tipos, cab, vel = L["caida_tipo"], L["caida_cabeza"], L["caida_vel"]
        opuesto = {"abajo": "arriba", "arriba": "abajo"}.get(tipo)
        c = np.where(tipos == tipo, 0.0, np.where(tipos == opuesto, 2.0, 1.0))
        c = c + np.abs((cab - rel + math.pi) % (2 * math.pi) - math.pi) / math.pi * 2.0
        c = c + 0.15 * np.abs(np.minimum(vel, 4.0) - min(speed, 4.0))
        if dur is not None:                     # que no se quede revolcándose cuando ya debería estar levantándose
            c = c + 0.5 * np.maximum(0.0, L["caida_sube"] / 30.0 - (dur + 0.6))
        return int(np.argmin(c + self.rf.uniform(0, 0.4, len(c))))

    def _a_suelo_lafan(self, tipo, cab, d, speed, heading, pos3):
        """Caída entera de LaFAN1 (caer, tumbado, levantarse), alineada con hacia dónde mira el cuerpo."""
        f = self._cara if self._cara is not None else heading
        dur = self.pista.get("dur") if self.pista is not None else None
        k = self._elige_caida(tipo, (cab - f + math.pi) % (2 * math.pi) - math.pi, speed, dur)
        if k not in self._caidas:
            self._caidas[k] = self.rt.caida(k)
        Q, T = self._caidas[k]
        L = self.rt.lib
        n = len(Q)
        # recorrido horizontal de la pelvis en el clip (marco del esqueleto), para anclarla a la simulación
        pxy = np.asarray(L["caida_pelvis"][k][:n, :2], float) * self.rt.ratio
        sc = float(self.rig.matrix_world.to_scale()[0])
        a = f + math.pi / 2
        R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        llega = int(L["caida_llega"][k])
        # placaje: los dos llegan al suelo a la vez (la caída del clip se acelera o frena hasta ahí)
        ts = self.pista.get("t_suelo") if self.pista is not None else None
        vc = float(np.clip(llega / (30.0 * ts), 0.6, 2.5)) if ts else 1.0
        atras = np.asarray(self.pista.get("atras", (0.0, 0.0)) if self.pista is not None else (0.0, 0.0), float)
        self._suelo = {"modo": "lafan", "k": k, "Q": Q, "T": T, "n": n, "llega": llega, "vc": vc, "atras": atras,
                       "quieto": int(L["caida_quieto"][k]), "sube": int(L["caida_sube"][k]),
                       "yaw": Quaternion((0, 0, 1), a), "disp": sc * (pxy - pxy[0]) @ R.T,
                       "x": 0.0, "t": 0.0, "tb": 0.0, "fase": "cae", "prev": self._last, "desde": None}

    def _pose_suelo_lafan(self, pose, dt):
        from .mocap import nlerp
        S = self._suelo
        S["t"] += dt
        if pose == Pose.GROUND:
            v = S.get("vc", 1.0) if S["x"] < S["llega"] else 1.0
            S["x"] = min(S["x"] + dt * 30.0 * v, S["quieto"])        # cae y se queda quieto en el suelo
        elif S["fase"] == "cae" and S["x"] < S["sube"]:
            # la simulación lo levanta antes de que acabe la caída: sigue el clip deprisa (mezclar dos posturas muy
            # distintas da posturas raras) hasta donde empieza a levantarse
            S["x"] = min(S["x"] + 3 * dt * 30.0, float(S["sube"]))
        elif S["fase"] == "cae":
            # quieto en el suelo hasta aquí: salta (con mezcla) a donde empieza a levantarse, una postura parecida
            S["fase"], S["desde"], S["x"], S["tb"] = "levanta", self._last, float(S["sube"]), 0.0
        else:
            S["x"] += dt * 30.0 * self.v_lev_l
            S["tb"] += dt
        n = S["n"]
        x = min(S["x"], n - 1.0)
        i = min(int(x), n - 2)
        w = x - i
        Q = nlerp(S["Q"][i], S["Q"][i + 1], w)
        T = (1 - w) * S["T"][i] + w * S["T"][i + 1]
        rot = S["yaw"].copy()
        # la pelvis tumbada queda donde la simulación pone al jugador (el ruck se forma ahí); el recorrido y la
        # frenada los da la simulación. Al caer, el recorrido propio del clip se compensa poco a poco; al levantarse,
        # se mantiene el de tumbado y el cuerpo se mueve como en el clip
        xa = min(x, float(S["quieto"]))
        ia = min(int(xa), n - 2)
        wa = xa - ia
        rampa = min(1.0, xa / max(S["llega"], 1))
        comp = ((1 - wa) * S["disp"][ia] + wa * S["disp"][ia + 1]) * rampa - S.get("atras", np.zeros(2)) * rampa
        p = self._pos_sim
        loc = Vector((float(p[0]) - comp[0], float(p[1]) - comp[1], float(p[2])))
        if S["fase"] == "cae" and S["prev"] is not None and S["t"] < 0.2:
            u = _smooth(S["t"] / 0.2)
            Qf, Tf_, rf_, lf = S["prev"]
            Q, T, rot = nlerp(Qf, Q, u), (1 - u) * Tf_ + u * T, rf_.slerp(rot, u)
        if S["fase"] == "levanta" and S["desde"] is not None and S["tb"] < 0.3:
            u = _smooth(S["tb"] / 0.3)
            Qf, Tf_, _, _ = S["desde"]
            Q, T = nlerp(Qf, Q, u), (1 - u) * Tf_ + u * T
        if S["fase"] == "levanta" and S["x"] >= n - 1:
            self._suelo = None
            self._kind = "levanta"
        self._last = (Q, T, rot.copy(), loc.copy())
        for pb, q in zip(self.pbs, Q):
            pb.rotation_quaternion = q
        self.pbs[0].location = T
        self.rig.location = loc
        self.rig.rotation_quaternion = rot
        return True

    def _pose_suelo(self, pose, dt):
        """Caída, tumbado o levantarse; devuelve False cuando ha terminado de levantarse."""
        from .mocap import nlerp
        S = self._suelo
        if S.get("modo") == "lafan":
            return self._pose_suelo_lafan(pose, dt)
        Ql, Tl = S["Q"][0], S["T"][0]
        if pose == Pose.GROUND and S["fase"] == "levanta":
            # vuelve al suelo a medio levantarse: nueva caída desde aquí
            return None
        if pose == Pose.GROUND:
            S["t"] += dt
            u = min(S["t"] / S["Tf"], 1.0)
            if S["prev"] is None or u >= 1.0:
                Q, T, rot, loc = Ql, Tl, S["yaw"], S["loc"]
            else:
                Qf, Tf_, rf_, lf = S["prev"]
                g = u * u                                   # cae acelerando
                Q = nlerp(Qf, Ql, _smooth(u))
                T = (1 - g) * Tf_ + g * Tl
                rot = rf_.slerp(S["yaw"], _smooth(u))
                loc = lf.lerp(S["loc"], g)
        else:
            if S["fase"] != "levanta":
                S["fase"], S["t"] = "levanta", 0.0
            S["t"] += dt * self.v_lev
            n = len(S["Q"])
            x = min(S["t"] / S["dur"], 1.0) * (n - 1)
            i = min(int(x), n - 2)
            w = x - i
            Q = nlerp(S["Q"][i], S["Q"][i + 1], w)
            T = (1 - w) * S["T"][i] + w * S["T"][i + 1]
            rot, loc = S["yaw"], S["loc"]
            if x >= n - 1:
                self._suelo = None
                self._kind = "levanta"
        self._last = (Q, T, rot.copy(), loc.copy())
        for pb, q in zip(self.pbs, Q):
            pb.rotation_quaternion = q
        self.pbs[0].location = T
        self.rig.location = loc
        self.rig.rotation_quaternion = rot
        return True

    def _ruck_pose(self, rol, dt):
        """Postura de ruck de este papel con pataleo (8 fases precalculadas, con la variación de este jugador)."""
        if rol not in self._rk:
            fases = []
            for n in range(8):
                spec = _ruck_spec(rol, math.sin(2 * math.pi * n / 8))
                spec = {b: tuple(v + (j if v else 0.0) for v, j in zip(a, self.j_rk[b])) for b, a in spec.items()}
                fases.append(self.rt.static(spec))
            self._rk[rol] = (np.stack([q for q, _ in fases]), np.stack([t for _, t in fases]), 0.0, 1.0)
        self.ph_rk = (self.ph_rk + dt * self.f_rk * (0.5 if rol == "jackal" else 1.0)) % 1.0
        return self._cycle_at(self._rk[rol], self.ph_rk)

    FAM_DIR = {"fwd": 0.0, "atras": math.pi, "lado_i": math.pi / 2, "lado_d": -math.pi / 2}

    def _familia(self, speed, heading, vel_dir):
        """De frente, de lado o de espaldas según el ángulo entre el desplazamiento y la cara (con margen de 10°)."""
        if vel_dir is None or speed < 0.3 or len(self.fams) == 1:
            return self._fam
        rel = (vel_dir - heading + math.pi) % (2 * math.pi) - math.pi
        a = math.degrees(abs(rel))
        cand = "fwd" if a < 55 else ("atras" if a > 125 else ("lado_i" if rel > 0 else "lado_d"))
        if cand not in self.fams:
            cand = "fwd"
        cur = self._fam
        if cand != cur:
            lim = 55 if {cand, cur} & {"fwd"} else 125
            if cur in ("lado_i", "lado_d") and cand in ("lado_i", "lado_d"):
                lim = None
            if lim is None or abs(a - lim) >= 10:
                self._fam = cand
        return self._fam

    def _elige_descanso(self):
        """Cómo espera de pie esta vez: bucle de CMU, manos en la cadera o manos en las rodillas (más a menudo con el
        juego parado)."""
        if self.agent["kind"] != Kind.PLAYER or int(self.id) < 0:
            return "cmu"
        pc, pr = (0.3, 0.15) if self.parado else (0.12, 0.05)
        u = float(self.rr.random())
        return "cadera" if u < pc else ("rodillas" if u < pc + pr else "cmu")

    def _descanso(self, tipo, dt):
        if tipo not in self._desc:
            fases = []
            for n in range(8):
                spec = _descanso_spec(tipo, math.sin(2 * math.pi * n / 8))
                spec = {b: tuple(v + (0.5 * j if v else 0.0) for v, j in zip(a, self.j_rk[b])) for b, a in spec.items()}
                fases.append(self.rt.static(spec))
            self._desc[tipo] = (np.stack([q for q, _ in fases]), np.stack([t for _, t in fases]), 0.0, 1.0)
        self.ph_resp = (self.ph_resp + dt * self.f_resp) % 1.0
        return self._cycle_at(self._desc[tipo], self.ph_resp)

    def _idle(self, dt, speed=0.0):
        # cada vez que se para (por debajo de 0,6 m/s) elige cómo espera
        if speed >= 0.6:
            self._quieto_var = None
        elif self._quieto_var is None:
            self._quieto_var = self._elige_descanso()
        if self._quieto_var in ("cadera", "rodillas"):
            return self._descanso(self._quieto_var, dt)
        if self.quieto is None:
            return self.static["idle"]
        from .mocap import nlerp
        Q, T = self.quieto
        self.q_t = (self.q_t + dt) % 4.0
        x = self.q_t / 4.0 * len(Q)
        i = int(x) % len(Q)
        j = (i + 1) % len(Q)
        w = x - math.floor(x)
        return nlerp(Q[i], Q[j], w), (1 - w) * T[i] + w * T[j]

    def _locomotion(self, speed, dt, cyc=None):
        from .mocap import nlerp
        cyc = self.cycles if cyc is None else cyc
        vs = [c[2] for c in cyc]
        if speed <= vs[0]:
            a = b = 0
            w = 0.0
            stride = cyc[0][3]
        elif speed >= vs[-1]:
            a = b = len(cyc) - 1
            w = 0.0
            # por encima del ciclo más rápido: la zancada crece hasta un 25 % y el resto es cadencia
            stride = cyc[-1][3] * min(speed / vs[-1], 1.25)
        else:
            a = int(np.searchsorted(vs, speed)) - 1
            b = a + 1
            w = (speed - vs[a]) / (vs[b] - vs[a])
            stride = (1 - w) * cyc[a][3] + w * cyc[b][3]
        self.phase = (self.phase + speed * dt / max(stride, 0.3)) % 1.0
        Qa, Ta = self._cycle_at(cyc[a], self.phase)
        if b == a:
            return Qa, Ta
        Qb, Tb = self._cycle_at(cyc[b], self.phase)
        return nlerp(Qa, Qb, w), (1 - w) * Ta + w * Tb

    # ------------------------------------------------------------------ pose por frame
    def set_pose(self, pose: int, speed: float, dt: float, pos3, heading: float, vel_dir=None):
        """vel_dir: dirección del desplazamiento; si se aleja de `heading` se usa el ciclo de lado o de espaldas y
        el cuerpo se orienta para que los pies vayan con el desplazamiento."""
        from .mocap import nlerp
        pose = int(pose)
        # al suelo y arriba con los clips de levantarse (si los hay)
        if "levanta_D" in self.rt.lib and self.agent["kind"] == Kind.PLAYER:
            if pose == Pose.GROUND and (self._suelo is None or self._suelo["fase"] == "levanta"):
                self._a_suelo(speed, heading, vel_dir, pos3)
            self._pos_sim = pos3
            if self._suelo is not None and self._pose_suelo(pose, dt):
                return
            if self._kind == "levanta":           # acaba de levantarse: mezcla con lo que diga la simulación
                self._from, self._t = self._last, 0.0
                self._kind = None
        kind = "loco" if pose == Pose.UPRIGHT else pose
        if kind == "loco":
            Qi, Ti = self._idle(dt, speed)
            fam = self._familia(speed, heading, vel_dir)
            if fam != "fwd" and vel_dir is not None and speed >= 0.15:
                heading = vel_dir - self.FAM_DIR[fam]
            kind = ("loco", fam)
            if speed < 0.15:
                Q, T = Qi, Ti
            else:
                Q, T = self._locomotion(speed, dt, self.fams[fam])
                wi = _smooth((speed - 0.15) / 0.6)
                if wi < 1:
                    Q, T = nlerp(Qi, Q, wi), (1 - wi) * Ti + wi * T
            if self.placa is not None and self.agent["kind"] == Kind.PLAYER:
                # entrada del placaje: baja, cabeza arriba, zancada larga y brazos abiertos para agarrar
                if self._entrada is None:
                    spec = {b: tuple(v + (j if v else 0.0) for v, j in zip(a, self.j_rk[b])) for b, a in ENTRADA.items()}
                    self._entrada = self.rt.static(spec)
                we = 0.85 * _smooth(min(max(self.placa, 0.0), 1.0))
                Qe, Te = self._entrada
                Q, T = nlerp(Q, Qe, we), (1 - we) * T + we * Te
        elif pose == Pose.BENT and self.agent["kind"] == Kind.PLAYER:
            rol = self.ruck or "atado"
            kind = ("ruck", rol)
            Q, T = self._ruck_pose(rol, dt)
            if rol == "frente":
                heading += self.y_rk
        else:
            Q, T = self.static[pose]
        yaw = Quaternion((0, 0, 1), heading + math.pi / 2)
        self._cara = heading
        loc = Vector(tuple(float(v) for v in pos3))
        if pose == Pose.GROUND:
            rot = yaw @ Quaternion((1, 0, 0), math.pi / 2)
            ch, sh = math.cos(heading), math.sin(heading)
            loc += Vector((-0.9 * self.s * ch, -0.9 * self.s * sh, self.front))
        else:
            rot = yaw
        # transición suave entre clases de postura
        if self._kind is not None and kind != self._kind and self._last is not None:
            self._from = self._last
            self._t = 0.0
        self._kind = kind
        self._t += dt
        if self._from is not None and self._t < self.BLEND_S:
            w = _smooth(self._t / self.BLEND_S)
            Qf, Tf, rf, lf = self._from
            Q = nlerp(Qf, Q, w)
            T = (1 - w) * Tf + w * T
            rot = rf.slerp(rot, w)
            loc = lf.lerp(loc, w)
        self._last = (Q, T, rot.copy(), loc.copy())
        for pb, q in zip(self.pbs, Q):
            pb.rotation_quaternion = q
        self.pbs[0].location = T
        self.rig.location = loc
        self.rig.rotation_quaternion = rot

    def set_number_size(self, size_m):
        if self.num is not None:
            self.num.data.size = size_m / self.body.scale

    def keypoints_world(self) -> np.ndarray:
        """(14, 3) posiciones en el mundo de KEYPOINTS (tras `view_layer.update()`)."""
        M = self.rig.matrix_world
        out = np.zeros((len(KEYPOINTS), 3))
        for k, (_, bone, end) in enumerate(KEYPOINTS):
            pb = self.rig.pose.bones[bone]
            out[k] = tuple(M @ (pb.tail if end == "tail" else pb.head))
        return out


def build_real_players(coll, agents, rng, kits, rkit, detalle=False, externos=None):
    """Personas realistas para todos los agentes (equipaciones ya creadas por `build.build_players`).
    detalle: pelo, piel con textura y tejido con relieve (`aspecto.py`), si están los recursos de MakeHuman.
    externos: mallas GLB (personas generadas o escaneadas) para los jugadores; los árbitros siguen siendo MPFB."""
    HS = ensure_mpfb()
    kit_materials_rest(kits)
    if detalle:
        from . import aspecto as A
        detalle = A.disponible()
        if detalle:
            for k in [*kits, rkit]:
                for z in ("shirt_r", "shirt", "shorts", "socks"):
                    A.fabric(k.mats.get(z))
                    A.dirty(k.mats.get(z))
    skin = [skin_material(f"skin_r{k}", c) for k, c in enumerate(SKIN_TONES)]
    hair = [new_material(f"hair_r{k}", c, 0.75) for k, c in enumerate(HAIR)]
    eye = new_material("eye_r", (0.55, 0.5, 0.45), 0.3)
    chars = []
    ext = list(externos or [])
    order = rng.permutation(len(ext)) if ext else []
    n_pl = 0
    for a in agents:
        kit = kits[a["team"]] if a["kind"] == Kind.PLAYER else rkit
        glb = None
        if ext and a["kind"] == Kind.PLAYER:
            glb = ext[order[n_pl % len(ext)]]
            n_pl += 1
        chars.append(RealCharacter(HS, coll, a, kit, rng, skin, hair, eye, detalle=detalle, glb=glb))
    return chars
