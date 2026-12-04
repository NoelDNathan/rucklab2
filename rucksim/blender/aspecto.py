"""Más realismo en las personas MPFB (estilo veo2): pelo de verdad, piel con textura y tejido con relieve.

Recursos del paquete oficial de MakeHuman (CC0, `makehuman_system_assets_cc0.zip`), que instala
`scripts/assets_realismo.sh` en `outputs/assets/makehuman/`:

- **pelo:** mallas `hair/*` ajustadas al cuerpo por MPFB (`add_mhclo_asset`) y colgadas del esqueleto; el color se
  saca de la textura en escala de grises por un tinte (castaño, negro, rubio…), con la transparencia de la textura;
- **piel:** texturas `skins/{young,middleage}_{african,asian,caucasian}_male*` según el tono del jugador;
- **tejido:** relieve de ruido (arrugas) y algo de brillo de tela en camiseta, pantalón y medias.

Sin el paquete, todo vuelve a lo de antes (cuero cabelludo pintado y piel lisa).
"""
from __future__ import annotations

from pathlib import Path

import bpy
import numpy as np

from .build import new_material

ROOT = Path(__file__).resolve().parents[2]
MH = ROOT / "outputs/assets/makehuman"
# pelos de jugador (los largos, poco: en el rugby amateur casi todos lo llevan corto)
HAIRS = {"short01": 3, "short02": 3, "short03": 3, "short04": 3, "afro01": 1, "long01": 0.4, "ponytail01": 0.4}
# texturas de piel por tono (índice de `build.SKIN_TONES`, de claro a oscuro)
SKINS = {0: ["young_caucasian_male", "young_caucasian_male2", "middleage_caucasian_male"],
         1: ["young_caucasian_male2", "middleage_caucasian_male", "young_asian_male"],
         2: ["young_asian_male", "middleage_asian_male"],
         3: ["young_african_male", "middleage_african_male"],
         4: ["young_african_male", "middleage_african_male"]}
HAIR_COLORS = [(0.02, 0.015, 0.01), (0.06, 0.035, 0.02), (0.15, 0.08, 0.035), (0.35, 0.22, 0.1),
               (0.55, 0.42, 0.25), (0.08, 0.08, 0.08)]

_cache: dict = {}


def _cached(key):
    """Material de la caché si sigue vivo (al reiniciar la escena entre secuencias se borran todos)."""
    m = _cache.get(key)
    if m is None:
        return None
    try:
        m.name
        return m
    except ReferenceError:
        del _cache[key]
        return None


def disponible() -> bool:
    return (MH / "hair").exists() and (MH / "skins").exists()


def _image(p: Path):
    return bpy.data.images.load(str(p), check_existing=True)


def _diffuse(d: Path):
    pngs = [p for p in sorted(d.glob("*.png")) if "normal" not in p.name and "_ao" not in p.name]
    return pngs[0] if pngs else None


def skin_textured(tone: int, rng):
    """Piel con la textura de MakeHuman del tono pedido (una por tono y textura; se comparten)."""
    names = [n for n in SKINS[tone] if (MH / "skins" / n).exists()]
    name = names[int(rng.integers(0, len(names)))]
    key = ("skin", name)
    if _cached(key):
        return _cache[key]
    m = new_material(f"skin_{name}", (0.6, 0.45, 0.35), 0.45)
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = _image(_diffuse(MH / "skins" / name))
    uv = nt.nodes.new("ShaderNodeUVMap")
    uv.uv_map = "UVMap"
    nt.links.new(uv.outputs["UV"], tex.inputs["Vector"])
    nt.links.new(tex.outputs["Color"], b.inputs["Base Color"])
    b.inputs["Subsurface Weight"].default_value = 0.15
    b.inputs["Subsurface Radius"].default_value = (0.9, 0.35, 0.2)
    b.inputs["Subsurface Scale"].default_value = 0.01
    # poros y brillo de sudor
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 400.0
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.08
    nt.links.new(nz.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], b.inputs["Normal"])
    b.inputs["Roughness"].default_value = 0.4
    _cache[key] = m
    return m


def hair_material(name: str, color):
    """Textura del pelo en escala de grises × tinte; transparencia de la textura."""
    key = ("hair", name, tuple(np.round(color, 3)))
    if _cached(key):
        return _cache[key]
    m = new_material(f"hair_{name}", tuple(color), 0.5)
    nt = m.node_tree
    out = nt.nodes["Material Output"]
    b = nt.nodes["Principled BSDF"]
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = _image(_diffuse(MH / "hair" / name))
    bw = nt.nodes.new("ShaderNodeRGBToBW")
    nt.links.new(tex.outputs["Color"], bw.inputs["Color"])
    mul = nt.nodes.new("ShaderNodeMix")
    mul.data_type = "RGBA"
    mul.blend_type = "MULTIPLY"
    mul.inputs["Factor"].default_value = 1.0
    nt.links.new(bw.outputs["Val"], mul.inputs[6])
    mul.inputs[7].default_value = (*np.clip(np.asarray(color) * 2.2, 0, 1), 1)
    nt.links.new(mul.outputs[2], b.inputs["Base Color"])
    b.inputs["Sheen Weight"].default_value = 0.3
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(tex.outputs["Alpha"], mix.inputs["Fac"])
    nt.links.new(tr.outputs[0], mix.inputs[1])
    nt.links.new(b.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    _cache[key] = m
    return m


def add_hair(HS, mesh, rng):
    """Pelo ajustado al cuerpo (antes de aplicar las shape keys y borrar las mallas de ayuda). Devuelve
    (objeto, color) o (None, None) si sale rapado."""
    if rng.random() < 0.12:
        return None, None
    names = [n for n in HAIRS if (MH / "hair" / n / f"{n}.mhclo").exists()]
    w = np.array([HAIRS[n] for n in names], float)
    name = names[int(rng.choice(len(names), p=w / w.sum()))]
    # MPFB borra todos los materiales sin usuarios al cargar un recurso: se protegen los nuestros mientras tanto
    prot = [m for m in bpy.data.materials if m.users == 0 and not m.use_fake_user]
    for m in prot:
        m.use_fake_user = True
    try:
        obj = HS.add_mhclo_asset(str(MH / "hair" / name / f"{name}.mhclo"), mesh, asset_type="Hair",
                                 subdiv_levels=0)
    finally:
        for m in prot:
            m.use_fake_user = False
    color = HAIR_COLORS[int(rng.integers(0, len(HAIR_COLORS)))]
    obj.data.materials.clear()
    obj.data.materials.append(hair_material(name, color))
    return obj, color


def fabric(m, rng=None, strength=0.25, scale=None):
    """Relieve de tela (arrugas de ruido en el espacio del objeto) y brillo de tela."""
    if m is None or m.get("_tela"):
        return m
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    tc = nt.nodes.new("ShaderNodeTexCoord")
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = scale or 25.0
    nz.inputs["Detail"].default_value = 3.0
    try:
        nz.inputs["Distortion"].default_value = 0.6
    except Exception:
        pass
    nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = strength
    nt.links.new(nz.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], b.inputs["Normal"])
    b.inputs["Sheen Weight"].default_value = max(b.inputs["Sheen Weight"].default_value, 0.4)
    b.inputs["Roughness"].default_value = 0.75
    m["_tela"] = True
    return m


# ----------------------------------------------------------------------------- estilo de cada jugador


def player_style(agent: dict, rng) -> dict:
    """Complementos (solo en el estilo con detalle): manga larga, medias bajadas, cinta en los muslos, casco de melé.
    Los delanteros (complexión alta) llevan más cinta y casco."""
    b = float(agent.get("build", 0.5))
    fw = b > 0.55
    return {"manga_larga": bool(rng.random() < 0.15), "medias_bajadas": bool(rng.random() < 0.2),
            "cinta": bool(rng.random() < (0.35 if fw else 0.1)), "casco": bool(rng.random() < (0.3 if fw else 0.05)),
            "holgura": float(rng.uniform(0.6, 1.2)), "barro": float(rng.uniform(0, 1) ** 1.5 * (1.3 if fw else 0.8))}


def _dominant(obj, bones):
    """Hueso dominante de cada vértice (por los grupos de vértices del esqueleto)."""
    n = len(obj.data.vertices)
    names = {g.index: g.name for g in obj.vertex_groups}
    best = np.zeros(n)
    dom = np.full(n, "", object)
    for v in obj.data.vertices:
        for g in v.groups:
            nm = names[g.group]
            if nm in bones and g.weight > best[v.index]:
                best[v.index], dom[v.index] = g.weight, nm
    return dom


def _garment(body, coll, faces: np.ndarray, off_m: np.ndarray, name: str, thick=0.004, wrinkle=0.006):
    """Prenda: copia de las caras `faces` del cuerpo, separada `off_m` (m, por vértice) a lo largo de la normal, con
    grosor (borde visible en el bajo) y pliegues (desplazamiento de ruido en reposo). Hereda grupos de vértices,
    esqueleto y materiales del cuerpo."""
    import bmesh
    mesh, k = body.mesh, body.scale
    o = mesh.copy()
    o.data = mesh.data.copy()
    o.name = name
    coll.objects.link(o)
    bm = bmesh.new()
    bm.from_mesh(o.data)
    bm.faces.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if not faces[f.index]], context="FACES_ONLY")
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    bm.to_mesh(o.data)
    bm.free()
    me = o.data
    n = len(me.vertices)
    V = np.empty(n * 3)
    me.vertices.foreach_get("co", V)
    V = V.reshape(n, 3)
    N = np.empty(n * 3)
    me.vertices.foreach_get("normal", N)
    N = N.reshape(n, 3)
    # el desplazamiento viene dado por vértice del cuerpo: se recupera por vecino más cercano en reposo
    Vb = np.empty(len(mesh.data.vertices) * 3)
    mesh.data.vertices.foreach_get("co", Vb)
    Vb = Vb.reshape(-1, 3)
    from scipy.spatial import cKDTree
    _, j = cKDTree(Vb).query(V)
    me.vertices.foreach_set("co", (V + N * (off_m[j] / k)[:, None]).ravel())
    me.update()
    # pliegues: desplazamiento de ruido en las coordenadas de reposo, antes del esqueleto
    tex = bpy.data.textures.new(f"{name}_pliegues", "CLOUDS")
    tex.noise_scale = 0.08 / k
    tex.noise_depth = 1
    dp = o.modifiers.new("pliegues", "DISPLACE")
    dp.texture = tex
    dp.texture_coords = "LOCAL"
    dp.strength = wrinkle / k
    dp.mid_level = 0.5
    sol = o.modifiers.new("grosor", "SOLIDIFY")
    sol.thickness = thick / k
    sol.offset = -1.0
    # orden: pliegues → esqueleto → grosor
    names = [m.name for m in o.modifiers]
    try:
        o.modifiers.move(names.index("pliegues"), 0)
    except Exception:
        pass
    return o


def build_garments(body, coll, rig, reg, fz, style, rng, SHIRT, SHORTS):
    """Camiseta y pantalón como prendas sueltas (más holgadas cuanto más abajo; el pantalón, con vuelo)."""
    mesh, k = body.mesh, body.scale
    me = mesh.data
    n = len(me.vertices)
    V = np.empty(n * 3)
    me.vertices.foreach_get("co", V)
    V = V.reshape(n, 3) * k                                          # metros, en reposo
    dom = _dominant(mesh, set(rig.data.bones.keys()))
    H = {b.name: (np.array(b.head_local) * k, np.array(b.tail_local) * k) for b in rig.data.bones}
    h = style["holgura"]
    z = V[:, 2]
    off = np.zeros(n)
    # camiseta: 0,6–2 cm, más suelta en la cintura y en el bajo de la manga
    chest = H["spine_03"][0][2]
    hem = H["thigh_l"][0][2] + 0.07
    off_sh = 0.006 * h + 0.014 * h * np.clip((chest - z) / max(chest - hem, 1e-3), 0, 1)
    for s in "lr":
        a, b = H[f"upperarm_{s}"]
        d = b - a
        t = np.clip((V - a) @ d / (d @ d), 0, 1)
        arm = dom == f"upperarm_{s}"
        off_sh[arm] = 0.005 * h + 0.010 * h * t[arm]
    shirt_f = fz == SHIRT
    # pantalón: 0,7 cm en la cadera, ~1,5 cm de vuelo en el bajo (con más, o más largo, parece una falda)
    off_pa = np.full(n, 0.007 * h)
    for s in "lr":
        a, b = H[f"thigh_{s}"]
        d = b - a
        t = np.clip((V - a) @ d / (d @ d), 0, 1)
        th = dom == f"thigh_{s}"
        off_pa[th] = 0.007 * h + 0.012 * h * t[th]
    shorts_f = fz == SHORTS
    out = []
    if shirt_f.any():
        out.append(_garment(body, coll, shirt_f, off_sh, f"p{body.id}_camiseta", wrinkle=0.004 * h))
    if shorts_f.any():
        out.append(_garment(body, coll, shorts_f, off_pa, f"p{body.id}_pantalon", wrinkle=0.005 * h))
    return out


def scrum_cap(body, coll, rig, cap_mat):
    """Casco de melé: casquete que cubre el cráneo y las orejas, 1,5 cm por fuera."""
    mesh, k = body.mesh, body.scale
    me = mesh.data
    n = len(me.vertices)
    V = np.empty(n * 3)
    me.vertices.foreach_get("co", V)
    V = V.reshape(n, 3)
    dom = _dominant(mesh, {"head"})
    hd = dom == "head"
    if not hd.any():
        return None
    h0 = np.array(rig.data.bones["head"].head_local)
    top = V[hd, 2].max()
    rel = (V[:, 2] - h0[2]) / max(top - h0[2], 1e-6)
    yc = np.median(V[hd, 1])
    face = (V[:, 1] < yc - 0.04 / k) & (rel < 0.8)                   # la cara queda fuera
    sel_v = hd & (rel > 0.35) & ~face
    L = np.empty(len(me.loops), int)
    me.loops.foreach_get("vertex_index", L)
    ls = np.empty(len(me.polygons), int)
    me.polygons.foreach_get("loop_start", ls)
    faces = np.minimum.reduceat(sel_v[L].astype(int), ls).astype(bool)
    o = _garment(body, coll, faces, np.full(n, 0.015), f"p{body.id}_casco", thick=0.008, wrinkle=0.0)
    o.data.materials.clear()
    o.data.materials.append(cap_mat)
    for p in o.data.polygons:
        p.material_index = 0
    return o


def dirty(m, mud=(0.12, 0.08, 0.04), grass=(0.05, 0.09, 0.03)):
    """Barro y manchas de césped en la tela: ruido en las coordenadas de reposo (atributo «rest»), más abajo cuanto
    más sucio, con intensidad por jugador (Object Info › Random, el material se comparte en el equipo)."""
    if m is None or m.get("_barro"):
        return m
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    sock = b.inputs["Base Color"]
    src = sock.links[0].from_socket if sock.is_linked else None
    base_val = tuple(sock.default_value)
    at = nt.nodes.new("ShaderNodeAttribute")
    at.attribute_name = "rest"
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 6.0
    nz.inputs["Detail"].default_value = 6.0
    nt.links.new(at.outputs["Vector"], nz.inputs["Vector"])
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(at.outputs["Vector"], sep.inputs[0])
    low = nt.nodes.new("ShaderNodeMapRange")                       # 1 a la altura de las rodillas, 0 a 1,3 m
    low.inputs["From Min"].default_value = 1.3
    low.inputs["From Max"].default_value = 0.4
    nt.links.new(sep.outputs["Z"], low.inputs["Value"])
    oi = nt.nodes.new("ShaderNodeObjectInfo")
    amt = nt.nodes.new("ShaderNodeMath")
    amt.operation = "MULTIPLY"
    nt.links.new(oi.outputs["Random"], amt.inputs[0])
    nt.links.new(low.outputs["Result"], amt.inputs[1])
    thr = nt.nodes.new("ShaderNodeMath")                            # cuanto más sucio, más superficie
    thr.operation = "SUBTRACT"
    nt.links.new(nz.outputs["Fac"], thr.inputs[0])
    nt.links.new(amt.outputs[0], thr.inputs[1])
    mask = nt.nodes.new("ShaderNodeMapRange")
    mask.inputs["From Min"].default_value = 0.35
    mask.inputs["From Max"].default_value = 0.15
    mask.inputs["To Max"].default_value = 0.85
    nt.links.new(thr.outputs[0], mask.inputs["Value"])
    col = nt.nodes.new("ShaderNodeMix")
    col.data_type = "RGBA"
    col.inputs["Factor"].default_value = 0.6
    col.inputs[6].default_value = (*mud, 1)
    col.inputs[7].default_value = (*grass, 1)
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    nt.links.new(mask.outputs["Result"], mix.inputs["Factor"])
    if src is not None:
        nt.links.new(src, mix.inputs[6])
    else:
        mix.inputs[6].default_value = base_val
    nt.links.new(col.outputs[2], mix.inputs[7])
    nt.links.new(mix.outputs[2], sock)
    m["_barro"] = True
    return m


# ----------------------------------------------------------------------------- silueta de jugador de rugby


def rugby_targets(mesh, agent: dict, rng):
    """Silueta de jugador: hombros anchos, dorsales y pectorales, cadera estrecha; los delanteros con cuello grueso
    y algo de cintura. Objetivos (shape keys) de MPFB; se aplican junto a los de las medidas."""
    try:
        from bl_ext.user_default.mpfb.services.targetservice import TargetService
        import bl_ext.user_default.mpfb as mp
        base = Path(mp.__file__).parent / "data" / "targets"
    except Exception:
        return {}
    b = float(agent.get("build", 0.5))
    w = {"torso/measure-shoulder-dist-incr": rng.uniform(0.7, 1.0),
         "torso/torso-muscle-dorsi-incr": rng.uniform(0.5, 1.0),
         "torso/torso-muscle-pectoral-incr": rng.uniform(0.2, 0.6),
         "torso/torso-scale-horiz-incr": rng.uniform(0.1, 0.4),
         "torso/measure-hips-circ-decr": rng.uniform(0.5, 0.9),
         "neck/measure-neck-circ-incr": rng.uniform(0.0, 0.4) + 0.6 * b,
         "torso/measure-waist-circ-incr": max(0.0, rng.uniform(-0.3, 0.6) * b),
         "hip/hip-scale-horiz-decr": rng.uniform(0.2, 0.6)}
    arm, leg, dl = rng.uniform(0.4, 0.9), rng.uniform(0.4, 0.9), rng.uniform(0.6, 1.0)   # simétricos
    for lado in "lr":
        w[f"arms/{lado}-upperarm-muscle-incr"] = arm
        w[f"arms/{lado}-upperarm-shoulder-muscle-incr"] = dl
        w[f"legs/{lado}-upperleg-muscle-incr"] = leg
        w[f"legs/{lado}-lowerleg-muscle-incr"] = 0.6 * leg
    out = {}
    for name, v in w.items():
        p = base / f"{name}.target.gz"
        if p.exists() and v > 0.01:
            TargetService.load_target(mesh, str(p), weight=float(v))
            out[name] = round(float(v), 2)
    return out
