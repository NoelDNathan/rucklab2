"""Escenario realista para el estilo «veo2»: luz y fondo de un HDRI real, césped artificial oscuro con líneas de
varios deportes, vallas altas, torres de focos, porterías de fútbol y gente en la banda (suplentes, entrenadores).

Solo cambia lo que rodea a los jugadores. Todo lo que se añade tiene `pass_index` 0 (fondo): no entra en las
etiquetas y, si tapa a un jugador, cuenta como oclusión. Por eso no hay red en la valla del lado de la cámara (la
red semitransparente se tomaría por oclusión de todo el campo).
"""
from __future__ import annotations

import math

import bmesh
import bpy
import numpy as np

from . import hdri as HD
from .build import Kit, _mesh_from_bmesh, add_obj, mesh_box, mesh_cylinder, mesh_sphere, new_material
from rucksim.tactical.enums import Kind


# ----------------------------------------------------------------------------- luz y fondo


def setup_world_hdri(scene, rng, h, strength=None, rot_deg=None):
    """Mundo con el HDRI `h` (entrada de `hdri.lista()`) girado `rot_deg` alrededor de Z. Devuelve el «look» para
    los metadatos (incluida la dirección del sol en el mundo)."""
    w = bpy.data.worlds.new("World")
    scene.world = w
    try:
        w.use_nodes = True
    except Exception:
        pass
    nt = w.node_tree
    bg = nt.nodes.get("Background") or nt.nodes.new("ShaderNodeBackground")
    out = nt.nodes.get("World Output") or nt.nodes.new("ShaderNodeOutputWorld")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    rz = float(rng.uniform(0, 360) if rot_deg is None else rot_deg)
    mp.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(rz))
    env = nt.nodes.new("ShaderNodeTexEnvironment")
    env.image = bpy.data.images.load(str(HD.ruta(h).resolve()), check_existing=True)
    nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], env.inputs["Vector"])
    nt.links.new(env.outputs["Color"], bg.inputs["Color"])
    s = float(rng.uniform(0.7, 1.3) if strength is None else strength)
    bg.inputs["Strength"].default_value = s
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    # dirección del sol en el mundo: el vector de consulta es Rz(rz)·v, así que el sol está en v = Rz(−rz)·d_hdri
    so = HD.sol(h)
    e, lon = math.radians(so["elev"]), math.radians(so["lon"])
    # (comprobado con la sombra de un poste vista desde arriba: la versión anterior daba el acimut girado 180°)
    d = np.array([math.cos(e) * math.cos(lon), -math.cos(e) * math.sin(lon), math.sin(e)])
    c, sn = math.cos(-math.radians(rz)), math.sin(-math.radians(rz))
    d = np.array([c * d[0] - sn * d[1], sn * d[0] + c * d[1], d[2]])
    return {"hdri": h["nombre"], "luz": h["luz"], "hdri_rot": rz, "hdri_fuerza": s, "sol_elev": so["elev"],
            "sol_pico": so["pico"],
            "sol_dir": [float(v) for v in d]}


# ----------------------------------------------------------------------------- césped y líneas

OVERRIDES: dict = {}        # pruebas: valores fijos para los parámetros sorteados del césped (mismo número de sorteos)


def _ov(name, v):
    return OVERRIDES.get(name, v)


def turf_material(rng):
    """Césped artificial visto de lejos: verde amarillento con manchas suaves de varias escalas, grano de matas de
    10–40 cm, franjas del rodillo de 5–8 m, zonas gastadas más claras y amarillentas, poco brillo (mate) y relieve fino
    de fibra. Ajustado con `scripts/realismo_color.py` frente a tres vídeos reales (solo imágenes, sin etiquetas)."""
    m = bpy.data.materials.new("Turf")
    try:
        m.use_nodes = True
    except Exception:
        pass
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    tc = nt.nodes.new("ShaderNodeTexCoord")

    def noise(scale, detail=4.0):
        n = nt.nodes.new("ShaderNodeTexNoise")
        n.inputs["Scale"].default_value = scale
        n.inputs["Detail"].default_value = detail
        nt.links.new(tc.outputs["Object"], n.inputs["Vector"])
        return n

    def mixc(a, b, fac, blend="MIX"):
        x = nt.nodes.new("ShaderNodeMix")
        x.data_type = "RGBA"
        x.blend_type = blend
        if isinstance(fac, float):
            x.inputs["Factor"].default_value = fac
        else:
            nt.links.new(fac, x.inputs["Factor"])
        for k, v in ((6, a), (7, b)):
            if isinstance(v, tuple):
                x.inputs[k].default_value = (*v, 1)
            else:
                nt.links.new(v, x.inputs[k])
        return x.outputs[2]

    big, mid, fine = noise(float(rng.uniform(0.02, 0.05))), noise(float(rng.uniform(0.15, 0.4))), noise(40.0, 2.0)
    # verde amarillento (en los tres vídeos reales medidos, b de Lab +16…+24: nada de turquesa), de oscuro a claro
    base = np.array([rng.uniform(0.03, 0.065), rng.uniform(0.06, 0.12), rng.uniform(0.006, 0.02)])
    lum = float(base @ np.array([0.2126, 0.7152, 0.0722]))
    # menos saturado hacia un gris cálido (hacia el gris neutro el azul sube y vuelve el turquesa): croma de Lab ~20–30
    gris = lum * np.array([1.0, 1.0, 0.45])
    base = (gris + _ov("satur", float(rng.uniform(0.45, 0.7))) * (base - gris)) * _ov("brillo", 1.0)
    f = nt.nodes.new("ShaderNodeMath")
    f.operation = "MULTIPLY_ADD"
    f.inputs[1].default_value = 0.5
    nt.links.new(big.outputs["Fac"], f.inputs[0])
    nt.links.new(mid.outputs["Fac"], f.inputs[2])
    f2 = nt.nodes.new("ShaderNodeMath")
    f2.operation = "MULTIPLY_ADD"
    f2.inputs[1].default_value = 0.35
    nt.links.new(fine.outputs["Fac"], f2.inputs[0])
    nt.links.new(f.outputs[0], f2.inputs[2])
    rg = nt.nodes.new("ShaderNodeMapRange")
    rg.inputs["From Min"].default_value = 0.55
    rg.inputs["From Max"].default_value = 1.25
    nt.links.new(f2.outputs[0], rg.inputs["Value"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (*(base * rng.uniform(0.7, 0.82)), 1)
    ramp.color_ramp.elements[1].color = (*(base * rng.uniform(1.15, 1.35)), 1)
    nt.links.new(rg.outputs["Result"], ramp.inputs["Fac"])
    col = ramp.outputs["Color"]
    # franjas del rodillo (a lo largo o a lo ancho)
    if rng.random() < 0.5:
        wave = nt.nodes.new("ShaderNodeTexWave")
        wave.wave_type = "BANDS"
        wave.bands_direction = str(rng.choice(["X", "Y"]))
        wave.wave_profile = "SAW"
        wave.inputs["Scale"].default_value = 1.0 / float(rng.uniform(10, 16))
        nt.links.new(tc.outputs["Object"], wave.inputs["Vector"])
        st = nt.nodes.new("ShaderNodeMath")
        st.operation = "GREATER_THAN"
        st.inputs[1].default_value = 0.5
        nt.links.new(wave.outputs["Fac"], st.inputs[0])
        k = float(rng.uniform(0.03, 0.09))
        sc = nt.nodes.new("ShaderNodeMath")
        sc.operation = "MULTIPLY_ADD"
        sc.inputs[1].default_value = 2 * k
        sc.inputs[2].default_value = 1 - k
        nt.links.new(st.outputs[0], sc.inputs[0])
        comb = nt.nodes.new("ShaderNodeCombineColor")
        for i in range(3):
            nt.links.new(sc.outputs[0], comb.inputs[i])
        col = mixc(col, comb.outputs[0], 1.0, "MULTIPLY")
    # zonas gastadas: más claras y amarillentas (relleno de caucho y arena a la vista)
    worn = noise(float(rng.uniform(0.04, 0.1)), 2.0)
    wt = nt.nodes.new("ShaderNodeMapRange")
    wt.inputs["From Min"].default_value = float(rng.uniform(0.6, 0.7))
    wt.inputs["From Max"].default_value = 0.8
    wt.inputs["To Max"].default_value = float(rng.uniform(0.2, 0.5))
    nt.links.new(worn.outputs["Fac"], wt.inputs["Value"])
    col = mixc(col, tuple(base * np.array([2.0, 1.45, 1.6])), wt.outputs["Result"])
    # grano de 10–40 cm (matas de fibra, relleno): lo que da textura al césped de lejos; el ruido fino de 2,5 cm se
    # promedia dentro del píxel y el campo quedaba liso
    grano = noise(float(rng.uniform(3.0, 8.0)), 6.0)
    gr = nt.nodes.new("ShaderNodeMapRange")
    a = float(rng.uniform(0.12, 0.3))
    gr.inputs["From Min"].default_value = 0.3
    gr.inputs["From Max"].default_value = 0.7
    gr.inputs["To Min"].default_value = 1 - a
    gr.inputs["To Max"].default_value = 1 + a
    nt.links.new(grano.outputs["Fac"], gr.inputs["Value"])
    gc = nt.nodes.new("ShaderNodeCombineColor")
    for i in range(3):
        nt.links.new(gr.outputs["Result"], gc.inputs[i])
    col = mixc(col, gc.outputs[0], 1.0, "MULTIPLY")
    # moteado de 3–6 cm (fibra y caucho): de cerca y con cámaras nítidas (móvil) el césped real se ve granulado
    mot = noise(float(rng.uniform(18, 30)), 2.0)
    mr = nt.nodes.new("ShaderNodeMapRange")
    a = float(rng.uniform(0.05, 0.4))
    mr.inputs["From Min"].default_value = 0.35
    mr.inputs["From Max"].default_value = 0.65
    mr.inputs["To Min"].default_value = 1 - a
    mr.inputs["To Max"].default_value = 1 + a
    nt.links.new(mot.outputs["Fac"], mr.inputs["Value"])
    mc = nt.nodes.new("ShaderNodeCombineColor")
    for i in range(3):
        nt.links.new(mr.outputs["Result"], mc.inputs[i])
    col = mixc(col, mc.outputs[0], 1.0, "MULTIPLY")
    nt.links.new(col, bsdf.inputs["Base Color"])
    # brillo de fibra a contraluz y relieve de fibra. Poco: con especular 0,3–0,6 y sheen 0,05–0,2, en ángulo rasante
    # el campo reflejaba el cielo y salía turquesa y lavado (b de Lab +8 frente a +16…+24 en los vídeos reales)
    for name, v in (("Sheen Weight", _ov("sheen", float(rng.uniform(0.0, 0.06)))),
                    ("Sheen Roughness", float(rng.uniform(0.3, 0.6))),
                    ("Specular IOR Level", _ov("spec", float(rng.uniform(0.04, 0.15))))):
        try:
            bsdf.inputs[name].default_value = v
        except Exception:
            pass
    try:
        bsdf.inputs["Sheen Tint"].default_value = (0.45, 0.5, 0.2, 1)
    except Exception:
        pass
    bsdf.inputs["Roughness"].default_value = _ov("rough", float(rng.uniform(0.8, 0.95)))
    fib = noise(300.0, 1.0)
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.3
    nt.links.new(fib.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def outer_ground_material(rng):
    """Fuera del campo: hierba natural, tierra o asfalto."""
    kind = rng.choice(["hierba", "tierra", "asfalto"], p=[0.5, 0.25, 0.25])
    c = {"hierba": (0.06, 0.1, 0.03), "tierra": (0.2, 0.15, 0.09), "asfalto": (0.09, 0.09, 0.09)}[str(kind)]
    m = new_material("outer", tuple(np.array(c) * rng.uniform(0.7, 1.3)), 0.95)
    nt = m.node_tree
    tc = nt.nodes.new("ShaderNodeTexCoord")
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 0.2
    nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (*(np.array(c) * 0.6), 1)
    ramp.color_ramp.elements[1].color = (*(np.array(c) * 1.4), 1)
    nt.links.new(nz.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], nt.nodes["Principled BSDF"].inputs["Base Color"])
    return m


def _segments_mesh(name, segs, width, z):
    """Una malla con todos los segmentos [(p0, p1)] (discontinuos ya troceados)."""
    bm = bmesh.new()
    for p0, p1 in segs:
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        L = float(np.linalg.norm(p1 - p0))
        if L < 1e-6:
            continue
        u = (p1 - p0) / L
        n = np.array([-u[1], u[0]]) * width / 2
        vs = [bm.verts.new((*(p0 - n), z)), bm.verts.new((*(p1 - n), z)),
              bm.verts.new((*(p1 + n), z)), bm.verts.new((*(p0 + n), z))]
        bm.faces.new(vs)
    return _mesh_from_bmesh(name, bm)


def _arc(c, r, a0, a1, n=24):
    t = np.linspace(a0, a1, n)
    P = np.stack([c[0] + r * np.cos(t), c[1] + r * np.sin(t)], 1)
    return list(zip(P[:-1], P[1:]))


def football_lines(L, W, cx=0.0, cy=0.0, rot=False):
    """Campo de fútbol (L × W) centrado en (cx, cy); rot: girado 90° (campos pequeños de través)."""
    hl, hw = L / 2, W / 2
    S = [((-hl, -hw), (hl, -hw)), ((-hl, hw), (hl, hw)), ((-hl, -hw), (-hl, hw)), ((hl, -hw), (hl, hw)),
         ((0, -hw), (0, hw))]
    S += _arc((0, 0), min(9.15, W * 0.15), 0, 2 * math.pi, 32)
    for s in (-1, 1):
        a_d, a_w = min(16.5, L * 0.16), min(20.16, W * 0.3)
        g_d, g_w = a_d / 3, a_w * 0.45
        for d, w in ((a_d, a_w), (g_d, g_w)):
            x = s * (hl - d)
            S += [((s * hl, -w), (x, -w)), ((s * hl, w), (x, w)), ((x, -w), (x, w))]
    out = []
    for p0, p1 in S:
        p0, p1 = np.array(p0, float), np.array(p1, float)
        if rot:
            p0, p1 = p0[::-1] * np.array([1, -1]), p1[::-1] * np.array([1, -1])
        out.append((p0 + (cx, cy), p1 + (cx, cy)))
    return out


LINE_COLORS = [(0.03, 0.12, 0.55), (0.75, 0.3, 0.03), (0.8, 0.7, 0.05), (0.7, 0.7, 0.68), (0.55, 0.05, 0.05)]


def line_material(name, color, rng, mezcla=1.0):
    """Pintura de línea sobre césped artificial, vista de lejos: poco reflectante (la fibra verde asoma entre la
    pintura), mate, con el mismo grano que el césped y tramos gastados que tiran al verde. `mezcla` < 1 apaga los
    colores hacia el césped. En los vídeos reales la línea es solo 13–23 puntos de L más clara que el césped y las de
    color casi no tienen color de más (dC 4–7); con blanco al 85 % y colores puros salían 44 y 28."""
    m = bpy.data.materials.new(name)
    try:
        m.use_nodes = True
    except Exception:
        pass
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    tc = nt.nodes.new("ShaderNodeTexCoord")
    verde = np.array([0.035, 0.07, 0.012])
    c = np.asarray(color, float)
    c = verde + mezcla * (c - verde)

    def ruido(scale, detail, lo, hi, a0, a1):
        n = nt.nodes.new("ShaderNodeTexNoise")
        n.inputs["Scale"].default_value = scale
        n.inputs["Detail"].default_value = detail
        nt.links.new(tc.outputs["Object"], n.inputs["Vector"])
        r = nt.nodes.new("ShaderNodeMapRange")
        r.inputs["From Min"].default_value, r.inputs["From Max"].default_value = lo, hi
        r.inputs["To Min"].default_value, r.inputs["To Max"].default_value = a0, a1
        nt.links.new(n.outputs["Fac"], r.inputs["Value"])
        return r.outputs["Result"]

    g = float(rng.uniform(0.15, 0.35))
    grano = ruido(float(rng.uniform(4, 10)), 6.0, 0.3, 0.7, 1 - g, 1 + g)
    gasto = ruido(float(rng.uniform(0.3, 1.5)), 4.0, float(rng.uniform(0.45, 0.6)), 0.75, 0.0, float(rng.uniform(0.2, 0.7)))
    mx = nt.nodes.new("ShaderNodeMix")
    mx.data_type = "RGBA"
    nt.links.new(gasto, mx.inputs["Factor"])
    mx.inputs[6].default_value = (*c, 1)
    mx.inputs[7].default_value = (*verde, 1)
    mul = nt.nodes.new("ShaderNodeMix")
    mul.data_type = "RGBA"
    mul.blend_type = "MULTIPLY"
    mul.inputs["Factor"].default_value = 1.0
    nt.links.new(mx.outputs[2], mul.inputs[6])
    gc = nt.nodes.new("ShaderNodeCombineColor")
    for i in range(3):
        nt.links.new(grano, gc.inputs[i])
    nt.links.new(gc.outputs[0], mul.inputs[7])
    nt.links.new(mul.outputs[2], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.92
    try:
        bsdf.inputs["Specular IOR Level"].default_value = 0.1
    except Exception:
        pass
    return m


def blanco_linea(rng):
    """Blanco de las líneas de rugby: albedo 0,25–0,45, cálido (crema) y con 10–30 % de verde de la fibra que asoma
    entre la pintura (en el vídeo real la línea no es gris neutro)."""
    w = float(rng.uniform(0.25, 0.45)) * np.array([1.0, 0.97, float(rng.uniform(0.8, 0.92))])
    k = float(rng.uniform(0.1, 0.3))
    return tuple((1 - k) * w + k * np.array([0.035, 0.07, 0.012]))


def multisport_lines(coll, pitch, rng, rng_mat=None):
    """Líneas de otros deportes encima del campo (el campo real es de fútbol y rugby): un campo de fútbol grande y, a
    veces, dos de fútbol 7 de través; cada juego de un color, apagado. rng_mat: generador para los materiales (aparte,
    para no cambiar los demás sorteos de la escena)."""
    rng_mat = rng if rng_mat is None else rng_mat
    cols = rng.permutation(len(LINE_COLORS))
    hl, hw = pitch.hl + pitch.in_goal * rng.uniform(0, 0.6), pitch.hw * rng.uniform(0.9, 1.0)
    sets = [football_lines(2 * hl * rng.uniform(0.9, 1.0), 2 * hw * rng.uniform(0.92, 1.0))]
    if rng.random() < 0.5:
        for s in (-1, 1):
            sets.append(football_lines(2 * hw * 0.95, rng.uniform(35, 45), cx=s * hl / 2, rot=True))
    for k, segs in enumerate(sets):
        c = np.array(LINE_COLORS[int(cols[k % len(cols)])]) * rng.uniform(0.8, 1.1)
        me = _segments_mesh(f"lines_fut{k}", segs, 0.1, 0.003 + 0.0005 * k)
        if min(LINE_COLORS[int(cols[k % len(cols)])]) > 0.5:          # blanco: como las de rugby
            mat = line_material(f"lines_fut{k}", blanco_linea(rng_mat), rng_mat)
        else:
            # de color: oscuras y casi del color del césped (en el real, la azul apenas se distingue)
            mat = line_material(f"lines_fut{k}", np.clip(c, 0, 1) * 0.7, rng_mat,
                                mezcla=float(rng_mat.uniform(0.1, 0.25)))
        add_obj(f"LinesFut{k}", me, coll, mat=mat)


# ----------------------------------------------------------------------------- vallas, focos, porterías


def net_material(rng, alpha):
    m = bpy.data.materials.new("Net")
    try:
        m.use_nodes = True
    except Exception:
        pass
    nt = m.node_tree
    out = nt.nodes["Material Output"]
    bsdf = nt.nodes["Principled BSDF"]
    g = float(rng.uniform(0.02, 0.1))
    bsdf.inputs["Base Color"].default_value = (g, g * 1.05, g, 1)
    bsdf.inputs["Roughness"].default_value = 0.5
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    mix.inputs["Fac"].default_value = alpha
    nt.links.new(tr.outputs[0], mix.inputs[1])
    nt.links.new(bsdf.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    return m


def fence(coll, p0, p1, height, rng, post_mat, net_mat, spacing=3.0):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    L = float(np.linalg.norm(p1 - p0))
    u = (p1 - p0) / L
    for t in np.arange(0, L + 0.01, spacing):
        q = p0 + u * t
        add_obj("fpost", mesh_cylinder("fpost", 0.04, 0.04, height, segs=6, top_origin=False), coll,
                loc=(q[0], q[1], 0), mat=post_mat)
    if net_mat is not None:
        o = add_obj("fnet", mesh_box("fnet", L, 0.01, height, origin=(0, 0, height / 2)), coll,
                    loc=(*((p0 + p1) / 2), 0), mat=net_mat)
        o.rotation_euler = (0, 0, math.atan2(u[1], u[0]))


def floodlight(coll, x, y, h, rng, mat, head_mat):
    add_obj("mast", mesh_cylinder("mast", 0.18, 0.28, h, segs=8, top_origin=False), coll, loc=(x, y, 0), mat=mat)
    head = add_obj("lamps", mesh_box("lamps", 2.4, 0.4, 1.4), coll, loc=(x, y, h + 0.4), mat=head_mat)
    head.rotation_euler = (math.radians(rng.uniform(10, 25)), 0, math.atan2(-y, -x) + math.pi / 2)


def football_goal(coll, x, y, heading, w, h, mat, net_mat):
    """Portería (dos postes, larguero y red) mirando hacia `heading` (rad)."""
    c, s = math.cos(heading), math.sin(heading)
    px, py = -s, c                                   # dirección del larguero
    for k in (-1, 1):
        add_obj("gpost", mesh_cylinder("gpost", 0.06, 0.06, h, segs=8, top_origin=False), coll,
                loc=(x + k * px * w / 2, y + k * py * w / 2, 0), mat=mat)
    bar = add_obj("gbar", mesh_cylinder("gbar", 0.06, 0.06, w, segs=8, top_origin=False), coll,
                  loc=(x - px * w / 2, y - py * w / 2, h), mat=mat)
    bar.rotation_euler = (-math.pi / 2, 0, math.atan2(py, px) - math.pi / 2)
    d = 1.5
    net = add_obj("gnet", mesh_box("gnet", d, w, h, origin=(-d / 2, 0, h / 2)), coll, loc=(x, y, 0), mat=net_mat)
    net.rotation_euler = (0, 0, heading)


def build_surroundings_veo(coll, pitch, rng, cam_side, sol=None, dos_bandas=False):
    """Instalación deportiva: valla alta en los fondos y en la banda lejana (en la de la cámara, solo postes y
    barandilla baja), torres de focos y porterías de fútbol
    (los edificios y árboles los pone el HDRI).
    dos_bandas: hay una cámara en cada banda; las dos llevan barandilla baja (una red entre una cámara y el campo
    taparía a todos en el índice de objetos)."""
    hl, hw = pitch.hl + pitch.in_goal, pitch.hw
    gx, gy = hl + rng.uniform(2, 6), hw + rng.uniform(3, 7)
    # suelo exterior solo hasta unos metros tras la valla: más allá se ve el suelo del propio HDRI (si el plano llega al
    # horizonte, se ve como una franja lisa detrás de la valla)
    ext = float(rng.uniform(6, 15))
    add_obj("Outer", mesh_box("outer", 2 * (gx + ext), 2 * (gy + ext), 0.02, origin=(0, 0, -0.03)), coll,
            mat=outer_ground_material(rng))
    g = bpy.data.objects.get("Ground")          # el césped artificial llega hasta la valla (más 1 m)
    if g is not None:
        g.scale = ((2 * gx + 2) / 260, (2 * gy + 2) / 200, 1)
    post_mat = new_material("fence_post", tuple([rng.uniform(0.25, 0.55)] * 3), 0.4, metallic=0.6)
    net_mat = net_material(rng, float(rng.uniform(0.04, 0.14)))
    fh = float(rng.uniform(4, 7))
    far = -cam_side
    if not dos_bandas:
        fence(coll, (-gx, far * gy), (gx, far * gy), fh, rng, post_mat, net_mat)
    for s in (-1, 1):
        fence(coll, (s * gx, -gy), (s * gx, gy), fh + rng.uniform(0, 3), rng, post_mat, net_mat)
    # lado de la cámara: barandilla baja (detrás de la cámara no se ve)
    for lado in ((cam_side, far) if dos_bandas else (cam_side,)):
        fence(coll, (-gx, lado * gy), (gx, lado * gy), 1.1, rng, post_mat, None, spacing=2.5)
        rail = add_obj("rail", mesh_box("rail", 2 * gx, 0.05, 0.05), coll, loc=(0, lado * gy, 1.1), mat=post_mat)
        rail.hide_render = rng.random() < 0.3
    # torres de focos
    mast_mat = new_material("mast", tuple([rng.uniform(0.4, 0.7)] * 3), 0.5, metallic=0.5)
    head_mat = new_material("lamp_head", (0.15, 0.15, 0.16), 0.4, metallic=0.4)
    n = int(rng.choice([4, 6]))
    xs = np.linspace(-gx, gx, n // 2)
    for x in xs:
        for s in (-1, 1):
            floodlight(coll, x, s * (gy + rng.uniform(0.5, 3)), float(rng.uniform(14, 22)), rng, mast_mat, head_mat)
    # porterías de fútbol en los fondos y algunas pequeñas apoyadas en la valla lejana
    gm = new_material("goal", (0.85, 0.85, 0.85), 0.4)
    gnet = net_material(rng, 0.08)
    for s in (-1, 1):
        football_goal(coll, s * (gx - rng.uniform(0.5, 2.5)), rng.uniform(-8, 8), math.pi if s > 0 else 0.0,
                      7.32, 2.44, gm, gnet)
    # (con una cámara en cada banda no: su red quedaría entre la cámara B y el campo)
    for _ in range(0 if dos_bandas else int(rng.integers(0, 4))):
        football_goal(coll, rng.uniform(-hl, hl), far * (gy - 1.0), math.pi / 2 * (-far), 5.0, 2.0, gm, gnet)
    out = {"valla_alto": fh, "valla_x": gx, "valla_y": gy}
    if sol is not None:
        out["sombras"] = sombras_lejanas(coll, np.random.default_rng(int(rng.integers(1 << 31))), sol, gx, gy)
    return out


def _arbol(coll, x, y, h, rng, mat, nombre):
    """Copa irregular (varias esferas) sobre un tronco: solo para la sombra."""
    obs = [add_obj(f"{nombre}_tronco", mesh_cylinder("tronco", 0.25, 0.2, h * 0.5, top_origin=False), coll,
                   loc=(x, y, 0), mat=mat)]
    r0 = h * rng.uniform(0.2, 0.32)
    for _ in range(int(rng.integers(4, 9))):
        r = r0 * rng.uniform(0.5, 1.0)
        c = (x + rng.normal(0, r0 * 0.6), y + rng.normal(0, r0 * 0.6), h - r0 + rng.normal(0, r0 * 0.4))
        obs.append(add_obj(f"{nombre}_copa", mesh_sphere("copa", r, segs=10, rings=6), coll, loc=c, mat=mat))
    return obs


def sombras_lejanas(coll, rng, sol, gx, gy):
    """Árboles y edificios fuera de la instalación que, con el sol bajo, dejan sombras grandes sobre el campo (como
    en el clip real de la Veo). La cámara no los ve (el fondo es el del HDRI): solo dan sombra. Se colocan hacia el
    sol desde un punto del campo, a la distancia a la que su sombra llega a él."""
    elev = float(sol.get("sol_elev", 90.0))
    d = np.asarray(sol.get("sol_dir", (0, 0, 1)), float)
    # solo con sol directo (en los atardeceres con bruma el HDRI no tiene sol: pico < 100)
    if sol.get("luz") == "nublado" or sol.get("sol_pico", 1e4) < 300 or elev > 45 or elev < 2 or rng.random() < 0.25:
        return 0
    u = d[:2] / max(np.linalg.norm(d[:2]), 1e-6)            # hacia el sol, en el suelo
    t = math.tan(math.radians(max(elev, 4.0)))
    mat = new_material("sombra", (0.1, 0.12, 0.08), 0.9)
    obs = []
    for k in range(int(rng.integers(1, 5))):
        T = np.array([rng.uniform(-gx, gx), rng.uniform(-gy, gy)])
        # salir de la instalación caminando hacia el sol
        sx = (gx + 3 - np.sign(u[0]) * T[0]) / abs(u[0]) if abs(u[0]) > 1e-3 else np.inf
        sy = (gy + 3 - np.sign(u[1]) * T[1]) / abs(u[1]) if abs(u[1]) > 1e-3 else np.inf
        dist = min(sx, sy) + rng.uniform(0, 12)
        if rng.random() < 0.6:                                 # fila de árboles
            h = float(np.clip(dist * t * rng.uniform(1.0, 1.3), 6, 25))
            if h / t < dist * 0.8:
                continue
            P = T + u * dist
            w = np.array([-u[1], u[0]])
            for j in range(int(rng.integers(2, 7))):
                q = P + w * (j - 2) * rng.uniform(4, 8)
                obs += _arbol(coll, q[0], q[1], h * rng.uniform(0.8, 1.1), rng, mat, f"sombra{k}_{j}")
        else:                                                  # edificio o grada
            h = float(np.clip(dist * t * rng.uniform(1.0, 1.4), 5, 25))
            if h / t < dist * 0.8:
                continue
            P = T + u * (dist + 5)
            L = float(rng.uniform(15, 50))
            o = add_obj(f"sombra{k}_edif", mesh_box("edif", L, 10, h, origin=(0, 0, h / 2)), coll,
                        loc=(P[0], P[1], 0), mat=mat)
            o.rotation_euler = (0, 0, math.atan2(u[1], u[0]) + math.pi / 2 + rng.normal(0, 0.3))
            obs.append(o)
    for o in obs:
        o.visible_camera = False
        o.visible_glossy = False
        o.visible_transmission = False
        o.pass_index = 0
    return len(obs)


# ----------------------------------------------------------------------------- gente en la banda


def bystander_kits(rng, kits):
    """Chándales y chaquetas oscuras, además de las equipaciones de los equipos (suplentes)."""
    from .humans import kit_materials_rest
    out = []
    for k in range(3):
        c = np.array(rng.choice([(0.02, 0.02, 0.03), (0.05, 0.07, 0.2), (0.2, 0.2, 0.22), (0.5, 0.05, 0.05),
                                 (0.85, 0.85, 0.85)])) * rng.uniform(0.8, 1.2)
        c = tuple(np.clip(c, 0, 1))
        dark = (0.03, 0.03, 0.04)
        kit = Kit(c, c, "liso", dark, dark, (0.9, 0.9, 0.9))
        kit.mats = {"shirt": new_material(f"by_shirt{k}", c, 0.8), "shorts": new_material(f"by_sh{k}", dark, 0.8),
                    "socks": new_material(f"by_so{k}", dark, 0.8), "number": new_material(f"by_n{k}", (0.9,) * 3)}
        out.append(kit)
    kit_materials_rest(out)
    return out + list(kits)


def build_bystanders(coll, pitch, rng, kits, cam_side, cam_x=0.0, n=None, cam_b_x=None):
    """Gente de pie en las bandas (sobre todo en la de la cámara): suplentes, entrenadores, público. No son agentes:
    `pass_index` 0, sin etiqueta. cam_b_x: hay otra cámara en la banda lejana, a esa x; la gente de esa banda se pone a
    12–40 m de ella, como en la de la cámara (no delante)."""
    from .humans import RealCharacter, ensure_mpfb, skin_material
    from .build import HAIR, SKIN_TONES
    from rucksim.tactical.enums import Pose
    n = int(rng.integers(3, 15) if n is None else n)
    if n == 0:
        return []
    HS = ensure_mpfb()
    skin = [skin_material(f"by_skin{k}", c) for k, c in enumerate(SKIN_TONES)]
    hair = [new_material(f"by_hair{k}", c, 0.75) for k, c in enumerate(HAIR)]
    eye = new_material("by_eye", (0.55, 0.5, 0.45), 0.3)
    bk = bystander_kits(rng, kits)
    hl, hw = pitch.hl + pitch.in_goal, pitch.hw
    out = []
    # grupos: banda de la cámara a 12–40 m de ella (se ven cuando la cámara gira hacia un fondo), banda lejana y fondos
    groups = []
    for _ in range(int(rng.integers(1, 4))):
        r = rng.random()
        if r < 0.5:
            groups.append(("banda", cam_x + rng.choice([-1, 1]) * rng.uniform(12, 40), cam_side))
        elif r < 0.8:
            if cam_b_x is None:
                groups.append(("banda", rng.uniform(-hl * 0.8, hl * 0.8), -cam_side))
            else:
                groups.append(("banda", cam_b_x + rng.choice([-1, 1]) * rng.uniform(12, 40), -cam_side))
        else:
            groups.append(("fondo", rng.choice([-1, 1]) * (hl + rng.uniform(1, 4)), rng.uniform(-hw * 0.8, hw * 0.8)))
    for k in range(n):
        kind, ga, gb = groups[int(rng.integers(0, len(groups)))]
        if kind == "banda":
            x, side = ga + rng.normal(0, 4), gb
            y = side * (hw + rng.uniform(0.8, 3.5))
            heading = math.atan2(-side, 0.0) + rng.normal(0, 0.5)
        else:
            x, y = ga + np.sign(ga) * rng.uniform(0, 2), gb + rng.normal(0, 3)
            heading = math.atan2(0.0, -np.sign(ga)) + rng.normal(0, 0.5)
        agent = {"id": -1, "team": -1, "number": 0, "kind": int(Kind.REFEREE), "height": float(rng.uniform(1.6, 1.95)),
                 "build": float(rng.uniform(0, 1))}
        from . import aspecto as A
        ch = RealCharacter(HS, coll, agent, bk[int(rng.integers(0, len(bk)))], rng, skin, hair, eye,
                           detalle=A.disponible())
        for m in ch.meshes:
            m.pass_index = 0
        ch.set_pose(int(Pose.UPRIGHT), 0.0, 1 / 30, np.array([x, y, 0.0]), heading)
        out.append([round(float(x), 2), round(float(y), 2)])
    return out
