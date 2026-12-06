"""Construcción de la escena en Blender (bpy 5.x): campo, entorno, luz, jugadores y cámara.

Todo procedural y sin assets externos (licencia limpia). Los jugadores son maniquíes articulados
con primitivas (tronco, cabeza, brazos, piernas, botas) y equipación procedural con dorsal.
"""
from __future__ import annotations

import math
from pathlib import Path
from dataclasses import dataclass, field

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

from ..pitch import Pitch
from ..tactical.enums import Kind, Pose

# ----------------------------------------------------------------------------- utilidades


def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    return bpy.context.scene


def new_material(name, color, roughness=0.6, metallic=0.0, emission=None):
    m = bpy.data.materials.new(name)
    try:
        m.use_nodes = True
    except Exception:
        pass
    bsdf = m.node_tree.nodes.get("Principled BSDF") or m.node_tree.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    m.diffuse_color = (*color, 1.0)
    return m


def _mesh_from_bmesh(name, bm):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    return me


def mesh_cylinder(name, r1, r2, length, segs=12, top_origin=True, sx=1.0):
    """Cilindro/cono a lo largo de z con el origen arriba (para colgar de una articulación)."""
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=segs, radius1=r2, radius2=r1, depth=length)
    off = -length / 2 if top_origin else length / 2
    for v in bm.verts:
        v.co.z += off
        v.co.x *= sx
    return _mesh_from_bmesh(name, bm)


def mesh_sphere(name, r, sx=1.0, sy=1.0, sz=1.0, segs=12, rings=8, z0=0.0):
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=segs, v_segments=rings, radius=r)
    for v in bm.verts:
        v.co.x *= sx
        v.co.y *= sy
        v.co.z = v.co.z * sz + z0
    return _mesh_from_bmesh(name, bm)


def mesh_box(name, sx, sy, sz, origin=(0, 0, 0)):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        v.co.x = v.co.x * sx + origin[0]
        v.co.y = v.co.y * sy + origin[1]
        v.co.z = v.co.z * sz + origin[2]
    me = _mesh_from_bmesh(name, bm)
    for p in me.polygons:
        p.use_smooth = False
    return me


def add_obj(name, data, coll, parent=None, loc=(0, 0, 0), mat=None):
    o = bpy.data.objects.new(name, data)
    coll.objects.link(o)
    if parent is not None:
        o.parent = parent
    o.location = loc
    if mat is not None and data is not None and hasattr(data, "materials"):
        data.materials.append(mat)
    return o


# ----------------------------------------------------------------------------- render


def _enable_gpu():
    """Activa Cycles en GPU (OptiX o CUDA). Devuelve el tipo usado o None si no hay GPU."""
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
    except Exception:
        return None
    for dev_type in ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"):
        try:
            prefs.compute_device_type = dev_type
            prefs.get_devices()
        except Exception:
            continue
        gpus = [d for d in prefs.devices if d.type == dev_type]
        if gpus:
            for d in prefs.devices:
                d.use = d.type == dev_type
            return dev_type
    return None


def setup_render(scene, width, height, fps, samples=16, use_denoise=True, device=None):
    """device: "CPU" | "GPU"; por defecto la variable de entorno RUCKSIM_RENDER_DEVICE (o CPU)."""
    import os
    scene.render.engine = "CYCLES"
    cy = scene.cycles
    device = (device or os.environ.get("RUCKSIM_RENDER_DEVICE", "CPU")).upper()
    cy.device = "CPU"
    if device == "GPU":
        kind = _enable_gpu()
        if kind:
            cy.device = "GPU"
            print(f"render en GPU ({kind})", flush=True)
        else:
            print("aviso: no hay GPU para Cycles; se renderiza en CPU", flush=True)
    cy.samples = samples
    cy.use_adaptive_sampling = True
    cy.adaptive_threshold = 0.05
    cy.max_bounces = 3
    cy.diffuse_bounces = 2
    cy.glossy_bounces = 1
    cy.transmission_bounces = 1
    cy.volume_bounces = 0
    cy.caustics_reflective = False
    cy.caustics_refractive = False
    try:
        cy.use_denoising = use_denoise
        if use_denoise:
            cy.denoiser = "OPENIMAGEDENOISE"
            if cy.device == "GPU":
                # por defecto Blender hace el denoise en CPU: con un render en GPU era el cuello de botella
                # (1080p: ~11 s/frame con la GPU al 6 %)
                cy.denoising_use_gpu = os.environ.get("RUCKSIM_DENOISE_GPU", "1") == "1"
    except Exception:
        cy.use_denoising = False
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.fps = int(round(fps))
    scene.render.use_persistent_data = True
    scene.render.film_transparent = False
    vl = scene.view_layers[0]
    vl.use_pass_object_index = True
    im = scene.render.image_settings
    try:
        im.media_type = "MULTI_LAYER_IMAGE"
    except Exception:
        pass
    im.file_format = "OPEN_EXR_MULTILAYER"
    im.color_depth = "16"
    im.exr_codec = "ZIP"
    try:
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        try:
            scene.view_settings.view_transform = "Filmic"
        except Exception:
            pass


# ----------------------------------------------------------------------------- mundo y campo


def setup_world(scene, rng, sun_elev_deg, sun_azim_deg, overcast):
    w = bpy.data.worlds.new("World")
    scene.world = w
    try:
        w.use_nodes = True
    except Exception:
        pass
    nt = w.node_tree
    bg = nt.nodes.get("Background") or nt.nodes.new("ShaderNodeBackground")
    out = nt.nodes.get("World Output") or nt.nodes.new("ShaderNodeOutputWorld")
    sky = nt.nodes.new("ShaderNodeTexSky")
    for t in ("MULTIPLE_SCATTERING", "SINGLE_SCATTERING", "HOSEK_WILKIE", "PREETHAM"):
        try:
            sky.sky_type = t
            break
        except Exception:
            continue
    for attr, val in (("sun_elevation", math.radians(sun_elev_deg)), ("sun_rotation", math.radians(sun_azim_deg)),
                      ("sun_disc", False), ("air_density", 1.0 + 2 * overcast), ("dust_density", 1.0 + 4 * overcast),
                      ("altitude", 100.0)):
        if hasattr(sky, attr):
            try:
                setattr(sky, attr, val)
            except Exception:
                pass
    if hasattr(sky, "sun_direction"):
        e, a = math.radians(sun_elev_deg), math.radians(sun_azim_deg)
        sky.sun_direction = (math.cos(e) * math.sin(a), math.cos(e) * math.cos(a), math.sin(e))
    # mezcla con gris para días nublados
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.inputs["Factor"].default_value = overcast * 0.85
    nt.links.new(sky.outputs["Color"], mix.inputs[6])
    g = 0.55 + 0.25 * rng.random()
    mix.inputs[7].default_value = (g, g, g * 1.02, 1.0)
    nt.links.new(mix.outputs[2], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = 0.35 + 0.4 * overcast
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    # sol
    ld = bpy.data.lights.new("Sun", type="SUN")
    ld.energy = 3.5 * (1 - 0.8 * overcast)
    ld.angle = math.radians(0.6 + 8 * overcast)
    ld.color = (1.0, 0.96, 0.9)
    sun = bpy.data.objects.new("Sun", ld)
    scene.collection.objects.link(sun)
    e, a = math.radians(sun_elev_deg), math.radians(sun_azim_deg)
    d = Vector((math.cos(e) * math.sin(a), math.cos(e) * math.cos(a), math.sin(e)))
    sun.rotation_euler = d.to_track_quat("Z", "Y").to_euler()


def grass_material(rng, artificial=False):
    m = bpy.data.materials.new("Grass")
    try:
        m.use_nodes = True
    except Exception:
        pass
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    tc = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 0.08
    noise.inputs["Detail"].default_value = 6.0
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
    fine = nt.nodes.new("ShaderNodeTexNoise")
    fine.inputs["Scale"].default_value = 3.0
    nt.links.new(tc.outputs["Object"], fine.inputs["Vector"])
    wave = nt.nodes.new("ShaderNodeTexWave")   # bandas de corte del césped
    wave.wave_type = "BANDS"
    wave.bands_direction = "X"
    wave.inputs["Scale"].default_value = 1.0 / float(rng.uniform(8, 14))
    wave.inputs["Distortion"].default_value = 0.0
    nt.links.new(tc.outputs["Object"], wave.inputs["Vector"])
    h = rng.uniform(0.0, 0.08)
    base = np.array([0.08 + h * 0.5, 0.22 + rng.uniform(-0.04, 0.04), 0.05])
    dark = base * rng.uniform(0.6, 0.8)
    worn = np.array([0.25, 0.2, 0.1]) if not artificial else base * 0.9
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (*dark, 1)
    ramp.color_ramp.elements[1].color = (*base, 1)
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    stripes = nt.nodes.new("ShaderNodeMix")
    stripes.data_type = "RGBA"
    stripes.blend_type = "MULTIPLY"
    stripes.inputs["Factor"].default_value = float(rng.uniform(0.05, 0.2))
    nt.links.new(ramp.outputs["Color"], stripes.inputs[6])
    nt.links.new(wave.outputs["Fac"], stripes.inputs[7])
    wornmix = nt.nodes.new("ShaderNodeMix")
    wornmix.data_type = "RGBA"
    wm = nt.nodes.new("ShaderNodeMath")
    wm.operation = "GREATER_THAN"
    wm.inputs[1].default_value = float(rng.uniform(0.62, 0.72))
    nt.links.new(fine.outputs["Fac"], wm.inputs[0])
    nt.links.new(wm.outputs[0], wornmix.inputs["Factor"])
    nt.links.new(stripes.outputs[2], wornmix.inputs[6])
    wornmix.inputs[7].default_value = (*worn, 1)
    nt.links.new(wornmix.outputs[2], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.95
    try:
        bsdf.inputs["Specular IOR Level"].default_value = 0.2
    except Exception:
        pass
    return m


def build_pitch(coll, pitch: Pitch, rng, artificial_p=0.15, material=None):
    gm = material or grass_material(rng, artificial=rng.random() < artificial_p)
    add_obj("Ground", mesh_box("ground", 260, 200, 0.02, origin=(0, 0, -0.01)), coll, mat=gm)
    # líneas: una sola malla con todos los segmentos (discontinuas troceadas)
    bm = bmesh.new()
    lw = 0.1
    for sg in pitch.line_segments():
        p0, p1 = sg["p0"], sg["p1"]
        L = float(np.linalg.norm(p1 - p0))
        u = (p1 - p0) / L
        n = np.array([-u[1], u[0]]) * lw / 2
        pieces = [(0.0, L)]
        if sg["dashed"]:
            pieces = [(s, min(s + 2.0, L)) for s in np.arange(0, L, 4.0)]
        for a, b in pieces:
            q0, q1 = p0 + u * a, p0 + u * b
            vs = [bm.verts.new((*(q0 - n), 0.004)), bm.verts.new((*(q1 - n), 0.004)),
                  bm.verts.new((*(q1 + n), 0.004)), bm.verts.new((*(q0 + n), 0.004))]
            bm.faces.new(vs)
    lm = new_material("Lines", (0.85, 0.85, 0.83), roughness=0.8)
    me = _mesh_from_bmesh("lines", bm)
    add_obj("Lines", me, coll, mat=lm)
    # palos en H con protectores
    pm = new_material("Posts", (0.9, 0.9, 0.9), roughness=0.4)
    pad = new_material("Pads", tuple(rng.uniform(0.05, 0.9, 3)), roughness=0.7)
    for p in pitch.posts():
        for s in (-1, 1):
            add_obj("post", mesh_cylinder("post", 0.08, 0.08, p["height"], top_origin=False), coll,
                    loc=(p["x"], s * p["half_gap"], 0), mat=pm)
            add_obj("pad", mesh_cylinder("pad", 0.3, 0.3, 2.0, top_origin=False), coll,
                    loc=(p["x"], s * p["half_gap"], 0), mat=pad)
        bar = mesh_cylinder("bar", 0.07, 0.07, 2 * p["half_gap"], top_origin=False)
        o = add_obj("bar", bar, coll, loc=(p["x"], -p["half_gap"], p["crossbar"]), mat=pm)
        o.rotation_euler = (-math.pi / 2, 0, 0)


def build_surroundings(coll, pitch: Pitch, rng):
    hw, hl = pitch.hw, pitch.hl + pitch.in_goal
    # vallas publicitarias a lo largo de las bandas y fondos
    for s in (-1, 1):
        x = -hl - 6
        while x < hl + 6:
            L = float(rng.uniform(4, 9))
            col = tuple(rng.uniform(0.05, 0.95, 3))
            add_obj("board", mesh_box("board", L, 0.08, 1.0, origin=(0, 0, 0.5)), coll,
                    loc=(x + L / 2, s * (hw + rng.uniform(4.5, 6.5)), 0), mat=new_material("board", col, 0.5))
            x += L + float(rng.uniform(0, 1.5))
    # árboles y edificios lejanos
    tm = [new_material(f"tree{k}", (0.05 + 0.08 * rng.random(), 0.15 + 0.15 * rng.random(), 0.05), 0.9)
          for k in range(3)]
    trunk = new_material("trunk", (0.2, 0.13, 0.07), 0.9)
    for _ in range(int(rng.integers(15, 40))):
        side = rng.choice([-1, 1])
        if rng.random() < 0.7:
            x, y = rng.uniform(-hl - 20, hl + 20), side * (hw + rng.uniform(14, 45))
        else:
            x, y = side * (hl + rng.uniform(12, 30)), rng.uniform(-hw - 20, hw + 20)
        h = float(rng.uniform(6, 16))
        add_obj("trunk", mesh_cylinder("trunk", 0.25, 0.3, h * 0.4, segs=8, top_origin=False), coll,
                loc=(x, y, 0), mat=trunk)
        add_obj("crown", mesh_sphere("crown", h * 0.3, sz=1.2, segs=10, rings=6), coll,
                loc=(x, y, h * 0.65), mat=tm[int(rng.integers(0, 3))])
    for _ in range(int(rng.integers(3, 9))):
        side = rng.choice([-1, 1])
        x, y = rng.uniform(-hl - 40, hl + 40), side * (hw + rng.uniform(50, 90))
        w, d, h = rng.uniform(10, 40), rng.uniform(8, 20), rng.uniform(5, 18)
        col = tuple(rng.uniform(0.3, 0.85, 3))
        add_obj("bld", mesh_box("bld", w, d, h, origin=(0, 0, h / 2)), coll, loc=(x, y, 0),
                mat=new_material("bld", col, 0.8))
    # público en la banda lejana (distractores)
    skin = new_material("crowd_skin", (0.6, 0.42, 0.32), 0.6)
    for _ in range(int(rng.integers(8, 40))):
        x = rng.uniform(-hl, hl)
        y = hw + rng.uniform(6.8, 10.0)
        col = tuple(rng.uniform(0.05, 0.9, 3))
        body = add_obj("fan", mesh_cylinder("fan", 0.2, 0.22, 1.45, segs=8, top_origin=False), coll,
                       loc=(x, y, 0), mat=new_material("fan", col, 0.8))
        add_obj("fanh", mesh_sphere("fanh", 0.11, segs=8, rings=6), coll, parent=body, loc=(0, 0, 1.6), mat=skin)


# ----------------------------------------------------------------------------- equipaciones

SKIN_TONES = [(0.85, 0.65, 0.52), (0.75, 0.55, 0.42), (0.6, 0.42, 0.3), (0.42, 0.28, 0.18), (0.28, 0.18, 0.12)]
HAIR = [(0.05, 0.04, 0.03), (0.15, 0.09, 0.05), (0.35, 0.22, 0.1), (0.6, 0.48, 0.3), (0.12, 0.12, 0.12)]


@dataclass
class Kit:
    shirt: tuple
    shirt2: tuple
    pattern: str              # liso | aros | mitades | rayas
    shorts: tuple
    socks: tuple
    number: tuple
    mats: dict = field(default_factory=dict)


def _rand_color(rng, dark=0.0):
    """dark: probabilidad de un color oscuro (negro, marino, granate, verde botella), como en los clubes reales."""
    if rng.random() < dark:
        c = np.array([(0.02, 0.02, 0.02), (0.02, 0.03, 0.12), (0.2, 0.01, 0.03), (0.01, 0.1, 0.04),
                      (0.08, 0.08, 0.09)][int(rng.integers(0, 5))])
        return tuple(np.clip(c * rng.uniform(0.8, 1.3) + rng.normal(0, 0.01, 3), 0, 1))
    palette = [(0.75, 0.05, 0.05), (0.05, 0.1, 0.5), (0.02, 0.02, 0.02), (0.9, 0.9, 0.9), (0.05, 0.4, 0.1),
               (0.95, 0.75, 0.05), (0.4, 0.05, 0.4), (0.05, 0.45, 0.7), (0.9, 0.35, 0.02), (0.4, 0.0, 0.05),
               (0.5, 0.5, 0.5), (0.1, 0.6, 0.55)]
    c = np.array(palette[int(rng.integers(0, len(palette)))]) * rng.uniform(0.85, 1.1)
    return tuple(np.clip(c + rng.normal(0, 0.04, 3), 0, 1))


def _lum(c):
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def random_kits(rng, min_contrast=0.15, estilo=None):
    """estilo="real": más colores oscuros y más aros/rayas (lo habitual en clubes amateur)."""
    real = estilo == "real"
    kits = []
    while len(kits) < 2:
        shirt = _rand_color(rng, dark=0.45 if real else 0.0)
        if kits:
            d = np.linalg.norm(np.array(shirt) - np.array(kits[0].shirt))
            if d < min_contrast * 3:
                continue
        pattern = rng.choice(["liso", "aros", "aros", "rayas", "mitades"] if real else
                             ["liso", "liso", "aros", "mitades", "rayas"])
        shirt2 = _rand_color(rng, dark=0.45 if real else 0.0)
        shorts = rng.choice([shirt, (0.9, 0.9, 0.9), (0.02, 0.02, 0.02), shirt2])
        socks = rng.choice([shirt, shirt2, (0.02, 0.02, 0.02)])
        number = (0.95, 0.95, 0.95) if _lum(shirt) < 0.4 else (0.02, 0.02, 0.02)
        kits.append(Kit(tuple(shirt), tuple(shirt2), str(pattern), tuple(shorts), tuple(socks), number))
    for k, kit in enumerate(kits):
        kit.mats = {"shirt": shirt_material(f"shirt{k}", kit), "shorts": new_material(f"shorts{k}", kit.shorts, 0.7),
                    "socks": new_material(f"socks{k}", kit.socks, 0.8), "number": new_material(f"num{k}", kit.number, 0.6)}
    return kits


def referee_kit(rng, kits):
    while True:
        c = _rand_color(rng)
        if all(np.linalg.norm(np.array(c) - np.array(k.shirt)) > 0.5 for k in kits):
            break
    kit = Kit(c, c, "liso", (0.02, 0.02, 0.02), (0.02, 0.02, 0.02), (0.9, 0.9, 0.9))
    kit.mats = {"shirt": new_material("ref_shirt", c, 0.6), "shorts": new_material("ref_shorts", kit.shorts, 0.7),
                "socks": new_material("ref_socks", kit.socks, 0.8), "number": new_material("ref_num", kit.number)}
    return kit


def shirt_material(name, kit: Kit):
    m = new_material(name, kit.shirt, roughness=0.65)
    if kit.pattern == "liso":
        return m
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep.inputs[0])
    math_n = nt.nodes.new("ShaderNodeMath")
    if kit.pattern == "aros":       # aros horizontales (en z del tronco)
        math_n.operation = "SINE"
        mul = nt.nodes.new("ShaderNodeMath")
        mul.operation = "MULTIPLY"
        mul.inputs[1].default_value = 2 * math.pi / 0.16
        nt.links.new(sep.outputs["Z"], mul.inputs[0])
        nt.links.new(mul.outputs[0], math_n.inputs[0])
    elif kit.pattern == "rayas":    # rayas verticales
        math_n.operation = "SINE"
        mul = nt.nodes.new("ShaderNodeMath")
        mul.operation = "MULTIPLY"
        mul.inputs[1].default_value = 2 * math.pi / 0.12
        nt.links.new(sep.outputs["Y"], mul.inputs[0])
        nt.links.new(mul.outputs[0], math_n.inputs[0])
    else:                           # mitades (izquierda/derecha)
        math_n.operation = "SIGN"
        nt.links.new(sep.outputs["Y"], math_n.inputs[0])
    gt = nt.nodes.new("ShaderNodeMath")
    gt.operation = "GREATER_THAN"
    gt.inputs[1].default_value = 0.0
    nt.links.new(math_n.outputs[0], gt.inputs[0])
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    nt.links.new(gt.outputs[0], mix.inputs["Factor"])
    mix.inputs[6].default_value = (*kit.shirt, 1)
    mix.inputs[7].default_value = (*kit.shirt2, 1)
    nt.links.new(mix.outputs[2], bsdf.inputs["Base Color"])
    return m


# ----------------------------------------------------------------------------- jugadores


class Character:
    """Maniquí articulado. Sistema local: x delante, y izquierda, z arriba; origen en los pies."""

    def __init__(self, coll, agent: dict, kit: Kit, rng, skin_mats, hair_mats):
        self.id = agent["id"]
        self.agent = agent
        s = agent["height"] / 1.85
        wb = 1.0 + 0.25 * agent["build"]
        self.s = s
        pidx = self.id + 1
        self.meshes = []
        skin = skin_mats[int(rng.integers(0, len(skin_mats)))]
        hair = hair_mats[int(rng.integers(0, len(hair_mats)))]
        boots = new_material(f"boots{self.id}", tuple(rng.choice([(0.02, 0.02, 0.02), (0.9, 0.9, 0.9),
                                                                   tuple(rng.uniform(0, 1, 3))])), 0.4)
        nm = f"p{self.id}"

        def M(name, data, parent, loc=(0, 0, 0), mat=None):
            o = add_obj(f"{nm}_{name}", data, coll, parent=parent, loc=loc, mat=mat)
            o.pass_index = pidx
            self.meshes.append(o)
            return o

        def E(name, parent, loc=(0, 0, 0)):
            return add_obj(f"{nm}_{name}", None, coll, parent=parent, loc=loc)

        self.root = E("root", None)
        self.hip_h = 0.95 * s
        self.pelvis = E("pelvis", self.root, (0, 0, self.hip_h))
        tl = 0.55 * s
        tw, td = 0.21 * s * wb, 0.13 * s * wb
        self.torso = E("torso", self.pelvis)
        M("chest", mesh_cylinder("chest", tw * 1.05, tw * 0.9, tl, top_origin=False, sx=td / tw), self.torso,
          mat=kit.mats["shirt"])
        M("hips", mesh_cylinder("hips", tw * 0.9, tw * 0.85, 0.16 * s, top_origin=True, sx=td / tw), self.torso,
          loc=(0, 0, 0.04 * s), mat=kit.mats["shorts"])
        M("neck", mesh_cylinder("neck", 0.055 * s * wb, 0.06 * s * wb, 0.1 * s, top_origin=False), self.torso,
          loc=(0, 0, tl - 0.02 * s), mat=skin)
        hr = 0.105 * s
        head = M("head", mesh_sphere("head", hr, sx=1.05, sz=1.15), self.torso, loc=(0, 0, tl + 0.06 * s + hr), mat=skin)
        if rng.random() < 0.85:
            capmat = kit.mats["shirt"] if (agent["number"] <= 8 and rng.random() < 0.3) else hair
            M("hair", mesh_sphere("hair", hr * 1.04, sx=1.05, sz=0.7, z0=hr * 0.35), head, mat=capmat)
        # dorsal en la espalda
        if agent["kind"] == Kind.PLAYER:
            cu = bpy.data.curves.new(f"{nm}_num", type="FONT")
            cu.body = str(agent["number"])
            cu.size = 0.2 * s
            cu.align_x = "CENTER"
            cu.align_y = "CENTER"
            cu.extrude = 0.003
            txt = M("num", cu, self.torso, loc=(-td - 0.008, 0, tl * 0.62), mat=kit.mats["number"])
            txt.rotation_euler = (math.pi / 2, 0, -math.pi / 2)
        # piernas
        thl, shl = 0.46 * s, 0.45 * s
        self.hips, self.knees, self.shoulders, self.elbows = [], [], [], []
        for side in (1, -1):
            hip = E(f"hip{side}", self.pelvis, (0, side * 0.1 * s * wb, 0))
            M(f"thigh{side}", mesh_cylinder("thigh", 0.085 * s * wb, 0.065 * s * wb, thl), hip, mat=kit.mats["shorts"])
            knee = E(f"knee{side}", hip, (0, 0, -thl))
            M(f"kneecap{side}", mesh_sphere("kneecap", 0.06 * s * wb), knee, mat=skin)
            M(f"shin{side}", mesh_cylinder("shin", 0.06 * s * wb, 0.045 * s * wb, shl - 0.05 * s), knee,
              mat=kit.mats["socks"])
            M(f"boot{side}", mesh_box("boot", 0.26 * s, 0.09 * s, 0.07 * s, origin=(0.06 * s, 0, 0.035 * s)), knee,
              loc=(0, 0, -shl), mat=boots)
            self.hips.append(hip)
            self.knees.append(knee)
            sh = E(f"shoulder{side}", self.torso, (0, side * (tw + 0.035 * s), tl - 0.06 * s))
            M(f"uarm{side}", mesh_cylinder("uarm", 0.055 * s * wb, 0.045 * s * wb, 0.29 * s), sh, mat=kit.mats["shirt"])
            el = E(f"elbow{side}", sh, (0, 0, -0.29 * s))
            M(f"farm{side}", mesh_cylinder("farm", 0.042 * s * wb, 0.035 * s * wb, 0.27 * s), el, mat=skin)
            self.shoulders.append(sh)
            self.elbows.append(el)
        self.phase = float(rng.uniform(0, 2 * math.pi))

    def set_pose(self, pose: int, speed: float, dt: float, pos3, heading: float, vel_dir=None):
        a = min(speed / 8.0, 1.0)
        self.phase += 2 * math.pi * speed * dt / (1.2 + 0.35 * speed)
        ph = self.phase
        hip_y = [0.0, 0.0]
        knee_y = [0.0, 0.0]
        sh_y = [0.0, 0.0]
        sh_x = [0.0, 0.0]
        el_y = [0.0, 0.0]
        pelvis_z = self.hip_h
        lean = 0.0
        root_rot = (0.0, 0.0, heading)
        root_off = np.zeros(3)
        if pose == Pose.UPRIGHT or pose == Pose.LIFTED:
            if speed > 0.3:
                A = math.radians(12 + 38 * a)
                for k, sgn in enumerate((1, -1)):
                    swing = sgn * math.sin(ph)
                    hip_y[k] = -A * swing
                    knee_y[k] = math.radians(8 + (20 + 60 * a) * max(0.0, math.cos(ph + (0 if sgn > 0 else math.pi))))
                    sh_y[k] = A * 0.8 * swing
                    el_y[k] = -math.radians(15 + 60 * a)
                    sh_x[k] = sgn * math.radians(6)
                lean = math.radians(3 + 14 * a)
                pelvis_z = self.hip_h - 0.03 * self.s * a + 0.02 * self.s * abs(math.sin(ph))
            else:
                sh_x = [math.radians(8), -math.radians(8)]
                el_y = [-math.radians(10)] * 2
            if pose == Pose.LIFTED:
                sh_y = [-math.radians(165)] * 2
                el_y = [0.0, 0.0]
                lean = 0.0
        elif pose == Pose.BENT:
            lean = math.radians(65)
            pelvis_z = self.hip_h * 0.82
            hip_y = [math.radians(-45), math.radians(-30)]
            knee_y = [math.radians(55), math.radians(45)]
            sh_y = [math.radians(-80), math.radians(-70)]
            el_y = [-math.radians(30)] * 2
            sh_x = [math.radians(25), -math.radians(25)]
        elif pose == Pose.SCRUM:
            lean = math.radians(82)
            pelvis_z = self.hip_h * 0.78
            hip_y = [math.radians(-35), math.radians(-20)]
            knee_y = [math.radians(50), math.radians(35)]
            sh_y = [math.radians(-75), math.radians(-75)]
            sh_x = [math.radians(45), -math.radians(45)]
            el_y = [-math.radians(20)] * 2
        elif pose == Pose.CROUCH:
            lean = math.radians(35)
            pelvis_z = self.hip_h * 0.55
            hip_y = [math.radians(-95), math.radians(-85)]
            knee_y = [math.radians(120), math.radians(110)]
            sh_y = [math.radians(-40)] * 2
            el_y = [-math.radians(30)] * 2
        elif pose == Pose.GROUND:
            # tumbado boca abajo a lo largo de la orientación
            root_rot = (0.0, math.pi / 2, heading)
            ch, sh_ = math.cos(heading), math.sin(heading)
            root_off = np.array([-0.9 * self.s * ch, -0.9 * self.s * sh_, 0.14 * self.s])
            sh_y = [math.radians(-20), math.radians(10)]
            hip_y = [math.radians(-5), math.radians(10)]
            knee_y = [math.radians(10), math.radians(25)]
        self.root.location = Vector(tuple(np.asarray(pos3, float) + root_off))
        self.root.rotation_mode = "ZYX" if pose == Pose.GROUND else "XYZ"
        self.root.rotation_euler = root_rot
        self.pelvis.location.z = pelvis_z
        self.torso.rotation_euler = (0.0, lean, 0.0)
        for k in range(2):
            self.hips[k].rotation_euler = (0.0, hip_y[k], 0.0)
            self.knees[k].rotation_euler = (0.0, knee_y[k], 0.0)
            # los brazos cuelgan del torso inclinado: compensamos para que el swing sea respecto a la vertical
            self.shoulders[k].rotation_euler = (sh_x[k], sh_y[k] - (lean if pose == Pose.UPRIGHT else 0.0), 0.0)
            self.elbows[k].rotation_euler = (0.0, el_y[k], 0.0)


def build_players(coll, agents, rng, personas="maniqui", kit_estilo=None, detalle=False):
    """Jugadores y árbitros. `personas`: «maniqui» (primitivas), «mpfb» (cuerpos realistas con mocap),
    «ia» o «bedlam» (mallas externas, ver `externo.py`)."""
    kits = random_kits(rng, estilo=kit_estilo)
    rkit = referee_kit(rng, kits)
    if personas in ("mpfb", "ia", "bedlam"):
        from .humans import build_real_players
        ext = None
        if personas in ("ia", "bedlam"):      # mallas externas: IA (scripts/gpu/run_ia.sh) o SMPL-X con piel
            import os                         # BEDLAM (scripts/bedlam_cuerpos.py)
            raiz = Path(__file__).resolve().parents[2] / "outputs/assets"
            d = Path(os.environ.get("RUCKSIM_IA_GLB", raiz / "ia/glb")) if personas == "ia" else \
                Path(os.environ.get("RUCKSIM_BEDLAM_GLB", raiz / "bedlam/glb"))
            ext = sorted(d.glob("*.glb"))
            if not ext:
                raise FileNotFoundError(f"no hay mallas GLB en {d}")
        return build_real_players(coll, agents, rng, kits, rkit, detalle=detalle, externos=ext), kits
    skin_mats = [new_material(f"skin{k}", c, 0.55) for k, c in enumerate(SKIN_TONES)]
    hair_mats = [new_material(f"hair{k}", c, 0.7) for k, c in enumerate(HAIR)]
    chars = []
    for a in agents:
        kit = kits[a["team"]] if a["kind"] == Kind.PLAYER else rkit
        chars.append(Character(coll, a, kit, rng, skin_mats, hair_mats))
    return chars, kits


def build_ball(coll):
    m = new_material("ball", (0.92, 0.9, 0.85), 0.5)
    return add_obj("ball", mesh_sphere("ball", 0.1, sx=1.45, segs=12, rings=8), coll, mat=m)


# ----------------------------------------------------------------------------- cámara


def build_camera(scene):
    cd = bpy.data.cameras.new("Cam")
    cd.sensor_fit = "HORIZONTAL"
    cd.sensor_width = 36.0
    cd.clip_start = 0.5
    cd.clip_end = 600.0
    cam = bpy.data.objects.new("Cam", cd)
    scene.collection.objects.link(cam)
    scene.camera = cam
    return cam


def set_camera(cam_obj, R_world2cv: np.ndarray, C: np.ndarray, hfov: float):
    """Coloca la cámara de Blender a partir de la cámara OpenCV (filas de R = derecha, abajo, delante)."""
    r, d, f = R_world2cv
    Mrot = np.stack([r, -d, -f], 1)  # columnas = ejes x, y, z de la cámara de Blender en el mundo
    M4 = Matrix(((Mrot[0, 0], Mrot[0, 1], Mrot[0, 2], C[0]),
                 (Mrot[1, 0], Mrot[1, 1], Mrot[1, 2], C[1]),
                 (Mrot[2, 0], Mrot[2, 1], Mrot[2, 2], C[2]),
                 (0, 0, 0, 1)))
    cam_obj.matrix_world = M4
    cam_obj.data.lens = 18.0 / math.tan(hfov / 2)
