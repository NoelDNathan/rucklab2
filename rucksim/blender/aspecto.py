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
