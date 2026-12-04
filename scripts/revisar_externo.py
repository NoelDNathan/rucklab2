"""Revisión de una malla externa con esqueleto (`rucksim/blender/externo.py`): qué caras se estiran al trotar.

    python scripts/revisar_externo.py outputs/assets/ia/glb/j00_0.glb [SALIDA]

Monta el cuerpo como en el render, lo pone en un fotograma de trote y cuenta las aristas (con caras) que se estiran
más de 3 veces, por extremidad y hueso dominante de sus extremos. Con una malla bien montada salen pocas, casi todas
en las axilas. Si salen muchas entre tronco y brazo, o entre muslo y mano, las etiquetas o los pesos están mal.
"""
import os
import sys
from collections import Counter
from pathlib import Path

import bpy  # noqa: I001 (bmesh solo existe después de importar bpy)
import bmesh
import numpy as np

from rucksim.blender import build as BD, externo as X, humans as HU, mocap as MC
from rucksim.tactical.enums import Kind


def main(glb, out):
    out.mkdir(parents=True, exist_ok=True)
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    HS = HU.ensure_mpfb()
    rng = np.random.default_rng(0)
    kits = BD.random_kits(rng, estilo="real")
    HU.kit_materials_rest(kits)
    coll = bpy.data.collections.new("revision")
    bpy.context.scene.collection.children.link(coll)
    ag = {"id": 0, "kind": Kind.PLAYER, "team": 0, "height": 1.85, "build": 0.6, "number": 7}
    os.environ["EXTERNO_DEBUG"] = str(out / "etiquetas.npz")
    body = X.ExtBody(HS, ag, rng, coll, kits[0], Path(glb), out / "tmp")
    rig, obj = body.rig, body.mesh
    lab = body._lab
    G = HU._groups(obj)
    bones = [b for b in rig.data.bones.keys() if b in G]
    dom = np.array(bones)[np.stack([G[b] for b in bones], 1).argmax(1)]
    rt = MC.Retarget(rig, keep=body.keep_rest)
    cls = sorted(set(rt.lib["cls"].tolist()))
    Q, T, _, _ = rt.cycle(int(np.nonzero(rt.lib["cls"] == cls[-1])[0][0]))
    n = len(Q) // 3
    for pb, q in zip([rig.pose.bones[b] for b in MC.BONES], Q[n]):
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = q
    rig.pose.bones["pelvis"].location = T[n]
    bpy.context.view_layer.update()
    ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    me = ev.to_mesh()
    P = np.array([v.co[:] for v in me.vertices]) / body.scale
    ev.to_mesh_clear()
    R = X._verts(obj)
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    E = np.array([[e.verts[0].index, e.verts[1].index] for e in bm.edges if e.link_faces])
    bm.free()
    l0 = np.linalg.norm(R[E[:, 0]] - R[E[:, 1]], axis=1)
    l1 = np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1)
    bad = E[l1 / np.maximum(l0, 1e-6) > 3]
    print(f"aristas estiradas ×3: {len(bad)} de {len(E)}")
    c = Counter((int(lab[a]), str(dom[a]), int(lab[b]), str(dom[b])) for a, b in bad)
    print("(extremidad, hueso) — (extremidad, hueso):  0 tronco, 1/2 brazo, 3/4 pierna, 5/6 antebrazo y mano, 7 cabeza")
    for k, v in c.most_common(15):
        print(f"  {v:4d}  {k}")


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2] if len(sys.argv) > 2 else "outputs/tmp_revision"))
