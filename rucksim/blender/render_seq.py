"""Render en Blender (Cycles CPU) de una secuencia ya simulada + ground truth exacto por píxel.

    python -m rucksim.blender.render_seq outputs/seq --out outputs/seq_render --start 0 --end 300 \
        --width 960 --height 540 --samples 16

Por frame:
  1. coloca jugadores (pose procedural), balón y cámara;
  2. renderiza RGB (con la transformación de color de la escena) + pase de índice de objeto (EXR);
  3. caja visible = píxeles del índice del jugador; silueta completa = rasterizado de sus polígonos
     proyectados con la misma cámara → visibilidad exacta.
Salida: frames PNG, vídeo mp4 comprimido, boxes.npz, gt.txt (MOT), cvat_video.xml y meta.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from ..boxsim.render import BoxGT
from ..camera.model import CameraTrack
from ..export.schema import LabelSchema
from ..export.writers import write_cvat_video, write_mot_gt, write_seqinfo, write_yolo_labels
from ..tactical.sim import SimResult


def slice_sim(sim: SimResult, frames: list[int]) -> SimResult:
    idx = np.asarray(frames)
    step = int(frames[1] - frames[0]) if len(frames) > 1 else 1
    remap = {f: k for k, f in enumerate(frames)}
    evs = []
    for e in sim.events:
        ks = [k for k, f in enumerate(frames) if e["start_frame"] <= f <= e["end_frame"]]
        if ks:
            evs.append({**e, "start_frame": ks[0], "end_frame": ks[-1]})
    return replace(sim, fps=sim.fps / step, pos=sim.pos[idx], heading=sim.heading[idx], speed=sim.speed[idx],
                   pose=sim.pose[idx], ball=sim.ball[idx], phase=sim.phase[idx], possession=sim.possession[idx],
                   carrier=sim.carrier[idx], events=evs)


# fases con el juego parado o casi (los que esperan descansan más a menudo: manos en la cadera o en las rodillas)
PARADO = {3, 4, 7, 8, 9}        # melé, touche, ensayo, reinicio, penalti (tactical.enums.Phase)
ENTRADA_S = 0.4                 # el placador se agacha y abre los brazos en los últimos 0,4 s antes del contacto


def info_rucks(sim: SimResult) -> list[dict]:
    """Rucks de la simulación: frames, placado (el portador justo antes) y participantes."""
    out = []
    for e in sim.events:
        if e.get("type") != "ruck":
            continue
        f0 = int(e["start_frame"])
        f1 = int(e["end_frame"]) if e.get("end_frame") is not None else sim.n_frames - 1
        tk = int(sim.carrier[f0 - 1]) if f0 > 0 else -1
        if tk < 0 or tk not in e["participants"]:
            q = np.asarray(e["pos"][:2])
            tk = int(min(e["participants"], key=lambda i: np.linalg.norm(sim.pos[f0, i, :2] - q)))
        out.append({"f0": f0, "f1": f1, "tk": tk, "parts": set(int(i) for i in e["participants"])})
    return out


def roles_ruck(sim: SimResult, f: int, rucks: list[dict], team: np.ndarray) -> dict:
    """Papel de cada agrupado (BENT) en un ruck en el frame f: agente → "frente" (los dos primeros de cada equipo,
    empujando contra el rival), "atado" (detrás, agarrado a un compañero) o "jackal" (defensor sobre el balón antes
    de que llegue ningún atacante)."""
    from ..tactical.enums import Pose
    out = {}
    for r in rucks:
        if not (r["f0"] <= f <= r["f1"]):
            continue
        q = sim.pos[f, r["tk"], :2]
        ids = [i for i in r["parts"] if sim.pose[f, i] == int(Pose.BENT)]
        dist = {i: float(np.linalg.norm(sim.pos[f, i, :2] - q)) for i in ids}
        ta = team[r["tk"]]
        att = sorted((i for i in ids if team[i] == ta), key=dist.get)
        dfn = sorted((i for i in ids if team[i] != ta), key=dist.get)
        contacto = any(dist[i] < 1.4 for i in att)
        for lado in (att, dfn):
            for k, i in enumerate(lado):
                out[i] = "frente" if (k < 2 and contacto) else "atado"
        if dfn and not contacto and dist[dfn[0]] < 1.1:
            out[dfn[0]] = "jackal"
    return out


def pistas_caida(sim: SimResult, seed: int = 0) -> dict:
    """Cómo cae cada uno en cada placaje (sobre la simulación completa): agente → [(frame inicio, frame fin, pista)].

    El portador (`sim.carrier` justo antes) y el placador (el otro que cae a la vez a menos de 2,5 m):
    - el placador cae hacia el portador, boca abajo o de lado;
    - el portador placado de frente cae hacia atrás (boca arriba o de lado, la cabeza lejos del placador); por
      detrás o de lado, hacia delante;
    - un placaje fallado (cae sin portador cerca): el placador se lanza hacia donde corría.
    Placador y placado llegan al suelo a la vez (`t_suelo`, 0,45–0,75 s): van agarrados. Cada clip de LaFAN tarda lo
    suyo (0,8 s de mediana) y antes uno tocaba el suelo cuando el otro aún estaba de pie."""
    from ..tactical.enums import Pose
    rng = np.random.default_rng([seed % 2 ** 31, 104723])
    rng_t = np.random.default_rng([seed % 2 ** 31, 104729])     # aparte: no cambia los demás sorteos
    G = sim.pose == int(Pose.GROUND)
    T = sim.n_frames
    P = sim.pos[:, :, :2]
    out = {}

    def fin(f, i):
        g = f
        while g + 1 < T and G[g + 1, i]:
            g += 1
        return g

    def ang(v):
        return float(np.arctan2(v[1], v[0]))

    rucks = info_rucks(sim)
    team = np.array([a["team"] for a in sim.agents])
    for f in range(1, T):
        nuevos = [int(i) for i in np.nonzero(G[f] & ~G[f - 1])[0]]
        if not nuevos:
            continue
        c = int(sim.carrier[f - 1])
        cerca = [int(j) for j in np.nonzero(G[max(0, f - 3):f + 4].any(0))[0]]
        t_suelo = None
        for i in nuevos:
            v = P[f, i] - P[max(0, f - 6), i]
            rk = next((r for r in rucks if r["f0"] < f <= r["f1"] and i in r["parts"]), None)
            if rk is not None:
                # dentro de un ruck: el defensor limpiado cae hacia atrás, lejos del balón; el atacante, encima
                q = P[f, rk["tk"]]
                if team[i] == team[rk["tk"]]:
                    pista = {"tipo": str(rng.choice(["abajo", "lado"], p=[0.7, 0.3])), "cabeza": ang(q - P[f, i])}
                else:
                    pista = {"tipo": str(rng.choice(["arriba", "lado"])), "cabeza": ang(P[f, i] - q)}
            elif i == c:
                otros = [j for j in cerca if j != c and np.linalg.norm(P[f, j] - P[f, c]) < 2.5]
                if otros:
                    j = min(otros, key=lambda j: np.linalg.norm(P[f, j] - P[f, c]))
                    d = P[f, c] - P[f, j]                       # del placador al portador
                    de_frente = np.dot(v, d) < -0.3 * np.linalg.norm(v) * np.linalg.norm(d)
                    if de_frente:
                        pista = {"tipo": str(rng.choice(["arriba", "lado"], p=[0.6, 0.4])), "cabeza": ang(d)}
                    else:
                        pista = {"tipo": str(rng.choice(["abajo", "lado"], p=[0.6, 0.4])),
                                 "cabeza": ang(v / (np.linalg.norm(v) + 1e-6) + 0.5 * d / (np.linalg.norm(d) + 1e-6))}
                    t_suelo = t_suelo if t_suelo is not None else float(rng_t.uniform(0.45, 0.75))
                    pista["t_suelo"] = t_suelo
                else:
                    pista = {"tipo": str(rng.choice(["abajo", "lado"])), "cabeza": ang(v)}
            elif c >= 0 and np.linalg.norm(P[f, i] - P[f, c]) < 2.5:
                pista = {"tipo": str(rng.choice(["abajo", "lado"], p=[0.6, 0.4])), "cabeza": ang(P[f, c] - P[f, i]),
                         "entra": True}                         # placador: se agacha y abre los brazos antes
                if G[f, c]:                                     # cae con el portador: a la vez
                    t_suelo = t_suelo if t_suelo is not None else float(rng_t.uniform(0.45, 0.75))
                    pista["t_suelo"] = t_suelo
                    # tumbado con la cabeza en los muslos del placado (pelvis a ~1,3 m), no debajo de él: la
                    # simulación los deja a < 1 m y los dos cuerpos caían uno encima del otro
                    d = P[f, c] - P[f, i]
                    dn = float(np.linalg.norm(d))
                    if dn < 1.3:
                        pista["atras"] = (-(1.3 - dn) * d / (dn + 1e-6)).tolist()
            else:
                pista = {"tipo": str(rng.choice(["abajo", "lado"], p=[0.7, 0.3])), "cabeza": ang(v)}
            g = fin(f, i)
            pista["dur"] = (g - f + 1) / sim.fps                 # cuánto va a estar en el suelo
            out.setdefault(i, []).append((f, g, pista))
    return out


def _read_exr_index(path: Path):
    """Lee el pase de índice de objeto de un EXR multicapa (Blender lo escribe en varias partes)."""
    import OpenEXR
    with OpenEXR.File(str(path), separate_channels=True) as f:
        for part in f.parts:
            for name, ch in part.channels.items():
                if "Object Index" in name or "IndexOB" in name:
                    return np.asarray(ch.pixels).astype(np.float32)
    raise KeyError(f"sin pase de índice de objeto en {path}")


class _MeshCache:
    """Vértices locales y polígonos de cada malla de un personaje (para la silueta completa).

    Las mallas rígidas (maniquí) se leen una vez; las deformadas por un esqueleto (personas MPFB) se
    leen ya evaluadas en cada frame (la topología no cambia)."""

    def __init__(self, char):
        self.parts = []
        for o in char.meshes:
            if o.type != "MESH":
                continue
            me = o.data
            deform = any(m.type == "ARMATURE" for m in o.modifiers)
            V = None if deform else np.array([v.co[:] for v in me.vertices], np.float64)
            polys = [np.array(p.vertices[:], int) for p in me.polygons]
            self.parts.append((o, V, polys))

    def polygons_world(self):
        import bpy
        out = []
        dg = None
        for o, V, polys in self.parts:
            if V is None:
                dg = dg or bpy.context.evaluated_depsgraph_get()
                ev = o.evaluated_get(dg)
                me = ev.to_mesh()
                V = np.empty(len(me.vertices) * 3)
                me.vertices.foreach_get("co", V)
                V = V.reshape(-1, 3)
                ev.to_mesh_clear()
                M = np.array(ev.matrix_world)
            else:
                M = np.array(o.matrix_world)
            W = V @ M[:3, :3].T + M[:3, 3]
            out.append((W, polys))
        return out


class _Vista:
    """Una cámara del render: carpeta de salida, su pista de cámara y las etiquetas que se van acumulando."""

    def __init__(self, out: Path, cam: CameraTrack, K: int, N: int, nkp: int, nombre: str):
        self.out, self.cam, self.nombre = out, cam, nombre
        for d in ("frames", "exr", "gt_frames"):
            (out / d).mkdir(parents=True, exist_ok=True)
        self.amodal = np.full((K, N, 4), np.nan, np.float32)
        self.visible = np.full((K, N, 4), np.nan, np.float32)
        self.vis = np.zeros((K, N), np.float32)
        self.infr = np.zeros((K, N), np.float32)
        self.area = np.zeros((K, N), np.float32)
        self.kp = np.full((K, N, nkp, 3), np.nan, np.float32)
        self.times = []

    def cargar(self, k) -> bool:
        """Reanudación: si este frame ya está hecho, carga sus etiquetas."""
        gtf = self.out / "gt_frames" / f"{k:06d}.npz"
        if not (gtf.exists() and (self.out / "frames" / f"{k:06d}.png").exists()):
            return False
        z = np.load(gtf)
        self.amodal[k], self.visible[k], self.vis[k] = z["amodal"], z["visible"], z["vis"]
        self.infr[k], self.area[k] = z["infr"], z["area"]
        if "kp" in z:
            self.kp[k] = z["kp"]
        return True


def _render_vista(v: _Vista, k, f, scene, camobj, caches, chars, has_kp, width, height, keep_exr):
    """Renderiza el frame k desde la cámara de la vista y calcula su ground truth exacto por píxel."""
    import bpy

    from . import build as B
    cam = v.cam
    B.set_camera(camobj, cam.R(f), cam.C(f), float(cam.hfov[f]))
    bpy.context.view_layer.update()
    exr_path = v.out / "exr" / f"{k:06d}.exr"
    im = scene.render.image_settings
    im.media_type = "MULTI_LAYER_IMAGE"
    im.file_format = "OPEN_EXR_MULTILAYER"
    im.color_depth = "16"
    scene.render.filepath = str(exr_path)
    bpy.ops.render.render(write_still=True)
    rr = bpy.data.images["Render Result"]
    im.media_type = "IMAGE"
    im.file_format = "PNG"
    im.color_mode = "RGB"
    im.color_depth = "8"
    rr.save_render(filepath=str(v.out / "frames" / f"{k:06d}.png"), scene=scene)
    idx = np.rint(_read_exr_index(exr_path)).astype(np.int32)
    if not keep_exr:
        exr_path.unlink()
    # ground truth
    for i in range(len(chars)):
        polys = caches[i].polygons_world()
        uvs, ok = [], True
        allp = []
        for W, plist in polys:
            uv, dep = cam.project(f, W)
            if (dep < 0.3).any():
                ok = False
                break
            for p in plist:
                allp.append(np.clip(uv[p], -1e4, 1e4).astype(np.int32))
            uvs.append(uv)
        if not ok or not uvs:
            continue
        U = np.concatenate(uvs)
        x1, y1, x2, y2 = U[:, 0].min(), U[:, 1].min(), U[:, 0].max(), U[:, 1].max()
        if x2 < 0 or y2 < 0 or x1 >= width or y1 >= height:
            continue
        full_area = max((x2 - x1) * (y2 - y1), 1e-6)
        cx1, cy1, cx2, cy2 = max(x1, 0), max(y1, 0), min(x2, width - 1), min(y2, height - 1)
        v.infr[k, i] = (cx2 - cx1) * (cy2 - cy1) / full_area
        v.amodal[k, i] = (cx1, cy1, cx2, cy2)
        ix1, iy1, ix2, iy2 = int(cx1), int(cy1), int(np.ceil(cx2)) + 1, int(np.ceil(cy2)) + 1
        own = np.zeros((iy2 - iy1, ix2 - ix1), np.uint8)
        cv2.fillPoly(own, [p - np.array([ix1, iy1], np.int32) for p in allp], 1)
        full = int(own.sum())
        m = idx[iy1:iy2, ix1:ix2] == (i + 1)
        nv = int(m.sum())
        if full == 0:
            continue
        v.vis[k, i] = min(1.0, nv / full)
        v.area[k, i] = nv
        if nv:
            ys, xs = np.nonzero(m)
            v.visible[k, i] = (xs.min() + ix1, ys.min() + iy1, xs.max() + ix1 + 1, ys.max() + iy1 + 1)
    if has_kp:
        nkp = v.kp.shape[2]
        for i, ch in enumerate(chars):
            uv, dep = cam.project(f, ch.keypoints_world())
            ok = dep > 0.3
            v.kp[k, i, :, :2] = np.where(ok[:, None], uv, np.nan)
            u = np.clip(np.rint(uv[:, 0]).astype(int), 0, width - 1)
            vv0 = np.clip(np.rint(uv[:, 1]).astype(int), 0, height - 1)
            inside = ok & (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height)
            own = np.zeros(nkp, bool)
            for d in ((0, 0), (3, 0), (-3, 0), (0, 3), (0, -3)):   # tolerancia: la articulación cae dentro del cuerpo
                uu = np.clip(u + d[0], 0, width - 1)
                vv = np.clip(vv0 + d[1], 0, height - 1)
                own |= idx[vv, uu] == (i + 1)
            v.kp[k, i, :, 2] = (inside & own).astype(np.float32)
    np.savez(v.out / "gt_frames" / f"{k:06d}.npz", amodal=v.amodal[k], visible=v.visible[k], vis=v.vis[k],
             infr=v.infr[k], area=v.area[k], **({"kp": v.kp[k]} if has_kp else {}))


def render_sequence(seq_dir, out_dir, start=0, end=None, step=1, width=960, height=540, samples=16,
                    seed=0, schema: LabelSchema | None = None, keep_exr=False, bitrate="6M", denoise=True,
                    personas="maniqui", estilo=None, dos_camaras=None):
    """estilo="veo": como el vídeo real de Veo (720p muy comprimido, césped artificial casi siempre).
    estilo="veo2": además, luz y fondo de un HDRI real, césped artificial oscuro con líneas de varios deportes, vallas,
    focos, porterías de fútbol, gente en la banda y equipaciones de club (ver `entorno.py`).
    dos_camaras: renderiza también la cámara B de la secuencia (`camera_b.npz`, p. ej. en la otra banda) en
    `<out_dir>_B`, con la misma estructura de salida. Es el mismo partido en la misma escena (mismas poses, mismos
    ids): se construye una vez y cada frame se renderiza desde las dos cámaras. None = si la secuencia la tiene."""
    import bpy

    from . import build as B

    seq_dir, out = Path(seq_dir), Path(out_dir)
    sim = SimResult.load(seq_dir)
    cam_full = CameraTrack.load(seq_dir / "camera.npz")
    cam = replace(cam_full, width=width, height=height)
    pb = seq_dir / "camera_b.npz"
    cam_b = None
    if dos_camaras or (dos_camaras is None and pb.exists()):
        cam_b = replace(CameraTrack.load(pb), width=width, height=height)
    end = sim.n_frames if end is None else min(end, sim.n_frames)
    frames = list(range(start, end, step))
    rng = np.random.default_rng(seed)

    scene = B.reset_scene()
    B.setup_render(scene, width, height, sim.fps / step, samples=samples, use_denoise=denoise)
    coll = scene.collection
    if estilo == "veo2":
        from . import entorno as E
        from . import hdri as HD
        hs = HD.lista()
        look = E.setup_world_hdri(scene, rng, hs[int(rng.integers(0, len(hs)))])
        # contraste de la curva de tono: las cámaras reales salen más contrastadas que el AgX por defecto (generador
        # aparte: no cambia los demás sorteos de la escena)
        look["tono"] = str(np.random.default_rng(seed + 7919).choice(
            ["AgX - Medium High Contrast", "AgX - High Contrast", "AgX - Very High Contrast"], p=[0.45, 0.4, 0.15]))
        try:
            scene.view_settings.look = look["tono"]
        except Exception:
            pass
        look["overcast"] = 0.9 if look["luz"] == "nublado" else 0.15
        cam_side = 1.0 if cam.C(0)[1] >= 0 else -1.0
        dos_bandas = cam_b is not None and (1.0 if cam_b.C(0)[1] >= 0 else -1.0) != cam_side
        B.build_pitch(coll, sim.pitch, rng, material=E.turf_material(rng))
        lrng = np.random.default_rng(seed + 104729)          # materiales de las líneas (no cambia los demás sorteos)
        lin = bpy.data.objects.get("Lines")
        if lin is not None:
            lin.data.materials[0] = E.line_material("Lines_veo2", E.blanco_linea(lrng), lrng)
        E.multisport_lines(coll, sim.pitch, rng, rng_mat=lrng)
        look["instalacion"] = E.build_surroundings_veo(coll, sim.pitch, rng, cam_side, sol=look, dos_bandas=dos_bandas)
    else:
        sun_elev = float(rng.uniform(8, 60))
        look = {"sun_elev": sun_elev, "sun_azim": float(rng.uniform(0, 360)), "overcast": float(rng.random() ** 1.5)}
        B.setup_world(scene, rng, look["sun_elev"], look["sun_azim"], look["overcast"])
        B.build_pitch(coll, sim.pitch, rng, artificial_p=0.8 if estilo == "veo" else 0.15)
        B.build_surroundings(coll, sim.pitch, rng)
    t_build = time.time()
    chars, kits = B.build_players(coll, sim.agents, rng, personas=personas,
                                  kit_estilo="real" if estilo == "veo2" else None, detalle=estilo == "veo2")
    if estilo == "veo2" and personas in ("mpfb", "ia", "bedlam"):
        look["gente_banda"] = (E.build_bystanders(coll, sim.pitch, rng, kits, cam_side, float(cam.C(0)[0]),
                                                  cam_b_x=float(cam_b.C(0)[0]) if dos_bandas else None))
    t_build = time.time() - t_build
    ball = B.build_ball(coll)
    camobj = B.build_camera(scene)
    caches = [_MeshCache(c) for c in chars]
    N = len(chars)
    K = len(frames)
    # articulaciones 2D (solo personas MPFB): u, v, visible (1 = el píxel es del propio jugador)
    has_kp = all(hasattr(c, "keypoints_world") for c in chars)
    nkp = 14
    vistas = [_Vista(out, cam, K, N, nkp, "A")]
    if cam_b is not None:
        vistas.append(_Vista(out.parent / f"{out.name}_B", cam_b, K, N, nkp, "B"))
    dt = step / sim.fps
    caidas = pistas_caida(sim, seed)
    rucks = info_rucks(sim)
    team = np.array([a["team"] for a in sim.agents])
    for k, f in enumerate(frames):
        # dirección del desplazamiento (puede no ser a donde mira: de lado o de espaldas)
        fa, fb = max(f - 1, 0), min(f + 1, sim.n_frames - 1)
        dv = sim.pos[fb, :, :2] - sim.pos[fa, :, :2]
        vdir = np.arctan2(dv[:, 1], dv[:, 0])
        roles = roles_ruck(sim, f, rucks, team)
        parado = int(sim.phase[f]) in PARADO
        for i, ch in enumerate(chars):
            if hasattr(ch, "pista"):
                ch.pista = next((p for a, b, p in caidas.get(i, []) if a <= f <= b), None)
                ch.ruck = roles.get(i)
                ch.parado = parado
                # placador: cuánto lleva de la entrada (0 → 1 al contacto): se agacha y abre los brazos
                ch.placa = next((1.0 - (a - f) / (ENTRADA_S * sim.fps) for a, b, p in caidas.get(i, [])
                                 if p.get("entra") and 0 < a - f <= ENTRADA_S * sim.fps), None)
            ch.set_pose(int(sim.pose[f, i]), float(sim.speed[f, i]), dt, sim.pos[f, i], float(sim.heading[f, i]),
                        vel_dir=float(vdir[i]))
        ball.location = tuple(float(v) for v in sim.ball[f])
        if f > 0:
            v = sim.ball[f] - sim.ball[f - 1]
            if np.linalg.norm(v[:2]) > 1e-3:
                ball.rotation_euler = (0.0, -np.arctan2(v[2], np.linalg.norm(v[:2])), np.arctan2(v[1], v[0]))
        for vi in vistas:
            if vi.cargar(k):                                      # reanudación
                continue
            t0 = time.time()
            _render_vista(vi, k, f, scene, camobj, caches, chars, has_kp, width, height, keep_exr)
            vi.times.append(time.time() - t0)
            if k % 10 == 0:
                print(f"frame {k + 1}/{K} ({f}) cámara {vi.nombre} {vi.times[-1]:.1f}s/frame", flush=True)
    ssim = slice_sim(sim, frames)
    schema = schema or LabelSchema(min_area=40.0 * (width * height) / (1920 * 1080))
    from .postfx import PhoneLook, apply_phone_look, encode_video
    gts = []
    for vi in vistas:
        o, c = vi.out, vi.cam
        gt = BoxGT(amodal=vi.amodal, visible=vi.visible, vis=vi.vis, in_frame=vi.infr, area=vi.area, width=width,
                   height=height)
        gt.save(o / "boxes.npz")
        gts.append(gt)
        if has_kp:
            from .humans import KEYPOINTS
            np.savez_compressed(o / "keypoints.npz", kp=vi.kp, names=np.array([n for n, _, _ in KEYPOINTS]))
        ssim.save(o)
        cam_sl = CameraTrack(center=c.center, yaw=c.yaw[frames], tilt=c.tilt[frames], roll=c.roll[frames],
                             hfov=c.hfov[frames], width=width, height=height)
        cam_sl.save(o / "camera.npz")
        write_mot_gt(o / "gt.txt", ssim, gt, schema)
        write_seqinfo(o / "seqinfo.ini", o.name, ssim, gt)
        write_cvat_video(o / "cvat_video.xml", ssim, gt, schema, task_name=o.name)
        write_yolo_labels(o / "labels_yolo", ssim, gt, schema)
        # aspecto de vídeo: la cámara A con el generador de siempre; la B con uno propio (otra cámara, otro aspecto)
        rv = rng if vi.nombre == "A" else np.random.default_rng(seed + 2000003)
        plook = PhoneLook.random(rv, overcast=look["overcast"], width=width)
        if estilo in ("veo", "veo2"):            # Veo a 720p: poco caudal, sin temblor de mano
            plook.bitrate = f"{rv.uniform(2.0, 4.5):.1f}M"
            plook.shutter = float(rv.uniform(0.05, 0.15))
        homs = [c.image_to_image(f - 1, f) if f > 0 else None for f in frames]
        apply_phone_look(o / "frames", o / "frames_movil", cam_sl, plook, rv, homographies=homs)
        encode_video(o / "frames_movil", o / "video.mp4", ssim.fps, plook.bitrate)
        encode_video(o / "frames", o / "video_limpio.mp4", ssim.fps, "20M")
        meta = {"source": str(seq_dir), "frames": frames, "width": width, "height": height, "samples": samples,
                "seed": seed, "look": look, "personas": personas, "estilo": estilo, "build_s": t_build,
                "kits": [{"shirt": kk.shirt, "pattern": kk.pattern} for kk in kits],
                "sec_per_frame": float(np.mean(vi.times)) if vi.times else None, "phone_look": plook.__dict__,
                "camara": vi.nombre, "otras_camaras": [w.out.name for w in vistas if w is not vi]}
        (o / "render_meta.json").write_text(json.dumps(meta, indent=1, default=float))
    return gts[0]                              # el de la cámara A, como antes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seq_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--keep-exr", action="store_true")
    ap.add_argument("--no-denoise", action="store_true")
    ap.add_argument("--personas", default="maniqui", choices=["maniqui", "mpfb", "ia", "bedlam"],
                    help="maniquíes de primitivas o cuerpos MPFB con movimiento capturado")
    ap.add_argument("--estilo", default=None, choices=["veo", "veo2"])
    ap.add_argument("--una-camara", action="store_true", help="no renderizar la cámara B aunque la secuencia la tenga")
    a = ap.parse_args()
    render_sequence(a.seq_dir, a.out, a.start, a.end, a.step, a.width, a.height, a.samples, a.seed,
                    keep_exr=a.keep_exr, denoise=not a.no_denoise, personas=a.personas, estilo=a.estilo,
                    dos_camaras=False if a.una_camara else None)


if __name__ == "__main__":
    main()
