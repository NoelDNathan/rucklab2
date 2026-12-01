"""Dataset sintético de dorsales: jugadores con número conocido y legibilidad exacta por píxel.

Cada imagen es un grupo de jugadores de dos equipos sobre el césped, con orientaciones, posturas,
fuentes y tamaños de número aleatorios, vistos desde una cámara elevada. El número de cada jugador
tiene su propio índice de objeto, así que se sabe exactamente cuántos píxeles del dorsal se ven
y dónde están. Con eso se entrena un lector de dorsales que también aprende a decir "no se lee".

    python -m rucksim.blender.dorsal_dataset --out outputs/dorsal_v1 --n 300 --seed 0

Salida: images/{k}.png y anotaciones.jsonl (una línea por imagen con la lista de jugadores).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import time
from pathlib import Path

import numpy as np

from ..pitch import Pitch
from ..tactical.enums import Kind, Pose

NUM_OFFSET = 1000


def system_fonts():
    """Fuentes sans/serif/mono del sistema; las camisetas reales usan tipografías muy variadas."""
    pats = ["/usr/share/fonts/truetype/**/*.ttf", "/usr/share/fonts/opentype/**/*.otf",
            "/usr/share/fonts/truetype/**/*.otf"]
    out = []
    for p in pats:
        out += glob.glob(p, recursive=True)
    bad = ("IPA", "Thin", "ExtraLight", "Light", "Italic", "Oblique", "Emoji", "Color", "Symbol", "Math",
           "CJK", "Arabic", "Hebrew", "Devanagari", "Thai", "Mono", "unifont", "opens___", "Loma")
    return sorted(f for f in out if not any(b in Path(f).name for b in bad))


def look_at(C, target):
    f = np.asarray(target, float) - np.asarray(C, float)
    f /= np.linalg.norm(f)
    r = np.cross(f, [0.0, 0.0, 1.0])
    r /= np.linalg.norm(r)
    d = np.cross(f, r)
    return np.stack([r, d, f])


def render_dataset(out_dir, n_images=300, seed=0, width=960, height=540, samples=16, n_players=8,
                   personas="maniqui"):
    import bpy

    from . import build as B
    from .render_seq import _read_exr_index

    out = Path(out_dir)
    (out / "images").mkdir(parents=True, exist_ok=True)
    ann_path = out / "anotaciones.jsonl"
    done = set()
    if ann_path.exists():
        for line in ann_path.read_text().splitlines():
            done.add(json.loads(line)["imagen"])
    fonts = system_fonts()
    pitch = Pitch()
    t_all = time.time()
    for k in range(n_images):
        name = f"{k:06d}.png"
        if name in done:
            continue
        t0 = time.time()
        rng = np.random.default_rng([seed, k])
        scene = B.reset_scene()
        B.setup_render(scene, width, height, 30, samples=samples)
        coll = scene.collection
        B.setup_world(scene, rng, float(rng.uniform(8, 60)), float(rng.uniform(0, 360)), float(rng.random() ** 1.5))
        B.build_pitch(coll, pitch, rng)
        B.build_surroundings(coll, pitch, rng)
        # jugadores: dos equipos, números únicos por equipo (1-23: incluye suplentes)
        agents = []
        nums = {0: rng.permutation(np.arange(1, 24)), 1: rng.permutation(np.arange(1, 24))}
        for i in range(n_players):
            t = i % 2
            fwd = rng.random() < 0.5
            agents.append({"id": i, "kind": Kind.PLAYER, "team": t, "number": int(nums[t][i // 2]),
                           "height": float(rng.uniform(1.80, 1.97) if fwd else rng.uniform(1.70, 1.90)),
                           "build": float(rng.uniform(0.6, 1.0) if fwd else rng.uniform(0.0, 0.5))})
        chars, kits = B.build_players(coll, agents, rng, personas=personas)
        team_font = [fonts[int(rng.integers(len(fonts)))] if fonts else None for _ in range(2)]
        team_size = [float(rng.uniform(0.17, 0.27)) for _ in range(2)]
        num_objs = {}
        for ch, a in zip(chars, agents):
            o = bpy.data.objects.get(f"p{a['id']}_num")
            if o is None:
                continue
            if team_font[a["team"]]:
                try:
                    o.data.font = bpy.data.fonts.load(team_font[a["team"]], check_existing=True)
                except RuntimeError:          # formato no soportado: fuente por defecto
                    team_font[a["team"]] = None
            if hasattr(ch, "set_number_size"):
                ch.set_number_size(team_size[a["team"]] * ch.s)
            else:
                o.data.size = team_size[a["team"]] * ch.s
            o.pass_index = NUM_OFFSET + a["id"] + 1
            num_objs[a["id"]] = o
        # disposición: rejilla con jitter alrededor de un punto del campo
        c0 = np.array([rng.uniform(-35, 35), rng.uniform(-25, 25)])
        spacing = rng.uniform(1.6, 3.0)
        cols = 4
        # cámara dentro del recinto (fuera de él, gradas y vallas tapan la vista)
        cam_h = rng.uniform(3, 12)
        for _ in range(50):
            cam_yaw = rng.uniform(0, 2 * math.pi)
            dist = rng.uniform(12, 55)
            C = np.array([c0[0] + dist * math.cos(cam_yaw), c0[1] + dist * math.sin(cam_yaw), cam_h])
            if abs(C[0]) < pitch.hl + 8 and abs(C[1]) < pitch.hw + 3:
                break
        to_cam = (C[:2] - c0) / np.linalg.norm(C[:2] - c0)
        players = []
        for i, (ch, a) in enumerate(zip(chars, agents)):
            r, cidx = divmod(i, cols)
            p = c0 + np.array([(cidx - (cols - 1) / 2) * spacing, (r - 0.5) * spacing]) + rng.normal(0, 0.4, 2)
            # 60 % de espaldas a la cámara (±70°), el resto al azar
            back = math.atan2(-to_cam[1], -to_cam[0])
            heading = back + rng.uniform(-1.2, 1.2) if rng.random() < 0.6 else rng.uniform(-math.pi, math.pi)
            u = rng.random()
            pose = Pose.UPRIGHT if u < 0.8 else (Pose.BENT if u < 0.95 else Pose.CROUCH)
            speed = float(rng.choice([0.0, rng.uniform(1, 4), rng.uniform(4, 8)]))
            ch.set_pose(int(pose), speed, 0.0, (p[0], p[1], 0.0), float(heading))
            # ángulo entre la espalda y la dirección a la cámara (0 = de espaldas a la cámara)
            fwd = np.array([math.cos(heading), math.sin(heading)])
            v = C[:2] - p
            v /= np.linalg.norm(v)
            ang = math.degrees(math.acos(np.clip(-fwd @ v, -1, 1)))
            players.append({"id": a["id"], "equipo": a["team"], "dorsal": a["number"], "postura": int(pose),
                            "angulo_espalda": round(ang, 1), "fuente": Path(team_font[a["team"]]).stem
                            if team_font[a["team"]] else "bfont", "pos": [float(p[0]), float(p[1])]})
        # encuadre: el grupo ocupa entre ~50 % y ~140 % del ancho (algunos quedan fuera)
        group_w = spacing * cols + 1.5
        cover = rng.uniform(0.5, 1.4)
        hfov = 2 * math.atan((group_w / cover) / 2 / dist)
        target = np.array([c0[0], c0[1], rng.uniform(0.6, 1.2)])
        R = look_at(C, target)
        camobj = B.build_camera(scene)
        B.set_camera(camobj, R, C, hfov)
        bpy.context.view_layer.update()
        exr = out / "images" / f"{k:06d}.exr"
        im = scene.render.image_settings
        im.media_type = "MULTI_LAYER_IMAGE"
        im.file_format = "OPEN_EXR_MULTILAYER"
        im.color_depth = "16"
        scene.render.filepath = str(exr)
        bpy.ops.render.render(write_still=True)
        rr = bpy.data.images["Render Result"]
        im.media_type = "IMAGE"
        im.file_format = "PNG"
        im.color_mode = "RGB"
        im.color_depth = "8"
        rr.save_render(filepath=str(out / "images" / name), scene=scene)
        idx = np.rint(_read_exr_index(exr)).astype(np.int32)
        exr.unlink()
        for pl in players:
            body = (idx == pl["id"] + 1) | (idx == NUM_OFFSET + pl["id"] + 1)
            num = idx == NUM_OFFSET + pl["id"] + 1
            ys, xs = np.nonzero(body)
            pl["caja"] = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1] if len(xs) else None
            ys, xs = np.nonzero(num)
            pl["px_dorsal"] = int(num.sum())
            pl["caja_dorsal"] = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1] if len(xs) else None
        rec = {"imagen": name, "camara": {"C": C.tolist(), "hfov_deg": math.degrees(hfov)},
               "jugadores": [p for p in players if p["caja"] is not None]}
        with ann_path.open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(f"imagen {k + 1}/{n_images} {time.time() - t0:.1f}s", flush=True)
    print(f"total {time.time() - t_all:.0f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--personas", default="maniqui", choices=["maniqui", "mpfb"])
    a = ap.parse_args()
    render_dataset(a.out, a.n, a.seed, a.width, a.height, a.samples, personas=a.personas)


if __name__ == "__main__":
    main()
