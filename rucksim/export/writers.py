"""Exportadores: CVAT for video 1.1 (XML), MOTChallenge (gt/det) y JSON interno por frame."""
from __future__ import annotations

import json
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

from ..boxsim.render import BoxGT
from ..camera.model import CameraTrack
from ..tactical.enums import Kind
from ..tactical.sim import SimResult
from .schema import LabelSchema


def _exportable(sim: SimResult, schema: LabelSchema) -> list[int]:
    out = []
    for a in sim.agents:
        if a["kind"] == Kind.PLAYER or (schema.referee_label and a["kind"] == Kind.REFEREE):
            out.append(a["id"])
    return out


def _boxes(gt: BoxGT, schema: LabelSchema) -> np.ndarray:
    return gt.visible if schema.box == "visible" else gt.amodal


def write_cvat_video(path, sim: SimResult, gt: BoxGT, schema: LabelSchema, task_name="rucksim",
                     frame_offset=0, frames=None):
    """CVAT for video 1.1: un track por jugador con atributos de equipo y dorsal.

    `frames`: subconjunto de frames (p.ej. cada 2) que corresponde a los frames del vídeo exportado.
    """
    frames = list(range(sim.n_frames)) if frames is None else list(frames)
    present = gt.present(schema.min_vis, schema.min_area)
    boxes = _boxes(gt, schema)
    tv = schema.team_values
    L = []
    L.append('<?xml version="1.0" encoding="utf-8"?>\n<annotations>\n  <version>1.1</version>\n  <meta>\n    <task>\n')
    L.append(f"      <name>{escape(task_name)}</name>\n      <size>{len(frames)}</size>\n"
             f"      <mode>interpolation</mode>\n      <start_frame>0</start_frame>\n"
             f"      <stop_frame>{len(frames) - 1}</stop_frame>\n      <labels>\n")
    L.append(f"        <label>\n          <name>{escape(schema.label)}</name>\n          <attributes>\n"
             f"            <attribute><name>{escape(schema.team_attr)}</name><mutable>False</mutable>"
             f"<input_type>select</input_type><default_value>{tv[0]}</default_value>"
             f"<values>{chr(10).join(tv)}</values></attribute>\n"
             f"            <attribute><name>{escape(schema.number_attr)}</name><mutable>False</mutable>"
             f"<input_type>number</input_type><default_value>1</default_value><values>1;99;1</values></attribute>\n"
             f"          </attributes>\n        </label>\n")
    if schema.referee_label:
        L.append(f"        <label>\n          <name>{escape(schema.referee_label)}</name>\n"
                 f"          <attributes></attributes>\n        </label>\n")
    L.append(f"      </labels>\n      <original_size><width>{gt.width}</width><height>{gt.height}</height>"
             f"</original_size>\n    </task>\n  </meta>\n")
    tid = 0
    for i in _exportable(sim, schema):
        a = sim.agents[i]
        is_player = a["kind"] == Kind.PLAYER
        label = schema.label if is_player else schema.referee_label
        rows = []
        was_in = False
        for k, f in enumerate(frames):
            if present[f, i]:
                x1, y1, x2, y2 = boxes[f, i]
                occ = int(gt.vis[f, i] < schema.occluded_below)
                attrs = ""
                if is_player:
                    attrs = (f'\n      <attribute name="{escape(schema.team_attr)}">{tv[a["team"]]}</attribute>'
                             f'\n      <attribute name="{escape(schema.number_attr)}">{a["number"]}</attribute>\n    ')
                rows.append(f'    <box frame="{k + frame_offset}" keyframe="1" outside="0" occluded="{occ}" '
                            f'xtl="{x1:.2f}" ytl="{y1:.2f}" xbr="{x2:.2f}" ybr="{y2:.2f}" z_order="0">{attrs}</box>\n')
                was_in = True
                last_box = (x1, y1, x2, y2)
            elif was_in:
                x1, y1, x2, y2 = last_box
                rows.append(f'    <box frame="{k + frame_offset}" keyframe="1" outside="1" occluded="0" '
                            f'xtl="{x1:.2f}" ytl="{y1:.2f}" xbr="{x2:.2f}" ybr="{y2:.2f}" z_order="0"></box>\n')
                was_in = False
        if not rows:
            continue
        L.append(f'  <track id="{tid}" label="{escape(label)}" source="manual">\n')
        L.extend(rows)
        L.append("  </track>\n")
        tid += 1
    L.append("</annotations>\n")
    Path(path).write_text("".join(L), encoding="utf-8")


def write_mot_gt(path, sim: SimResult, gt: BoxGT, schema: LabelSchema):
    """gt.txt estilo MOT17: frame,id,x,y,w,h,conf,clase,visibilidad (frame e id desde 1)."""
    present = gt.present(schema.min_vis, schema.min_area)
    boxes = _boxes(gt, schema)
    rows = []
    for i in _exportable(sim, schema):
        if sim.agents[i]["kind"] != Kind.PLAYER:
            continue
        for f in np.nonzero(present[:, i])[0]:
            x1, y1, x2, y2 = boxes[f, i]
            rows.append(f"{f + 1},{i + 1},{x1:.2f},{y1:.2f},{x2 - x1:.2f},{y2 - y1:.2f},1,1,{gt.vis[f, i]:.3f}")
    rows.sort(key=lambda r: (int(r.split(",")[0]), int(r.split(",")[1])))
    Path(path).write_text("\n".join(rows) + "\n")


def write_mot_det(path, dets: np.ndarray):
    rows = [f"{int(d[0]) + 1},-1,{d[1]:.2f},{d[2]:.2f},{d[3] - d[1]:.2f},{d[4] - d[2]:.2f},{d[5]:.3f},-1,-1,-1"
            for d in dets]
    Path(path).write_text("\n".join(rows) + "\n")


def write_mot_tracks(path, tracks: np.ndarray):
    """tracks: (M, 6+) frame, id, x1, y1, x2, y2."""
    rows = [f"{int(t[0]) + 1},{int(t[1])},{t[2]:.2f},{t[3]:.2f},{t[4] - t[2]:.2f},{t[5] - t[3]:.2f},1,-1,-1,-1"
            for t in tracks]
    Path(path).write_text("\n".join(rows) + "\n")


def write_seqinfo(path, name, sim: SimResult, gt: BoxGT):
    Path(path).write_text(f"[Sequence]\nname={name}\nimDir=img1\nframeRate={int(round(sim.fps))}\n"
                          f"seqLength={sim.n_frames}\nimWidth={gt.width}\nimHeight={gt.height}\nimExt=.jpg\n")


def write_frames_json(path, sim: SimResult, cam: CameraTrack, gt: BoxGT, schema: LabelSchema, every=1):
    """Formato interno completo: por frame, cámara + todos los agentes (incluido lo no visible)."""
    present = gt.present(schema.min_vis, schema.min_area)
    out = []
    for f in range(0, sim.n_frames, every):
        objs = []
        for i, a in enumerate(sim.agents):
            o = {"id": i, "kind": a["kind"], "team": a["team"], "number": a["number"],
                 "pitch_xyz": [round(float(v), 3) for v in sim.pos[f, i]],
                 "heading": round(float(sim.heading[f, i]), 3), "pose": int(sim.pose[f, i]),
                 "vis": round(float(gt.vis[f, i]), 3), "in_frame": round(float(gt.in_frame[f, i]), 3),
                 "labeled": bool(present[f, i])}
            if np.isfinite(gt.visible[f, i, 0]):
                o["bbox_visible"] = [round(float(v), 1) for v in gt.visible[f, i]]
            if np.isfinite(gt.amodal[f, i, 0]):
                o["bbox_amodal"] = [round(float(v), 1) for v in gt.amodal[f, i]]
            objs.append(o)
        out.append({"frame": f, "phase": int(sim.phase[f]), "ball": [round(float(v), 3) for v in sim.ball[f]],
                    "camera": cam.per_frame_dict(f), "objects": objs})
    Path(path).write_text(json.dumps({"fps": sim.fps, "frames": out}))


def write_yolo_labels(out_dir, sim: SimResult, gt: BoxGT, schema: LabelSchema, prefix=""):
    """Un .txt por frame (formato YOLO): clase cx cy w h normalizados. Clase 0 = jugador."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    present = gt.present(schema.min_vis, schema.min_area)
    boxes = _boxes(gt, schema)
    players = [a["id"] for a in sim.agents if a["kind"] == Kind.PLAYER]
    W, H = gt.width, gt.height
    for k in range(gt.vis.shape[0]):
        rows = []
        for i in players:
            if present[k, i]:
                x1, y1, x2, y2 = boxes[k, i]
                rows.append(f"0 {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
        (out / f"{prefix}{k:06d}.txt").write_text("\n".join(rows) + ("\n" if rows else ""))
