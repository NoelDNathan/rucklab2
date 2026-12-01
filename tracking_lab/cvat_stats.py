"""Estadísticas de una exportación CVAT for video 1.1 (real o sintética) para calibrar el simulador.

    python -m tracking_lab.cvat_stats mi_partido.xml [sintetico.xml ...]

Compara: altura de las cajas, jugadores etiquetados por frame, fracción marcada como occluded,
longitud de los tramos visibles, nº de tracks y uso de los atributos (equipo, dorsal).
"""
from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from collections import Counter

import numpy as np


def cvat_stats(path: str) -> dict:
    root = ET.parse(path).getroot()
    size = root.find("meta/task/size")
    n_frames = int(size.text) if size is not None else None
    W = root.find("meta/task/original_size/width")
    H = root.find("meta/task/original_size/height")
    W = float(W.text) if W is not None else None
    H = float(H.text) if H is not None else None
    heights, occl, per_frame, segs = [], [], Counter(), []
    labels, attrs = Counter(), Counter()
    n_tracks = 0
    for tr in root.findall("track"):
        n_tracks += 1
        labels[tr.get("label")] += 1
        run = 0
        for b in tr.findall("box"):
            if b.get("outside") == "1":
                if run:
                    segs.append(run)
                run = 0
                continue
            run += 1
            y1, y2 = float(b.get("ytl")), float(b.get("ybr"))
            heights.append((y2 - y1) * (1080.0 / H if H else 1.0))
            occl.append(b.get("occluded") == "1")
            per_frame[int(b.get("frame"))] += 1
            for a in b.findall("attribute"):
                attrs[a.get("name")] += 1
        if run:
            segs.append(run)
    h = np.array(heights) if heights else np.zeros(1)
    pf = np.array(list(per_frame.values())) if per_frame else np.zeros(1)
    sg = np.array(segs) if segs else np.zeros(1)
    return {
        "fichero": path, "frames": n_frames, "tracks": n_tracks, "etiquetas": dict(labels),
        "cajas": int(len(heights)), "atributos": dict(attrs),
        "altura_px_1080p_p10_p50_p90": [float(x) for x in np.percentile(h, [10, 50, 90])],
        "jugadores_por_frame_media": float(pf.mean()),
        "frac_occluded": float(np.mean(occl)) if occl else 0.0,
        "tramo_visible_frames_p50_p90": [float(x) for x in np.percentile(sg, [50, 90])],
        "tramos_por_track": float(len(segs) / max(n_tracks, 1)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("xml", nargs="+")
    a = ap.parse_args()
    for p in a.xml:
        print(json.dumps(cvat_stats(p), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
