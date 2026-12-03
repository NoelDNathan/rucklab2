"""Vídeo de las predicciones en el clip real, junto al etiquetado a mano.

    python -m tracking_lab.video_real --det coco --out outputs/real/prueba1-80s/predicciones_coco.mp4

Izquierda: el tracker (ByteTrack + CMC, con re-ID y puerta por equipo). Color del borde = equipo
(desconocido en gris); número = identidad del tracker. Caja roja gruesa = en ese frame el jugador cambia de
identidad respecto al frame anterior en que se le vio (un fallo).
Derecha: el etiquetado (GT), número = jugador; en blanco si el tracker no lo encuentra en ese frame.
"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import cv2
import numpy as np

from .eval.metrics import match_per_frame
from .eval_real import image_cmc, load_real, run_bytetrack, team_quality, track_quality

TEAM_COL = {0: (40, 200, 255), 1: (255, 120, 40), -1: (160, 160, 160)}


def id_color(i):
    rng = np.random.default_rng(int(i) * 7919)
    return tuple(int(v) for v in rng.integers(60, 255, 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", default="outputs/real/prueba1-80s")
    ap.add_argument("--det", default="coco")
    ap.add_argument("--reid", default="outputs/vast/tanda2/resultados_gpu/reid_mpfb_soft.pt")
    ap.add_argument("--out", default=None)
    ap.add_argument("--escala", type=float, default=0.75)
    ap.add_argument("--fps30", default=None, help="carpeta con frames30/ y dets30_<det>.npy: el mejor sistema "
                    "(30 fps + puerta por equipo + unión de pistas + sin pistas sin equipo)")
    a = ap.parse_args()
    rd = Path(a.real)
    c = load_real(rd)
    dets = np.load(rd / f"dets_{a.det}.npy")
    dteam, _, _, _ = team_quality(c, dets)
    from .eval_render import crops_for
    from .reid import CNNEmbedder
    titulo = f"{a.det} + re-ID + equipo"
    if a.fps30:
        from .eval_real import drop_non_players
        from .eval_real30 import to10
        from .reid import hist_embed
        from .stitch_img import stitch
        from .team_classifier import fit_assign, region_features
        src = Path(a.fps30)
        fr = sorted((src / "frames30").glob("*.jpg"))
        d30 = np.load(src / f"dets30_{a.det}.npy").copy()
        d30[:, 6], _ = fit_assign(d30, region_features(src / "frames30", d30))
        Hs = image_cmc(fr)
        o30 = run_bytetrack({"T": len(fr), "frames": fr, "fps": 30}, d30, Hs, None, team_gate=True)
        o30 = drop_non_players(stitch(o30, d30, hist_embed(crops_for(src / "frames30", d30)), Hs, 30), d30)
        out = to10(o30)
        dteam = d30[np.isclose(d30[:, 0] % 3, 0)].copy()
        dteam[:, 0] //= 3
        titulo = f"{a.det} 30 fps + equipo + union"
    else:
        E = CNNEmbedder.load(a.reid).embed(crops_for(c["frames"][0].parent, dteam), use_proj=True)
        E = E - E.mean(0)
        E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
        out = run_bytetrack(c, dteam, image_cmc(c["frames"]), E, emb_thr=0.25, team_gate=True)
    r = track_quality(c, out)
    print({k: round(v, 3) for k, v in r.items()}, flush=True)
    M = match_per_frame(c["visible"], c["present"], out, c["T"])
    # equipo por track (voto de sus detecciones)
    from .trackers.kalman import iou_matrix
    team_of = {}
    for f in range(c["T"]):
        o = out[out[:, 0] == f]
        d = dteam[dteam[:, 0] == f]
        if len(o) and len(d):
            iou = iou_matrix(o[:, 2:6], d[:, 1:5])
            for k in range(len(o)):
                j = iou[k].argmax()
                if iou[k, j] > 0.6 and d[j, 6] >= 0:
                    team_of.setdefault(int(o[k, 1]), []).append(int(d[j, 6]))
    team_of = {t: int(np.bincount(v).argmax()) for t, v in team_of.items()}
    # cambios de identidad por jugador y frame
    switch = np.zeros(M.shape, bool)
    last = np.full(M.shape[1], -1)
    for f in range(c["T"]):
        for p in np.nonzero(M[f] >= 0)[0]:
            if last[p] >= 0 and M[f, p] != last[p]:
                switch[f, p] = True
            last[p] = M[f, p]
    sw_frames = {}
    for f, p in zip(*np.nonzero(switch)):
        for g in range(f, min(f + 8, c["T"])):           # mantener el aviso 0,8 s
            sw_frames.setdefault(g, set()).add((int(M[f, p]), f))
    dst = Path(a.out or rd / f"predicciones_{a.det}.mp4")
    tmp = dst.with_suffix(".frames")
    tmp.mkdir(exist_ok=True)
    s = a.escala
    n_sw = 0
    for f in range(c["T"]):
        img = cv2.imread(str(c["frames"][f]))
        L, R = img.copy(), img.copy()
        o = out[out[:, 0] == f]
        bad = {t for t, _ in sw_frames.get(f, set())}
        for row in o:
            t = int(row[1])
            x1, y1, x2, y2 = [int(v) for v in row[2:6]]
            col = TEAM_COL[team_of.get(t, -1)]
            cv2.rectangle(L, (x1, y1), (x2, y2), col, 2)
            if t in bad:
                cv2.rectangle(L, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), (0, 0, 255), 3)
            cv2.putText(L, str(t), (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2, cv2.LINE_AA)
        n_sw += int(switch[f].sum())
        for p in np.nonzero(c["present"][f])[0]:
            x1, y1, x2, y2 = [int(v) for v in c["visible"][f, p]]
            found = M[f, p] >= 0
            col = id_color(p) if found else (255, 255, 255)
            cv2.rectangle(R, (x1, y1), (x2, y2), col, 2 if found else 1)
            lab = ("A" if c["cls"][p] == 2 else "") + str(p)
            cv2.putText(R, lab, (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2, cv2.LINE_AA)
        for im, txt in ((L, f"PREDICCION ({titulo})  ids nuevas/cambiadas: {n_sw}"),
                        (R, "ETIQUETADO A MANO (blanco = no encontrado)")):
            cv2.rectangle(im, (0, 0), (im.shape[1], 30), (0, 0, 0), -1)
            cv2.putText(im, txt, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(L, f"{f / 10:4.1f} s", (8, img.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (255, 255, 255), 2, cv2.LINE_AA)
        both = np.concatenate([L, R], 1)
        both = cv2.resize(both, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(tmp / f"{f:06d}.jpg"), both, [cv2.IMWRITE_JPEG_QUALITY, 92])
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "10", "-i", str(tmp / "%06d.jpg"),
                    "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-crf", "23", str(dst)], check=True)
    for p in tmp.glob("*.jpg"):
        p.unlink()
    tmp.rmdir()
    print(dst)


if __name__ == "__main__":
    main()
