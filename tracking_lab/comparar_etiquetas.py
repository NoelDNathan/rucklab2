"""Compara un juego de etiquetas con el GT real de prueba1-80s: HOTA/DetA/AssA por umbral, gráfico y vídeo.

Solo mide; no corrige ni desplaza ninguna caja. Las etiquetas y el vídeo son privados (R2), no van a git.

    python -I tracking_lab/comparar_etiquetas.py DATOS SALIDA

DATOS: `gt_mot/gt/gt.txt` (real; clase 1 jugador), `etiquetas.mot.txt` y `cajas.csv` (las que se miden) y `clip.mp4`.
"""
import csv
import json
import subprocess
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

import numpy as np  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402

from tracking_lab.eval.metrics import (ALFAS, BANDA, _frames, _patch_numpy_aliases, hota_banda,  # noqa: E402
                                       match_per_frame, trackeval_metrics)
from tracking_lab.trackers.kalman import iou_matrix  # noqa: E402

T = 300
MARCA = "Claude (a mano)"


def caja(r):
    return (r[2], r[3], r[2] + r[4], r[3] + r[5])


def densa(a):
    ids = np.unique(a[:, 1]).astype(int)
    col = {i: k for k, i in enumerate(ids)}
    vis = np.full((T, len(ids), 4), np.nan)
    for r in a:
        vis[int(r[0]) - 1, col[int(r[1])]] = caja(r)
    return vis, np.isfinite(vis[..., 0])


def medir(gv, gp, tracks):
    _patch_numpy_aliases()
    from trackeval.metrics import HOTA
    gt_ids, gt_b, tr_ids, tr_b = _frames(gv, gp, tracks, T)
    ug, ut = np.unique(np.concatenate(gt_ids)), np.unique(np.concatenate(tr_ids))
    gm, tm = {g: k for k, g in enumerate(ug)}, {t: k for k, t in enumerate(ut)}
    data = {"num_timesteps": T, "num_gt_ids": len(ug), "num_tracker_ids": len(ut),
            "num_gt_dets": int(sum(map(len, gt_ids))), "num_tracker_dets": int(sum(map(len, tr_ids))),
            "gt_ids": [np.array([gm[g] for g in x], int) for x in gt_ids],
            "tracker_ids": [np.array([tm[t] for t in x], int) for x in tr_ids],
            "similarity_scores": [iou_matrix(a, b) for a, b in zip(gt_b, tr_b)]}
    h = HOTA().eval_sequence(data)
    i50 = int(np.nonzero(np.isclose(ALFAS, 0.5))[0][0])
    m = trackeval_metrics(gv, gp, tracks, T)
    r = {f"{k}@0.5": float(h[k][i50]) for k in ("HOTA", "DetA", "AssA", "DetRe", "DetPr", "LocA")}
    r.update(hota_banda(h["HOTA"]))
    r.update({k: m[k] for k in ("IDF1", "IDSW", "CLR_FP", "CLR_FN")})
    r["HOTA"] = m["HOTA"]
    r["HOTA_alfa"] = [float(x) for x in h["HOTA"]]
    M = match_per_frame(gv, gp, tracks, T)
    cambios = sum(int((s[1:] != s[:-1]).sum()) for s in (M[M[:, p] >= 0, p] for p in range(M.shape[1])))
    r["cambios_id_por_jugador"] = cambios / gp.shape[1]
    r["cajas"], r["cajas_gt"] = data["num_tracker_dets"], data["num_gt_dets"]
    return r


def desglose(jug, mias):
    """Aciertos de las cajas medidas según estén marcadas como tapadas, y qué hay junto a las que no casan."""
    por = {}
    for r in mias:
        por.setdefault(int(r["fotograma"]), []).append(([float(r[k]) for k in ("x1", "y1", "x2", "y2")],
                                                        int(r["tapado"])))
    ac = {0: [], 1: []}
    sin = {"sin_caja_real_cerca": 0, "caja_real_mal_ajustada": 0, "caja_real_ya_ocupada": 0}
    for f in range(T):
        g = np.array([caja(r) for r in jug[jug[:, 0] == f + 1]])
        mine = por.get(f, [])
        M = iou_matrix(np.array([m[0] for m in mine]), g)
        got = dict(zip(*linear_sum_assignment(-M)))
        for i, (_, tap) in enumerate(mine):
            ok = i in got and M[i, got[i]] >= 0.5
            ac[tap].append(ok)
            if not ok:
                mx = M[i].max()
                sin["sin_caja_real_cerca" if mx < 0.2 else "caja_real_mal_ajustada" if mx < 0.5
                    else "caja_real_ya_ocupada"] += 1
    return {"acierto_libres": float(np.mean(ac[0])), "n_libres": len(ac[0]),
            "acierto_tapadas": float(np.mean(ac[1])), "n_tapadas": len(ac[1]), "sin_pareja": sin}


def grafico(res, out):
    from tracking_lab.graficos import AZUL, GRIS, TINTA, TINTA2, _plt
    plt = _plt()
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.6, 3.9), gridspec_kw={"width_ratios": [1.25, 1]})
    series = (("v3", "v3 (tracker automático)", GRIS, "--"), ("mias", MARCA, AZUL, "-"))
    a.axvspan(*BANDA, color="#eef3fb", zorder=0)
    a.text(np.mean(BANDA), 0.03, "banda principal\nα 0,50–0,75", ha="center", va="bottom", fontsize=7, color=TINTA2)
    k = (ALFAS >= BANDA[0] - 1e-9) & (ALFAS <= BANDA[1] + 1e-9)
    for key, et, c, ls in series:
        h = np.array(res[key]["HOTA_alfa"])
        a.plot(ALFAS, h, color=c, lw=2, ls=ls, label=et)
        a.plot(ALFAS[k], h[k], "o", color=c, ms=4, markeredgecolor="white", markeredgewidth=0.8)
    a.set_xlabel("umbral de IoU α")
    a.set_ylim(0, 1)
    a.set_title("HOTA según el umbral", fontsize=9, loc="left", color=TINTA)
    a.legend(fontsize=7.5, frameon=False, loc="upper right")
    ms = ("HOTA@0.5", "DetA@0.5", "AssA@0.5", "IDF1")
    x = np.arange(len(ms))
    for i, (key, _, c, _) in enumerate(series):
        v = [res[key][m] for m in ms]
        xs = x + (i - 0.5) * 0.38
        b.bar(xs, v, width=0.36, color=c)
        for xx, vv in zip(xs, v):
            b.text(xx, vv + 0.015, f"{vv:.2f}".replace(".", ","), ha="center", va="bottom", fontsize=7.5, color=TINTA)
    b.set_xticks(x)
    b.set_xticklabels(["HOTA 0,5", "DetA 0,5\n(detección)", "AssA 0,5\n(identidad)", "IDF1"], fontsize=7.5)
    b.set_ylim(0, 1.05)
    b.set_title("Solape del 50 %", fontsize=9, loc="left", color=TINTA)
    for ax in (a, b):
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        ax.set_axisbelow(True)
    fig.suptitle("prueba1 (30 s, real): parecido con las etiquetas reales, solo jugadores", x=0.01, ha="left",
                 fontsize=10.5, color=TINTA)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def video(datos, jug, arb, mias, ids, out):
    import cv2
    from PIL import Image, ImageDraw, ImageFont
    e = 1.5
    W, H = 1920, 1080
    cian, magenta, gris = (255, 220, 0), (200, 0, 255), (190, 190, 190)          # BGR
    fuente = "/usr/share/fonts/truetype/dejavu/DejaVuSans{}.ttf"
    f1 = ImageFont.truetype(fuente.format("-Bold"), 24)
    por_m = {}
    for r in mias:
        por_m.setdefault(int(r[0]) - 1, []).append(r)
    cap = cv2.VideoCapture(str(datos / "clip.mp4"))
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s",
                           f"{W}x{H}", "-r", "10", "-i", "-", "-c:v", "libx264", "-crf", "22", "-preset", "medium",
                           "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    n = 0
    for f in range(T):
        ok, im = cap.read()
        if not ok:
            break
        im = cv2.resize(im, (W, H), interpolation=cv2.INTER_CUBIC)
        g = jug[jug[:, 0] == f + 1]
        m = por_m.get(f, [])
        txt = lambda s, x, y, c: cv2.putText(im, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1,  # noqa: E731
                                             cv2.LINE_AA)
        for filas, col, nombre, abajo in ((g, cian, lambda i: str(i), False),
                                          (m, magenta, lambda i: ids.get(i, str(i)), True)):
            for r in filas:
                x1, y1, x2, y2 = (int(round(v * e)) for v in caja(r))
                cv2.rectangle(im, (x1, y1), (x2, y2), col, 2, cv2.LINE_AA)
                txt(nombre(int(r[1])), x1, y2 + 13 if abajo else y1 - 4, col)
        for r in arb[arb[:, 0] == f + 1]:
            x1, y1, x2, y2 = (int(round(v * e)) for v in caja(r))
            cv2.rectangle(im, (x1, y1), (x2, y2), gris, 1, cv2.LINE_AA)
            txt("arbitro", x1, y1 - 4, gris)
        M = iou_matrix(np.array([caja(r) for r in g]), np.array([caja(r) for r in m]))
        a, b = linear_sum_assignment(-M)
        casan = int((M[a, b] >= 0.5).sum())
        pil = Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(pil, "RGBA")
        d.rectangle((16, 16, 700, 196), fill=(0, 0, 0, 175))
        for y, col, s in ((30, cian[::-1], f"Etiquetas reales (CVAT): {len(g)} jugadores"),
                          (64, magenta[::-1], f"Etiquetas de Claude, a mano: {len(m)}"),
                          (98, gris, "Árbitro de las reales (no cuenta)")):
            d.rectangle((32, y + 4, 56, y + 22), outline=col, width=3)
            d.text((68, y), s, font=f1, fill=(255, 255, 255))
        d.text((32, 132), f"Coinciden (solape ≥ 50 %): {casan}", font=f1, fill=(255, 255, 255))
        d.text((32, 164), f"Fotograma {f + 1}/300  ·  {f / 10:.1f} s".replace(".", ","), font=f1,
               fill=(210, 210, 210))
        ff.stdin.write(cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR).tobytes())
        n += 1
    ff.stdin.close()
    assert ff.wait() == 0 and n == T, f"vídeo incompleto: {n} fotogramas"


def main():
    datos, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    real = np.loadtxt(datos / "gt_mot/gt/gt.txt", delimiter=",")
    jug, arb = real[real[:, 7] == 1], real[real[:, 7] != 1]
    mias = np.loadtxt(datos / "etiquetas.mot.txt", delimiter=",")
    filas = list(csv.DictReader(open(datos / "cajas.csv", encoding="utf-8-sig")))
    ids = {int(r["id_mot"]): r["id_jugador"] for r in csv.DictReader(open(datos / "ids_mot.csv", encoding="utf-8-sig"))}
    gv, gp = densa(jug)
    tr = np.array([(r[0] - 1, r[1], *caja(r)) for r in mias])
    v3 = np.load(RAIZ / "outputs/sam/prueba1/v3.npy")             # 30 fps; fotograma etiquetado k = 3k
    v3 = v3[np.isclose(v3[:, 0] % 3, 0)].copy()
    v3[:, 0] //= 3
    res = {"mias": medir(gv, gp, tr), "v3": medir(gv, gp, v3), "desglose": desglose(jug, filas),
           "cajas_arbitro_quitadas": int(len(arb))}
    alin = {}                                                     # comprobación del desfase de fotogramas
    for o in range(-2, 3):
        t2 = tr.copy()
        t2[:, 0] += o
        M = match_per_frame(gv, gp, t2[(t2[:, 0] >= 0) & (t2[:, 0] < T)], T)
        alin[o] = float((M[gp] >= 0).mean())
    res["alineacion"] = alin
    (out / "hota.json").write_text(json.dumps(res, indent=1))
    for k in ("mias", "v3"):
        print(k, {q: round(v, 3) for q, v in res[k].items() if q != "HOTA_alfa"})
    print(res["desglose"], "\nalineacion", {k: round(v, 3) for k, v in alin.items()})
    grafico(res, out / "hota_etiquetas.png")
    video(datos, jug, arb, mias, ids, out / "comparacion_etiquetas_prueba1.mp4")
    print("ok")


if __name__ == "__main__":
    main()
