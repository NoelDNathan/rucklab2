"""Tramos de pista sin contacto en vídeo real sin etiquetas, para entrenar el re-ID entre compañeros.

En el clip etiquetado, los tramos de pista en los que el jugador no toca a nadie son puros (0,997, `oraculo_cortes`):
cada uno es una sola persona. Y dos tramos que coinciden en el tiempo son por fuerza dos personas distintas. Con eso
salen positivos (dos recortes del mismo tramo) y negativos seguros (tramos simultáneos, sobre todo del mismo equipo)
sin etiquetar nada. Aquí no se usa ningún etiquetado.

    # 1) frames (en trozos de 150 s) y detecciones en la GPU
    python -m tracking_lab.tramos_reales frames --video V.mp4 --nombre santboi1 --out outputs/tanda6/tramos
    python -m tracking_lab.tramos_reales detectar --out outputs/tanda6/tramos --device cuda
    # 2) tramos y recortes de cada trozo (CPU, en paralelo)
    python -m tracking_lab.tramos_reales tramos --trozo outputs/tanda6/tramos/santboi1_000

Cada trozo acaba con `tramos.npz`: recortes 128×64 (como `eval_render.crops_for`), tramo, frame, equipo del tramo y
caja. Las confianzas de RF-DETR se pasan a la escala del tracker con la tabla de `MAPA` (cuantiles brutos → finales
del clip prueba1, sacados solo de detecciones: sin etiquetas).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np

PERSON = 1
MAPA = Path(__file__).parent / "data" / "mapa_conf_rfdetr.npz"


def guardar_mapa(bruto="outputs/real/prueba1-corte/dets30_rfdetr_bruto.npy",
                 final="outputs/real/prueba1-corte/dets30_rfdetr.npy"):
    """Tabla monótona confianza bruta → confianza en la escala del tracker (la de `det_rfdetr --igualar`)."""
    a, b = np.load(bruto)[:, 5], np.load(final)[:, 5]
    q = np.linspace(0, 1, 201)
    MAPA.parent.mkdir(exist_ok=True)
    np.savez(MAPA, bruto=np.quantile(a, q), final=np.quantile(b, q))


def mapa_conf(s):
    m = np.load(MAPA)
    return np.interp(s, m["bruto"], m["final"])


def cmd_frames(a):
    dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                                a.video], capture_output=True, text=True).stdout)
    out = Path(a.out)
    malos = json.loads(Path(a.excluir).read_text()).get(a.nombre, []) if a.excluir else []
    for k, t0 in enumerate(np.arange(0, dur - 5, a.trozo)):
        d = out / f"{a.nombre}_{k:03d}" / "frames"
        d.mkdir(parents=True, exist_ok=True)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t0:.2f}", "-i", a.video, "-t", str(a.trozo),
                        "-vf", f"fps={a.fps},scale=1280:720", "-q:v", "3", "-start_number", "0",
                        str(d / "%06d.jpg")], check=True)
        # intervalos dañados del archivo (segundos del vídeo) → frames de este trozo
        exc = [[int((s - t0) * a.fps), int(np.ceil((e - t0) * a.fps))] for s, e in malos
               if e > t0 and s < t0 + a.trozo]
        (d.parent / "info.json").write_text(json.dumps({"video": a.nombre, "t0": float(t0), "fps": a.fps,
                                                        "excluir": exc}))
        print(d.parent.name, len(list(d.glob("*.jpg"))), flush=True)


def cmd_detectar(a):
    import cv2
    import rfdetr
    model = rfdetr.RFDETRMedium(resolution=960, device=a.device)
    for tz in sorted(p for p in Path(a.out).iterdir() if (p / "frames").is_dir()):
        dst = tz / "dets_bruto.npy"
        if dst.exists():
            continue
        fr = sorted((tz / "frames").glob("*.jpg"))
        rows, t0 = [], time.time()
        for i in range(0, len(fr), a.lote):
            ims = [cv2.imread(str(p))[:, :, ::-1].copy() for p in fr[i:i + a.lote]]
            preds = model.predict(ims, threshold=0.1)
            if not isinstance(preds, list):
                preds = [preds]
            for j, p in enumerate(preds):
                for b, s, c in zip(p.xyxy, p.confidence, p.class_id):
                    if int(c) == PERSON:
                        rows.append([i + j, *b, s, -1, 0, 0])
        np.save(dst, np.array(rows, np.float64).reshape(-1, 9))
        print(tz.name, len(fr), "frames", len(rows), "cajas", f"{time.time() - t0:.0f} s", flush=True)


def tramos_de(out, fps, min_s=1.0, min_h=40, borde=4, W=1280, H=720):
    """Filas de `out` en tramos limpios (sin contacto) de ≥ `min_s` s, con caja ≥ `min_h` px y sin tocar el borde."""
    from .oraculo_cortes import contactos, cortar
    cont = contactos(out)
    o, tipo = cortar(out, cont, hueco=max(2, int(fps / 2)))
    ok = np.array([tipo[int(t)] == "limpio" for t in o[:, 1]])
    h = o[:, 5] - o[:, 3]
    ok &= (h >= min_h) & (o[:, 2] > borde) & (o[:, 4] < W - borde) & (o[:, 5] < H - borde)
    o = o[ok]
    keep = np.zeros(len(o), bool)
    for t in np.unique(o[:, 1]):
        k = np.nonzero(o[:, 1] == t)[0]
        if np.ptp(o[k, 0]) >= min_s * fps:
            keep[k] = True
    return o[keep]


def cmd_tramos(a):
    from .banda import detect_lines, filter_dets
    from .eval_real import image_cmc, run_bytetrack
    from .eval_render import crops_for
    from .team_classifier import fit_assign, region_features
    tz = Path(a.trozo)
    info = json.loads((tz / "info.json").read_text())
    fps = info["fps"]
    fr = sorted((tz / "frames").glob("*.jpg"))
    d = np.load(tz / "dets_bruto.npy")
    for s, e in info.get("excluir", []):           # frames dañados: sin detecciones (el hueco corta los tramos)
        d = d[(d[:, 0] < s) | (d[:, 0] > e)]
    t0 = time.time()
    Hs = image_cmc(fr)
    lines, grass = detect_lines(fr, d, Hs, fps)
    d = d[filter_dets(d, lines, grass)].copy()
    d[:, 5] = mapa_conf(d[:, 5])
    out = run_bytetrack({"T": len(fr), "frames": fr, "fps": fps}, d, Hs, None)
    o = tramos_de(out, fps)
    # equipo: color por caja (todas son cajas sin contacto) y voto por tramo
    dd = np.zeros((len(o), 9))
    dd[:, 0], dd[:, 1:5], dd[:, 5], dd[:, 6] = o[:, 0], o[:, 2:6], 1.0, -1
    team = np.full(len(o), -1)
    if len(o) >= 20:
        team, _ = fit_assign(dd, region_features(tz / "frames", dd))
    eq = np.full(len(o), -1)
    for t in np.unique(o[:, 1]):
        k = np.nonzero(o[:, 1] == t)[0]
        v = np.bincount(team[k][team[k] >= 0], minlength=2)
        if v.sum() >= 3 and v.max() >= 0.7 * v.sum():
            eq[k] = int(v.argmax())
    # recortes: uno de cada `cada` frames de cada tramo
    sel = (o[:, 0].astype(int) % a.cada) == 0
    o, eq = o[sel], eq[sel]
    X = crops_for(tz / "frames", np.c_[o[:, 0], o[:, 2:6]])
    np.savez(tz / "tramos.npz", crops=X, tramo=o[:, 1].astype(np.int32), frame=o[:, 0].astype(np.int32),
             equipo=eq.astype(np.int8), caja=o[:, 2:6].astype(np.float32))
    n_tr = len(np.unique(o[:, 1]))
    resumen = {"trozo": tz.name, "frames": len(fr), "dets": int(len(d)), "filas_tracker": int(len(out)),
               "tramos": n_tr, "recortes": int(len(o)), "con_equipo": float((eq >= 0).mean()) if len(eq) else 0.0,
               "seg": round(time.time() - t0)}
    (tz / "tramos.json").write_text(json.dumps(resumen))
    print(json.dumps(resumen), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("frames")
    p.add_argument("--video", required=True)
    p.add_argument("--nombre", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--fps", type=int, default=15)
    p.add_argument("--trozo", type=float, default=150.0)
    p.add_argument("--excluir", default=None, help="JSON {nombre: [[s0, s1], ...]} con intervalos dañados")
    p = sub.add_parser("detectar")
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--lote", type=int, default=16)
    p = sub.add_parser("tramos")
    p.add_argument("--trozo", required=True)
    p.add_argument("--cada", type=int, default=3, help="un recorte de cada N frames (a 15 fps: 5 por segundo)")
    sub.add_parser("mapa")
    a = ap.parse_args()
    {"frames": cmd_frames, "detectar": cmd_detectar, "tramos": cmd_tramos,
     "mapa": lambda a: guardar_mapa()}[a.cmd](a)


if __name__ == "__main__":
    main()
