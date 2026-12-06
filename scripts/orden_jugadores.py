"""¿Están los jugadores demasiado ordenados? Métricas de colocación y movimiento en imagen, sin etiquetas.

    python scripts/orden_jugadores.py real:video.mp4 ... sim:configs/scenarios/partido.yaml@veo2

Para comparar vídeo real (cualquier cámara, sin calibrar) con la simulación táctica (sin render) se usan medidas que
casi no dependen de la cámara, en unidades de **altura de persona** (h) en la imagen:

- `alineados`: fracción de jugadores en la fila más larga (≥ 4 pies sobre una recta, a < 0,3 h de ella, sin huecos de
  más de 4 h). Una recta del campo sigue siendo recta en la imagen, así que la medida no depende de la perspectiva.
- `quietos`: fracción de jugadores que se mueven a menos de 0,5 m/s respecto al campo.
- `v50`, `v90`: mediana y percentil 90 de la velocidad (m/s, tomando h ≈ 1,8 m).
- `coherencia`: coseno medio entre las direcciones de los que se mueven (> 1,5 m/s); 1 = todos hacia el mismo lado.
- `huecos_cv`: variación (desviación / media) de los huecos entre vecinos de esa fila; bajo = espaciado regular.
- `vecino_cv`: variación (desviación / media) de la distancia al vecino más próximo; bajo = reparto regular.

Vídeo real: personas de YOLO11n (COCO) cada 0,1 s durante 0,4 s en anclas cada 2 s; el movimiento de la cámara se
compensa con una homografía de puntos del fondo (ORB, sin las cajas). Solo cuentan los planos abiertos (≥ 8 personas
con altura mediana < 15 % de la imagen). Simulación: los mismos cálculos con las cajas proyectadas del simulador
(visibles ≥ 50 %), ruido de 0,04 h en los pies como el de un detector, y la homografía exacta de la cámara.

Regla del proyecto: el GT del clip real de prueba es solo para medir el tracking; aquí no se usa ningún GT real.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

H_M = 1.8           # altura de persona supuesta (m)
DT, K = 0.1, 4      # 4 pasos de 0,1 s
ANCLA_S = 2.0


# ----------------------------------------------------------------------------- medidas comunes
def alineados(P, h, tol=0.3, hueco=4.0, minimo=4):
    """Fracción de puntos en la fila más larga y variación (desv./media) de los huecos dentro de ella."""
    n = len(P)
    if n < minimo:
        return np.nan, np.nan
    best, best_cv = 0, np.nan
    for i in range(n):
        for j in range(i + 1, n):
            d = P[j] - P[i]
            L = np.linalg.norm(d)
            if L < 1e-6:
                continue
            u = d / L
            nrm = np.array([-u[1], u[0]])
            off = np.abs((P - P[i]) @ nrm) / h
            idx = np.nonzero(off < tol)[0]
            if len(idx) < max(minimo, best + 1):
                continue
            s = (P[idx] - P[i]) @ u
            o = np.argsort(s)
            s, hh = s[o], h[idx][o]
            # cadena más larga sin huecos grandes (en alturas locales)
            gaps = np.diff(s) / (0.5 * (hh[1:] + hh[:-1]))
            run = cur = 1
            ini = r0 = 0
            for k, g in enumerate(gaps):
                if g < hueco:
                    cur += 1
                else:
                    cur, ini = 1, k + 1
                if cur > run:
                    run, r0 = cur, ini
            if run > best:
                best = run
                gg = gaps[r0:r0 + run - 1]
                best_cv = float(gg.std() / max(gg.mean(), 1e-6)) if run >= minimo else np.nan
    return (best / n if best >= minimo else 0.0), best_cv


def vecino_cv(P, h):
    if len(P) < 4:
        return np.nan
    D = np.linalg.norm(P[:, None] - P[None], axis=2) / np.sqrt(h[:, None] * h[None])
    np.fill_diagonal(D, np.inf)
    nn = D.min(1)
    return float(nn.std() / nn.mean())


def movimiento(V):
    """V: (n, 2) velocidades en m/s (en la imagen, compensada la cámara)."""
    if len(V) < 4:
        return {}
    sp = np.linalg.norm(V, axis=1)
    out = {"quietos": float((sp < 0.5).mean()), "v50": float(np.median(sp)), "v90": float(np.percentile(sp, 90))}
    m = sp > 1.5
    if m.sum() >= 3:
        u = V[m] / sp[m, None]
        C = u @ u.T
        k = m.sum()
        out["coherencia"] = float((C.sum() - k) / (k * (k - 1)))
    return out


def resumen(filas):
    ks = sorted({k for f in filas for k in f})
    return {k: float(np.nanmean([f.get(k, np.nan) for f in filas])) for k in ks}, len(filas)


# ----------------------------------------------------------------------------- vídeo real
_DET = None


def detectar(im):
    global _DET
    if _DET is None:
        from ultralytics import YOLO
        _DET = YOLO("yolo11n.pt")
    r = _DET(im[..., ::-1].copy(), classes=[0], conf=0.35, imgsz=1280, verbose=False)[0]
    return r.boxes.xyxy.cpu().numpy()


def homografia(a, b, cajas_a, cajas_b):
    ga, gb = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
    ma, mb = np.full(ga.shape, 255, np.uint8), np.full(gb.shape, 255, np.uint8)
    for m, cs in ((ma, cajas_a), (mb, cajas_b)):
        for x0, y0, x1, y1 in cs:
            m[max(0, int(y0) - 5):int(y1) + 5, max(0, int(x0) - 5):int(x1) + 5] = 0
    orb = cv2.ORB_create(3000)
    ka, da = orb.detectAndCompute(ga, ma)
    kb, db = orb.detectAndCompute(gb, mb)
    if da is None or db is None or len(ka) < 30 or len(kb) < 30:
        return None
    mt = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
    good = [m[0] for m in mt if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
    if len(good) < 25:
        return None
    A = np.float32([ka[m.queryIdx].pt for m in good])
    B = np.float32([kb[m.trainIdx].pt for m in good])
    H, inl = cv2.findHomography(A, B, cv2.RANSAC, 2.0)
    if H is None or inl.sum() < 20:
        return None
    return H


def _pies(c):
    return np.stack([(c[:, 0] + c[:, 2]) / 2, c[:, 3]], 1), c[:, 3] - c[:, 1]


def _aplicar(H, P):
    q = np.c_[P, np.ones(len(P))] @ H.T
    return q[:, :2] / q[:, 2:3]


def enlazar(P0, h0, P1, h1, gate=0.5):
    if len(P0) == 0 or len(P1) == 0:
        return []
    C = np.linalg.norm(P0[:, None] - P1[None], axis=2) / np.sqrt(h0[:, None] * h1[None])
    r, c = linear_sum_assignment(np.where(C < gate, C, 1e3))
    return [(i, j) for i, j in zip(r, c) if C[i, j] < gate]


def filas_video(path, max_anclas=60):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    Hh = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    paso = max(1, int(round(DT * fps)))
    anclas = np.arange(0, tot - K * paso - 1, int(ANCLA_S * fps))
    if len(anclas) > max_anclas:
        anclas = anclas[np.linspace(0, len(anclas) - 1, max_anclas).astype(int)]
    filas = []
    for a in anclas:
        ims = []
        for k in range(K + 1):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(a + k * paso))
            ok, im = cap.read()
            if not ok:
                break
            ims.append(im)
        if len(ims) < K + 1:
            continue
        c0 = detectar(ims[0])
        P0, h0 = _pies(c0)
        if len(P0) < 8 or np.median(h0) > 0.15 * Hh:
            continue                                     # plano cerrado: no sirve para la colocación
        al, hc = alineados(P0, h0)
        f = {"alineados": al, "huecos_cv": hc, "vecino_cv": vecino_cv(P0, h0), "n": len(P0)}
        # seguir a cada persona 0,4 s compensando la cámara
        cadena = {i: i for i in range(len(P0))}
        Pk, hk, ck, Htot = P0, h0, c0, np.eye(3)
        ok = True
        for k in range(1, K + 1):
            c1 = detectar(ims[k])
            H = homografia(ims[k - 1], ims[k], ck, c1)
            if H is None:
                ok = False
                break
            Htot = H @ Htot
            P1, h1 = _pies(c1)
            pares = dict(enlazar(_aplicar(H, Pk), hk, P1, h1))
            cadena = {i0: pares[j] for i0, j in cadena.items() if j in pares}
            Pk, hk, ck = P1, h1, c1
        if ok and cadena:
            i0 = np.array(list(cadena))
            i4 = np.array([cadena[i] for i in i0])
            d = (Pk[i4] - _aplicar(Htot, P0[i0])) / (0.5 * (h0[i0] + hk[i4]))[:, None]
            f.update(movimiento(d * H_M / (K * DT)))
        filas.append(f)
    return filas


# ----------------------------------------------------------------------------- simulación (sin render)
def filas_sim(spec, seeds=range(10), segundos=60, ruido=0.04):
    """spec: escenario[@veo|@veo2]. Genera tácticas y cámara como batch.py, sin render."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from rucksim.boxsim.render import render_boxes
    from rucksim.camera.operator import operator_config_from_dict, simulate_operator
    from rucksim.pipeline import load_scenario
    from rucksim.tactical.sim import config_from_dict, run_tactical
    ruta, _, estilo = spec.partition("@")
    estilo, _, des = estilo.partition("@")          # escenario@veo2@0 → sin desorden (movimiento de antes)
    filas = []
    for seed in seeds:
        rng = np.random.default_rng(seed + 77)
        scn = load_scenario(ruta)
        scn["tactical"]["duration_s"] = segundos
        cam_cfg = {**scn.get("camera", {}), "seed": seed}
        if estilo in ("veo", "veo2"):
            hgt, sb = rng.uniform(3.5, 6), rng.uniform(2.5, 6)
            cam_cfg.update({"height_m": [hgt, hgt + 0.01], "setback": [sb, sb + 0.01], "side": "lateral",
                            "cam_x": [-3.0, 3.0], "hfov_deg": [35.0, 80.0], "zoom_style": [1.15, 1.5],
                            "jitter_deg": [0.0, 0.03], "width": 1280, "height": 720})
            scn["tactical"]["pitch_small"] = True
            if estilo == "veo2":
                cam_cfg.update({"hfov_deg": [50.0, 85.0], "zoom_style": [1.3, 1.8], "tilt_bias_deg": [3.0, 8.0]})
        tc = {**scn["tactical"], "seed": seed}
        if des:
            tc["desorden"] = float(des)
        sim = run_tactical(config_from_dict(tc))
        cam = simulate_operator(sim, operator_config_from_dict(cam_cfg))
        gt = render_boxes(sim, cam, scale=0.25)
        fps = sim.fps
        paso = int(round(DT * fps))
        for a in range(0, sim.n_frames - K * paso - 1, int(ANCLA_S * fps)):
            b = a + K * paso
            m = (gt.vis[a] >= 0.5) & np.isfinite(gt.amodal[a, :, 0]) & (gt.in_frame[a] > 0.9)   # árbitros incluidos: el detector también los ve
            if m.sum() < 8:
                continue
            c = gt.amodal[a, m]
            P0, h0 = _pies(c)
            if np.median(h0) > 0.15 * cam.height:
                continue
            P0 = P0 + rng.normal(0, ruido, P0.shape) * h0[:, None]
            al, hc = alineados(P0, h0)
            f = {"alineados": al, "huecos_cv": hc, "vecino_cv": vecino_cv(P0, h0), "n": int(m.sum())}
            mb = m & np.isfinite(gt.amodal[b, :, 0])
            if mb.sum() >= 4:
                Pa, ha = _pies(gt.amodal[a, mb])
                Pb, hb = _pies(gt.amodal[b, mb])
                Pa = Pa + rng.normal(0, ruido, Pa.shape) * ha[:, None]
                Pb = Pb + rng.normal(0, ruido, Pb.shape) * hb[:, None]
                d = (Pb - _aplicar(cam.image_to_image(a, b), Pa)) / (0.5 * (ha + hb))[:, None]
                f.update(movimiento(d * H_M / (K * DT)))
            filas.append(f)
    return filas


def main():
    res = {}
    for spec in sys.argv[1:]:
        nombre, ruta = spec.split(":", 1)
        filas = filas_sim(ruta) if nombre.startswith("sim") else filas_video(ruta)
        res[nombre] = resumen(filas)
        print(f"{nombre}: {res[nombre][1]} planos abiertos", flush=True)
    ks = ["alineados", "huecos_cv", "vecino_cv", "quietos", "v50", "v90", "coherencia", "n"]
    print(f"{'':12s}" + "".join(f"{n[:11]:>12s}" for n in res))
    for k in ks:
        print(f"{k:12s}" + "".join(f"{res[n][0].get(k, np.nan):12.2f}" for n in res))
    return res


if __name__ == "__main__":
    main()
