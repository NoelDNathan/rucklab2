"""Calibración del vídeo real (Veo, campo multideporte; las líneas de rugby son las blancas) por homografía del suelo.

    python -m tracking_lab.calib_real --out outputs/real/prueba1-corte/calib.npz

Modelo del campo (x a lo largo, desde la línea de ensayo hacia el medio campo; y a lo ancho, desde la banda cercana):
bandas y = 0 e y = W, ensayo x = 0, 22 m, línea de 10 m (en este campo solo hay cruces pintadas) y medio campo; las
líneas de 5 y 15 m paralelas a la banda solo se pintan como cruces en esas transversales.

Arranque (frame 0), como un clic a mano: se identifican a ojo la banda, la línea de ensayo (pasa por la base de los
palos), la de 22 y la transversal de las cruces, y la homografía se ajusta con esas líneas probando qué línea es cada
trazo de las cruces (5 / 15 m desde cada banda) y dejando libres el ancho del campo y la distancia de la transversal.
Gana con claridad (1,6 px frente a 5,0 de la siguiente): cruces a 5 y 15 m de la banda cercana, transversal a 35 m de
la línea de ensayo (la de 10 m: el medio campo a 45 m, campo de ~90 m) y ancho 62,6 m. No se usa el etiquetado.

Cámara: con las mismas líneas del frame 0 se ajusta una cámara (centro, rotación, focal; punto principal en el centro
de la imagen; 2,25 px de error): queda en el medio campo (x = 44,0 m), 4,0 m por detrás de la banda y a 4,3 m de
altura, con focal 877 px (72° de campo horizontal). La cámara de Veo
es virtual y gira sobre un punto fijo, así que en cada frame solo cambian la rotación y el zoom (4 parámetros); una
homografía libre (8) resbala a lo largo de las líneas.

Frames siguientes: predicción con el movimiento de la cámara (homografías entre frames), convertida a rotación y zoom,
y ajuste para que los puntos del modelo caigan sobre las líneas blancas detectadas (distancia truncada, de grueso a
fino), con un término que la ata a la predicción.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares

from .banda import green_mask

# Arranque del frame 0 de prueba1-corte (frame 2400 del vídeo): homografía suelo → imagen (8 parámetros) y cámara
# ajustada a las mismas líneas: centro (m), rotación (Rodrigues) y focal (px).
CAM0_PRUEBA1 = dict(C=[44.015945, -4.034819, 4.324301], rvec=[1.58589, 0.857376, -0.686321], f=876.708191)
H0_PRUEBA1 = np.array([-9.6027e-01, 2.620101e+01, 1.5862089e+02, -4.1258e+00, 2.80667e+00, 2.9129584e+02,
                       -2.115e-02, 1.282e-02, 1.0])


def model_points(D, W, step=0.25, cross=1.5):
    """Puntos (N, 2) sobre las líneas blancas: continuas y cruces de las 5/15 m con las transversales."""
    hl = D + 10.0
    cont = [((0, 0), (2 * hl, 0)), ((0, W), (2 * hl, W))]
    for x in (0.0, 22.0, hl, 2 * hl - 22.0, 2 * hl):
        cont.append(((x, 0), (x, W)))
    pts = [np.linspace(a, b, int(np.hypot(*np.subtract(b, a)) / step) + 1) for a, b in cont]
    for x in (22.0, D, hl, 2 * hl - D, 2 * hl - 22.0):
        for y in (5.0, 15.0, W - 15.0, W - 5.0):
            s = np.arange(-cross, cross + 1e-6, step)
            pts.append(np.c_[x + s, np.full_like(s, y)])
            if x in (D, 2 * hl - D):
                pts.append(np.c_[np.full_like(s, x), y + s])
    return np.concatenate(pts)


def white_mask(img, boxes=(), work=640):
    """Líneas pintadas (como en `banda.white_segments`): top-hat del brillo, poca saturación, junto al césped."""
    scale = work / img.shape[1]
    small = cv2.resize(img, None, fx=scale, fy=scale)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    th = cv2.morphologyEx(hsv[..., 2], cv2.MORPH_TOPHAT, k)
    white = ((th > 30) & (hsv[..., 1] < 90)).astype(np.uint8)
    white[~(cv2.dilate(green_mask(small).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)] = 0
    for b in boxes:
        x0, y0, x1, y1 = (int(v * scale) for v in b)
        white[max(0, y0 - 2):y1 + 3, max(0, x0 - 2):x1 + 3] = 0
    return white, scale


def _proj(H, P):
    q = np.c_[P, np.ones(len(P))] @ H.T
    return q[:, :2] / q[:, 2:3], q[:, 2]


def _h(v):
    return np.r_[v, 1.0].reshape(3, 3)


def fit_frame(H_pred, dt, scale, P, shape, taus=(20.0, 8.0, 4.0), prior_px=6.0, grid=None):
    """Ajusta la homografía a la transformada de distancia `dt` (en píxeles de trabajo)."""
    h, w = shape
    grid = grid if grid is not None else _grid_from(H_pred, w, h)
    g_pred, _ = _proj(H_pred, grid)
    v = (H_pred / H_pred[2, 2]).ravel()[:8]
    info = {}
    for tau in taus:
        def res(x):
            H = _h(x)
            q, z = _proj(H, P)
            ok = (z > 0) & (q[:, 0] >= 0) & (q[:, 0] < w) & (q[:, 1] >= 0) & (q[:, 1] < h)
            d = np.full(len(P), 0.0)
            if ok.any():
                d[ok] = np.minimum(map_coordinates(dt, [q[ok, 1] * scale, q[ok, 0] * scale], order=1), tau * scale)
            d = d / (tau * scale) * np.sqrt(ok.mean() + 1e-9)     # solo cuenta lo que cae dentro de la imagen
            gq, _ = _proj(H, grid)
            pr = ((gq - g_pred) / prior_px).ravel() * np.sqrt(len(P) / max(len(grid), 1)) * 0.05
            return np.r_[d, pr]
        r = least_squares(res, v, x_scale="jac", max_nfev=60, method="trf", loss="linear")
        v = r.x
    H = _h(v)
    q, z = _proj(H, P)
    ok = (z > 0) & (q[:, 0] >= 0) & (q[:, 0] < w) & (q[:, 1] >= 0) & (q[:, 1] < h)
    if ok.any():
        dd = map_coordinates(dt, [q[ok, 1] * scale, q[ok, 0] * scale], order=1) / scale
        info = {"visibles": int(ok.sum()), "inliers": float((dd < 3).mean())}
    return H, info


def _grid_from(H, w, h):
    """Puntos del suelo que caen en la imagen (para el término de la predicción)."""
    px = np.array([[x, y] for x in np.linspace(0.1 * w, 0.9 * w, 5) for y in np.linspace(0.45 * h, 0.95 * h, 4)])
    g, _ = _proj(np.linalg.inv(H), px)
    return g


def decompose(H, size=(1280, 720)):
    """Homografía suelo → imagen ⇒ (focal, R, C) con el punto principal en el centro de la imagen."""
    c = np.array(size, float) / 2
    T = np.array([[1, 0, -c[0]], [0, 1, -c[1]], [0, 0, 1]])
    Hc = T @ H
    h1, h2 = Hc[:, 0], Hc[:, 1]
    f = float(np.sqrt(-(h1[0] * h2[0] + h1[1] * h2[1]) / (h1[2] * h2[2])))
    A = np.diag([1 / f, 1 / f, 1]) @ Hc
    A /= (np.linalg.norm(A[:, 0]) + np.linalg.norm(A[:, 1])) / 2
    if A[2, 2] < 0:
        A = -A
    R = np.c_[A[:, 0], A[:, 1], np.cross(A[:, 0], A[:, 1])]
    U, _, Vt = np.linalg.svd(R)
    R = U @ Vt
    return f, R, -R.T @ A[:, 2]


def _rodrigues(w):
    return cv2.Rodrigues(np.asarray(w, float).reshape(3, 1))[0]


class RotZoomCamera:
    """Centro fijo C; por frame θ = (rotación respecto a R0 en vector de Rodrigues, log del zoom)."""

    def __init__(self, f0, R0, C, size=(1280, 720)):
        self.f0, self.R0, self.C, self.size = f0, R0, np.asarray(C, float), size

    def H(self, th):
        f = self.f0 * np.exp(th[3])
        K = np.array([[f, 0, self.size[0] / 2], [0, f, self.size[1] / 2], [0, 0, 1]])
        R = _rodrigues(th[:3]) @ self.R0
        return K @ R @ np.c_[np.eye(3)[:, :2], -self.C]

    def from_h(self, H, th0, grid):
        """θ cuya homografía se parece más a H en los puntos `grid` del suelo."""
        g, _ = _proj(H, grid)
        r = least_squares(lambda th: (_proj(self.H(th), grid)[0] - g).ravel(), th0, method="lm")
        return r.x


def fit_frame_cam(cam, th_pred, dt, scale, P, shape, grid, taus=(20.0, 8.0, 4.0), prior_px=6.0):
    h, w = shape
    g_pred, _ = _proj(cam.H(th_pred), grid)
    th = th_pred.copy()
    for tau in taus:
        def res(x):
            q, z = _proj(cam.H(x), P)
            ok = (z > 0) & (q[:, 0] >= 0) & (q[:, 0] < w - 1) & (q[:, 1] >= 0) & (q[:, 1] < h - 1)
            d = np.zeros(len(P))
            if ok.any():
                d[ok] = np.minimum(map_coordinates(dt, [q[ok, 1] * scale, q[ok, 0] * scale], order=1), tau * scale)
            n = max(int(ok.sum()), 1)
            d = d / (tau * scale) / np.sqrt(n)
            gq, _ = _proj(cam.H(x), grid)
            return np.r_[d, ((gq - g_pred) / prior_px).ravel() / np.sqrt(len(grid)) * 0.3]
        th = least_squares(res, th, x_scale="jac", max_nfev=80).x
    q, z = _proj(cam.H(th), P)
    ok = (z > 0) & (q[:, 0] >= 0) & (q[:, 0] < w - 1) & (q[:, 1] >= 0) & (q[:, 1] < h - 1)
    info = {}
    if ok.any():
        dd = map_coordinates(dt, [q[ok, 1] * scale, q[ok, 0] * scale], order=1) / scale
        info = {"visibles": int(ok.sum()), "inliers": float((dd < 3).mean())}
    return th, info


def calibrate(frames, dets, Hs, H0, D, W, min_inliers=0.25, cam0=None):
    P = model_points(D, W)
    img0 = cv2.imread(str(frames[0]))
    size = (img0.shape[1], img0.shape[0])
    if cam0 is not None:
        f0, R0, C = cam0["f"], _rodrigues(cam0["rvec"]), np.asarray(cam0["C"], float)
    else:
        f0, R0, C = decompose(H0, size)
    cam = RotZoomCamera(f0, R0, C, size)
    H0 = cam.H(np.zeros(4))
    grid = _grid_from(H0, *size)
    ths = [cam.from_h(H0, np.zeros(4), grid)]
    infos = [{"usado": "arranque", "camara": {"focal_px": f0, "centro_m": C.round(2).tolist()}}]
    for f in range(1, len(frames)):
        H_prev = cam.H(ths[-1])
        Hp = (Hs[f] if Hs[f] is not None else np.eye(3)) @ H_prev
        grid = _grid_from(H_prev, *size)
        th_pred = cam.from_h(Hp, ths[-1], grid)
        img = cv2.imread(str(frames[f]))
        white, scale = white_mask(img, dets[dets[:, 0] == f, 1:5] if len(dets) else ())
        dt = cv2.distanceTransform((white == 0).astype(np.uint8), cv2.DIST_L2, 3)
        th, info = fit_frame_cam(cam, th_pred, dt, scale, P, img.shape[:2], grid)
        if info.get("inliers", 0) < min_inliers:
            th, info = th_pred, dict(info, usado="prediccion")
        ths.append(th)
        infos.append(info)
        if f % 100 == 0:
            print(f, info, flush=True)
    Hg = np.array([cam.H(t) for t in ths])
    return Hg / Hg[:, 2:3, 2:3], infos, cam, np.array(ths)


def draw(img, H, D, W):
    hl = D + 10.0
    segs = [((0, 0), (2 * hl, 0)), ((0, W), (2 * hl, W))] + [((x, 0), (x, W)) for x in (0, 22, D, hl)] + \
           [((0, y), (2 * hl, y)) for y in (5, 15, W - 15, W - 5)]
    for a, b in segs:
        q, z = _proj(H, np.linspace(a, b, 300))
        q = q[z > 0]
        for p0, p1 in zip(q[:-1], q[1:]):
            if np.abs(np.r_[p0, p1]).max() < 1e4:
                cv2.line(img, tuple(map(int, p0)), tuple(map(int, p1)), (0, 0, 255), 1, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="outputs/real/prueba1-corte/frames30")
    ap.add_argument("--dets", default="outputs/real/prueba1-corte/dets30_rfdetr_bruto.npy")
    ap.add_argument("--D", type=float, default=35.0)
    ap.add_argument("--W", type=float, default=62.6)
    ap.add_argument("--out", default="outputs/real/prueba1-corte/calib.npz")
    ap.add_argument("--vistas", default=None, help="carpeta para guardar frames con el modelo dibujado")
    ap.add_argument("--metodo", default="segmentos", choices=["segmentos", "camara"])
    a = ap.parse_args()
    from .eval_real import image_cmc
    frames = sorted(Path(a.frames).glob("*.jpg"))
    d = np.load(a.dets)
    d = d[d[:, 5] >= 0.3]
    if a.metodo == "camara":
        Hg, infos, cam, ths = calibrate(frames, d, image_cmc(frames), H0_PRUEBA1.reshape(3, 3), a.D, a.W,
                                         cam0=CAM0_PRUEBA1)
        np.savez(a.out, H_ground=Hg, D=a.D, W=a.W, theta=ths, f0=cam.f0, R0=cam.R0, C=cam.C)
    else:
        Hg, infos = calibrate_lines(frames, d, image_cmc(frames), H0_PRUEBA1.reshape(3, 3), a.D, a.W)
        np.savez(a.out, H_ground=Hg, D=a.D, W=a.W, C=np.asarray(CAM0_PRUEBA1["C"]))
        err = [i["error_px"] for i in infos if "error_px" in i]
        print(f"error mediano por frame (px): {np.median(err):.2f}, p90 {np.percentile(err, 90):.2f}")
    n_pred = sum(i.get("usado") == "prediccion" for i in infos)
    print(f"{len(frames)} frames, con predicción {n_pred}")
    if a.vistas:
        Path(a.vistas).mkdir(parents=True, exist_ok=True)
        for f in range(0, len(frames), 150):
            cv2.imwrite(str(Path(a.vistas) / f"{f:04d}.jpg"), draw(cv2.imread(str(frames[f])), Hg[f], a.D, a.W))



# ----------------------------------------------------------------------------- ajuste por segmentos asociados
def model_lines(D, W, cross=3.0):
    """Líneas del modelo: (recta en el suelo (a, b, c), tramo válido [(x0, y0), (x1, y1)])."""
    hl = D + 10.0
    L = [((0, 1, 0), ((0, 0), (2 * hl, 0))), ((0, 1, -W), ((0, W), (2 * hl, W)))]
    for x in (0.0, 22.0, hl, 2 * hl - 22.0, 2 * hl):
        L.append(((1, 0, -x), ((x, 0), (x, W))))
    for x in (22.0, D, hl, 2 * hl - D, 2 * hl - 22.0):
        for y in (5.0, 15.0, W - 15.0, W - 5.0):
            L.append(((0, 1, -y), ((x - cross, y), (x + cross, y))))
        if x in (D, 2 * hl - D):
            for y in (5.0, 15.0, W - 15.0, W - 5.0):
                L.append(((1, 0, -x), ((x, y - cross), (x, y + cross))))
    return [(np.asarray(l, float), np.asarray(t, float)) for l, t in L]


def segments(img, boxes=(), work=640, min_len=25):
    white, scale = white_mask(img, boxes, work)
    s = cv2.HoughLinesP(white, 1, np.pi / 180, 25, minLineLength=min_len, maxLineGap=10)
    return np.zeros((0, 4)) if s is None else s.reshape(-1, 4) / scale


def _img_line(H, lw):
    l = np.linalg.inv(H).T @ lw
    return l / np.hypot(l[0], l[1])


def associate(H, segs, lines, size, max_px, max_deg=8.0, n=10):
    """Para cada segmento, la línea del modelo cuyo tramo proyectado está más cerca (distancia media y ángulo)."""
    w, h = size
    out = []
    Hinv = np.linalg.inv(H)
    for s in segs:
        P = np.linspace(s[:2], s[2:], n)
        ang = np.degrees(np.arctan2(s[3] - s[1], s[2] - s[0])) % 180
        g, z = _proj(Hinv, P)
        best = None
        for k, (lw, tr) in enumerate(lines):
            li = _img_line(H, lw)
            d = np.abs(np.c_[P, np.ones(n)] @ li).mean()
            la = np.degrees(np.arctan2(-li[0], li[1])) % 180
            da = min(abs(ang - la), 180 - abs(ang - la))
            if d > max_px or da > max_deg:
                continue
            # el segmento tiene que caer (en el suelo) sobre el tramo pintado de esa línea
            u = tr[1] - tr[0]
            t = ((g - tr[0]) @ u) / (u @ u)
            if (z > 0).all() and ((t > -0.15) & (t < 1.15)).mean() < 0.7:
                continue
            if best is None or d < best[0]:
                best = (d, k)
        if best is not None:
            out.append((P, best[1]))
    return out


def fit_frame_lines(H_pred, segs, lines, size, grid, rounds=(30.0, 15.0, 7.0), prior_px=8.0, min_pairs=4):
    """Homografía (8 parámetros) que lleva las líneas del modelo a los segmentos asociados, atada a la predicción."""
    g_pred, _ = _proj(H_pred, grid)
    v = (H_pred / H_pred[2, 2]).ravel()[:8]
    pairs = []
    for max_px in rounds:
        pairs = associate(_h(v), segs, lines, size, max_px)
        kinds = {int(abs(lines[k][0][0]) > 0.5) for _, k in pairs}
        if len(pairs) < min_pairs or len(kinds) < 2:       # hacen falta líneas en las dos direcciones
            return H_pred, {"pares": len(pairs), "usado": "prediccion"}
        P = np.concatenate([p for p, _ in pairs])
        L = np.concatenate([np.repeat(lines[k][0][None], len(p), 0) for p, k in pairs])

        def res(x):
            H = _h(x)
            li = np.linalg.inv(H).T @ L.T
            li = li / np.hypot(li[0], li[1])
            d = np.einsum("ij,ji->i", np.c_[P, np.ones(len(P))], li)
            gq, _ = _proj(H, grid)
            return np.r_[d / np.sqrt(len(P)), ((gq - g_pred) / prior_px).ravel() / np.sqrt(len(grid)) * 0.5]
        v = least_squares(res, v, x_scale="jac", loss="soft_l1", f_scale=3.0 / np.sqrt(len(P)), max_nfev=200).x
    H = _h(v)
    li = np.linalg.inv(H).T @ L.T
    li = li / np.hypot(li[0], li[1])
    d = np.abs(np.einsum("ij,ji->i", np.c_[P, np.ones(len(P))], li))
    return H, {"pares": len(pairs), "error_px": float(np.median(d))}


def calibrate_lines(frames, dets, Hs, H0, D, W):
    lines = model_lines(D, W)
    img0 = cv2.imread(str(frames[0]))
    size = (img0.shape[1], img0.shape[0])
    out, infos = [H0 / H0[2, 2]], [{"usado": "arranque"}]
    for f in range(1, len(frames)):
        Hp = (Hs[f] if Hs[f] is not None else np.eye(3)) @ out[-1]
        img = cv2.imread(str(frames[f]))
        segs = segments(img, dets[dets[:, 0] == f, 1:5] if len(dets) else ())
        H, info = fit_frame_lines(Hp, segs, lines, size, _grid_from(Hp, *size))
        out.append(H / H[2, 2])
        infos.append(info)
        if f % 100 == 0:
            print(f, info, flush=True)
    return np.array(out), infos


if __name__ == "__main__":
    main()
