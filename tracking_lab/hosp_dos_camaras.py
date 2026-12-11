"""Prueba de dos cámaras en Hospitalet: emparejar las pistas de A (iPhone, en alto) y B (Nothing, a ras de campo, en
la banda opuesta) en un tramo de solape, sin calibrar con las líneas del campo.

1. **Movimiento de cada cámara**: homografía entre frames consecutivos (10 fps) con ORB sobre el fondo (fuera de las
   cajas de personas y, en A, sin la barandilla de abajo) y RANSAC. Las dos cámaras giran y hacen zoom casi sin
   desplazarse: una homografía vale para toda la imagen.
2. **Homografía del suelo A→B** en un instante, con puntos marcados a ojo en un frame de cada cámara (pies de
   jugadores reconocibles por dorsal o por ser el árbitro, marcas del campo) → `--semilla`.
3. **Seguimiento**: H(t+1) = M_B · H(t) · M_A⁻¹, corregida en cada paso emparejando los pies de los jugadores (mismo
   equipo salvo «?»; húngaro con «no emparejar») con un desplazamiento mediano en la imagen de B.
4. **Pistas**: pares (pista A, pista B) emparejados en suficientes instantes.
5. **Comprobación sin GT**: con `--sin-equipo`, el acuerdo de equipo de los emparejados (al azar ≈ 0,5); y, en los
   pares en que las dos pistas tienen número, ¿coincide? (casi no hay: B tiene pocas lecturas limpias).

Resultado (1.ª parte, VID…173521, 184 s; `docs/hospitalet_autoetiquetas.md` §8): con una semilla a mano, la
correspondencia aguanta como mucho ~40 s (acuerdo de equipo 0,83–0,97, ~9 parejas por instante de ~13 personas en
B); más lejos deriva y el acuerdo cae a 0,5–0,7. Relocalizar solo con los jugadores no la recupera. Hace falta un ancla fija:
calibrar cada cámara con el campo (líneas, palos) o semillas cada ~30 s.

    python -m tracking_lab.hosp_dos_camaras --semilla outputs/dos_camaras/semilla.json --out outputs/dos_camaras/prueba
"""
from __future__ import annotations

import os
import argparse
import json
import pickle
import tarfile
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .hosp_cvat import cerca_camara

U = Path(os.environ.get("RUCK_UNIDAS", "outputs/tanda8/unidas"))
IDX = Path("outputs/tanda8/indices")


class Frames:
    """Frames de un tar de `extraer_dos_camaras` (nombres `<cámara>_<frame>.jpg`)."""

    def __init__(self, tar, pref):
        self.tf = tarfile.open(tar)  # noqa: SIM115 (se lee a lo largo de todo el proceso)
        self.n = {int(m.name[len(pref) + 1:-4]): m for m in self.tf.getmembers() if m.name.startswith(pref + "_")}
        self.k = np.array(sorted(self.n))

    def img(self, k):
        return cv2.imdecode(np.frombuffer(self.tf.extractfile(self.n[int(k)]).read(), np.uint8), 1)


def tiempos(video):
    ix = np.load(IDX / f"{video}.npz")
    return (ix["pts"] - ix["pts"][0]) * float(ix["tb"])


def nombres_equipo(video, colores):
    c = colores[video]
    rojo = [c[k][0][2] - c[k][0][0] if c[k][0] else -1e9 for k in ("0", "1")]
    return ("naranja", "negro") if rojo[0] >= rojo[1] else ("negro", "naranja")


class Pistas:
    """Cajas de las pistas unidas de un vídeo, con equipo por nombre (o «arbitro»), número y pies."""

    def __init__(self, video, colores, verdes):
        z = np.load(U / f"{video}.npz")
        self.C = z["cajas"]
        self.num = z["pista_numero"]
        nf, eq, t5 = z["pista_n_frames"], z["pista_equipo"], z["pista_t5"]
        tot = t5.sum(1)
        arb = (tot >= 2) & (t5[:, 1] >= 0.6 * np.maximum(tot, 1e-9))
        ver = verdes.get(video, {})
        for g in np.flatnonzero(arb):                     # la misma regla que hosp_cvat --verde-pistas
            v = ver.get(str(int(g)))
            if v is not None and v[1] >= 2 and v[0] < 0.02:
                arb[g] = False
        nm = nombres_equipo(video, colores)
        self.nm = np.array([*nm, "?"])
        self.equipo = np.array(["arbitro" if arb[g] else (nm[eq[g]] if eq[g] >= 0 else "?") for g in range(len(nf))])
        self.ok = (nf >= 30) & ~cerca_camara(z)
        o = np.argsort(self.C[:, 0], kind="stable")
        self.o, self.f = o, self.C[o, 0]

    def en(self, k):
        """(pistas, pies (N, 2), alto de caja, equipo) en el frame k. Equipo: el de la pista; si no está decidido, el
        de la caja (columna 7); si tampoco, «?» (empareja con cualquiera)."""
        r = self.o[np.searchsorted(self.f, k):np.searchsorted(self.f, k, "right")]
        r = r[self.ok[self.C[r, 1].astype(int)]]
        c = self.C[r]
        g = c[:, 1].astype(int)
        pies = np.stack([(c[:, 2] + c[:, 4]) / 2, c[:, 5]], 1)
        eq = self.equipo[g].copy()
        sin = eq == "?"
        eq[sin] = self.nm[np.where(c[sin, 7] >= 0, c[sin, 7], 2).astype(int)]
        return g, pies, c[:, 5] - c[:, 3], eq

    def cajas(self, k):
        r = self.o[np.searchsorted(self.f, k):np.searchsorted(self.f, k, "right")]
        return self.C[r]


def mascara_fondo(shape, cajas, escala, abajo=0.0, margen=0.15):
    h, w = shape
    m = np.full((h, w), 255, np.uint8)
    for x1, y1, x2, y2 in cajas[:, 2:6] * escala:
        dx, dy = (x2 - x1) * margen, (y2 - y1) * margen
        m[max(int(y1 - dy), 0):int(y2 + dy), max(int(x1 - dx), 0):int(x2 + dx)] = 0
    if abajo:
        m[int((1 - abajo) * h):] = 0
    return m


def movimiento(fr, pistas, abajo=0.0, ancho=960):
    """{k: M} homografía (en píxeles del frame completo) del frame anterior extraído al k; None si falla."""
    orb = cv2.ORB_create(4000)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    prev = None
    M = {}
    for k in fr.k:
        img = fr.img(k)
        s = ancho / img.shape[1]
        g = cv2.cvtColor(cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        mk = mascara_fondo(g.shape, pistas.cajas(k), s, abajo)
        kp, des = orb.detectAndCompute(g, mk)
        if prev is not None and des is not None and prev[1] is not None:
            mt = bf.match(prev[1], des)
            if len(mt) >= 30:
                p0 = np.float32([prev[0][m.queryIdx].pt for m in mt])
                p1 = np.float32([kp[m.trainIdx].pt for m in mt])
                H, inl = cv2.findHomography(p0, p1, cv2.RANSAC, 2.0)
                if H is not None and inl.sum() >= 20:
                    S = np.diag([s, s, 1.0])
                    M[int(k)] = np.linalg.inv(S) @ H @ S
                else:
                    M[int(k)] = None
            else:
                M[int(k)] = None
        prev = (kp, des)
    return M


def proyectar(H, P):
    q = np.c_[P, np.ones(len(P))] @ H.T
    return q[:, :2] / q[:, 2:3]


def emparejar(H, a, b, gate=1.2, equipo=True):
    """a, b = (pistas, pies, alto, equipos). Coste: distancia de los pies en cada imagen (proyectando con H y H⁻¹)
    en altos de caja (≈ 1,8 m), media de las dos; mismo equipo obligatorio salvo «?» (o `equipo` False, para medir
    el acuerdo de equipo como comprobación). Devuelve [(i, j, coste)]."""
    ga, pa, ha, ea = a
    gb, pb, hb, eb = b
    if not len(ga) or not len(gb):
        return []
    if not equipo:
        ea, eb = np.full(len(ga), "?"), np.full(len(gb), "?")
    qa = proyectar(H, pa)
    qb = proyectar(np.linalg.inv(H), pb)
    dB = np.linalg.norm(qa[:, None] - pb[None], axis=2) / np.maximum(hb[None], 20)
    dA = np.linalg.norm(pa[:, None] - qb[None], axis=2) / np.maximum(ha[:, None], 20)
    c = (dA + dB) / 2
    c[(ea[:, None] != eb[None]) & (ea[:, None] != "?") & (eb[None] != "?")] = 1e3
    n, m = c.shape
    big = np.full((n + m, n + m), gate)
    big[:n, :m] = c
    big[n:, m:] = 0
    r, cc = linear_sum_assignment(big)
    return [(i, j, float(c[i, j])) for i, j in zip(r, cc) if i < n and j < m and c[i, j] < gate]


def seguir(H0, k0, pasos, MA, MB, A, B, peso=0.3, min_pares=4, equipo=True):
    """Recorre `pasos` [(kA_img, kA, kB_img, kB)] desde el índice k0, hacia delante y hacia atrás. Devuelve {i: H} y
    los emparejamientos por paso.

    Corrección de la deriva: solo un desplazamiento en la imagen de B (`peso` × la mediana de los residuos de los
    emparejados). Reajustar H entera con los pies emparejados la estropeaba: B, a ras de suelo, comprime la
    profundidad (al fondo, 1 px de alto ≈ 2 m) y el ajuste queda mal condicionado."""
    Hs, pares = {k0: H0}, {}
    for sentido in (1, -1):
        H = H0
        rango = range(k0, len(pasos)) if sentido == 1 else range(k0, -1, -1)
        prev = None
        for i in rango:
            kAi, kA, kBi, kB = pasos[i]
            if prev is not None:
                pkAi, _, pkBi, _ = pasos[prev]
                if sentido == 1:
                    ma, mb = MA.get(kAi) if kAi != pkAi else np.eye(3), MB.get(kBi) if kBi != pkBi else np.eye(3)
                else:
                    ma = MA.get(pkAi) if kAi != pkAi else np.eye(3)
                    mb = MB.get(pkBi) if kBi != pkBi else np.eye(3)
                    ma = None if ma is None else np.linalg.inv(ma)
                    mb = None if mb is None else np.linalg.inv(mb)
                if ma is None or mb is None:
                    ma = np.eye(3) if ma is None else ma
                    mb = np.eye(3) if mb is None else mb
                H = mb @ H @ np.linalg.inv(ma)
                H /= H[2, 2]
            a, b = A.en(kA), B.en(kB)
            m = emparejar(H, a, b, equipo=equipo)
            if len(m) >= min_pares and peso > 0:
                pa = np.array([a[1][i_] for i_, _, _ in m])
                pb = np.array([b[1][j] for _, j, _ in m])
                T = np.eye(3)
                T[:2, 2] = peso * np.median(pb - proyectar(H, pa), 0)
                H = T @ H
                H /= H[2, 2]
                m = emparejar(H, a, b, equipo=equipo)
            Hs[i] = H.copy()
            pares[i] = [(int(a[0][i_]), int(b[0][j]), c) for i_, j, c in m]
            prev = i
    return Hs, pares


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video-a", default="1era parte")
    ap.add_argument("--video-b", default="VID20261114173521")
    ap.add_argument("--frames-a", default="outputs/dos_camaras/framesA.tar")
    ap.add_argument("--frames-b", default="outputs/dos_camaras/framesB.tar")
    ap.add_argument("--desfase", type=float, default=341.0893, help="t_A = t_B + desfase (sincro.json)")
    ap.add_argument("--semilla", required=True, help="json: kB, puntos A [[x,y],...] y B [[x,y],...] (frames completos)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-pasos", type=int, default=10)
    ap.add_argument("--movimiento", default="outputs/dos_camaras/movimiento.pkl",
                    help="caché del movimiento de las dos cámaras (se calcula si no existe)")
    ap.add_argument("--sin-equipo", action="store_true",
                    help="emparejar sin mirar el equipo, para usar el acuerdo de equipo como comprobación sin GT")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    colores = json.loads(Path("outputs/tanda8/colores_equipos.json").read_text())
    verdes = json.loads((U / "verde_pistas.json").read_text())
    A, B = Pistas(a.video_a, colores, verdes), Pistas(a.video_b, colores, verdes)
    FA, FB = Frames(a.frames_a, "A"), Frames(a.frames_b, "B")
    tA, tB = tiempos(a.video_a), tiempos(a.video_b)
    # pasos: cada frame extraído de B, con el frame de A más cercano en el tiempo (imagen y cajas)
    pasos = []
    for kB in FB.k:
        ta = tB[kB] + a.desfase
        kA = int(np.abs(tA - ta).argmin())
        kAi = int(FA.k[np.abs(tA[FA.k] - ta).argmin()])
        if abs(tA[kA] - ta) < 0.05 and abs(tA[kAi] - ta) < 0.1:
            pasos.append((kAi, kA, int(kB), int(kB)))
    print(f"{len(pasos)} pasos", flush=True)
    cache = Path(a.movimiento)
    if cache.exists():
        with cache.open("rb") as fh:
            MA, MB = pickle.load(fh)
    else:
        MA = movimiento(FA, A, abajo=0.12)
        MB = movimiento(FB, B)
        with cache.open("wb") as fh:
            pickle.dump((MA, MB), fh)
    print(f"movimiento: A {sum(v is None for v in MA.values())} fallos de {len(MA)}, B "
          f"{sum(v is None for v in MB.values())} de {len(MB)}", flush=True)
    sem = json.loads(Path(a.semilla).read_text())
    if "H" in sem:                                        # homografía ya ajustada (p. ej. con la línea del campo)
        H0 = np.array(sem["H"], float)
    else:
        H0, _ = cv2.findHomography(np.float32(sem["A"]), np.float32(sem["B"]), 0)
    i0 = int(np.argmin([abs(p[3] - sem["kB"]) for p in pasos]))
    Hs, pares = seguir(H0, i0, pasos, MA, MB, A, B, equipo=not a.sin_equipo)
    # acuerdo de equipo de los emparejados (con los dos equipos conocidos), por tramos de 10 s: al azar ≈ 0,5
    acu, tot = np.zeros(len(pasos)), np.zeros(len(pasos))
    for i, (_, kA, _, kB) in enumerate(pasos):
        ea, eb = dict(zip(*A.en(kA)[::3])), dict(zip(*B.en(kB)[::3]))
        par = [(ea[ga], eb[gb]) for ga, gb, _ in pares.get(i, []) if "?" not in (ea[ga], eb[gb])]
        acu[i], tot[i] = sum(x == y for x, y in par), len(par)
    tramos = range(0, len(pasos), 100)
    # pares de pistas
    cnt: dict = {}
    for m in pares.values():
        for ga, gb, _ in m:
            cnt[(ga, gb)] = cnt.get((ga, gb), 0) + 1
    pasos_a, pasos_b = {}, {}
    for (ga, gb), n in cnt.items():
        pasos_a[ga] = pasos_a.get(ga, 0) + n
        pasos_b[gb] = pasos_b.get(gb, 0) + n
    elegidos = [(ga, gb, n) for (ga, gb), n in cnt.items()
                if n >= a.min_pasos and n >= 0.5 * pasos_a[ga] and n >= 0.5 * pasos_b[gb]]
    # comprobación con el número
    con_num = [(ga, gb) for ga, gb, _ in elegidos if A.num[ga] >= 0 and B.num[gb] >= 0]
    iguales = sum(A.num[ga] == B.num[gb] for ga, gb in con_num)
    arb = [(ga, gb) for ga, gb, _ in elegidos if A.equipo[ga] == "arbitro" or B.equipo[gb] == "arbitro"]
    n_emp = np.array([len(pares.get(i, [])) for i in range(len(pasos))])
    n_a = np.array([len(A.en(p[1])[0]) for p in pasos])
    n_b = np.array([len(B.en(p[3])[0]) for p in pasos])
    res = {"pasos": len(pasos), "emparejados_por_paso_mediana": float(np.median(n_emp)),
           "personas_A_mediana": float(np.median(n_a)), "personas_B_mediana": float(np.median(n_b)),
           "pares_de_pistas": len(elegidos), "pares_con_numero_en_las_dos": len(con_num),
           "mismo_numero": int(iguales), "pares_arbitro": len(arb), "paso_semilla": i0,
           "emparejados_por_10s": [float(np.median(n_emp[j:j + 100])) for j in tramos],
           "acuerdo_equipo_por_10s": [round(float(acu[j:j + 100].sum() / max(tot[j:j + 100].sum(), 1)), 3)
                                      for j in tramos],
           "acuerdo_equipo": round(float(acu.sum() / max(tot.sum(), 1)), 3),
           "pares_num": [[int(ga), int(gb), int(A.num[ga]), int(B.num[gb]), A.equipo[ga]] for ga, gb in con_num]}
    print(json.dumps(res, ensure_ascii=False), flush=True)
    (out / "resumen.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    np.savez_compressed(out / "seguimiento.npz", pasos=np.array(pasos), H=np.array([Hs[i] for i in range(len(pasos))]),
                        elegidos=np.array(elegidos).reshape(-1, 3))
    (out / "pares_por_paso.json").write_text(json.dumps({str(i): m for i, m in pares.items()}))


if __name__ == "__main__":
    main()
