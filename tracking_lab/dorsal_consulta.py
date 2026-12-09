"""Dorsales de Hospitalet con ayuda de subagentes: hojas de recortes del torso numerados para que un modelo de visión
lea el número de cada uno, y afinado del lector (`dorsal.DorsalNet`) con esas lecturas.

    python -m tracking_lab.dorsal_consulta hojas --t8 outputs/tanda8 --n 40 --por-hoja 30
    # ... un subagente por grupo de hojas escribe outputs/tanda8/consultas/respuestas/<hoja>.json
    python -m tracking_lab.dorsal_consulta juntar --t8 outputs/tanda8
    python -m tracking_lab.dorsal_consulta afinar --t8 outputs/tanda8 --base outputs/modelos/dorsal_veo2/dorsal.pt

Los recortes salen de `torsos/` (pasada de la tanda 8, cada 15 frames, cajas ≥ 110 px). Se eligen por pista (como mucho
`--por-pista`, los de más legibilidad según el lector actual, más algunos al azar para que también haya «no se lee»),
para repartir las consultas entre muchos jugadores y momentos. Lo que no se ve claro se marca como no legible: el
lector solo debe leer lo seguro (un dorsal mal leído funde a dos jugadores).
"""
from __future__ import annotations

import argparse
import json
import tarfile
from pathlib import Path

import cv2
import numpy as np

CELDA = 160


def _recortes(t8):
    """(clave, vídeo, trozo, frame, fila) de todos los recortes guardados."""
    out = []
    for t in sorted((Path(t8) / "torsos").glob("*.tar")):
        with tarfile.open(t) as tf:
            for n in tf.getnames():
                trozo, base = n.split("/")
                k, fila = base[:-4].split("_")
                out.append((n, trozo.split("__")[0], trozo, int(k), int(fila)))
    return out


def _pista_de(t8):
    """{(trozo, fila): (vídeo, pista, equipo, p_legible, número leído)} a partir de pistas/ y ligeros/."""
    res = {}
    for f in sorted((Path(t8) / "pistas").glob("*.npz")):
        z = np.load(f)
        trozos = json.loads(str(z["trozos"]))
        c = z["cajas"]
        eq = z["pista_equipo"]
        for zi, nombre in trozos.items():
            m = c[:, 9] == int(zi)
            lig = np.load(Path(t8) / "ligeros" / f"{nombre}.npz")
            dor = {int(r[0]): (float(r[2]), int(r[1])) for r in lig["dor"]}
            for fila, g in zip(c[m, 8].astype(int), c[m, 1].astype(int)):
                pl, num = dor.get(fila, (0.0, -1))
                res[(nombre, int(fila))] = (f.stem, int(g), int(eq[g]), float(pl), int(num))
    return res


def hojas(t8, n_hojas=40, por_hoja=30, por_pista=3, frac_azar=0.25, seed=0):
    rng = np.random.default_rng(seed)
    t8 = Path(t8)
    rec = _recortes(t8)
    info = _pista_de(t8)
    by_track: dict = {}
    for r in rec:
        i = info.get((r[2], r[4]))
        if i is None or i[2] < 0:             # sin pista o sin equipo (banquillo, público, árbitro dudoso)
            continue
        by_track.setdefault((i[0], i[1]), []).append((r, i))
    elegidos = []
    for v in by_track.values():
        v = sorted(v, key=lambda x: -x[1][3])
        k = max(1, int(round(por_pista * (1 - frac_azar))))
        sel = v[:k]
        resto = v[k:]
        if resto and len(sel) < por_pista:
            sel += [resto[i] for i in rng.choice(len(resto), min(por_pista - len(sel), len(resto)), replace=False)]
        elegidos += sel
    rng.shuffle(elegidos)
    elegidos = elegidos[:n_hojas * por_hoja]
    out = t8 / "consultas"
    (out / "hojas").mkdir(parents=True, exist_ok=True)
    (out / "respuestas").mkdir(parents=True, exist_ok=True)
    tars: dict = {}
    manifiesto = {}
    cols = 6
    for h in range(int(np.ceil(len(elegidos) / por_hoja))):
        grupo = elegidos[h * por_hoja:(h + 1) * por_hoja]
        filas = int(np.ceil(len(grupo) / cols))
        lienzo = np.full((filas * (CELDA + 22), cols * CELDA, 3), 255, np.uint8)
        celdas = {}
        for j, (r, i) in enumerate(grupo):
            trozo = r[2]
            if trozo not in tars:
                tars[trozo] = tarfile.open(t8 / "torsos" / f"{trozo}.tar")
            img = cv2.imdecode(np.frombuffer(tars[trozo].extractfile(r[0]).read(), np.uint8), 1)
            img = cv2.resize(img, (CELDA, CELDA), interpolation=cv2.INTER_CUBIC)
            y, x = (j // cols) * (CELDA + 22), (j % cols) * CELDA
            lienzo[y + 22:y + 22 + CELDA, x:x + CELDA] = img
            cv2.putText(lienzo, str(j + 1), (x + 4, y + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 200), 2)
            celdas[str(j + 1)] = {"recorte": r[0], "video": i[0], "pista": i[1], "equipo": i[2], "p_legible": i[3],
                                  "lector": i[4]}
        nombre = f"hoja_{h:03d}"
        cv2.imwrite(str(out / "hojas" / f"{nombre}.jpg"), lienzo, [cv2.IMWRITE_JPEG_QUALITY, 92])
        manifiesto[nombre] = celdas
    (out / "manifiesto.json").write_text(json.dumps(manifiesto, indent=0))
    print(f"{len(manifiesto)} hojas, {len(elegidos)} recortes de {len(by_track)} pistas → {out}")
    return out


PROMPT = """Eres un anotador cuidadoso. Cada imagen es una hoja con recortes del torso de jugadores de rugby (vídeo de
un partido, de día o de noche con focos), cada uno con un número rojo arriba a la izquierda (el índice de la celda, NO es un dorsal).
Para cada celda, di el número de la camiseta (dorsal) del jugador principal (el centrado) si se lee CLARAMENTE
(cifras completas, sin adivinar); si no se ve, está tapado, borroso o cortado, o hay dudas, pon null. Los dorsales de
rugby van del 1 al 23. No uses el número rojo del índice.

Lee con la herramienta Read cada una de estas imágenes:
{hojas}

Para cada hoja, escribe con la herramienta Write el archivo {resp}/<nombre de la hoja sin .jpg>.json con un objeto
JSON {{"1": 7, "2": null, ...}} (todas las celdas de la hoja). Al final responde solo «hecho» y el número de hojas."""


def juntar(t8):
    out = Path(t8) / "consultas"
    man = json.loads((out / "manifiesto.json").read_text())
    filas = []
    for h, celdas in man.items():
        p = out / "respuestas" / f"{h}.json"
        if not p.exists():
            continue
        r = json.loads(p.read_text())
        for j, c in celdas.items():
            v = r.get(j)
            num = int(v) if isinstance(v, (int, float)) or (isinstance(v, str) and v.isdigit()) else None
            if num is not None and not 0 <= num <= 29:
                num = None
            filas.append({**c, "hoja": h, "celda": j, "llm": num})
    (out / "etiquetas.json").write_text(json.dumps(filas, indent=0))
    leg = [f for f in filas if f["llm"] is not None]
    acuerdo = [f["lector"] == f["llm"] for f in leg if f["p_legible"] >= 0.7]
    print(f"{len(filas)} recortes con respuesta, {len(leg)} legibles; el lector actual coincide en "
          f"{np.mean(acuerdo) if acuerdo else float('nan'):.2f} de los que ve legibles ({len(acuerdo)})")
    return filas


def _aumentar(c, rng):
    """Pequeño desplazamiento/escala del recorte ya hecho + la degradación del entrenamiento con render."""
    from .dorsal import degrade
    s = rng.uniform(0.9, 1.1)
    dx, dy = rng.normal(0, 0.05, 2) * c.shape[0]
    M = np.array([[s, 0, (1 - s) * c.shape[1] / 2 + dx], [0, s, (1 - s) * c.shape[0] / 2 + dy]], np.float32)
    c = cv2.warpAffine(c, M, (c.shape[1], c.shape[0]), borderMode=cv2.BORDER_REPLICATE)
    if rng.random() < 0.5:
        c, _ = degrade(c, rng)
    return c


def afinar(t8, base, out_dir, epochs=8, steps=100, bs=64, lr=2e-4, seed=0):
    """Afinado del lector con las lecturas de los subagentes. Validación: pistas apartadas (no recortes sueltos de
    una pista que también está en entrenamiento)."""
    from .dorsal import DorsalNet
    t8 = Path(t8)
    rng = np.random.default_rng(seed)
    filas = json.loads((t8 / "consultas" / "etiquetas.json").read_text())
    tars: dict = {}
    X = []
    for f in filas:
        trozo = f["recorte"].split("/")[0]
        if trozo not in tars:
            tars[trozo] = tarfile.open(t8 / "torsos" / f"{trozo}.tar")
        X.append(cv2.imdecode(np.frombuffer(tars[trozo].extractfile(f["recorte"]).read(), np.uint8), 1))
    X = np.array(X)
    leg = np.array([f["llm"] is not None for f in filas])
    num = np.array([f["llm"] if f["llm"] is not None else 0 for f in filas])
    pista = np.array([f"{f['video']}:{f['pista']}" for f in filas])
    up = np.unique(pista)
    rng.shuffle(up)
    va_p = set(up[:max(1, len(up) // 6)])
    va = np.array([p in va_p for p in pista])
    net = DorsalNet.load(base)
    torch = net.torch
    from .dorsal import evaluate
    print("antes:", json.dumps(evaluate(net, X[va], leg[va], num[va])), flush=True)
    opt = torch.optim.AdamW(net.params(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * steps)
    ce = torch.nn.CrossEntropyLoss(reduction="none")
    tr = np.flatnonzero(~va)
    log = []
    for ep in range(epochs):
        net.backbone.train()
        tot = 0.0
        for _ in range(steps):
            b = tr[rng.integers(0, len(tr), bs)]
            xb = np.array([_aumentar(X[i], rng) for i in b])
            o = net.forward(net._to_t(xb))
            lg_t = torch.from_numpy(leg[b].astype(np.int64))
            dc_t, un_t = torch.from_numpy(num[b] // 10), torch.from_numpy(num[b] % 10)
            w = lg_t.float()
            loss = ce(o["leg"], lg_t).mean() + ((ce(o["dec"], dc_t) + ce(o["uni"], un_t)) * w).sum() / w.sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        ev = evaluate(net, X[va], leg[va], num[va])
        log.append({"epoca": ep + 1, "perdida": tot / steps, **ev})
        print(f"época {ep + 1}: pérdida {tot / steps:.3f} | {json.dumps(ev)}", flush=True)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    net.save(out / "dorsal.pt")
    (out / "entrenamiento.json").write_text(json.dumps({"n": int(len(X)), "n_val": int(va.sum()),
                                                        "legibles": int(leg.sum()), "log": log}, indent=1))
    return log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("modo", choices=["hojas", "juntar", "afinar", "prompt"])
    ap.add_argument("--t8", default="outputs/tanda8")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--por-hoja", type=int, default=30)
    ap.add_argument("--base", default="outputs/modelos/dorsal_veo2/dorsal.pt")
    ap.add_argument("--out", default="outputs/modelos/dorsal_hosp")
    ap.add_argument("--hojas", nargs="*", default=[])
    a = ap.parse_args()
    if a.modo == "hojas":
        hojas(a.t8, a.n, a.por_hoja)
    elif a.modo == "juntar":
        juntar(a.t8)
    elif a.modo == "afinar":
        afinar(a.t8, a.base, a.out)
    else:
        d = Path(a.t8).resolve() / "consultas"
        print(PROMPT.format(hojas="\n".join(str(d / "hojas" / h) for h in a.hojas), resp=d / "respuestas"))


if __name__ == "__main__":
    main()
