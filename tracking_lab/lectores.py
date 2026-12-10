"""Fase 2, punto 3 del plan de identidad: comparar lectores de dorsal con la misma medida.

Bancos (recortes del torso de 128×128, `dorsal.torso_crop`):
- **hosp**: los 1.200 recortes de Hospitalet leídos por subagentes (195 con número; «null» si había duda), de 400
  pistas. Ninguno cae en el margen del examen (comprobado). Verdad = la lectura del subagente.
- **render**: los 8 clips de la tanda 4 (cajas de RF-DETR ≥ 40 px emparejadas con el GT). Verdad = el número del
  jugador; «espalda visible» = ángulo de la espalda a la cámara ≤ 60°, visibilidad ≥ 0,7 y caja ≥ 60 px.
  `render_elegir.npz` es una muestra de los clips ELEGIR para elegir modelo y tamaño; los de COMPROBAR no se usan
  para elegir nada.

Lectores: `veo2` (DorsalNet entrenado solo con renders), `afinado` (veo2 afinado con los subagentes; en hosp, por
pliegues de pistas apartadas: ningún recorte se mide con un modelo que vio su pista) y el VLM sin entrenar
(`lector_vlm.py`).

Medida (una lectura cuenta si el lector da número): puntuación s = p_legible × confianza.
- AP: área bajo la curva precisión–recall al ordenar por s (recall sobre los recortes con número de verdad);
- recall con precisión ≥ 0,90 / 0,95; acierto del número en los legibles (sin umbral);
- AUC de legibilidad (p_legible frente a «tiene número»); ECE de s como probabilidad de acierto;
- intervalo del AP remuestreando pistas (hosp) o jugadores (render).

    python -m tracking_lab.lectores preparar
    python -m tracking_lab.lectores kfold --base outputs/modelos/dorsal_veo2/dorsal.pt     # (mejor en GPU)
    python -m tracking_lab.lectores medir
"""
from __future__ import annotations

import argparse
import json
import tarfile
from pathlib import Path

import cv2
import numpy as np

OUT = Path("outputs/lectores")
T8 = Path("outputs/tanda8")
ETIQ = Path("outputs/tanda9_cpu/consultas/etiquetas.json")
VEO2 = Path("outputs/modelos/dorsal_veo2/dorsal.pt")
HOSP = Path("outputs/modelos/dorsal_hosp/dorsal.pt")
ALTO_MIN = 40
ESPALDA = dict(ang=60.0, vis=0.7, alto=60.0)


# ------------------------------------------------------------------------------------------------------------- datos
def hosp_datos():
    filas = json.loads(ETIQ.read_text())
    tars, X = {}, []
    for f in filas:
        trozo = f["recorte"].split("/")[0]
        if trozo not in tars:
            tars[trozo] = tarfile.open(T8 / "torsos" / f"{trozo}.tar")
        X.append(cv2.imdecode(np.frombuffer(tars[trozo].extractfile(f["recorte"]).read(), np.uint8), 1))
    leg = np.array([f["llm"] is not None for f in filas])
    num = np.array([f["llm"] if f["llm"] is not None else -1 for f in filas])
    grupo = np.array([f"{f['video']}:{f['pista']}" for f in filas])
    camara = np.array(["A" if f["video"] in ("1era parte", "2da parte A") else "B" for f in filas])
    return {"crops": np.array(X), "leg": leg, "num": num, "grupo": grupo, "camara": camara,
            "recorte": np.array([f["recorte"] for f in filas])}


def pliegues(grupo, k=5, seed=0):
    """Pliegue de cada recorte, repartiendo pistas enteras."""
    u = np.unique(grupo)
    np.random.default_rng(seed).shuffle(u)
    p = {g: i % k for i, g in enumerate(u)}
    return np.array([p[g] for g in grupo])


def render_clips():
    from .asociacion import COMPROBAR, ELEGIR
    return list(ELEGIR) + list(COMPROBAR)


def render_verdad(n):
    from .dorsal_sim import verdad
    V = verdad(n)
    m = V["gid"] >= 0
    esp = m & (np.nan_to_num(V["ang"], nan=180) <= ESPALDA["ang"]) & (V["vis"] >= ESPALDA["vis"]) & \
        (V["alto"] >= ESPALDA["alto"])
    return {"num": V["num"], "gid": V["gid"], "espalda": esp, "alto": V["alto"]}


def render_recortes(n, idx):
    """Recortes del torso de las detecciones `idx` del clip (los mismos que leyó `dorsal_sim.leer_clip`)."""
    from .asociacion import SIM, T6
    from .dorsal import torso_crop
    d = np.load(T6 / "sim" / n / "dets30_final.npy")
    fr = sorted((SIM / n / "frames30").glob("*.jpg"))
    X, cur, img = [], -1, None
    for j in idx:
        f = int(d[j, 0])
        if f != cur:
            cur, img = f, cv2.imread(str(fr[f]))
        X.append(torso_crop(img, d[j, 1:5]))
    return np.array(X)


def cmd_preparar(a):
    OUT.mkdir(parents=True, exist_ok=True)
    H = hosp_datos()
    np.savez_compressed(OUT / "hosp_1200.npz", **H)
    print(f"hosp: {len(H['crops'])} recortes, {H['leg'].sum()} con número, {len(np.unique(H['grupo']))} pistas")
    from .asociacion import ELEGIR
    rng = np.random.default_rng(0)
    (OUT / "render").mkdir(exist_ok=True)
    muestra = {k: [] for k in ("crops", "num", "gid", "espalda", "clip", "det")}
    for n in render_clips():
        V = render_verdad(n)
        idx = np.flatnonzero(V["alto"] >= ALTO_MIN)
        X = render_recortes(n, idx)
        with tarfile.open(OUT / "render" / f"{n}.tar", "w") as tf:
            for j, x in zip(idx, X):
                ok, buf = cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, 95])
                ti = tarfile.TarInfo(f"{n}/{j:06d}.jpg")
                ti.size = len(buf)
                tf.addfile(ti, __import__("io").BytesIO(buf.tobytes()))
        print(f"render {n}: {len(idx)} recortes ≥ {ALTO_MIN} px, espalda visible {V['espalda'][idx].sum()}", flush=True)
        if n in ELEGIR:     # muestra para elegir modelo y tamaño: mitad con la espalda visible, mitad al azar
            e = np.flatnonzero(V["espalda"][idx])
            o = np.flatnonzero(~V["espalda"][idx])
            pick = np.concatenate([rng.choice(e, min(len(e), 375), replace=False),
                                   rng.choice(o, min(len(o), 375), replace=False)])
            j = idx[pick]
            muestra["crops"].append(X[pick])
            for k, v in (("num", V["num"][j]), ("gid", V["gid"][j]), ("espalda", V["espalda"][j]),
                         ("clip", np.full(len(j), n)), ("det", j)):
                muestra[k].append(v)
    M = {k: np.concatenate(v) for k, v in muestra.items()}
    np.savez_compressed(OUT / "render_elegir.npz", **M)
    print(f"muestra ELEGIR: {len(M['crops'])} recortes, espalda visible {M['espalda'].sum()}")


# ----------------------------------------------------------------------------------------------------------- lectores
def leer_dorsalnet(modelo, X):
    from .dorsal import DorsalNet
    net = DorsalNet.load(modelo)
    import torch
    if torch.cuda.is_available():
        net.to("cuda")
        net.dev = "cuda"
    return net.predict(X)


def cmd_kfold(a):
    """Afinado del lector como `dorsal_consulta.afinar`, una vez por pliegue: se mide cada pista con el modelo que no
    la vio."""
    import torch
    from .dorsal import DorsalNet
    from .dorsal_consulta import _aumentar
    z = np.load(OUT / "hosp_1200.npz")
    X, leg, num = z["crops"], z["leg"], np.maximum(z["num"], 0)
    pl = pliegues(z["grupo"], a.k)
    P = np.zeros((len(X), 3), np.float32)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ce = torch.nn.CrossEntropyLoss(reduction="none")
    for f in range(a.k):
        rng = np.random.default_rng(f)
        net = DorsalNet.load(a.base)
        net.to(dev)
        net.dev = dev
        opt = torch.optim.AdamW(net.params(), lr=a.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs * a.steps)
        tr = np.flatnonzero(pl != f)
        for _ in range(a.epochs * a.steps):
            net.backbone.train()
            b = tr[rng.integers(0, len(tr), a.bs)]
            xb = np.array([_aumentar(X[i], rng) for i in b])
            o = net.forward(net._to_t(xb).to(dev))
            lg_t = torch.from_numpy(leg[b].astype(np.int64)).to(dev)
            dc_t = torch.from_numpy(num[b] // 10).to(dev)
            un_t = torch.from_numpy(num[b] % 10).to(dev)
            w = lg_t.float()
            loss = ce(o["leg"], lg_t).mean() + ((ce(o["dec"], dc_t) + ce(o["uni"], un_t)) * w).sum() / \
                w.sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        te = np.flatnonzero(pl == f)
        P[te] = net.predict(X[te])
        print(f"pliegue {f}: {len(tr)} para afinar, {len(te)} medidos", flush=True)
    np.save(OUT / "afinado_kfold_hosp.npy", P)


def cmd_dorsalnet(a):
    """Lecturas de veo2 y del afinado completo en las dos muestras (y en el render entero si se pide)."""
    for nombre, modelo in (("veo2", VEO2), ("afinado", HOSP)):
        for banco in ("hosp_1200", "render_elegir"):
            if nombre == "afinado" and banco == "hosp_1200":
                continue                  # en hosp el afinado se mide por pliegues (kfold)
            X = np.load(OUT / f"{banco}.npz")["crops"]
            np.save(OUT / f"{nombre}_{banco}.npy", leer_dorsalnet(modelo, X))
            print(nombre, banco, len(X), flush=True)


# ------------------------------------------------------------------------------------------------------------ medida
def medidas(P, num, pos, grupo, n_boot=200, seed=0):
    """P (N, ≥3): número, p_legible, confianza. num: número verdadero (−1 si no hay). pos: recortes que cuentan para el
    recall (los que tienen número de verdad / espalda visible). grupo: unidad del remuestreo."""
    from sklearn.metrics import roc_auc_score
    s = P[:, 1] * P[:, 2]
    lee = P[:, 0] >= 0
    ok = lee & (P[:, 0] == num) & (num >= 0)

    def curva(idx):
        o = idx[np.argsort(-s[idx], kind="stable")]
        o = o[lee[o]]
        c = np.cumsum(ok[o])
        prec = c / np.arange(1, len(o) + 1)
        npos = max(int(pos[idx].sum()), 1)
        rec = np.cumsum(ok[o] & pos[o]) / npos
        return prec, rec

    def ap(idx):
        prec, rec = curva(idx)
        if not len(rec):
            return 0.0
        # precisión interpolada (la máxima a la derecha), integrada sobre el recall
        pi = np.maximum.accumulate(prec[::-1])[::-1]
        return float(np.sum(np.diff(np.r_[0, rec]) * pi))

    todo = np.arange(len(P))
    prec, rec = curva(todo)

    def rec_a(p):
        m = prec >= p
        return round(float(rec[m].max()), 3) if m.any() else 0.0

    r = {"n": int(len(P)), "con_numero": int(pos.sum()), "AP": round(ap(todo), 3),
         "recall_p90": rec_a(0.90), "recall_p95": rec_a(0.95),
         "acierto_en_legibles": round(float((P[pos, 0] == num[pos]).mean()), 3) if pos.any() else None,
         "lecturas_conf09": int((lee & (s >= 0.9)).sum()),
         "precision_conf09": round(float(ok[lee & (s >= 0.9)].mean()), 3) if (lee & (s >= 0.9)).any() else None}
    try:
        r["AUC_legible"] = round(float(roc_auc_score(pos, P[:, 1])), 3)
    except ValueError:
        r["AUC_legible"] = None
    b = np.clip((s[lee] * 10).astype(int), 0, 9)
    r["ECE"] = round(float(sum(abs(ok[lee][b == k].mean() - s[lee][b == k].mean()) * (b == k).sum()
                               for k in range(10) if (b == k).any()) / max(lee.sum(), 1)), 3)
    if not n_boot:
        return r
    rng = np.random.default_rng(seed)
    gu = np.unique(grupo)
    gi = {g: np.flatnonzero(grupo == g) for g in gu}
    aps = [ap(np.concatenate([gi[g] for g in rng.choice(gu, len(gu))])) for _ in range(n_boot)]
    r["AP_ic90"] = [round(float(np.percentile(aps, 5)), 3), round(float(np.percentile(aps, 95)), 3)]
    return r


def cmd_medir(a):
    res = {}
    z = np.load(OUT / "hosp_1200.npz")
    for p in sorted(OUT.glob("*_hosp_1200.npy")) + sorted(OUT.glob("*_kfold_hosp.npy")):
        nombre = p.stem.replace("_hosp_1200", "").replace("_kfold_hosp", "_kfold")
        P = np.load(p)
        res[f"hosp/{nombre}"] = medidas(P, z["num"], z["leg"], z["grupo"])
        for c in ("A", "B"):
            m = z["camara"] == c
            res[f"hosp/{nombre}"][f"AP_cam{c}"] = medidas(P[m], z["num"][m], z["leg"][m], z["grupo"][m], 0)["AP"]
    if (OUT / "render_elegir.npz").exists():
        r = np.load(OUT / "render_elegir.npz")
        g = np.array([f"{c}:{x}" for c, x in zip(r["clip"], r["gid"])])
        for p in sorted(OUT.glob("*_render_elegir.npy")):
            res[f"render_elegir/{p.stem.replace('_render_elegir', '')}"] = medidas(np.load(p), r["num"], r["espalda"], g)
    # render entero (lecturas por detección en outputs/tanda6/sim/<clip>/dorsal<sufijo>.npy)
    from .asociacion import COMPROBAR, T6
    for suf in a.sufijos:
        Ps, nums, poss, gs = [], [], [], []
        for n in COMPROBAR:
            f = T6 / "sim" / n / f"dorsal{suf}.npy"
            if not f.exists():
                break
            V = render_verdad(n)
            m = V["alto"] >= ALTO_MIN
            Ps.append(np.load(f)[m])
            nums.append(V["num"][m])
            poss.append(V["espalda"][m])
            gs.append(np.array([f"{n}:{x}" for x in V["gid"][m]]))
        else:
            res[f"render_comprobar/{suf.strip('_') or 'veo2_antiguo'}"] = medidas(
                np.concatenate(Ps), np.concatenate(nums), np.concatenate(poss), np.concatenate(gs))
    (OUT / "medidas.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    cols = ["n", "con_numero", "AP", "AP_ic90", "recall_p90", "recall_p95", "acierto_en_legibles", "AUC_legible",
            "ECE", "lecturas_conf09", "precision_conf09"]
    print("banco/lector".ljust(34) + " ".join(c[:12].rjust(12) for c in cols))
    for k, v in res.items():
        print(k.ljust(34) + " ".join(str(v.get(c))[:12].rjust(12) for c in cols))


def cmd_a_render(a):
    """Lecturas por recorte del VLM (`lector_vlm --tars outputs/lectores/render`) → por detección, en el formato de
    `dorsal_sim.leer_clip`: outputs/tanda6/sim/<clip>/dorsal<sufijo>.npy (número −1 en las cajas no leídas)."""
    from .asociacion import T6
    for n in render_clips():
        f = Path(a.dir) / f"{n}.npz"
        if not f.exists():
            print("falta", f)
            continue
        z = np.load(f)
        d = np.load(T6 / "sim" / n / "dets30_final.npy")
        P = np.zeros((len(d), 3), np.float32)
        P[:, 0] = -1
        idx = np.array([int(str(x).rsplit("/", 1)[1][:-4]) for x in z["nombres"]])
        P[idx] = z["lecturas"][:, :3]
        np.save(T6 / "sim" / n / f"dorsal{a.sufijo}.npy", P)
        print(n, len(idx), "lecturas", int((P[:, 0] >= 0).sum()))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("preparar")
    s = sub.add_parser("kfold")
    s.add_argument("--base", default=str(VEO2))
    s.add_argument("--k", type=int, default=5)
    s.add_argument("--epochs", type=int, default=8)
    s.add_argument("--steps", type=int, default=100)
    s.add_argument("--bs", type=int, default=64)
    s.add_argument("--lr", type=float, default=2e-4)
    sub.add_parser("dorsalnet")
    s = sub.add_parser("a_render")
    s.add_argument("--dir", default=str(OUT / "vlm_render"))
    s.add_argument("--sufijo", default="_vlm")
    s = sub.add_parser("medir")
    s.add_argument("--sufijos", nargs="*", default=["_veo2"])
    a = ap.parse_args()
    {"preparar": cmd_preparar, "kfold": cmd_kfold, "dorsalnet": cmd_dorsalnet, "medir": cmd_medir,
     "a_render": cmd_a_render}[a.cmd](a)


if __name__ == "__main__":
    main()
