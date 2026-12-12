"""SAM 2.1 en los contactos: seguir la silueta de cada jugador a través de los grupos (melés, rucks, montones).

Idea (lo que hace una persona al mirar): cada jugador se ve suelto antes de entrar en el grupo. Se siembra SAM con su
caja de v3 en ese momento y SAM sigue su máscara a través del contacto. Al salir, la identidad la da la máscara, no la
asociación por cajas de v3.

Pasos:
  1. `preparar`: salida de v3 (`clean`) por clip, en `outputs/sam/<clip>/v3.npy` (CPU; los de la simulación ya están en
     `outputs/tanda6/sim/<clip>/v3_clean.npy`).
  2. `propagar` (GPU): por cada evento de grupo (`grupos.eventos` con `GRUPO_ELEGIDO`), siembra y propaga; guarda por
     (evento, frame, objeto) la caja de la máscara, su área y qué parte se monta sobre las máscaras de los demás.
     Resultado en `outputs/sam/<clip>/<modelo>.npz`. Es lo único caro.
  3. `elegir` (CPU): rejilla de `aplicar` (umbrales del freno de deriva, emparejamiento) en los clips ELEGIR de la
     simulación, comprobación en COMPROBAR, y medida única en prueba1 y Gòtics con lo elegido (nada se ajusta con
     ellos).

`aplicar` reescribe la salida de v3 dentro de cada evento: en cada frame empareja (húngaro por IoU) las cajas de SAM de
los objetos fiables con las filas de v3 y les pone el id sembrado; a partir del final del evento, renombra las pistas
de v3 según el emparejamiento del último frame. Un objeto deja de ser fiable (y se vuelve a v3) en cuanto su máscara
se encoge, crece o salta de golpe, o se monta sobre la de otro.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

OUT = Path("outputs/sam")
SIM = Path("outputs/tanda4/clips/renders")
T6 = Path("outputs/tanda6")
MODELOS = {"tiny": "facebook/sam2.1-hiera-tiny", "small": "facebook/sam2.1-hiera-small",
           "base": "facebook/sam2.1-hiera-base-plus", "large": "facebook/sam2.1-hiera-large",
           "sam3": "facebook/sam3", "sam31": "facebook/sam3.1"}


def recorte(sem, out, ini, fin, W, H, margen=0.3, min_lado=320):
    """Zona fija del evento (unión de las cajas de sus pistas en la ventana, con margen) para ampliarla: SAM reduce la
    imagen a ~1.000 px y los jugadores lejanos se quedan en pocos píxeles."""
    ids = list(sem)
    k = (out[:, 0] >= ini) & (out[:, 0] <= fin) & np.isin(out[:, 1], ids)
    B = out[k, 2:6]
    x1, y1, x2, y2 = B[:, 0].min(), B[:, 1].min(), B[:, 2].max(), B[:, 3].max()
    w, h = x2 - x1, y2 - y1
    lado = max(w, h) * (1 + margen)
    lado = max(lado, min_lado)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    a = int(max(0, cx - lado / 2)), int(max(0, cy - lado / 2))
    b = int(min(W, cx + lado / 2)), int(min(H, cy + lado / 2))
    return a[0], a[1], b[0], b[1]


# ------------------------------------------------------------------------------------------------ datos
def frames_de(clip):
    from .eval_reid_dorsal import CLIPS
    if clip in CLIPS:
        return sorted((Path(CLIPS[clip]["src"]) / "frames30").glob("*.jpg"))
    return sorted((SIM / clip / "frames30").glob("*.jpg"))


def v3_de(clip):
    p = T6 / "sim" / clip / "v3_clean.npy"
    return np.load(p) if p.exists() else np.load(OUT / clip / "v3.npy")


def eventos_de(out):
    from .grupos import GRUPO_ELEGIDO, eventos
    return eventos(out, **GRUPO_ELEGIDO)


def ventanas(out, lab, antes=10, despues=15):
    """Por evento: (e, f_ini, f_fin, semillas {id: (frame, caja)}). Semilla = última caja del id en
    [inicio − antes, inicio] fuera de cualquier grupo; si entra más tarde, su primera caja del evento."""
    T = int(out[:, 0].max()) + 1
    res = []
    for e in np.unique(lab[lab >= 0]):
        m = np.nonzero(lab == e)[0]
        f0, f1 = int(out[m, 0].min()), int(out[m, 0].max())
        ids = np.unique(out[m, 1]).astype(int)
        sem = {}
        for i in ids:
            k = np.nonzero((out[:, 1] == i) & (out[:, 0] >= f0 - antes) & (out[:, 0] <= f0) & (lab == -1))[0]
            if len(k) == 0:
                k = m[out[m, 1] == i][:1]
            else:
                k = k[np.argmax(out[k, 0])][None]
            sem[int(i)] = (int(out[k[0], 0]), out[k[0], 2:6].astype(float))
        ini = min(f for f, _ in sem.values())
        res.append((int(e), ini, min(f1 + despues, T - 1), sem))
    return res


# ------------------------------------------------------------------------------------------------ SAM (GPU)
def cmd_propagar(a):
    import torch
    from PIL import Image
    dev = a.device
    if a.modelo == "sam31":                           # código de Meta (paquete sam3 de GitHub), no transformers
        pred31 = _sam31_predictor()
        a.recorte_siempre = True                      # con todo el frame sigue a ~25 personas y no cabe en 24 GB
    else:
        if a.modelo == "sam3":
            from transformers import Sam3TrackerVideoModel as Modelo
            from transformers import Sam3TrackerVideoProcessor as Proc
        else:
            from transformers import Sam2VideoModel as Modelo
            from transformers import Sam2VideoProcessor as Proc
        proc = Proc.from_pretrained(MODELOS[a.modelo])
        dt = torch.bfloat16 if dev.startswith("cuda") else torch.float32
        model = Modelo.from_pretrained(MODELOS[a.modelo]).to(dev, dtype=dt).eval()
    for clip in a.clips:
        dst = OUT / clip / f"{a.modelo}{'_rec' if a.recorte else ''}{a.sufijo}.npz"
        if dst.exists():
            print(clip, "ya está", flush=True)
            continue
        fr = frames_de(clip)
        out = v3_de(clip)
        lab = eventos_de(out)
        vs = ventanas(out, lab)
        if a.max_eventos:                             # depurar: los eventos más baratos
            vs = sorted(vs, key=lambda v: (v[2] - v[1]) * len(v[3]))[:a.max_eventos]
        filas = []                                    # evento, frame, obj, x1, y1, x2, y2, área, solape
        t0, nf = time.time(), 0
        for e, ini, fin, sem in vs:
            vid = [np.array(Image.open(fr[f]).convert("RGB")) for f in range(ini, fin + 1)]
            ox, oy = 0, 0
            rec = a.recorte or getattr(a, "recorte_siempre", False)
            if rec:
                Hf, Wf = vid[0].shape[:2]
                rx1, ry1, rx2, ry2 = recorte(sem, out, ini, fin, Wf, Hf)
                vid = [v[ry1:ry2, rx1:rx2] for v in vid]
                ox, oy = rx1, ry1
                sem = {i: (f, b - np.array([ox, oy, ox, oy])) for i, (f, b) in sem.items()}
            H, W = vid[0].shape[:2]
            if a.modelo == "sam31":
                prop = lambda sub: _propagar_evento_31(pred31, vid, sub, ini, H, W)  # noqa: E731
                k0 = 10 ** 6                          # todos a la vez: SAM 3.1 sigue a todas las personas
            else:
                prop = lambda sub: _propagar_evento(proc, model, vid, sub, ini, dev, dt, H, W)  # noqa: E731
                k0 = 8
            filas_e = _evento_por_grupos(prop, sem, e, ini, dev, ox, oy, k0)
            filas += filas_e
            if rec:                                   # las semillas se guardan en coordenadas del frame
                sem.update({i: (f, b + np.array([ox, oy, ox, oy])) for i, (f, b) in sem.items()})
                vs[[v[0] for v in vs].index(e)] = (e, ini, fin, sem)
            nf += fin - ini + 1
            if dev.startswith("cuda"):
                torch.cuda.empty_cache()
        dst.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dst, filas=np.array(filas, np.float32),
                            semillas=json.dumps([(e, ini, fin, {k: [f, list(map(float, b))] for k, (f, b) in sem.items()})
                                                 for e, ini, fin, sem in vs]))
        print(f"{clip}: {len(vs)} eventos, {nf} frames en {time.time() - t0:.0f} s", flush=True)


def _evento_por_grupos(prop, sem, e, ini, dev, ox, oy, k0):
    """Propaga los jugadores en grupos de K (K se parte en dos si falta memoria) y calcula el solape al final."""
    import torch
    ids = sorted(sem)
    k = k0
    while True:
        try:
            res = {}
            for g in range(0, len(ids), k):
                res.update(prop({i: sem[i] for i in ids[g:g + k]}))
                torch.cuda.empty_cache() if dev.startswith("cuda") else None
            break
        except torch.OutOfMemoryError:
            pass
        torch.cuda.empty_cache()
        if k == 1:
            raise RuntimeError("sin memoria con un solo jugador")
        k //= 2
        print(f"  evento {e}: sin memoria de GPU, grupos de {k}", flush=True)
    tot = {}
    for (f, oid), (bx, ar, m) in res.items():
        if m is not None:
            tot[f] = tot.get(f, 0) + m.astype(np.uint8)
    filas = []
    for (f, oid), (bx, ar, m) in sorted(res.items()):
        if m is None:
            filas.append((e, ini + f, oid, -1, -1, -1, -1, 0, 1.0))
            continue
        sol = float(((tot[f] > 1) & m).sum()) / max(1, m.sum())
        filas.append((e, ini + f, oid, bx[0] + ox, bx[1] + oy, bx[2] + ox, bx[3] + oy, ar, sol))
    return filas


def _sam31_predictor():
    """SAM 3.1 (Object Multiplex) con el código de Meta. Pesos en SAM31_CKPT (el repo de HF es con registro)."""
    import os
    from sam3.model_builder import build_sam3_multiplex_video_predictor
    ck = os.environ.get("SAM31_CKPT", "/root/hf_sam31/sam3.1_multiplex.pt")
    pred = build_sam3_multiplex_video_predictor(checkpoint_path=ck, max_num_objects=64, use_fa3=False,
                                                async_loading_frames=False)
    init = pred.model.init_state                      # su start_session pasa `offload_state_to_cpu`, que 3.1 no acepta

    def init_state(*args, offload_state_to_cpu=False, **kw):
        return init(*args, **kw)
    pred.model.init_state = init_state
    return pred


def _sesion_31(pred, imgs, d, cajas=None):
    """SAM 3.1 con el texto «person» sobre una lista de imágenes: {frame: {id: máscara bool}}. `cajas` (x1, y1, x2, y2
    en píxeles, frame 0) se añaden como ejemplos positivos: el trozo nuevo busca también a quien el anterior seguía
    tapado y una detección desde cero no ve."""
    import os
    import shutil
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    for k, im in enumerate(imgs):                     # su cargador de carpetas es el que propaga bien
        im.save(f"{d}/{k}.jpg", quality=95)
    sid = pred.handle_request(dict(type="start_session", resource_path=d, offload_video_to_cpu=True))["session_id"]
    res = {}
    try:
        pet = dict(type="add_prompt", session_id=sid, frame_index=0, text="person")
        if cajas:
            Wi, Hi = imgs[0].size
            b = np.array(cajas, float)
            b[:, [0, 2]] = np.clip(b[:, [0, 2]], 0, Wi) / Wi
            b[:, [1, 3]] = np.clip(b[:, [1, 3]], 0, Hi) / Hi
            b[:, 2:] -= b[:, :2]
            b = b[(b[:, 2] > 0) & (b[:, 3] > 0)]
            if len(b):
                pet.update(bounding_boxes=b.tolist(), bounding_box_labels=[1] * len(b))
        pred.handle_request(pet)
        for r in pred.handle_stream_request(dict(type="propagate_in_video", session_id=sid,
                                                 propagation_direction="forward", start_frame_index=0,
                                                 evict_cached_frame_outputs=True)):
            o = r["outputs"]
            M = o["out_binary_masks"]
            M = M.cpu().numpy() if hasattr(M, "cpu") else np.asarray(M)
            ids = [int(x) for x in np.asarray(o["out_obj_ids"]).reshape(-1)]
            res[int(r["frame_index"])] = {oid: M[k].astype(bool) for k, oid in enumerate(ids) if M[k].any()}
    finally:
        pred.handle_request(dict(type="close_session", session_id=sid))
        shutil.rmtree(d, ignore_errors=True)
    return res


def _iou_mascaras(a, b):
    i = np.logical_and(a, b).sum()
    return i / max(1, np.logical_or(a, b).sum())


def _caja(m):
    ys, xs = np.nonzero(m.any(1))[0], np.nonzero(m.any(0))[0]
    return (int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1)


def _encadenar(prev, loc, s0, solape):
    """{id local de `loc` (frames desde s0): id de `prev` (frames absolutos)} por el IoU medio de las máscaras en los
    frames comunes s0 … s0+solape-1 (húngaro). Umbral 0,3 y no 0,5: SAM parte a veces una persona en dos máscaras en
    un trozo y en una en el otro (IoU 0,40–0,46); con 0,5 cada frontera perdía ~20 % de las pistas. Las parejas falsas
    dan ~0,02."""
    from scipy.optimize import linear_sum_assignment
    comunes = [f for f in range(s0, s0 + solape) if f in prev and (f - s0) in loc]
    g_ids = sorted({g for f in comunes for g in prev[f]})
    l_ids = sorted({li for f in comunes for li in loc[f - s0]})
    mapa = {}
    if not (g_ids and l_ids):
        return mapa
    C = np.zeros((len(g_ids), len(l_ids)))
    for f in comunes:
        for a, g in enumerate(g_ids):
            for b, li in enumerate(l_ids):
                if g in prev[f] and li in loc[f - s0]:
                    C[a, b] += _iou_mascaras(prev[f][g], loc[f - s0][li])
    C /= max(1, len(comunes))
    for a, b in zip(*linear_sum_assignment(-C)):
        if C[a, b] >= 0.3:
            mapa[l_ids[b]] = g_ids[a]
    return mapa


def _sesion_31_seguro(pred, imgs, tmp, cajas, solape, s0=0):
    """`_sesion_31`, pero si el rastreador de SAM 3.1 falla por dentro («No points are provided»: pasó en tramos de
    prueba1, Gòtics y mele_s4602_B, y cortaba todas las pistas a la vez) parte el trozo en dos mitades solapadas y las
    encadena. Por debajo de 30 frames, trozo vacío."""
    try:
        return _sesion_31(pred, imgs, tmp, cajas)
    except RuntimeError as ex:
        if "No points are provided" not in str(ex):
            raise
    for k in list(pred._all_inference_states):
        pred.handle_request(dict(type="close_session", session_id=k))
    n = len(imgs)
    if n < 30:
        print(f"  trozo {s0}-{s0 + n}: SAM 3.1 falla por dentro; trozo vacío", flush=True)
        return {}
    m = n // 2
    print(f"  trozo {s0}-{s0 + n}: SAM 3.1 falla por dentro; lo parto en {s0}-{s0 + m + solape} y {s0 + m}-{s0 + n}",
          flush=True)
    a = _sesion_31_seguro(pred, imgs[:m + solape], tmp, cajas, solape, s0)
    b = _sesion_31_seguro(pred, imgs[m:], tmp, [_caja(x) for x in a.get(m, {}).values()] or None, solape, s0 + m)
    mapa = _encadenar(a, b, m, solape)
    sig = 1 + max([i for d in a.values() for i in d], default=-1)
    for li in sorted({li for d in b.values() for li in d}):
        if li not in mapa:
            mapa[li] = sig
            sig += 1
    for fl, d in b.items():
        if m + fl >= m + solape or (m + fl) not in a:
            a[m + fl] = {mapa[li]: x for li, x in d.items()}
    return a


def _propagar_evento_31(pred, vid, sem, ini, H, W, trozo=150, solape=10, tmp="/root/tmp_sam31"):
    """SAM 3.1 no sigue objetos sembrados con clics (los clics solo corrigen objetos que ya existen) y con 24 GB no
    pasa de ~200 frames (pico medido: 21,4 GB con 60, 23,2 GB con 150). Por eso: texto «person» sobre la zona del grupo (`--recorte`), en trozos de
    `trozo` frames que se solapan `solape`; las pistas de SAM se encadenan entre trozos por el IoU de sus máscaras en
    los frames comunes, y a cada jugador de v3 se le da la pista de SAM cuya caja mejor coincide con la suya en el frame
    de siembra. Mismo formato de salida que `_propagar_evento`."""
    import torch
    from PIL import Image
    from scipy.optimize import linear_sum_assignment
    L = len(vid)
    imgs = [Image.fromarray(v) for v in vid]
    pistas = {}                                       # frame -> {pista global: máscara}
    sig = 0
    s0 = 0
    while s0 < L:
        s1 = min(L, s0 + trozo)
        cajas = [_caja(m) for m in pistas.get(s0, {}).values()] if s0 > 0 else None
        loc = None
        try:
            loc = _sesion_31_seguro(pred, imgs[s0:s1], tmp, cajas, solape, s0)
        except torch.OutOfMemoryError:
            pass
        if loc is None:                              # fuera del `except`: el error guardado retenía la memoria
            import gc                                 # (rucks_s4601: sin memoria hasta con trozos de 9)
            for k in list(pred._all_inference_states):
                pred.handle_request(dict(type="close_session", session_id=k))
            gc.collect()
            torch.cuda.empty_cache()
            if trozo <= 20:
                print(f"  sin memoria con trozos de {trozo}: evento sin SAM", flush=True)
                return {(int(f - ini), int(i)): (None, 0, None) for i, (f, b) in sem.items()}
            print(f"  sin memoria con trozos de {trozo}: pruebo {trozo // 2}", flush=True)
            return _propagar_evento_31(pred, vid, sem, ini, H, W, trozo // 2, max(4, solape // 2), tmp)
        torch.cuda.empty_cache()
        mapa = _encadenar(pistas, loc, s0, solape) if s0 > 0 else {}
        for li in sorted({li for d in loc.values() for li in d}):
            if li not in mapa:
                mapa[li] = sig
                sig += 1
        desde = s0 + (solape if s0 > 0 else 0)        # en los frames comunes manda el trozo anterior
        for fl, d in loc.items():
            f = s0 + fl
            if f >= desde or f not in pistas:
                pistas[f] = {mapa[li]: m for li, m in d.items()}
        if s1 == L:
            break
        s0 = s1 - solape
    # asignar a cada jugador de v3 su pista de SAM en el frame de siembra (húngaro por frame)
    asig = {}
    por_f = {}
    for i, (f, b) in sem.items():
        por_f.setdefault(int(f - ini), []).append((int(i), np.asarray(b, float)))
    for f, lst in por_f.items():
        cand = pistas.get(f, {})
        if not cand:
            continue
        gs = list(cand)
        cajas = np.array([_caja(cand[g]) for g in gs], float)
        M = _iou(np.array([b for _, b in lst]), cajas)
        for a, c in zip(*linear_sum_assignment(-M)):
            if M[a, c] >= 0.3:
                asig[lst[a][0]] = (f, gs[c])
    res = {}
    for i, (f0, g) in asig.items():
        for f in range(f0, L):
            m = pistas.get(f, {}).get(g)
            if m is None:
                res[(f, i)] = (None, 0, None)
            else:
                res[(f, i)] = (_caja(m), int(m.sum()), m[::4, ::4])
    for i, (f, b) in sem.items():                     # sin pista de SAM: no fiable desde el principio
        if int(i) not in asig:
            res[(int(f - ini), int(i))] = (None, 0, None)
    return res


def _propagar_evento(proc, model, vid, sem, ini, dev, dt, H, W):
    """Una sesión de SAM con los jugadores de `sem`. Devuelve {(frame relativo, id): (caja, área, máscara/4)}."""
    import torch
    res = {}
    kw = dict(video_storage_device="cpu", processing_device="cpu") if dev.startswith("cuda") else {}
    s = proc.init_video_session(video=vid, inference_device=dev, dtype=dt, **kw)
    por_f = {}
    for i, (f, b) in sem.items():
        por_f.setdefault(f, []).append((i, b))
    with torch.inference_mode():
        for f, lst in sorted(por_f.items()):
            proc.add_inputs_to_inference_session(inference_session=s, frame_idx=f - ini,
                                                 obj_ids=[i for i, _ in lst],
                                                 input_boxes=[[list(map(float, b)) for _, b in lst]])
            model(inference_session=s, frame_idx=f - ini)     # calcula ya la memoria de ese frame de siembra
        for o in model.propagate_in_video_iterator(s, start_frame_idx=0):
            mk = proc.post_process_masks([o.pred_masks], original_sizes=[[H, W]], binarize=True)[0][:, 0]
            mk = mk.to(dev).bool()
            for j, oid in enumerate(o.object_ids):
                mj = mk[j]
                ar = int(mj.sum())
                if ar == 0:
                    res[(o.frame_idx, oid)] = (None, 0, None)
                    continue
                ys = torch.nonzero(mj.any(1)).flatten()
                xs = torch.nonzero(mj.any(0)).flatten()
                caja = (int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1)
                res[(o.frame_idx, oid)] = (caja, ar, mj[::4, ::4].cpu().numpy())
    del s
    return res


# ------------------------------------------------------------------------------------------------ aplicar (CPU)
def _iou(A, B):
    x1 = np.maximum(A[:, None, 0], B[None, :, 0])
    y1 = np.maximum(A[:, None, 1], B[None, :, 1])
    x2 = np.minimum(A[:, None, 2], B[None, :, 2])
    y2 = np.minimum(A[:, None, 3], B[None, :, 3])
    i = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    a = (A[:, 2] - A[:, 0]) * (A[:, 3] - A[:, 1])
    b = (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1])
    return i / (a[:, None] + b[None, :] - i + 1e-9)


def fiables(F, sem, cfg):
    """{(frame, obj): caja} de los objetos aún fiables. Un objeto deja de serlo para el resto del evento en cuanto:
    máscara vacía, solape con otras > `solape`, área fuera de [1/`area`, `area`] × la de su primer frame, o salto del
    centro > `salto` alturas entre frames."""
    ok = {}
    for oid in np.unique(F[:, 2]).astype(int):
        g = F[F[:, 2] == oid]
        g = g[np.argsort(g[:, 1])]
        f_sem = sem[str(oid)][0] if str(oid) in sem else sem[oid][0]
        g = g[g[:, 1] >= f_sem]
        if not len(g) or g[0, 7] <= 0:
            continue
        a0, prev = g[0, 7], None
        for r in g:
            if r[7] <= 0 or r[8] > cfg["solape"] or not (a0 / cfg["area"] <= r[7] <= a0 * cfg["area"]):
                break
            c = np.array([(r[3] + r[5]) / 2, (r[4] + r[6]) / 2])
            h = r[6] - r[4]
            if prev is not None and np.linalg.norm(c - prev) > cfg["salto"] * h:
                break
            prev = c
            ok[int(r[1]), oid] = r[3:7].copy()
    return ok


def aplicar(out, cache, cfg):
    """Reescribe ids (y, si `cfg['caja']`, las cajas) de v3 dentro de cada evento con lo que dice SAM."""
    from scipy.optimize import linear_sum_assignment
    F_all = cache["filas"]
    sems = json.loads(str(cache["semillas"]))
    o = out.copy()
    nuevo = int(o[:, 1].max()) + 1
    for e, ini, fin, sem in sems:
        F = F_all[F_all[:, 0] == e]
        ok = fiables(F, sem, cfg)
        if not ok:
            continue
        # emparejar por frame
        asig = {}                                   # frame -> {fila: obj}
        for f in range(ini, fin + 1):
            objs = [oid for (ff, oid) in ok if ff == f]
            k = np.nonzero(o[:, 0] == f)[0]
            if not objs or not len(k):
                continue
            Bs = np.array([ok[f, i] for i in objs])
            M = _iou(Bs, o[k, 2:6])
            r, c = linear_sum_assignment(-M)
            asig[f] = {int(k[cc]): objs[rr] for rr, cc in zip(r, c) if M[rr, cc] >= cfg["iou"]}
        if not asig:
            continue
        if cfg.get("relevo"):
            # cuando SAM pierde a un jugador, su identidad sigue con la pista de v3 que llevaba su caja la última vez
            # (sin esto, esas cajas recibían ids nuevos y troceaban las pistas: SAM 3.1 pierde ~28 % en las melés)
            ultimo = {}                             # id de v3 -> jugador sembrado
            for f in range(ini, fin + 1):
                k = np.nonzero(o[:, 0] == f)[0]
                m = asig.get(f, {})
                for j in k:
                    if int(j) in m:
                        ultimo[int(o[j, 1])] = m[int(j)]
                en_uso = set(m.values())
                for j in k:
                    v = ultimo.get(int(o[j, 1]))
                    if int(j) not in m and v is not None and v not in en_uso:
                        m[int(j)] = v
                        en_uso.add(v)
                if m:
                    asig[f] = m
        # renombrar dentro del evento; los ids que quedan libres pasan a ids nuevos (uno por id original)
        libre = {}
        usados = set().union(*[set(v.values()) for v in asig.values()])
        for f, m in asig.items():
            k = np.nonzero(o[:, 0] == f)[0]
            for j in k:
                if int(j) in m:
                    if cfg["caja"] and (f, m[int(j)]) in ok:
                        o[j, 2:6] = ok[f, m[int(j)]]
                    o[j, 1] = m[int(j)]
                elif int(o[j, 1]) in usados:
                    old = int(o[j, 1])
                    if old not in libre:
                        libre[old] = nuevo
                        nuevo += 1
                    o[j, 1] = libre[old]
        # después del evento: permutación del último frame emparejado
        fu = max(asig)
        perm = {}
        for j, oid in asig[fu].items():
            perm[int(out[j, 1])] = oid                 # id de v3 en ese frame -> id sembrado
        despues = np.nonzero(o[:, 0] > fu)[0]
        if perm and len(despues):
            dest = set(perm.values())
            ids = o[despues, 1].astype(int)
            nuevos = {}
            for i in np.unique(ids):
                if i in perm:
                    nuevos[i] = perm[i]
                elif i in dest:                        # su continuación quedó sin dueño
                    nuevos[i] = nuevo
                    nuevo += 1
            if nuevos:
                o[despues, 1] = [nuevos.get(i, i) for i in ids]
    return o


REJILLA = [dict(solape=so, area=ar, salto=sa, iou=io, caja=cj, relevo=rl)
           for so in (0.2, 0.4, 1.01) for ar in (2.0, 4.0) for sa in (0.5, 1.5) for io in (0.3, 0.5)
           for cj in (False, True) for rl in (False, True)]


def _q(c, o, paso=None, ignorar=None):
    from .eval_real import track_quality
    from .grupos import resumen
    if paso is None:
        return resumen(track_quality(c, o))
    from .eval_reid_dorsal import medidas
    return medidas(c, o, paso, ignorar)


def cmd_elegir(a):
    from .asociacion import COMPROBAR, ELEGIR, cargar_sim
    res = {"modelo": a.modelo, "rejilla": []}
    cs = {n: cargar_sim(SIM / n, "clean")[0] for n in ELEGIR + COMPROBAR}
    base = {n: _q(cs[n], v3_de(n)) for n in cs}
    res["v3"] = base
    caches = {n: np.load(OUT / n / f"{a.modelo}.npz") for n in cs}
    met = ("HOTA_050_075", "HOTA@0.5", "HOTA@0.75", "IDF1", "cambios_id_por_jugador")
    for cfg in REJILLA:
        q = [_q(cs[n], aplicar(v3_de(n), caches[n], cfg)) for n in ELEGIR]
        m = {x: round(float(np.mean([r[x] for r in q])), 4) for x in met}
        res["rejilla"].append({**cfg, **m})
        print(cfg, m, flush=True)
    res["rejilla"].sort(key=lambda r: -(r["HOTA_050_075"] + r["IDF1"]))
    best = {k: res["rejilla"][0][k] for k in REJILLA[0]}
    res["elegida"] = best
    res["elegir_v3"] = {x: round(float(np.mean([base[n][x] for n in ELEGIR])), 4) for x in met}
    comp = {n: {"v3": base[n], "sam": _q(cs[n], aplicar(v3_de(n), caches[n], best))} for n in COMPROBAR}
    res["comprobar"] = comp
    for k in ("v3", "sam"):
        res[f"comprobar_media_{k}"] = {x: round(float(np.mean([comp[n][k][x] for n in comp])), 4) for x in met}
    print("ELEGIDA", best, "\nELEGIR v3", res["elegir_v3"], "\nmejor", res["rejilla"][0],
          "\nCOMPROBAR v3", res["comprobar_media_v3"], "\nCOMPROBAR sam", res["comprobar_media_sam"], flush=True)
    a.out = a.out or f"outputs/sam/elegir_{a.modelo}.json"
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


def cmd_real(a):
    """Medida ÚNICA en prueba1 y Gòtics con la configuración elegida en la simulación."""
    from .eval_real import load_real
    from .eval_reid_dorsal import CLIPS
    a.eleccion = a.eleccion or f"outputs/sam/elegir_{a.modelo}.json"
    a.out = a.out or f"outputs/sam/real_{a.modelo}.json"
    cfg = json.loads(Path(a.eleccion).read_text())["elegida"]
    res = {"modelo": a.modelo, "config": cfg, "clips": {}}
    for clip in ("prueba1", "gotics"):
        if not (OUT / clip / f"{a.modelo}.npz").exists():
            print(clip, "sin caché de", a.modelo, flush=True)
            continue
        C = CLIPS[clip]
        c = load_real(Path(C["real"]))
        out = v3_de(clip)
        cache = np.load(OUT / clip / f"{a.modelo}.npz")
        res["clips"][clip] = {"v3": _q(c, out, C["paso"], C["ignorar"]),
                              "sam": _q(c, aplicar(out, cache, cfg), C["paso"], C["ignorar"])}
        print(clip, res["clips"][clip], flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


def cmd_preparar(a):
    """v3 con `clean` en prueba1 y Gòtics, igual que `eval_reid_dorsal real` (receta 1, banda, dedup)."""
    from .eval_detectores import alinear, dedup_clases, filtro_banda
    from .eval_mejoras import best_pipeline_v3
    from .eval_real import image_cmc
    from .eval_real_reidtrack import eer_threshold, self_pairs
    from .eval_render import crops_for
    from .eval_reid_dorsal import CACHE, CLIPS, DETS, UMBRAL, embeber
    from .reid import hist_embed
    from .team_classifier import fit_assign, region_features
    for clip in a.clips:
        C = CLIPS[clip]
        src = Path(C["src"])
        fr = sorted((src / "frames30").glob("*.jpg"))
        c30 = {"T": len(fr), "frames": fr, "fps": 30}
        Hs = image_cmc(fr)
        lp = Path(C["lines"])
        lines = json.loads(lp.read_text()) if lp.exists() else {}
        d = filtro_banda(alinear(np.load(DETS.format(clip=clip)), UMBRAL), lines, C["start"])
        d = d[dedup_clases(d)]
        X = crops_for(src / "frames30", d)
        d[:, 6], _ = fit_assign(d, region_features(src / "frames30", d))
        Hh = hist_embed(X)
        E = embeber("clean", X, CACHE / f"{clip}_clean.npy")
        Ec = E - E.mean(0)
        Ec /= np.linalg.norm(Ec, axis=1, keepdims=True) + 1e-9
        thr, _ = eer_threshold(*self_pairs(d, Ec))
        out = np.asarray(best_pipeline_v3(c30, d, Ec, Hh, thr, Hs), float)[:, :6]
        (OUT / clip).mkdir(parents=True, exist_ok=True)
        np.save(OUT / clip / "v3.npy", out)
        print(clip, out.shape, flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("preparar")
    p.add_argument("--clips", nargs="+", default=["prueba1", "gotics"])
    p = sub.add_parser("propagar")
    p.add_argument("--clips", nargs="+", required=True)
    p.add_argument("--modelo", default="large", choices=list(MODELOS))
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-eventos", type=int, default=0, help="solo para depurar")
    p.add_argument("--sufijo", default="")
    p.add_argument("--recorte", action="store_true", help="ampliar la zona del grupo")
    p = sub.add_parser("elegir")
    p.add_argument("--modelo", default="large")
    p.add_argument("--out", default=None)
    p = sub.add_parser("real")
    p.add_argument("--modelo", default="large")
    p.add_argument("--eleccion", default=None)
    p.add_argument("--out", default=None)
    a = ap.parse_args()
    {"preparar": cmd_preparar, "propagar": cmd_propagar, "elegir": cmd_elegir, "real": cmd_real}[a.cmd](a)


if __name__ == "__main__":
    main()
