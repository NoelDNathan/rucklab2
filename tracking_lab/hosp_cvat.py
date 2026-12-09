"""Exporta las pistas de Hospitalet (tanda 8, `scripts/gpu/hosp_track.py`) a CVAT for video 1.1, para revisarlas a
mano en CVAT.

    python -m tracking_lab.hosp_cvat --pistas outputs/tanda8/pistas --out outputs/hospitalet_cvat \
        --equipos naranja,negro [--paso 3] [--videos "1era parte" VID20261114174306]

Un zip por vídeo (`<vídeo>.zip` con `annotations.xml`), para crear una tarea por vídeo y subirlo con «Upload
annotations → CVAT 1.1». Mismo esquema que Gòtics: `player` (atributos `team` y `number`) y `referee`, más un atributo
`fiabilidad` (alta/media/baja) para revisar primero lo dudoso. `etiquetas_cvat.json` lleva las etiquetas para pegarlas
en el editor «Raw» al crear la tarea.

- **Números de frame absolutos** (como en la exportación de Gòtics con `step=10`): el frame k del vídeo es el k-ésimo
  frame decodificado, sin los paquetes que la lista de edición descarta (lo mismo que cuenta CVAT). Con `--paso N`
  solo salen frames múltiplos de N, para una tarea con `frame step` N.
- **Fotogramas clave adaptativos**: Douglas-Peucker sobre las cuatro coordenadas, de modo que la interpolación lineal
  de CVAT entre claves se aparte como mucho `--tolerancia` px de la caja del tracker.
- Los huecos de una pista de más de `--hueco` frames se cierran con una caja `outside` (CVAT no interpola por encima).
- Árbitro: la misma regla que el conjunto del alumno (T5 lo ve como árbitro el 60 % de las veces, con ≥ 2 votos).
- Dorsal: el número solo se escribe si el lector lo da con seguridad y de forma consistente en la pista; si no, vacío.
- El tramo reservado para el examen final no tiene cajas (la pasada no lo decodificó): se comprueba igualmente.
"""
from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

# Tramo reservado (17:45:00–17:47:30), en segundos de cada vídeo: el mismo que en `scripts/gpu/hosp_pasada.py`.
EXCLUIR = {"1era parte": [(919.5, 1070.5)], "VID20261114174306": [(113.5, 264.5)]}


def keyframes(B, tol):
    """Índices de las filas de `B` (T, 4) que hacen falta como clave para que la interpolación lineal entre claves se
    aparte como mucho `tol` px de cada caja. `B` son frames seguidos (los huecos ya rellenos)."""
    T = len(B)
    if T <= 2:
        return list(range(T))
    keep = {0, T - 1}
    pila = [(0, T - 1)]
    while pila:
        i, j = pila.pop()
        if j - i < 2:
            continue
        t = (np.arange(i + 1, j) - i) / (j - i)
        interp = B[i] + t[:, None] * (B[j] - B[i])
        err = np.abs(B[i + 1:j] - interp).max(1)
        m = int(err.argmax())
        if err[m] > tol:
            k = i + 1 + m
            keep.add(k)
            pila += [(i, k), (k, j)]
    return sorted(keep)


def cerca_camara(z, aspecto=0.7, h_min=150):
    """Pistas de gente pegada a la cámara (espectadores y personal que pasan delante: cabezas y torsos cortados): caja
    mediana más ancha que `aspecto` × alto y de más de `h_min` px. Un jugador de pie da 0,3–0,4; revisado a ojo en
    las fotos de la tanda 8 (12 de 12 eran espectadores; los tres jugadores cercanos quedan fuera)."""
    C = z["cajas"]
    g = C[:, 1].astype(int)
    w, h = C[:, 4] - C[:, 2], C[:, 5] - C[:, 3]
    ng = len(z["pista_n_frames"])
    out = np.zeros(ng, bool)
    for t in np.unique(g):
        m = g == t
        out[t] = np.median(w[m] / np.maximum(h[m], 1)) > aspecto and np.median(h[m]) > h_min
    return out


def equipo_por_color(col, nf, equipos, min_recortes=3, min_frames=30, margen_claro=20.0):
    """{pista: (nombre, margen)} por el color de la camiseta: mediana de R − B de los recortes de torso de la pista
    (`color_pistas.json`) frente a un umbral de Otsu entre las pistas del vídeo. El más rojo es `equipos[0]`. Solo
    pistas con `min_recortes` y `min_frames`; `margen` es la distancia al umbral (cerca de 0, dudoso)."""
    d = {int(g): x for g, x in col.items() if x[1] >= min_recortes and nf[int(g)] >= min_frames}
    if len(d) < 4:
        return {}
    g = np.array(list(d))
    v = np.array([d[k][0] for k in g])
    best, th = 0.0, None
    for t in np.unique(v)[:-1]:
        a, b = v[v <= t], v[v > t]
        w = len(a) * len(b) * (a.mean() - b.mean()) ** 2
        if w > best:
            best, th = w, t
    if th is None:
        return {}
    return {int(k): (equipos[0] if x > th else equipos[1], float(x - th)) for k, x in zip(g, v)}


def dorsal_pista(D, min_lect=3, frac=0.7, pl=0.9, conf=0.9, h_min=100):
    """{pista: número} con las lecturas seguras (legible, confianza y altura de caja) y una mayoría clara."""
    if not len(D):
        return {}
    ok = (D[:, 3] >= pl) & (D[:, 4] >= conf) & (D[:, 5] >= h_min)
    out = {}
    for g in np.unique(D[ok, 0]).astype(int):
        v = D[ok & (D[:, 0] == g), 2].astype(int)
        c = np.bincount(v)
        if len(v) >= min_lect and c.max() >= frac * len(v):
            out[g] = int(c.argmax())
    return out


def fiabilidad(nf, conf_med, decidido, frac_relleno):
    """alta: ≥ 3 s, confianza mediana del maestro ≥ 0,5, equipo (o árbitro) decidido y pocos huecos;
    media: ≥ 1 s y decidido; baja: el resto."""
    if nf >= 90 and conf_med >= 0.5 and decidido and frac_relleno <= 0.1:
        return "alta"
    if nf >= 30 and decidido:
        return "media"
    return "baja"


def pistas_cvat(z, paso=1, hueco=5, tol=3.0, min_frames=15, equipos=("equipo_0", "equipo_1"), excluir=(), t=None,
                dorsales=None, color=None, margen_claro=20.0, verde=None):
    """Lista de pistas CVAT: dict(label, attrs, boxes=[(frame, outside, keyframe, x1, y1, x2, y2)]). `t`: segundos de
    cada frame (índice de la pasada), para comprobar que nada cae en `excluir`.

    `equipos`: nombre de los equipos 0 y 1 del tracker en este vídeo. `color`: {pista: (nombre, margen)} de
    `equipo_por_color`; si contradice al tracker, el equipo queda «?» y la pista baja a fiabilidad baja; si el tracker
    no decidió y el color es claro (|margen| ≥ `margen_claro`), se usa el color. `verde`: {pista: (verde mediano, n)}
    de `hosp_arbitro` (el árbitro de Hospitalet viste verde y blanco): una pista que T5 llama árbitro sin nada de verde
    (≥ 2 muestras, < 0,02) no lo es (en Hospitalet, gente con peto amarillo en la banda o pistas mezcladas): queda como
    jugador con equipo «?» y fiabilidad baja."""
    C = z["cajas"].astype(np.float64)
    nf, eq, t5 = z["pista_n_frames"], z["pista_equipo"], z["pista_t5"]
    tot = t5.sum(1)
    arb = (tot >= 2) & (t5[:, 1] >= 0.6 * np.maximum(tot, 1e-9))
    no_verde = set()
    for g in np.flatnonzero(arb) if verde is not None else ():
        v = verde.get(int(g))
        if v is not None and v[1] >= 2 and v[0] < 0.02:
            arb[g] = False
            no_verde.add(int(g))
    num = dorsal_pista(z["pista_dorsal"] if dorsales is None else dorsales)
    if "pista_numero" in z:         # pistas de hosp_dorsal_unir: número ya decidido (sin conflictos)
        num = {k: int(x) for k, x in enumerate(z["pista_numero"]) if x >= 0}
    fuera = cerca_camara(z)
    out = []
    for g in np.argsort(-nf):
        if nf[g] < min_frames:
            break
        if fuera[g]:
            continue
        R = C[C[:, 1] == g]
        R = R[np.argsort(R[:, 0])]
        f = R[:, 0].astype(int)
        # fiabilidad con la pista entera (no depende de `paso`)
        conf_med = float(np.nanmedian(R[:, 6])) if np.isfinite(R[:, 6]).any() else 0.0
        dif = np.diff(f)
        frac_relleno = float(dif[dif <= hueco].sum() - (dif <= hueco).sum()) / max(len(f), 1)
        decidido = bool(arb[g] or eq[g] >= 0)
        attrs = {"fiabilidad": fiabilidad(int(nf[g]), conf_med, decidido, frac_relleno)}
        if paso > 1:
            R, f = R[f % paso == 0], f[f % paso == 0]
            if len(f) < 2:
                continue
        for a, b in excluir:
            assert not ((t[f] >= a) & (t[f] <= b)).any(), f"pista {g} en el tramo reservado"
        # tramos de frames seguidos (huecos ≤ `hueco` se rellenan interpolando, como hará CVAT)
        corte = np.flatnonzero(np.diff(f) > hueco * max(paso, 1)) + 1
        boxes = []
        for s in np.split(np.arange(len(f)), corte):
            fs = f[s]
            todos = np.arange(fs[0], fs[-1] + 1, paso)
            B = np.stack([np.interp(todos, fs, R[s, 2 + k]) for k in range(4)], 1)
            for k in keyframes(B, tol):
                boxes.append((int(todos[k]), 0, 1, *B[k]))
            boxes.append((int(todos[-1] + paso), 1, 1, *B[-1]))       # sale: hasta la siguiente aparición
        if arb[g]:
            label = "referee"
        else:
            label = "player"
            team = equipos[eq[g]] if eq[g] >= 0 else "?"
            c = (color or {}).get(int(g))
            if c is not None:
                if team != "?" and c[0] != team:
                    team = "?"
                    attrs["fiabilidad"] = "baja"
                elif team == "?" and abs(c[1]) >= margen_claro:
                    team = c[0]
            if int(g) in no_verde:
                team = "?"
                attrs["fiabilidad"] = "baja"
            attrs["team"] = team
            attrs["number"] = str(num[g]) if g in num else ""
        out.append({"label": label, "attrs": attrs, "boxes": boxes, "pista": int(g)})
    return out


def etiquetas(equipos):
    fia = {"name": "fiabilidad", "mutable": False, "input_type": "select", "default_value": "baja",
           "values": ["alta", "media", "baja"]}
    return [{"name": "player", "attributes": [
                {"name": "team", "mutable": False, "input_type": "select", "default_value": "?",
                 "values": [*equipos, "?"]},
                {"name": "number", "mutable": False, "input_type": "text", "default_value": "", "values": [""]},
                fia]},
            {"name": "referee", "attributes": [fia]}]


def xml_cvat(tracks, n_frames, ancho, alto, paso, labels, nombre):
    L = ['<?xml version="1.0" encoding="utf-8"?>', "<annotations>", "  <version>1.1</version>", "  <meta>",
         "    <task>", f"      <name>{escape(nombre)}</name>", f"      <size>{(n_frames - 1) // paso + 1}</size>",
         "      <mode>interpolation</mode>", "      <overlap>0</overlap>", "      <start_frame>0</start_frame>",
         f"      <stop_frame>{(n_frames - 1) // paso * paso}</stop_frame>",
         f"      <frame_filter>{f'step={paso}' if paso > 1 else ''}</frame_filter>", "      <labels>"]
    for lab in labels:
        L += ["        <label>", f"          <name>{lab['name']}</name>", "          <attributes>"]
        for a in lab["attributes"]:
            L += ["            <attribute>", f"              <name>{a['name']}</name>",
                  f"              <mutable>{a['mutable']}</mutable>",
                  f"              <input_type>{a['input_type']}</input_type>",
                  f"              <default_value>{escape(a['default_value'])}</default_value>",
                  f"              <values>{escape(chr(10).join(a['values']))}</values>", "            </attribute>"]
        L += ["          </attributes>", "        </label>"]
    L += ["      </labels>", "      <original_size>", f"        <width>{ancho}</width>",
          f"        <height>{alto}</height>", "      </original_size>", "    </task>", "  </meta>"]
    ultimo = (n_frames - 1) // paso * paso
    for i, t in enumerate(tracks):
        L.append(f'  <track id="{i}" label="{t["label"]}" source="auto">')
        at = "".join(f'\n      <attribute name="{k}">{escape(v)}</attribute>' for k, v in t["attrs"].items())
        for fr, outside, key, x1, y1, x2, y2 in t["boxes"]:
            if fr > ultimo:
                continue
            x1, x2 = np.clip([x1, x2], 0, ancho)
            y1, y2 = np.clip([y1, y2], 0, alto)
            L.append(f'    <box frame="{fr}" keyframe="{key}" outside="{outside}" occluded="0" xtl="{x1:.2f}" '
                     f'ytl="{y1:.2f}" xbr="{x2:.2f}" ybr="{y2:.2f}" z_order="0">{at}\n    </box>')
        L.append("  </track>")
    L.append("</annotations>")
    return "\n".join(L) + "\n"


def a_sin_rotar(tracks, rot, w, h):
    """Pasa las cajas (vistas con la rotación aplicada, `w`×`h`) al frame tal como está guardado, para un CVAT que no
    aplique el metadato de rotación. La pasada giró con OpenCV: 90 → ROTATE_90_COUNTERCLOCKWISE, 270/−90 →
    ROTATE_90_CLOCKWISE. Devuelve (ancho, alto) del frame guardado."""
    rot = rot % 360
    if rot == 0:
        return w, h
    for t in tracks:
        nb = []
        for fr, o, k, x1, y1, x2, y2 in t["boxes"]:
            if rot == 90:                          # guardado (x, y) → visto (y, W − x), W = ancho guardado = h
                b = (h - y2, x1, h - y1, x2)
            elif rot == 270:                       # guardado (x, y) → visto (H − y, x), H = alto guardado = w
                b = (y1, w - x2, y2, w - x1)
            else:                                  # 180
                b = (w - x2, h - y2, w - x1, h - y1)
            nb.append((fr, o, k, *b))
        t["boxes"] = nb
    return (h, w) if rot in (90, 270) else (w, h)


def tamano(stem, sondeo):
    """(ancho, alto, frames) tal como se ven (con la rotación de los Nothing aplicada, como en la pasada)."""
    for x in sondeo:
        if Path(x["clave"]).stem == stem:
            w, h = x["ancho"], x["alto"]
            if x.get("rotacion") in (90, -90, 270) and h > w:
                w, h = h, w
            return w, h, int(x["frames"])
    raise KeyError(stem)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pistas", required=True, help="carpeta con <vídeo>.npz de hosp_track")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sondeo", default="outputs/videos_privados/hospitalet_sondeo.json")
    ap.add_argument("--videos", nargs="*", help="solo estos (stem); por defecto todos")
    ap.add_argument("--equipos", default="naranja,negro", help="nombres de los dos equipos")
    ap.add_argument("--colores", default="", help="colores_equipos.json (BGR medio del torso por vídeo y equipo): el "
                    "equipo más rojo que azul se llama como el primero de --equipos; sin él, 0 → primero")
    ap.add_argument("--paso", type=int, default=1)
    ap.add_argument("--hueco", type=int, default=5)
    ap.add_argument("--tolerancia", type=float, default=3.0)
    ap.add_argument("--min-frames", type=int, default=15)
    ap.add_argument("--color-pistas", default="", help="color_pistas.json (R − B por pista, de los torsos): pone «?» "
                    "donde contradice al tracker")
    ap.add_argument("--sin-rotar", action="store_true", help="cajas en el frame guardado (para un CVAT que no gire "
                    "los vídeos del Nothing según su metadato de rotación)")
    ap.add_argument("--dorsales", default="", help="carpeta con <vídeo>.npy de hosp_dorsal_releer (si no, las "
                    "lecturas del lector de la tanda 8)")
    ap.add_argument("--verde-pistas", default="", help="verde_pistas.json de hosp_arbitro: quita el árbitro a las "
                    "pistas sin nada del verde de su camiseta")
    a = ap.parse_args()
    verdes = json.loads(Path(a.verde_pistas).read_text()) if a.verde_pistas else {}
    equipos = tuple(a.equipos.split(","))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sondeo = json.loads(Path(a.sondeo).read_text())
    labels = etiquetas(equipos)
    (out / "etiquetas_cvat.json").write_text(json.dumps(labels, ensure_ascii=False, indent=2))
    resumen = {}
    for p in sorted(Path(a.pistas).glob("*.npz")):
        stem = p.stem
        if a.videos and stem not in a.videos:
            continue
        z = np.load(p)
        base = stem.removeprefix("muestra_")
        try:
            w, h, _ = tamano(base, sondeo)
        except KeyError:
            print(f"{stem}: no está en el sondeo, salto")
            continue
        ix = np.load(Path(a.pistas).parent / "indices" / p.name)
        t = (ix["pts"] - ix["pts"][0]) * float(ix["tb"])
        n = len(t)
        nombres = equipos
        if a.colores:
            c = json.loads(Path(a.colores).read_text())[stem]       # el 0/1 del tracker cambia de un vídeo a otro
            rojo = [c[k][0][2] - c[k][0][0] if c[k][0] else -1e9 for k in ("0", "1")]
            nombres = equipos if rojo[0] >= rojo[1] else equipos[::-1]
        dor = None
        if a.dorsales and (Path(a.dorsales) / f"{stem}.npy").exists():
            dor = np.load(Path(a.dorsales) / f"{stem}.npy")
        color = None
        if a.color_pistas:
            cp = json.loads(Path(a.color_pistas).read_text()).get(stem, {})
            color = equipo_por_color(cp, z["pista_n_frames"], equipos)
        verde = {int(k): tuple(x) for k, x in verdes[stem].items()} if stem in verdes else None
        tr = pistas_cvat(z, a.paso, a.hueco, a.tolerancia, a.min_frames, nombres, EXCLUIR.get(base, ()), t, dor, color,
                         verde=verde)
        if a.sin_rotar:
            w, h = a_sin_rotar(tr, int(ix["rot"]), w, h)
        xml = xml_cvat(tr, n, w, h, a.paso, labels, stem)
        with zipfile.ZipFile(out / f"{stem}.zip", "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("annotations.xml", xml)
        nb = sum(len(t["boxes"]) for t in tr)
        cajas = int(sum(z["pista_n_frames"][t["pista"]] for t in tr))
        fia = {k: sum(t["attrs"]["fiabilidad"] == k for t in tr) for k in ("alta", "media", "baja")}
        resumen[stem] = {"pistas": len(tr), "arbitro": sum(t["label"] == "referee" for t in tr),
                         "con_dorsal": sum(bool(t["attrs"].get("number")) for t in tr), "fiabilidad": fia,
                         "cajas_tracker": cajas, "cajas_xml": nb}
        print(f"{stem}: {len(tr)} pistas {fia}, {nb} cajas en el XML para {cajas} del tracker "
              f"({nb / max(cajas, 1):.1%})", flush=True)
    (out / "resumen.json").write_text(json.dumps(resumen, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
