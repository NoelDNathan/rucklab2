"""Gráficos de los resultados (decisión del 2026-12-10: van en cada informe).

Lee los JSON que ya dejan los experimentos y dibuja:
- `barras`: métodos y variantes (bases, escalera de la capa, oráculos) con las métricas de tracking (la principal,
  HOTA medio de α 0,50–0,75, más HOTA@0,5, HOTA@0,75, IDF1 y cambios de id) y las de identidad (nombre correcto,
  precisión, cobertura al 95 % y ECE). Las líneas de v3 y de las reglas duras se ven siempre.
- `curva`: HOTA por umbral α con la banda 0,50–0,75 sombreada (`hota_por_iou`, o cualquier resultado con
  `HOTA_alfa`).
- `evolucion`: una métrica a lo largo de versiones o tandas (un JSON de resumen por versión).

Formatos que entiende: `{banco: {"bases": {...}, variante: {"argmax": {...}}, "entreno": bool}}` (lab.json),
`{"clips": {...}}` (render.json, real.json), `{método: {métricas}}` (lab_resumen.json) y el de `hota_por_iou`
(`{"alfa": [...], método: {"HOTA": [...]}}`). Los bancos de entrenamiento no entran en las medias.

    python -m tracking_lab.graficos barras outputs/ident/fase1/lab.json --titulo "Laboratorio" --out outputs/ident/fase1/graficos/lab
    python -m tracking_lab.graficos curva outputs/ident/fase1/lab.json --metodos v3 reglas_dorsal plantilla oraculo_AB \
        --titulo "Laboratorio" --out outputs/ident/fase1/graficos/lab_curva.png
    python -m tracking_lab.graficos evolucion a.json b.json --etiquetas v1 v2 --metodo plantilla --out evol.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ALFAS = np.round(np.arange(0.05, 0.99, 0.05), 2)
RUIDO = 0.01            # ruido del tracker ante perturbaciones mínimas de las cajas (tanda 7, `tanda7_ruido.py`)
BANDA = (0.50, 0.75)

# colores: bases en gris neutro; capa y oráculos con las dos primeras posiciones de la paleta categórica validada
GRIS, AZUL, NARANJA = "#8a8a8a", "#257de0", "#f47230"
TINTA, TINTA2 = "#191919", "#666666"

NOMBRES = {
    "v3": "v3", "v3+grupos": "v3 + grupos", "reglas_dorsal": "reglas (dorsal)", "reglas_hosp": "reglas (Hospitalet)",
    "adelante": "capa: hacia delante", "suavizado": "capa: + suavizado", "exclusividad": "capa: + exclusividad",
    "plantilla": "capa: + plantilla", "capa": "capa", "capa_sin_nombres": "capa sin nombres",
    "oraculo_dorsal": "oráculo: dorsal perfecto", "oraculo_enlaces": "oráculo: enlaces perfectos",
    "oraculo_ambos": "oráculo: dorsal + enlaces", "oraculo_campo_exacto": "oráculo: posición exacta",
    "oraculo_campo_pies": "oráculo: posición por los pies", "oraculo_AB": "oráculo A↔B lectura a lectura",
    "oraculo_AB_tramo_pl": "oráculo A↔B por tramo (plantilla)", "oraculo_AB_tramo": "oráculo A↔B por tramo (suavizado)",
    "oraculo_AB_union": "oráculo A↔B: tramo de A+B juntos",
}
ORDEN = list(NOMBRES)
METRICAS = {
    "HOTA_050_075": "HOTA medio α 0,50–0,75\n(métrica principal)",
    "HOTA@0.5": "HOTA@0,5", "HOTA@0.75": "HOTA@0,75", "IDF1": "IDF1",
    "cambios_id_por_jugador": "cambios de id por jugador\n(menos es mejor)",
    "nombre_correcto": "nombre correcto\n(fracción del tiempo de jugador)",
    "precision_nombres": "precisión de los nombres\n(aciertos / nombrados)",
    "cobertura_095": "cobertura con precisión ≥ 0,95\n(fracción del tiempo)",
    "ECE": "ECE: error de calibración\n(menos es mejor; criterio < 0,05)",
}
TRACKING = ("HOTA_050_075", "HOTA@0.5", "HOTA@0.75", "IDF1", "cambios_id_por_jugador")
IDENTIDAD = ("nombre_correcto", "precision_nombres", "cobertura_095", "ECE")


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": TINTA2, "axes.labelcolor": TINTA, "xtick.color": TINTA2,
                         "ytick.color": TINTA, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "white", "axes.facecolor": "white"})
    return plt


def _grupo(m):
    return GRIS if m in ("v3", "v3+grupos", "reglas_dorsal", "reglas_hosp") else NARANJA if m.startswith("oraculo") \
        else AZUL


def _aplanar(r: dict) -> dict:
    """Un banco → {método: métricas}."""
    out = {}
    for k, v in r.items():
        if k == "bases" and isinstance(v, dict):
            out.update(v)
        elif isinstance(v, dict) and "argmax" in v:
            out[k] = v["argmax"]
        elif isinstance(v, dict) and any(x in v for x in ("HOTA_050_075", "nombre_correcto", "HOTA")):
            out[k.split("/")[0]] = v
    return out


def por_metodo(js: dict) -> dict:
    """{método: [métricas de cada banco de prueba]}."""
    if "clips" in js:
        js = js["clips"]
    vals = list(js.values())
    if vals and isinstance(vals[0], dict) and any(x in vals[0] for x in ("nombre_correcto", "HOTA_050_075", "HOTA")):
        return {k.split("/")[0]: [v] for k, v in js.items() if k.endswith("/argmax") or "/" not in k}   # resumen
    res: dict = {}
    for r in js.values():
        if not isinstance(r, dict) or r.get("entreno"):
            continue
        for m, q in _aplanar(r).items():
            res.setdefault(m, []).append(q)
    return res


def medias(pm: dict) -> dict:
    out = {}
    for m, qs in pm.items():
        d = {}
        for k in set().union(*qs):
            xs = [q[k] for q in qs if k in q]
            if k == "HOTA_alfa":
                d[k] = np.mean(np.array(xs, float), 0)
            elif all(isinstance(x, (int, float)) for x in xs):
                d[k] = float(np.mean(xs))
        d["n"] = len(qs)
        out[m] = d
    return out


def _ordenados(med):
    return [m for m in ORDEN if m in med] + sorted(m for m in med if m not in ORDEN)


def barras(med: dict, metricas, titulo: str, out: Path, ncol=3, delta: str | None = None):
    """delta: método base; si se da, cada barra es la diferencia con él (las de tracking se mueven en milésimas y
    con barras desde 0 no se verían). El valor absoluto de la base va en el título de cada panel."""
    plt = _plt()
    metricas = [k for k in metricas if any(k in v for v in med.values())]
    if not metricas:
        return None
    ms = [m for m in _ordenados(med) if any(k in med[m] for k in metricas)]
    nf = int(np.ceil(len(metricas) / ncol))
    fig, axs = plt.subplots(nf, min(ncol, len(metricas)), figsize=(3.6 * min(ncol, len(metricas)),
                                                                    0.28 * len(ms) * nf + 1.4 * nf + 0.6),
                            squeeze=False)
    y = np.arange(len(ms))[::-1]
    top_frac = 0.0
    if delta:
        for k in metricas:
            if not k.startswith("cambios") and k in med.get(delta, {}):
                d = [abs(med[m][k] - med[delta][k]) for m in ms if k in med[m]]
                top_frac = max([top_frac] + d)
    from matplotlib.ticker import MaxNLocator
    for i, k in enumerate(metricas):
        ax = axs[i // ncol, i % ncol]
        v = np.array([med[m].get(k, np.nan) for m in ms], float)
        cambios = k.startswith("cambios")
        dec = 1 if cambios else 3
        fmt = (lambda x: "0" if round(x, dec) == 0 else f"{x:+.{dec}f}") if delta else (lambda x: f"{x:.{dec}f}")
        ref = med.get(delta, {}).get(k, np.nan) if delta else 0.0
        if delta and not np.isfinite(ref):
            continue
        v = v - ref
        ax.barh(y, np.nan_to_num(v), height=0.62, color=[_grupo(m) for m in ms], edgecolor="white", linewidth=1)
        top = np.nanmax(np.abs(v)) if np.isfinite(v).any() else 1
        if delta and not cambios:                      # misma escala en todos los paneles de fracción
            top = max(top, top_frac, RUIDO * 1.3)
            ax.axvspan(-RUIDO, RUIDO, color="#f0f0f0", zorder=0)
        top = top or 1e-3
        for yy, vv in zip(y, v):
            if np.isfinite(vv):
                ax.text(vv + np.sign(vv or 1) * top * 0.03, yy, fmt(vv), va="center", fontsize=7, color=TINTA,
                        ha="left" if vv >= 0 else "right")
        for base, estilo in (("v3", "--"), ("reglas_dorsal", ":")):
            if base in med and k in med[base]:
                ax.axvline(med[base][k] - ref, color=TINTA, ls=estilo, lw=1)
        ax.set_xlim(-top * 1.45, top * 1.45) if delta else ax.set_xlim(0, top * 1.22)
        tit = METRICAS.get(k, k)
        if delta:
            tit += f"\n{NOMBRES.get(delta, delta)} = {ref:.1f}" if cambios else f"\n{NOMBRES.get(delta, delta)} = {ref:.3f}"
        ax.set_title(tit, fontsize=9, color=TINTA, loc="left", fontweight="bold" if k == "HOTA_050_075" else "normal")
        ax.set_yticks(y)
        ax.set_yticklabels([NOMBRES.get(m, m) for m in ms] if i % ncol == 0 else [])
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.grid(axis="x", color="#e6e6e6", lw=0.6)
        ax.set_axisbelow(True)
        uni = "cambios / jugador" if cambios else "fracción (0–1)"
        ax.set_xlabel(f"diferencia con {NOMBRES.get(delta, delta)} ({uni})" if delta else uni, fontsize=8,
                      color=TINTA2)
    for j in range(len(metricas), nf * ncol):
        if j // ncol < nf and j % ncol < axs.shape[1]:
            axs[j // ncol, j % ncol].axis("off")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    hay = {_grupo(m) for m in ms}
    ley = [Patch(color=c, label=e) for c, e in ((GRIS, "bases"), (AZUL, "capa de identidad"),
                                                (NARANJA, "oráculos (techo)")) if c in hay]
    ley += [Line2D([], [], color=TINTA, ls=x, lw=1, label=NOMBRES[b]) for b, x in (("v3", "--"), ("reglas_dorsal", ":"))
            if b in med]
    if delta:
        ley.append(Patch(color="#f0f0f0", label=f"±{RUIDO:.2f}: ruido del tracker (tanda 7)"))
    n = max(v.get("n", 1) for v in med.values())
    sub = f"\nbarras: diferencia con {NOMBRES.get(delta, delta)}; su valor, en el título de cada panel" if delta else ""
    fig.suptitle(f"{titulo} (media de {n} banco{'s' if n > 1 else ''}){sub}", x=0.01, ha="left", fontsize=11,
                 color=TINTA)
    fig.legend(handles=ley, loc="lower center", ncol=min(len(ley), 4), fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.06 if nf == 1 else 0.035, 1, 0.95 if nf == 1 else 0.965))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


LECTORES = {"veo2": "DorsalNet de render (veo2)", "afinado": "DorsalNet afinado (subagentes)",
            "afinado_kfold": "DorsalNet afinado (pistas apartadas)", "vlm4b_224": "Qwen3-VL 4B, 224 px",
            "vlm4b_320": "Qwen3-VL 4B, 320 px", "vlm8b_224": "Qwen3-VL 8B, 224 px", "vlm8b_320": "Qwen3-VL 8B, 320 px",
            "vlm": "Qwen3-VL (elegido)"}
MET_LECTOR = {"AP": "AP (precisión media al ordenar\npor confianza; más es mejor)",
              "recall_p90": "recall con precisión ≥ 0,90", "acierto_en_legibles": "acierto del número\nen los legibles",
              "AUC_legible": "AUC de «tiene número»", "ECE": "ECE de la confianza\n(menos es mejor)"}


def lectores(medidas: dict, bancos: dict, titulo: str, out: Path):
    """medidas: `lectores.py medir` ({"banco/lector": {...}}); bancos: {banco: título de la fila}. Una fila por banco,
    un panel por métrica; DorsalNet en gris, el modelo de visión y lenguaje en azul; AP con su intervalo al 90 %."""
    plt = _plt()
    filas = [b for b in bancos if any(k.startswith(b + "/") for k in medidas)]

    def lectores_de(b):
        ls = [k.split("/", 1)[1] for k in medidas if k.startswith(b + "/")]
        return [x for x in LECTORES if x in ls] + sorted(x for x in ls if x not in LECTORES)

    nl = [len(lectores_de(b)) for b in filas]
    fig, axs = plt.subplots(len(filas), len(MET_LECTOR), figsize=(3.1 * len(MET_LECTOR), 0.36 * sum(nl) + 1.0 * len(filas)
                                                                    + 0.9),
                            squeeze=False, gridspec_kw={"height_ratios": nl})
    for i, b in enumerate(filas):
        ls = lectores_de(b)
        y = np.arange(len(ls))[::-1]
        col = [AZUL if x.startswith("vlm") else GRIS for x in ls]
        for j, k in enumerate(MET_LECTOR):
            ax = axs[i, j]
            v = np.array([medidas[f"{b}/{x}"].get(k) if medidas[f"{b}/{x}"].get(k) is not None else np.nan
                          for x in ls], float)
            ax.barh(y, np.nan_to_num(v), height=0.62, color=col, edgecolor="white", linewidth=1)
            pos = v.copy()
            if k == "AP":
                ic = np.array([medidas[f"{b}/{x}"].get("AP_ic90", [np.nan, np.nan]) for x in ls], float)
                ok = np.isfinite(ic).all(1)
                ax.errorbar(v[ok], y[ok], xerr=np.abs(ic[ok].T - v[ok]), fmt="none", ecolor=TINTA, lw=0.8, capsize=2)
                pos = np.where(ok, ic[:, 1], v)
            for yy, vv, pp in zip(y, v, pos):
                if np.isfinite(vv):
                    ax.text(pp + 0.02, yy, f"{vv:.2f}", va="center", fontsize=7, color=TINTA)
            ax.set_xlim(0, 1.15)
            ax.set_ylim(-0.6, len(ls) - 0.4)
            ax.set_yticks(y)
            ax.set_yticklabels([LECTORES.get(x, x) for x in ls] if j == 0 else [], fontsize=8)
            ax.grid(axis="x", color="#e6e6e6", lw=0.6)
            ax.set_axisbelow(True)
            if i == 0:
                ax.set_title(MET_LECTOR[k], fontsize=8.5, color=TINTA, loc="left")
        # nombre del banco encima de su fila, desde el borde izquierdo de la figura
        axs[i, 0].annotate(bancos[b], xy=(0.005, 1), xycoords=("figure fraction", "axes fraction"),
                           xytext=(0, 32 if i == 0 else 6), textcoords="offset points", ha="left", va="bottom",
                           fontsize=9.5, fontweight="bold", color=TINTA)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=GRIS, label="DorsalNet (nuestro lector)"),
                        Patch(color=AZUL, label="modelo de visión y lenguaje, sin entrenar")],
               loc="upper right", ncol=2, fontsize=8, frameon=False)
    fig.suptitle(titulo, x=0.01, ha="left", fontsize=11, color=TINTA)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def antes_despues(datos: dict, metricas: dict, etiquetas: tuple, titulo: str, out: Path, nota: str | None = None):
    """datos: {grupo (p. ej. cámara): {"antes": {métrica: valor}, "despues": {...}}}; metricas: {clave: título}.
    Un panel por métrica, dos barras por grupo: antes en gris, después en azul, con el valor encima."""
    plt = _plt()
    gs = list(datos)
    fig, axs = plt.subplots(1, len(metricas), figsize=(2.9 * len(metricas), 3.3), squeeze=False)
    x = np.arange(len(gs))
    for ax, (k, t) in zip(axs[0], metricas.items()):
        a = np.array([datos[g]["antes"].get(k, np.nan) for g in gs], float)
        d = np.array([datos[g]["despues"].get(k, np.nan) for g in gs], float)
        top = np.nanmax(np.r_[a, d])
        for xs, v, c in ((x - 0.2, a, GRIS), (x + 0.2, d, AZUL)):
            ax.bar(xs, v, width=0.38, color=c, edgecolor="white", linewidth=1)
            for xx, vv in zip(xs, v):
                if np.isfinite(vv):
                    ax.text(xx, vv + 0.02 * top, f"{vv:.0%}" if top <= 1 else f"{vv:,.0f}".replace(",", "."),
                            ha="center", va="bottom", fontsize=7.5, color=TINTA)
        ax.set_xticks(x)
        ax.set_xticklabels(gs, fontsize=8)
        ax.set_ylim(0, top * 1.18)
        ax.set_title(t, fontsize=8.5, color=TINTA, loc="left")
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        ax.set_axisbelow(True)
        if top <= 1:
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=GRIS, label=etiquetas[0]), Patch(color=AZUL, label=etiquetas[1])],
               loc="lower center", ncol=2, fontsize=8, frameon=False)
    fig.suptitle(titulo, x=0.01, ha="left", fontsize=10.5, color=TINTA)
    if nota:
        fig.text(0.01, 0.875, nota, fontsize=7.5, color=TINTA2, ha="left", va="top")
    fig.tight_layout(rect=(0, 0.07, 1, 0.84 if nota else 0.9))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def curva(curvas: dict, titulo: str, out: Path):
    """curvas: {etiqueta: HOTA por α (19 valores)}. La primera es la de referencia (gris)."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.axvspan(*BANDA, color="#eef3fb", zorder=0)
    ax.text(np.mean(BANDA), 0.02, "banda de la métrica principal\nα 0,50–0,75", ha="center", va="bottom",
            fontsize=7.5, color=TINTA2, transform=ax.get_xaxis_transform())
    colores = [GRIS, AZUL, NARANJA, "#00b894"]
    if len(curvas) > len(colores):                       # nunca repetir colores: como mucho 4 curvas
        print(f"aviso: {len(curvas)} curvas; solo se dibujan las {len(colores)} primeras")
        curvas = dict(list(curvas.items())[:len(colores)])
    for i, (et, h) in enumerate(curvas.items()):
        h = np.asarray(h, float)
        k = (ALFAS >= BANDA[0] - 1e-9) & (ALFAS <= BANDA[1] + 1e-9)
        c = colores[i % len(colores)]
        ax.plot(ALFAS, h, color=c, lw=2, ls="--" if i == 0 else "-", label=f"{et}: {h[k].mean():.3f}")
        ax.plot(ALFAS[k], h[k], "o", color=c, ms=4, markeredgecolor="white", markeredgewidth=0.8)
    ax.set_xlabel("umbral de IoU α")
    ax.set_ylabel("HOTA (0–1)")
    ax.set_xlim(0.03, 0.97)
    ax.set_ylim(0, None)
    ax.grid(color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(title="método: HOTA medio α 0,50–0,75", fontsize=8, title_fontsize=8, frameon=False, loc="lower left")
    ax.set_title(titulo, loc="left", fontsize=10, color=TINTA)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def evolucion(versiones: list, metodo: str, metricas, titulo: str, out: Path, base="v3"):
    """versiones: [(etiqueta, medias)]. Una línea por métrica del método y la de la base en gris."""
    plt = _plt()
    metricas = [k for k in metricas if any(k in med.get(metodo, {}) for _, med in versiones)]
    fig, axs = plt.subplots(1, len(metricas), figsize=(3.2 * len(metricas), 3.4), squeeze=False)
    x = np.arange(len(versiones))
    for ax, k in zip(axs[0], metricas):
        v = [med.get(metodo, {}).get(k, np.nan) for _, med in versiones]
        b = [med.get(base, {}).get(k, np.nan) for _, med in versiones]
        ax.plot(x, b, color=GRIS, ls="--", lw=1.5, label=NOMBRES.get(base, base))
        ax.plot(x, v, color=AZUL, lw=2, marker="o", ms=5, markeredgecolor="white", label=NOMBRES.get(metodo, metodo))
        for xx, vv in zip(x, v):
            if np.isfinite(vv):
                ax.annotate(f"{vv:.3f}", (xx, vv), textcoords="offset points", xytext=(0, 6), ha="center",
                            fontsize=7, color=TINTA)
        if k == "ECE":
            ax.axhline(0.05, color=TINTA2, ls="-.", lw=1)
            ax.annotate("criterio 0,05", (x[0], 0.05), textcoords="offset points", xytext=(0, 3), fontsize=7,
                        color=TINTA2)
        # rango mínimo del eje: que un cambio dentro del ruido no parezca grande
        todo = np.array([*v, *b] + ([0.05] if k == "ECE" else []), float)
        todo = todo[np.isfinite(todo)]
        if len(todo) and not k.startswith("cambios"):
            c, span = (todo.max() + todo.min()) / 2, max(todo.max() - todo.min(), 0.06)
            ax.set_ylim(max(0.0, c - 0.65 * span), c + 0.65 * span)
        ax.set_xticks(x)
        ax.set_xticklabels([e for e, _ in versiones], fontsize=7.5)
        ax.set_title(METRICAS.get(k, k), fontsize=8.5, loc="left", color=TINTA)
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        ax.set_axisbelow(True)
    axs[0][0].legend(fontsize=7.5, frameon=False)
    fig.suptitle(titulo, x=0.01, ha="left", fontsize=10, color=TINTA)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def curvas_de(js: dict, metodos) -> dict:
    if "alfa" in js:                                         # formato de hota_por_iou
        return {NOMBRES.get(m, m): js[m]["HOTA"] for m in (metodos or [k for k in js if k != "alfa"])}
    med = medias(por_metodo(js))
    metodos = metodos or [m for m in _ordenados(med) if "HOTA_alfa" in med[m]][:4]
    return {NOMBRES.get(m, m): med[m]["HOTA_alfa"] for m in metodos if "HOTA_alfa" in med.get(m, {})}


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="orden", required=True)
    p = sp.add_parser("barras")
    p.add_argument("json")
    p.add_argument("--titulo", default="")
    p.add_argument("--out", required=True, help="prefijo: escribe <out>_tracking.png y <out>_identidad.png")
    p = sp.add_parser("curva")
    p.add_argument("json")
    p.add_argument("--metodos", nargs="*")
    p.add_argument("--titulo", default="HOTA por umbral de IoU")
    p.add_argument("--out", required=True)
    p = sp.add_parser("evolucion")
    p.add_argument("jsons", nargs="+")
    p.add_argument("--etiquetas", nargs="+", required=True)
    p.add_argument("--metodo", default="plantilla")
    p.add_argument("--metricas", nargs="+", default=["nombre_correcto", "precision_nombres", "ECE", "IDF1"])
    p.add_argument("--titulo", default="")
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.orden == "barras":
        med = medias(por_metodo(json.loads(Path(a.json).read_text())))
        for nombre, ms in (("tracking", TRACKING), ("identidad", IDENTIDAD)):
            r = barras(med, ms, f"{a.titulo}: {nombre}", Path(f"{a.out}_{nombre}.png"),
                       delta="v3" if nombre == "tracking" and "v3" in med else None, ncol=3 if nombre == "tracking" else 4)
            if r:
                print(r)
    elif a.orden == "curva":
        print(curva(curvas_de(json.loads(Path(a.json).read_text()), a.metodos), a.titulo, Path(a.out)))
    else:
        vs = [(e, medias(por_metodo(json.loads(Path(j).read_text())))) for e, j in zip(a.etiquetas, a.jsons)]
        print(evolucion(vs, a.metodo, a.metricas, a.titulo, Path(a.out)))


if __name__ == "__main__":
    main()
