"""Gráficos de `sam_salida`: acierto a la salida de los grupos, tracking con SAM solo en esa decisión, y la curva de
HOTA por α en prueba1.

    python -m tracking_lab.sam_salida_grafico
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .graficos import AZUL, GRIS, NARANJA, TINTA, TINTA2, _plt, curva

AZUL_CLARO, GRIS_CLARO = "#9cc5f2", "#c8c8c8"


def _pct(plt, ax):
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))


def salida(r, out):
    plt = _plt()
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 3.9), gridspec_kw=dict(width_ratios=[1, 2.8]))
    ax = axs[0]
    v = r["cambios_en_grupo"]
    ax.bar([0], [v], color=AZUL, width=0.5)
    ax.bar([0], [1 - v], bottom=[v], color="#d9d9d9", width=0.5)
    ax.text(0, v / 2, f"{v:.0%}\nen grupos\n(donde actúa SAM)", ha="center", va="center", color="white", fontsize=8)
    ax.text(0, v + (1 - v) / 2, f"{1 - v:.0%} fuera", ha="center", va="center", color=TINTA, fontsize=7.5)
    ax.set_xlim(-0.6, 0.6)
    ax.set_xticks([])
    ax.set_ylim(0, 1)
    _pct(plt, ax)
    ax.set_title("Dónde cambia v3 el id\n(8 clips de simulación)", fontsize=8.5, color=TINTA, loc="left")
    ax = axs[1]
    et = ["azar", "re-ID\n(apariencia,\nhoy)", "SAM 3\nsola", "SAM 3.1\nsola", "SAM 3;\nsi no, re-ID",
          "SAM 3.1;\nsi no, re-ID"]
    vals = [r["azar"], r["reid_acierto"], r["sam3_acierto_donde_decide"], r["sam31_acierto_donde_decide"],
            r["sam3_sam_y_si_no_o_fuera_reid"], r["sam31_sam_y_si_no_o_fuera_reid"]]
    cols = ["#d9d9d9", GRIS, AZUL_CLARO, AZUL_CLARO, AZUL, AZUL]
    ax.bar(range(len(vals)), vals, color=cols, width=0.62, edgecolor="white")
    for i, x in enumerate(vals):
        ax.text(i, x + 0.015, f"{x:.0%}", ha="center", fontsize=8, color=TINTA)
    ax.axhline(0.9, color=NARANJA, lw=1.2, ls="--")
    ax.text(len(vals) - 0.5, 0.91, "hace falta ≥ 90 %", ha="right", va="bottom", fontsize=7.5, color=NARANJA)
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(et, fontsize=7.3)
    ax.set_ylim(0, 1.05)
    _pct(plt, ax)
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title("¿Acierta quién sale de cada grupo? (240 salidas, ±3 %)", fontsize=8.5, color=TINTA, loc="left")
    ax.text(0.01, 0.985, f"Cuando SAM 3 y el re-ID señalan al mismo ({r['sam3_coinciden']:.0%} de las salidas): "
            f"{r['sam3_acierto_si_coinciden']:.0%} de acierto", transform=ax.transAxes, fontsize=7.5, color=TINTA2,
            va="top")
    fig.suptitle("SAM en la decisión que importa: quién sale del grupo", x=0.01, ha="left", fontsize=10.5, color=TINTA)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    for p in out:
        fig.savefig(p, dpi=130)
    plt.close(fig)


def union(u, ur, out):
    plt = _plt()
    bancos = [("ELEGIR\n(sim, elige el peso)", u["ELEGIR"]), ("COMPROBAR\n(sim)", u["COMPROBAR"]),
              ("prueba1\n(real, una medida)", ur["clips"]["prueba1"])]
    met = [("v3", "v3 (base)", GRIS), ("grupos", "+ grupos (apariencia)", GRIS_CLARO),
           (u["elegida"]["sam3"], "+ grupos con salida de SAM 3", AZUL),
           (u["elegida"]["sam31"], "+ grupos con salida de SAM 3.1", AZUL_CLARO)]
    fig, axs = plt.subplots(1, 3, figsize=(11.2, 3.9))
    for ax, (q, tit) in zip(axs, (("HOTA_050_075", "HOTA medio α 0,50–0,75 (principal)"), ("IDF1", "IDF1"),
                                  ("cambios_id_por_jugador", "cambios de id por jugador (menos es mejor)"))):
        w = 0.2
        for j, (k, et, col) in enumerate(met):
            xs, ys = [], []
            for i, (_, B) in enumerate(bancos):
                if k in B:
                    xs.append(i + (j - 1.5) * w)
                    ys.append(B[k][q])
            ax.bar(xs, ys, width=w * 0.92, color=col, label=et, edgecolor="white")
            if k == u["elegida"]["sam3"]:
                for x, y in zip(xs, ys):
                    ax.text(x, y, f"{y:.3f}" if q != "cambios_id_por_jugador" else f"{y:.1f}", ha="center",
                            va="bottom", fontsize=6.8, color=TINTA)
            if k == "v3":
                for x, y in zip(xs, ys):
                    ax.text(x, y, f"{y:.3f}" if q != "cambios_id_por_jugador" else f"{y:.1f}", ha="center",
                            va="bottom", fontsize=6.8, color=TINTA2)
        ax.set_xticks(range(len(bancos)))
        ax.set_xticklabels([b for b, _ in bancos], fontsize=7.5)
        vals = [B[k][q] for _, B in bancos for k, _, _ in met if k in B]
        lo, hi = min(vals), max(vals)
        ax.set_ylim(lo - (hi - lo) * 0.6 - 0.01, hi + (hi - lo) * 0.25 + 0.005)
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        ax.set_axisbelow(True)
        ax.set_title(tit, fontsize=8.5, color=TINTA, loc="left")
    h, l_ = axs[0].get_legend_handles_labels()
    fig.legend(h, l_, ncol=4, fontsize=7.5, frameon=False, loc="upper left", bbox_to_anchor=(0.01, 0.92))
    fig.suptitle("Tracking con SAM solo en la salida de los grupos (eje recortado; ruido ±0,01)", x=0.01, ha="left",
                 fontsize=10.5, color=TINTA)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    for p in out:
        fig.savefig(p, dpi=130)
    plt.close(fig)


def cajas(cp, cr, out, cp31=None, cr31=None):
    """v3, grupos con la salida de SAM 3, y además las cajas de los montones con la media v3/SAM (`sam_cajas`), con
    las de SAM 3 y, si se pasan, las de SAM 3.1."""
    plt = _plt()
    k = cp["elegida"]["final"]
    bancos = [("ELEGIR\n(sim, elige)", dict(cp["ELEGIR"])), ("COMPROBAR\n(sim)", dict(cp["COMPROBAR"])),
              ("prueba1\n(real, una medida)", dict(cr["prueba1"]))]
    met = [("v3", "v3 (base)", GRIS), ("final", "+ grupos con salida de SAM 3", GRIS_CLARO),
           (k, "+ cajas de los montones: media v3/SAM 3", AZUL)]
    if cp31 is not None:
        k31 = cp31["elegida"]["final"]
        for (_, B), src in zip(bancos, (cp31["ELEGIR"], cp31["COMPROBAR"], cr31["prueba1"])):
            B["s31"] = src[k31]
        met.append(("s31", "+ cajas: media v3/SAM 3.1 (prueba1: caché 70 % vacía)", AZUL_CLARO))
    fig, axs = plt.subplots(1, 4, figsize=(12.4, 3.9))
    for ax, (q, tit) in zip(axs, (("HOTA_050_075", "HOTA medio α 0,50–0,75"), ("HOTA@0.75", "HOTA@0,75"),
                                  ("IDF1", "IDF1"), ("cambios_id_por_jugador", "cambios de id por jugador\n(menos es mejor)"))):
        w = 0.8 / len(met)
        for j, (kk, et, col) in enumerate(met):
            xs = [i + (j - (len(met) - 1) / 2) * w for i in range(len(bancos))]
            ys = [B[kk][q] for _, B in bancos]
            ax.bar(xs, ys, width=w * 0.92, color=col, label=et, edgecolor="white")
            if j in (0, 2):
                for x, y in zip(xs, ys):
                    ax.text(x, y, f"{y:.3f}" if q != "cambios_id_por_jugador" else f"{y:.1f}", ha="center",
                            va="bottom", fontsize=6.5, color=TINTA if j == 2 else TINTA2)
        ax.set_xticks(range(len(bancos)))
        ax.set_xticklabels([b for b, _ in bancos], fontsize=7)
        vals = [B[kk][q] for _, B in bancos for kk, _, _ in met]
        lo, hi = min(vals), max(vals)
        ax.set_ylim(lo - (hi - lo) * 0.6 - 0.01, hi + (hi - lo) * 0.25 + 0.005)
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        ax.set_axisbelow(True)
        ax.set_title(tit, fontsize=8.5, color=TINTA, loc="left")
    h, l_ = axs[0].get_legend_handles_labels()
    fig.legend(h, l_, ncol=4, fontsize=7.2, frameon=False, loc="upper left", bbox_to_anchor=(0.01, 0.92))
    fig.suptitle("SAM 3 y SAM 3.1 para las cajas de los montones (eje recortado; ruido ±0,01)", x=0.01, ha="left",
                 fontsize=10.5, color=TINTA)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    for p in out:
        fig.savefig(p, dpi=130)
    plt.close(fig)


def dos_camaras(js, out):
    """Acierto a la salida con una o dos cámaras (simulación, 240 salidas), el voto de la otra cámara y por qué vota
    poco."""
    plt = _plt()
    T = js["total"]
    esc = [("oraculo_0.0", "emparejadas\nperfectas\n(oráculo)", NARANJA, "#f6c08f")] + [
        (f"realista_{s}", f"por posición\nen el campo,\nerror {s:g} m", AZUL, AZUL_CLARO) for s in (0.0, 1.0, 2.0, 4.0)]
    fig, axs = plt.subplots(1, 3, figsize=(12.4, 4.1), gridspec_kw=dict(width_ratios=[3.1, 2.3, 1]))
    ax = axs[0]
    base = T["todo|oraculo_0.0"]["A"]
    ax.bar([0], [base], color=GRIS, width=0.6)
    ax.text(0, base + 0.015, f"{base:.0%}", ha="center", fontsize=8, color=TINTA)
    for i, (k, _, c1, c2) in enumerate(esc, start=1):
        r = T[f"todo|{k}"]
        for dx, v, c in ((-0.17, r["desempate"], c1), (0.17, r["voto"], c2)):
            ax.bar([i + dx], [v], color=c, width=0.32, edgecolor="white")
            ax.text(i + dx, v + 0.015, f"{v:.0%}", ha="center", fontsize=7.2, color=TINTA)
    ax.axhline(0.9, color=NARANJA, lw=1.1, ls="--")
    ax.text(len(esc) + 0.45, 0.905, "hacía falta ≥ 90 %", ha="right", va="bottom", fontsize=7.5, color=NARANJA)
    ax.axhline(base, color=GRIS, lw=0.8, ls=":")
    ax.set_xticks(range(len(esc) + 1))
    ax.set_xticklabels(["una cámara\n(SAM 3; si no,\nre-ID)"] + [e[1] for e in esc], fontsize=7)
    ax.set_ylim(0, 1.05)
    _pct(plt, ax)
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title("Acierto a la salida con las dos cámaras (240 salidas, ±3 %)", fontsize=8.5, color=TINTA, loc="left")
    ax.text(0.01, 0.985, "barra oscura: si la cámara duda, decide la otra · barra clara: mayoría de 3 votos",
            transform=ax.transAxes, fontsize=7.2, color=TINTA2, va="top")
    ax = axs[1]
    for i, (k, et, c1, _) in enumerate(esc):
        r = T[f"todo|{k}"]
        ax.bar([i], [r["y_acierto"]], color=c1, width=0.6)
        ax.text(i, r["y_acierto"] + 0.015, f"{r['y_acierto']:.0%}", ha="center", fontsize=7.5, color=TINTA)
        ax.text(i, 0.03, f"vota en\n{r['y_cobertura']:.0%}", ha="center", fontsize=6.8, color="white")
    ax.axhline(base, color=GRIS, lw=0.8, ls=":")
    ax.text(len(esc) - 0.5, base + 0.01, "una cámara sola", ha="right", va="bottom", fontsize=7, color=TINTA2)
    ax.set_xticks(range(len(esc)))
    ax.set_xticklabels([e[1] for e in esc], fontsize=6.6)
    ax.set_ylim(0, 1.05)
    _pct(plt, ax)
    ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title("Acierto del voto de la otra cámara\ncuando vota", fontsize=8.5, color=TINTA, loc="left")
    ax = axs[2]
    e = js["estado_en_la_otra"]
    n = sum(e.values())
    y0 = 0
    for k, c in (("fuera de grupo", AZUL), ("dentro de un grupo", GRIS), ("no lo sigue", "#d9d9d9")):
        v = e.get(k, 0) / n
        ax.bar([0], [v], bottom=[y0], color=c, width=0.55, edgecolor="white")
        ax.text(0, y0 + v / 2, f"{k.replace('de un ', 'de un\n').replace('de grupo', 'de\ngrupo')}\n{v:.0%}", ha="center", va="center", fontsize=7.2,
                color="white" if c != "#d9d9d9" else TINTA)
        y0 += v
    ax.set_xlim(-0.5, 0.5)
    ax.set_xticks([])
    ax.set_ylim(0, 1)
    _pct(plt, ax)
    ax.set_title("El que sale, visto\ndesde la otra cámara", fontsize=8.5, color=TINTA, loc="left")
    fig.suptitle("Dos cámaras para decidir quién sale de cada grupo (simulación: 4 partidos × 2 cámaras)", x=0.01,
                 ha="left", fontsize=10.5, color=TINTA)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    for p in out:
        fig.savefig(p, dpi=130)
    plt.close(fig)


def main():
    r = json.loads(Path("outputs/sam/salida_sam.json").read_text())["resumen"]
    u = json.loads(Path("outputs/sam/union_sam.json").read_text())
    ur = json.loads(Path("outputs/sam/union_sam_real.json").read_text())
    salida(r, ["outputs/sam/sam_salida.png", "docs/sam_salida.png"])
    union(u, ur, ["outputs/sam/sam_union.png", "docs/sam_union.png"])
    p = ur["clips"]["prueba1"]
    k = u["elegida"]["sam3"]
    for dst in ("outputs/sam/sam_union_curva_prueba1.png", "docs/sam_union_curva_prueba1.png"):
        curva({"v3": p["v3"]["HOTA_alfa"], "v3 + grupos": p["grupos"]["HOTA_alfa"],
               "v3 + grupos con salida de SAM 3": p[k]["HOTA_alfa"]},
              "prueba1 (real): HOTA por umbral de IoU", Path(dst))
    cp = Path("outputs/sam/cajas_sam_probar.json")
    if cp.exists():
        c31 = Path("outputs/sam/cajas_sam_sam31_probar.json")
        cajas(json.loads(cp.read_text()), json.loads(Path("outputs/sam/cajas_sam_real.json").read_text()),
              ["outputs/sam/sam_cajas.png", "docs/sam_cajas.png"],
              *((json.loads(c31.read_text()), json.loads(Path("outputs/sam/cajas_sam_sam31_real.json").read_text()))
                if c31.exists() else ()))
    dc = Path("outputs/sam/dos_camaras.json")
    if dc.exists():
        dos_camaras(json.loads(dc.read_text()), ["outputs/sam/sam_dos_camaras.png", "docs/sam_dos_camaras.png"])
    print("hecho", np.round([p["v3"]["HOTA_050_075"], p[k]["HOTA_050_075"]], 4))


if __name__ == "__main__":
    main()
