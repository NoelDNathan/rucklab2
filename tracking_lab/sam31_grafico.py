"""Gráfico de SAM 3 / SAM 3.1 en los contactos frente a v3 (con relevo, configuración elegida en ELEGIR)."""
import json
from pathlib import Path

import numpy as np

from .graficos import AZUL, GRIS, TINTA, TINTA2, _plt

S = Path("outputs/sam")
MET = {"HOTA_050_075": "HOTA 0,50–0,75 (principal)", "HOTA@0.5": "HOTA@0,5", "HOTA@0.75": "HOTA@0,75",
       "IDF1": "IDF1", "cambios_id_por_jugador": "cambios de id por jugador (menos es mejor)"}
CLARO = "#9cc5f2"


def datos():
    d = {}
    for m in ("sam3", "sam31"):
        e = json.load(open(S / f"elegir_{m}_r.json"))
        r = json.load(open(S / f"real_{m}_r.json"))
        d.setdefault("v3", {})["ELEGIR\n(sim)"] = e["elegir_v3"]
        d["v3"]["COMPROBAR\n(sim)"] = e["comprobar_media_v3"]
        d[m] = {"ELEGIR\n(sim)": e["rejilla"][0], "COMPROBAR\n(sim)": e["comprobar_media_sam"]}
        for c, x in r["clips"].items():
            d["v3"][f"{c}\n(real)"] = x["v3"]
            d[m][f"{c}\n(real)"] = x["sam"]
    return d


def main(out=Path("outputs/sam/sam31_vs_v3.png")):
    plt = _plt()
    d = datos()
    bancos = list(d["v3"])
    fig, axs = plt.subplots(1, len(MET), figsize=(3.3 * len(MET), 3.6), squeeze=False)
    x = np.arange(len(bancos))
    sty = (("v3", "v3 (base)", GRIS), ("sam3", "v3 + SAM 3", CLARO), ("sam31", "v3 + SAM 3.1", AZUL))
    for ax, (k, t) in zip(axs[0], MET.items()):
        tops = []
        for n, (m, _, c) in enumerate(sty):
            v = np.array([d[m].get(b, {}).get(k, np.nan) for b in bancos], float)
            tops.append(np.nanmax(v))
            xs = x + (n - 1) * 0.27
            ax.bar(xs, v, width=0.26, color=c, edgecolor="white", linewidth=1)
            for xx, vv in zip(xs, v):
                if np.isfinite(vv):
                    ax.text(xx, vv, f"{vv:.2f}" if vv < 2 else f"{vv:.1f}", ha="center", va="bottom", fontsize=6,
                            color=TINTA, rotation=90)
                else:
                    ax.text(xx, 0, "—", ha="center", va="bottom", fontsize=7, color=TINTA2)
        ax.set_xticks(x)
        ax.set_xticklabels(bancos, fontsize=7)
        ax.set_ylim(0, max(tops) * 1.25)
        ax.set_title(t, fontsize=8.5, color=TINTA, loc="left")
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        ax.set_axisbelow(True)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=c, label=l) for _, l, c in sty], loc="lower center", ncol=3, fontsize=8,
               frameon=False)
    fig.suptitle("SAM en los contactos frente a v3 (con relevo; configuración elegida en ELEGIR)", x=0.01, ha="left",
                 fontsize=10.5, color=TINTA)
    fig.text(0.01, 0.885, "Gòtics sin SAM 3 (la máquina se destruyó a mitad). En real, SAM 3.1 cubrió poco: 70 % "
             "(prueba1) y 85 % (Gòtics) de filas vacías por un fallo interno en algunos trozos.",
             fontsize=7.5, color=TINTA2, ha="left", va="top")
    fig.tight_layout(rect=(0, 0.07, 1, 0.85))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


if __name__ == "__main__":
    print(main())
