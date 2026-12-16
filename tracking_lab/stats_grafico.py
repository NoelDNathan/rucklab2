"""Gráfico del informe de fiabilidad de las estadísticas (`docs/stats_fiabilidad.md`)."""
import json
import shutil
from pathlib import Path

import numpy as np

from .graficos import AZUL, GRIS, NARANJA, TINTA, TINTA2, _plt

OUT = Path("outputs/stats")
PANELES = (("centro_m", "Centro del equipo (error, m)", None),
           ("ancho_p10_90_m", "Anchura del equipo, P10–P90 (error, m)", None),
           ("vmax_error_ms", "Velocidad máxima por jugador (error, m/s)", None),
           ("dist_jugador_error", "Distancia por jugador (error)", "pct"))
BARRAS = (("v3_antes", "antes: v3 + media de 0,5 s", GRIS, None),
          ("v3_mejorado", "mejorado: v3 + suavizado RTS + filtro", AZUL, None),
          ("seguros_mejorado", "solo tramos seguros (cubre 24–50 % del tiempo)", AZUL, "////"),
          ("oraculo", "oráculo: equipo o identidad perfectos", NARANJA, None))
ORACULO = {"centro_m": "oraculo_v3_mejorado_equipo_gt", "ancho_p10_90_m": "oraculo_v3_mejorado_equipo_gt",
           "vmax_error_ms": "oraculo_identidad_gt", "dist_jugador_error": "oraculo_identidad_gt"}


def main():
    sim = json.loads((OUT / "fiabilidad.json").read_text())
    real = json.loads((OUT / "fiabilidad_real.json").read_text())
    grupos = {"ELEGIR\n(sim)": sim["ELEGIR"], "COMPROBAR\n(sim)": sim["COMPROBAR"], "prueba1\n(real)": real}
    plt = _plt()
    fig, axs = plt.subplots(2, 2, figsize=(7.6, 5.9))
    x = np.arange(len(grupos))
    w = 0.2
    for ax, (k, titulo, fmt) in zip(axs.ravel(), PANELES):
        top = 0
        barras = [b for b in BARRAS if b[0] != "seguros_mejorado" or k == "dist_jugador_error"]
        for i, (caso, _, col, hatch) in enumerate(barras):
            vals = np.array([(g.get(ORACULO[k] if caso == "oraculo" else caso) or {}).get(k) or np.nan
                             for g in grupos.values()], float)
            xs = x + (i - (len(barras) - 1) / 2) * w
            ax.bar(xs, vals, width=w * 0.92, color="white" if hatch else col, edgecolor=col if hatch else "white",
                   hatch=hatch, linewidth=1)
            for xx, v in zip(xs, vals):
                if np.isfinite(v):
                    ax.text(xx, v, f" {v:.0%}" if fmt else f" {v:.1f}".replace(".", ","), rotation=90, ha="center",
                            va="bottom", fontsize=6.8, color=TINTA)
            top = max(top, np.nanmax(np.r_[vals, 0]))
        ax.set_xticks(x)
        ax.set_xticklabels(list(grupos), fontsize=7.5)
        ax.set_ylim(0, top * 1.3)
        ax.set_title(titulo, fontsize=8.5, color=TINTA, loc="left")
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        ax.set_axisbelow(True)
        if fmt:
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(facecolor="white" if h else c, edgecolor=c, hatch=h, label=e)
                        for _, e, c, h in BARRAS], loc="lower center", ncol=2, fontsize=7.5, frameon=False)
    fig.suptitle("Error de las estadísticas de partido (más bajo es mejor)", x=0.01, ha="left", fontsize=10.5,
                 color=TINTA)
    fig.text(0.01, 0.935, "Simulación: 8 clips de 20 s (ELEGIR elige, COMPROBAR confirma). Real: prueba1, 30 s, "
             "referencia = cajas a mano proyectadas.\nOráculos solo en simulación. Distancia por jugador: «la pista "
             "que más le sigue = el jugador», jugadores con ≥ 20 m.", fontsize=7, color=TINTA2, ha="left", va="top")
    fig.tight_layout(rect=(0, 0.08, 1, 0.9))
    out = OUT / "fiabilidad.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    shutil.copy(out, "docs/stats_fiabilidad.png")
    print(out)


if __name__ == "__main__":
    main()
