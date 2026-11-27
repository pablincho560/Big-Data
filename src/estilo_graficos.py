"""Estilo común de las figuras (matplotlib), con la paleta categórica validada del skill de visualización.

Reglas aplicadas: máximo 2 px en líneas, rejilla tenue, sin marco superior/derecho, texto en tinta (no en el color
de la serie), leyenda siempre que hay 2 o más series, un color por entidad (la misma clase siempre tiene el mismo color).
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Paleta categórica (modo claro), en orden fijo
AZUL, NARANJA, AGUA, AMARILLO, MAGENTA, VERDE, VIOLETA, ROJO = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
CATEGORICA = [AZUL, NARANJA, AGUA, AMARILLO, MAGENTA, VERDE, VIOLETA, ROJO]
COLOR_NO_FRAUDE, COLOR_FRAUDE = AZUL, NARANJA
TINTA, TINTA_SUAVE, REJILLA, EJE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
# Rampa secuencial azul (claro -> oscuro) y par divergente azul <-> rojo con punto medio gris
SECUENCIAL = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
DIVERGENTE = ["#0e3d7e", "#2370cd", "#84b9f3", "#efefef", "#f4a6a6", "#dc3c3d", "#8f1d1e"]


def aplicar_estilo():
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "axes.edgecolor": EJE, "axes.labelcolor": TINTA_SUAVE, "axes.titlecolor": TINTA,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": REJILLA, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "xtick.color": TINTA_SUAVE, "ytick.color": TINTA_SUAVE, "text.color": TINTA,
        "lines.linewidth": 2.0, "legend.frameon": False, "legend.fontsize": 9,
        "font.family": "DejaVu Sans", "font.size": 9.5,
        "axes.prop_cycle": matplotlib.cycler(color=CATEGORICA),
    })


aplicar_estilo()
