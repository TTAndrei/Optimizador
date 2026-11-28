"""Figuras de flujos supersonicos con el solver compresible: Mach y schlieren numerico.

    PYTHONPATH=. python docs/figuras/supersonico.py      -> docs/figuras/supersonico/*.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from curvo import compresible as C, malla as M, malla_o as MO  # noqa: E402

AQUI = os.path.join(os.path.dirname(os.path.abspath(__file__)), "supersonico")


def grad_rho(s, rho):
    """|grad rho| por regla de la cadena en indices (centros de celda)."""
    x, y = s.met.xc.get(), s.met.yc.get()
    xe, xx = np.gradient(x)
    ye, yx = np.gradient(y)
    re, rx = np.gradient(rho)
    J = xx * ye - xe * yx
    return np.hypot((rx * ye - re * yx) / J, (re * xx - rx * xe) / J)


def figura(s, X, Y, nombre, titulo, lim, k=12):
    c = s.campos()
    g = grad_rho(s, c["rho"])
    sch = np.exp(-k * g / np.percentile(g, 99.5))
    xc, yc = s.met.xc.get(), s.met.yc.get()
    vmax = np.percentile(c["mach"], 99.9)
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.2), constrained_layout=True)
    pm = ax[0].pcolormesh(xc, yc, c["mach"], cmap="turbo", shading="gouraud", vmax=vmax,
                          rasterized=True)
    fig.colorbar(pm, ax=ax[0], label="Mach", shrink=0.85)
    ax[1].pcolormesh(xc, yc, sch, cmap="gray", shading="gouraud", vmin=0, vmax=1, rasterized=True)
    for a, t in zip(ax, ("Mach", "Schlieren numérico |∇ρ|")):
        a.fill(X[0], Y[0], color="0.25", zorder=3)
        a.set_xlim(lim[0]); a.set_ylim(lim[1]); a.set_aspect("equal"); a.set_title(t)
    fig.suptitle(titulo)
    ruta = os.path.join(AQUI, nombre + ".png")
    fig.savefig(ruta, dpi=150); plt.close(fig)
    print(ruta, flush=True)


def cilindro(M1=3.0):
    px, py = M.leer_dat("profiles/cilindro_D1.dat")
    X, Y, info = MO.generar_o(px, py, distancia_lejos=15, dn_pared=5e-3, n_sup=480, crecimiento=1.025)
    s = C.SolverCompresible(X, Y, info, mach=M1)
    for _ in range(4000):
        s.paso()
    figura(s, X, Y, "cilindro_m3", "Cilindro, M %g (Euler): choque de proa, expansión y estela" % M1,
           ((-1.5, 4.5), (-2.0, 2.0)))


def rombo(M1=2.0, alfa=2.0):
    px, py = M.leer_dat("validacion/v18_euler/diamante.dat")
    X, Y, info = M.generar_c(px, py, distancia_lejos=15, n_sup=600, n_estela=200, crecimiento=1.04)
    s = C.SolverCompresible(X, Y, info, mach=M1, alfa=alfa)
    s.correr(8000, tol=1e-8)
    figura(s, X, Y, "rombo_m2", k=40, titulo= "Perfil rómbico t/c 0.1, M %g, α %g° (Euler): choques y abanicos de expansión"
           % (M1, alfa), lim=((-0.4, 1.8), (-0.7, 0.7)))


def naca(M1=1.5, alfa=2.0):
    px, py = M.leer_dat("profiles/NACA_0012_sharp")
    X, Y, info = M.generar_c(px, py, distancia_lejos=15, n_sup=600, n_estela=200, crecimiento=1.04)
    s = C.SolverCompresible(X, Y, info, mach=M1, alfa=alfa)
    s.correr(8000, tol=1e-8)
    figura(s, X, Y, "naca0012_m15", "NACA 0012, M %g, α %g° (Euler): choque desprendido y choques de cola"
           % (M1, alfa), ((-0.6, 1.8), (-0.8, 0.8)))


if __name__ == "__main__":
    os.makedirs(AQUI, exist_ok=True)
    for f in (cilindro, rombo, naca):
        f()
