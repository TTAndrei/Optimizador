"""Mallas de las figuras supersonicas y su suficiencia: tres niveles (r = 2/3, 1, 3/2),
choque en celdas, tamano de celda en el choque y cambio de las cifras al refinar.

    PYTHONPATH=. python docs/figuras/supersonico_mallas.py cilindro|rombo|naca
    -> docs/figuras/supersonico/malla_<caso>.png y mallas.json
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from curvo import compresible as C, malla as M, malla_o as MO  # noqa: E402
from supersonico import grad_rho  # noqa: E402

AQUI = os.path.join(os.path.dirname(os.path.abspath(__file__)), "supersonico")
G = 1.4
NIVELES = {"grueso": 2 / 3, "figura": 1.0, "fino": 1.5}


def p_choque_normal(M1):
    return 1 + 2 * G / (G + 1) * (M1 ** 2 - 1)


def caso(nombre, r):
    """Malla de nivel r (r = 1: la de la figura) y solucion convergida."""
    if nombre == "cilindro":
        px, py = M.leer_dat("profiles/cilindro_D1.dat")
        X, Y, info = MO.generar_o(px, py, distancia_lejos=15, dn_pared=5e-3 / r,
                                  n_sup=int(480 * r), crecimiento=1.025 ** (1 / r))
        s = C.SolverCompresible(X, Y, info, mach=3.0)
        h = []
        for _ in range(int(6000 * r)):
            s.paso()
            h.append(s.coeficientes()[1])
        c = np.array(h[int(0.75 * len(h)):])
        q = dict(Cd=float(c.mean()), Cd_banda=float(np.ptp(c)))
    else:
        ruta = "validacion/v18_euler/diamante.dat" if nombre == "rombo" else "profiles/NACA_0012_sharp"
        px, py = M.leer_dat(ruta)
        X, Y, info = M.generar_c(px, py, distancia_lejos=15, n_sup=int(600 * r), n_estela=int(200 * r),
                                 crecimiento=1.04 ** (1 / r), dn_pared=M.DN_PARED / r)
        s = C.SolverCompresible(X, Y, info, mach=2.0 if nombre == "rombo" else 1.5, alfa=2.0)
        s.correr(int(12000 * r), tol=1e-8)
        cl, cd, cm = s.coeficientes()
        q = dict(Cl=cl, Cd=cd, Cm=cm)
    return s, X, Y, q


def linea_y_choque(nombre, s):
    """Columna i que cruza el choque y salto de presion esperado."""
    xc, yc = s.met.xc.get(), s.met.yc.get()
    p = s.primitivas()[3].get() / s.p_inf
    if nombre == "rombo":                         # radio desde x = 0.25 del extrados
        i = int(np.argmin(np.where(yc[0] > 0, np.abs(xc[0] - 0.25), 9)))
        p2 = p[0, i]
    else:                                         # linea de remanso
        i = int(np.argmin(np.where(xc[0] < 0.3, np.abs(yc[0]), 9)))
        p2 = p_choque_normal(s.mach)
    return i, p[:, i], xc[:, i], yc[:, i], p2


def medir_choque(nombre, s):
    i, pl, x, y, p2 = linea_y_choque(nombre, s)
    a = 1 + 0.1 * (p2 - 1)
    b = 1 + 0.9 * (p2 - 1)
    j_ext = np.flatnonzero(pl > a)[-1]           # celda mas exterior ya comprimida
    j_int = j_ext
    while j_int > 0 and pl[j_int] < b:
        j_int -= 1
    ds = np.hypot(np.diff(x), np.diff(y))
    return dict(celdas_en_choque=int(j_ext - j_int + 1), h_choque=float(ds[j_ext - 1]),
                x_choque=float(x[j_ext]), y_choque=float(y[j_ext]))


def figura_malla(nombre, s, X, Y, lim, zoom):
    J = s.met.J.get()
    h = np.sqrt(np.abs(J))
    g = grad_rho(s, s.campos()["rho"])
    xc, yc = s.met.xc.get(), s.met.yc.get()
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.4), constrained_layout=True)
    for a, (lx, ly), paso in ((ax[0], lim, 2), (ax[1], zoom, 1)):
        a.plot(X[:, ::paso], Y[:, ::paso], "k-", lw=0.15)
        a.plot(X[::paso].T, Y[::paso].T, "k-", lw=0.15)
        a.fill(X[0], Y[0], color="0.25", zorder=3)
        a.set_xlim(lx); a.set_ylim(ly); a.set_aspect("equal")
    pm = ax[0].pcolormesh(xc, yc, np.log10(h), cmap="viridis", shading="gouraud", alpha=0.75,
                          rasterized=True)
    fig.colorbar(pm, ax=ax[0], label="log10 tamaño de celda √área (c)", shrink=0.85)
    for a in ax:
        a.contour(xc, yc, g, levels=[np.percentile(g, 99.0)], colors="r", linewidths=0.8)
    ax[0].set_title("Malla %d × %d (cada 2.ª línea) y tamaño de celda; rojo: choques" % (s.ny, s.nx))
    ax[1].set_title("Detalle (todas las líneas)")
    ruta = os.path.join(AQUI, "malla_%s.png" % nombre)
    fig.savefig(ruta, dpi=160); plt.close(fig)
    return ruta


VISTAS = {"cilindro": (((-1.5, 4.5), (-2, 2)), ((-0.5, 0.2), (-0.35, 0.35))),
          "rombo": (((-0.4, 1.8), (-0.7, 0.7)), ((-0.05, 0.3), (-0.12, 0.12))),
          "naca": (((-0.6, 1.8), (-0.8, 0.8)), ((-0.15, 0.15), (-0.11, 0.11)))}

if __name__ == "__main__":
    nombre = sys.argv[1]
    ruta_j = os.path.join(AQUI, "mallas_%s.json" % nombre)
    out = {}
    for nivel, r in NIVELES.items():
        s, X, Y, q = caso(nombre, r)
        q.update(medir_choque(nombre, s), celdas=int(s.nx * s.ny), malla="%d x %d" % (s.ny, s.nx),
                 h_pared_min=float(np.sqrt(np.abs(s.met.J.get()[0])).min()))
        if nivel == "figura":
            q["figura"] = figura_malla(nombre, s, X, Y, *VISTAS[nombre])
        out[nivel] = q
        print(nombre, nivel, json.dumps(q, default=float), flush=True)
        json.dump(out, open(ruta_j, "w"), indent=1, default=float)
