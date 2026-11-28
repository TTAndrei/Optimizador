"""Dominio completo de las mallas de las figuras supersonicas (solo malla, sin resolver).

    PYTHONPATH=. python docs/figuras/supersonico_dominio.py -> docs/figuras/supersonico/dominio.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from curvo import malla as M, malla_o as MO  # noqa: E402

AQUI = os.path.join(os.path.dirname(os.path.abspath(__file__)), "supersonico")

casos = []
px, py = M.leer_dat("profiles/cilindro_D1.dat")
casos.append(("Cilindro M3 (O)",) + MO.generar_o(px, py, distancia_lejos=15, dn_pared=5e-3, n_sup=480,
                                                  crecimiento=1.025)[:2])
for t, ruta in (("Rombo M2 (C)", "validacion/v18_euler/diamante.dat"), ("NACA 0012 M1.5 (C)", "profiles/NACA_0012_sharp")):
    px, py = M.leer_dat(ruta)
    casos.append((t,) + M.generar_c(px, py, distancia_lejos=15, n_sup=600, n_estela=200, crecimiento=1.04)[:2])

fig, ax = plt.subplots(1, 3, figsize=(18, 6.5))
for a, (t, X, Y) in zip(ax, casos):
    ny, nx = X.shape
    for j in range(0, ny, 4):
        a.plot(X[j], Y[j], "k", lw=0.25)
    for i in range(0, nx, 6):
        a.plot(X[:, i], Y[:, i], "k", lw=0.25)
    a.plot(X[-1], Y[-1], "r", lw=1.2)
    a.plot(X[0], Y[0], "b", lw=1.5)
    a.set_aspect("equal")
    a.set_title(f"{t}: {nx-1}x{ny-1}, x[{X.min():.1f}, {X.max():.1f}] y[{Y.min():.1f}, {Y.max():.1f}]")
    a.set_xlabel("x / c (D)")
fig.suptitle("Dominio completo (1 de cada 4 lineas eta, 1 de cada 6 xi; rojo = contorno lejano)")
fig.tight_layout()
fig.savefig(os.path.join(AQUI, "dominio.png"), dpi=140)
for t, X, Y in casos:
    print(t, X.shape, "x", X.min(), X.max(), "y", Y.min(), Y.max())
