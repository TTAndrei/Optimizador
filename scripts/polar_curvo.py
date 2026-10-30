r"""Polar del solver curvilineo contra la de XFOIL que ya esta en el repo.

    PYTHONPATH=. .venv/bin/python scripts/polar_curvo.py --modelo none
    PYTHONPATH=. .venv/bin/python scripts/polar_curvo.py --modelo gamma_retheta --tu 0.070
    PYTHONPATH=. .venv/bin/python scripts/polar_curvo.py --comparar sa gamma_retheta_tu0.070

Los angulos son los de
`Sim_Cartesiano/results/1eraGranOptimizacion/verificacion_numerica/validacion_xfoil.json`
(airfoiltools, **Ncrit = 9**), para poder poner las dos curvas en los mismos
ejes sin interpolar. Por eso el barrido de transicion se pide con
`--tu 0.070`, que es el `Ncrit = 9` por la relacion de Mack
`Ncrit = -8.43 - 2.4 ln(Tu)`.

**Aqui si se usa `ParadaFuerzas`**, al reves que en `validacion/v6.../correr.py`:
una polar son seis corridas y lo que se compara es la forma de la curva, no el
tercer decimal de un punto. `t_final` queda de tope. El angulo que no converja
lo dice el `convergida: false` de su fila, y se cita asi.

**El angulo inclina la corriente, no la geometria**: una sola malla sirve para
la polar entera y no hay que regenerar nada entre angulos.
"""

import argparse
import json
import os
import time

import numpy as np

from curvo import convergencia as cvg, fuerzas as fz, malla as M
from curvo import transicion as tr
from curvo.solver import Solver

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SALIDA = os.path.join(RAIZ, "validacion", "v6_transicion_naca0012", "polares")
XFOIL = os.path.join(RAIZ, "Sim_Cartesiano", "results", "1eraGranOptimizacion",
                     "verificacion_numerica", "validacion_xfoil.json")

ANGULOS = (0.0, 2.0, 4.0, 6.0, 8.0, 10.0)
CASO = dict(perfil="NACA_0012_sharp", re=1.0e5, u_inf=1.0, dt=2.5e-3,
            t_final=20.0, cada=20, tol_fuerzas=5e-4)
BC = dict(oeste=None, este=None)


def etiqueta(modelo, tu):
    return modelo if modelo == "none" else "%s_tu%.3f" % (modelo, tu)


def correr(modelo, tu, angulos=ANGULOS, **cambios):
    import cupy as cp

    c = dict(CASO, **cambios)
    destino = os.path.join(SALIDA, etiqueta(modelo, tu))
    os.makedirs(destino, exist_ok=True)
    nu = c["u_inf"] / c["re"]
    px, py = M.leer_dat(os.path.join(RAIZ, "profiles", c["perfil"]))
    X, Y, info = M.generar_c(px, py)
    pasos = int(round(c["t_final"] / c["dt"]))

    filas = []
    for alfa in angulos:
        s = Solver(X, Y, info, nu=nu, u_inf=c["u_inf"], alfa=alfa, dt=c["dt"],
                   xp=cp, dtype=np.float32, turbulento=True,
                   transicion=modelo, tu_inf=tu)
        parada = cvg.ParadaFuerzas(tol=c["tol_fuerzas"])
        t0, k_final = time.time(), pasos
        for k in range(pasos + 1):
            if k % c["cada"] == 0:
                e = fz.estimadores_de_cl(s.met, s.u, s.v, s.p, info, nu,
                                         c["u_inf"], alfa, bc=BC, corte=s.corte)
                if parada.anotar(k * c["dt"], e["superficie"],
                                 e["fuerzas"]["Cd"])["ok"]:
                    k_final = k
                    break
            if k < pasos:
                s.paso()

        e = fz.estimadores_de_cl(s.met, s.u, s.v, s.p, info, nu, c["u_inf"],
                                 alfa, bc=BC, corte=s.corte)
        f, r = e["fuerzas"], parada.resumen()
        # `nu_t/nu` y no `gamma`: gamma vale 1 en la corriente libre por
        # condicion de contorno, y cerca del morro la capa es mas fina que
        # cualquier banda fija, asi que el maximo en la normal coge flujo no
        # viscoso. Y **no** se lee en la primera celda: con y+ < 1 ahi
        # `nu_t/nu ~ 0` aunque la capa este turbulenta.
        x_tr = tr.punto_de_transicion(s.met, info, s.nu_t / nu, 1.0, s.d_pared)
        filas.append({"alfa": alfa, "Cl": e["superficie"], "Cd": f["Cd"],
                      "Cd_p": f["Cd_presion"], "Cd_v": f["Cd_viscoso"],
                      "Cm": f["Cm"], "LD": e["superficie"] / f["Cd"],
                      "nut_nu": float(s.nu_t.max()) / nu,
                      "x_tr_sup": x_tr["sup"], "x_tr_inf": x_tr["inf"],
                      "t_corrido": k_final * c["dt"],
                      "convergida": bool(r["convergida"]),
                      "segundos": time.time() - t0})
        print("alfa %4.1f  Cl %.4f  Cd %.5f  L/D %5.1f  x_tr %.3f  "
              "t*=%.1f%s  %.0fs"
              % (alfa, filas[-1]["Cl"], filas[-1]["Cd"], filas[-1]["LD"],
                 filas[-1]["x_tr_sup"], filas[-1]["t_corrido"],
                 "" if filas[-1]["convergida"] else " (NO convergida)",
                 filas[-1]["segundos"]), flush=True)

    json.dump({"caso": dict(c, transicion=modelo, tu_inf=tu, celdas=int(
        s.met.J.size)), "puntos": filas},
        open(os.path.join(destino, "polar.json"), "w"), indent=1)
    return filas


def pendiente(alfas, cl, hasta=5.0):
    """`dCl/dalfa` por minimos cuadrados en el tramo lineal."""
    m = [i for i, a in enumerate(alfas) if a <= hasta]
    return float(np.polyfit([alfas[i] for i in m], [cl[i] for i in m], 1)[0])


def comparar(*etiquetas):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xf = json.load(open(XFOIL))
    ax_xf = [p["alpha"] for p in xf["puntos"]]
    cl_xf = [p["cl_xfoil"] for p in xf["puntos"]]
    cd_xf = [p["cd_xfoil"] for p in xf["puntos"]]

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    ax[0].plot(ax_xf, cl_xf, "k--o", ms=4, lw=1.0, label="XFOIL N9")
    ax[1].plot(ax_xf, cd_xf, "k--o", ms=4, lw=1.0, label="XFOIL N9")
    ax[2].plot(ax_xf, np.array(cl_xf) / np.array(cd_xf), "k--o", ms=4, lw=1.0,
               label="XFOIL N9")
    print("| caso | dCl/dalfa | Cl(4) | Cd(4) | L/D max | x_tr(4) |")
    print("|---|---|---|---|---|---|")
    for e in etiquetas:
        d = json.load(open(os.path.join(SALIDA, e, "polar.json")))
        a = [p["alfa"] for p in d["puntos"]]
        cl = [p["Cl"] for p in d["puntos"]]
        cd = [p["Cd"] for p in d["puntos"]]
        ld = [p["LD"] for p in d["puntos"]]
        ax[0].plot(a, cl, "-o", ms=4, lw=1.2, label=e)
        ax[1].plot(a, cd, "-o", ms=4, lw=1.2, label=e)
        ax[2].plot(a, ld, "-o", ms=4, lw=1.2, label=e)
        i4 = a.index(4.0)
        print("| %s | %.5f | %.4f | %.5f | %.1f | %.3f |"
              % (e, pendiente(a, cl), cl[i4], cd[i4], max(ld),
                 d["puntos"][i4]["x_tr_sup"]))
    print("| XFOIL N9 | %.5f | %.4f | %.5f | %.1f | %s |"
          % (xf["cl_pendiente_xfoil"], cl_xf[ax_xf.index(4.0)],
             cd_xf[ax_xf.index(4.0)],
             max(np.array(cl_xf) / np.array(cd_xf)), "0.37 aprox"))

    for a, n in zip(ax, ("$C_l$", "$C_d$", "$L/D$")):
        a.set_xlabel("alfa [grados]"); a.set_ylabel(n)
        a.grid(alpha=.3); a.legend(fontsize=8)
    ax[1].set_yscale("log")
    fig.suptitle("NACA 0012, Re = 1e5  |  polar del curvo frente a XFOIL Ncrit=9")
    fig.tight_layout()
    ruta = os.path.join(SALIDA, "polar.png")
    fig.savefig(ruta, dpi=150)
    plt.close(fig)
    print("\n%s" % ruta)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--modelo", choices=tr.MODELOS)
    p.add_argument("--tu", type=float, default=0.070)
    p.add_argument("--comparar", nargs="+", metavar="ETIQUETA")
    p.add_argument("--angulos", type=float, nargs="+", default=list(ANGULOS))
    a = p.parse_args()
    if a.comparar:
        comparar(*a.comparar)
    else:
        correr(a.modelo, a.tu, tuple(a.angulos))
