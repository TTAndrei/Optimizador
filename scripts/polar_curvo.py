r"""Polar del solver curvilineo contra la de XFOIL que ya esta en el repo.

    PYTHONPATH=. .venv/bin/python scripts/polar_curvo.py --modelo none
    PYTHONPATH=. .venv/bin/python scripts/polar_curvo.py --modelo gamma_retheta --tu 0.070
    PYTHONPATH=. .venv/bin/python scripts/polar_curvo.py --comparar sa gamma_retheta_tu0.070
    # un proceso por angulo (cada uno escribe punto_aXX.json; polar.json junta los que haya):
    PYTHONPATH=. .venv/bin/python scripts/polar_curvo.py --modelo none --angulos 4 --t_final 40
    # otro Re, malla con y+ < 1 y precision de `malla_para_re`, carpeta propia:
    PYTHONPATH=. .venv/bin/python scripts/polar_curvo.py --modelo none --re 6e6 --malla_re \
        --destino validacion/v25_naca0012_re6e6/polar --angulos 10

Los angulos son los de `validacion/datos/xfoil_naca0012_re1e5_n9.json`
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
XFOIL = os.path.join(RAIZ, "validacion", "datos", "xfoil_naca0012_re1e5_n9.json")

ANGULOS = (0.0, 2.0, 4.0, 6.0, 8.0, 10.0)
CASO = dict(perfil="NACA_0012_sharp", re=1.0e5, u_inf=1.0, dt=2.5e-3,
            t_final=20.0, cada=20, tol_fuerzas=5e-4)
BC = dict(oeste=None, este=None)


def etiqueta(modelo, tu):
    return modelo if modelo == "none" else "%s_tu%.3f" % (modelo, tu)


def y_mas_max(s):
    """y+ maximo de la primera celda, sqrt(|u1| d1 / nu) (como validacion/v22_drs/drs.py)."""
    h = lambda a: a.get() if hasattr(a, "get") else np.asarray(a)  # noqa: E731
    c = fz._celdas_perfil(s.info)
    g = fz.geometria_pared(s.met, s.info)
    d1 = np.abs((h(s.met.xc[0])[c] - g["x"]) * g["nx"] + (h(s.met.yc[0])[c] - g["y"]) * g["ny"])
    return float(np.sqrt(np.hypot(h(s.u[0])[c], h(s.v[0])[c]) * d1 / s.nu).max())


def juntar(destino):
    """polar.json con todos los punto_a*.json de la carpeta, ordenados por alfa."""
    pts = sorted((json.load(open(os.path.join(destino, f))) for f in os.listdir(destino)
                  if f.startswith("punto_a")), key=lambda d: d["punto"]["alfa"])
    json.dump({"caso": pts[-1]["caso"], "puntos": [d["punto"] for d in pts]},
              open(os.path.join(destino, "polar.json"), "w"), indent=1)


def correr(modelo, tu, angulos=ANGULOS, destino=None, malla_re=False, nivel=1.0, lejos=None,
           dt_local=None, **cambios):
    import cupy as cp

    c = dict(CASO, **cambios)
    destino = destino or os.path.join(SALIDA, etiqueta(modelo, tu))
    os.makedirs(destino, exist_ok=True)
    nu = c["u_inf"] / c["re"]
    px, py = M.leer_dat(os.path.join(RAIZ, "profiles", c["perfil"]))
    # nivel: la misma regla que validacion/v22_drs/drs.py (superficie, estela y crecimiento)
    kw = dict(n_sup=int(M.N_SUPERFICIE * nivel), n_estela=int(M.N_ESTELA * nivel),
              crecimiento=M.CRECIMIENTO ** (1 / nivel))
    if lejos:
        kw["distancia_lejos"] = lejos
    X, Y, info = M.generar_c(px, py, **kw, **(M.malla_para_re(c["re"]) if malla_re else {}))
    tipo = M.precision_para_re(c["re"]) if malla_re else np.float32
    pasos = int(round(c["t_final"] / c["dt"]))

    filas = []
    for alfa in angulos:
        s = Solver(X, Y, info, nu=nu, u_inf=c["u_inf"], alfa=alfa, dt=c["dt"],
                   xp=cp, dtype=tipo, turbulento=True,
                   transicion=modelo, tu_inf=tu, dt_local=dt_local)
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
                      "convergida": bool(r["convergida"]), "divergida": bool(r.get("divergida")),
                      "y_mas_max": y_mas_max(s),
                      "segundos": time.time() - t0})
        print("alfa %4.1f  Cl %.4f  Cd %.5f  L/D %5.1f  x_tr %.3f  "
              "t*=%.1f%s  %.0fs"
              % (alfa, filas[-1]["Cl"], filas[-1]["Cd"], filas[-1]["LD"],
                 filas[-1]["x_tr_sup"], filas[-1]["t_corrido"],
                 "" if filas[-1]["convergida"] else " (NO convergida)",
                 filas[-1]["segundos"]), flush=True)
        caso = dict(c, transicion=modelo, tu_inf=tu, malla_re=malla_re, nivel=nivel, lejos=lejos,
                    dt_local=dt_local,
                    dtype=str(s.dtype),
                    celdas=int(s.met.J.size))
        json.dump({"caso": caso, "punto": filas[-1]},
                  open(os.path.join(destino, "punto_a%05.1f.json" % alfa), "w"), indent=1)
        g = fz.geometria_pared(s.met, info)
        np.savez(os.path.join(destino, "cp_a%05.1f.npz" % alfa), x=g["x"], y=g["y"],
                 cp=fz.coeficiente_de_presion(s.met, s.p, info, c["u_inf"]))
    juntar(destino)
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
        ruta = os.path.join(SALIDA, e)        # e puede ser una ruta absoluta
        if any(f.startswith("punto_a") for f in os.listdir(ruta)):
            juntar(ruta)
        d = json.load(open(os.path.join(ruta, "polar.json")))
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
    p.add_argument("--re", type=float, default=CASO["re"])
    p.add_argument("--perfil", default=CASO["perfil"])
    p.add_argument("--t_final", type=float, default=CASO["t_final"])
    p.add_argument("--malla_re", action="store_true", help="malla y dtype de malla_para_re(re)")
    p.add_argument("--destino", help="carpeta de salida (defecto: v6/polares/<etiqueta>)")
    p.add_argument("--nivel", type=float, default=1.0, help="refino de malla (regla de drs.py)")
    p.add_argument("--lejos", type=float, help="distancia al lejano en cuerdas (defecto de generar_c)")
    p.add_argument("--dt_local", type=float, help="factor maximo del dt por celda (Solver dt_local)")
    a = p.parse_args()
    if a.comparar:
        comparar(*a.comparar)
    else:
        correr(a.modelo, a.tu, tuple(a.angulos), destino=a.destino, malla_re=a.malla_re,
               nivel=a.nivel, lejos=a.lejos, dt_local=a.dt_local,
               re=a.re, perfil=a.perfil, t_final=a.t_final)
