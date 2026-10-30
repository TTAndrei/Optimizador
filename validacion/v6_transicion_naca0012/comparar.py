r"""Tabla y figuras comparando las cuatro corridas de v6 contra XFOIL.

    PYTHONPATH=. .venv/bin/python validacion/v6_transicion_naca0012/comparar.py

Lee el `resultados.json` de cada subcarpeta (lo escribe `analizar.py`) y el
`pared_final.npz`, y saca:

- la tabla de Cl, Cd, Cd_p, Cd_v, Cm y punto de transicion frente a XFOIL
  Ncrit 5 y 9, en Markdown, lista para el README;
- `figuras/cf_comparado.png`: `Cf(x/c)` del extrados de las cuatro, con las
  asintotas de Blasius y de placa plana turbulenta. Es la comprobacion de que la
  capa laminar **es** laminar antes de transicionar y no solo de que el Cd
  integrado salga mejor;
- `figuras/gamma_comparado.png`: la intermitencia de pared de las que la tienen.

**El `Cd_v` es el numero que este trabajo ataca.** El Cl mejora o no segun lo
bien que salga la burbuja, y el `Cd_p` lo que hay que vigilar es que **no se
estropee**: en SA puro cuadra al 1.1 % con XFOIL N5, y esa es la prueba de que
el campo de presion esta bien.
"""

import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from curvo import transicion as tr, turbulencia as tu
from curvo.metrica import Metrica

AQUI = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(AQUI, "figuras")

# Orden de la tabla y etiqueta con la que se cita cada corrida.
CORRIDAS = [("sa", "SA"),
            ("sabc", "SA-BC Tu 0.371"),
            ("gr_n5", "$\\gamma$-Re$_\\theta$ Tu 0.371"),
            ("gr_n9", "$\\gamma$-Re$_\\theta$ Tu 0.070")]
FILAS = [("Cl_sup", "Cl", "%.5f", "Cl"),
         ("Cd", "Cd", "%.6f", "Cd"),
         ("Cd_p", "Cd presion", "%.6f", "Cdp"),
         ("Cd_v", "Cd viscoso", "%.6f", None),
         ("Cm", "Cm", "%.6f", "Cm")]


def carga():
    fuera = {}
    for tag, _ in CORRIDAS:
        ruta = os.path.join(AQUI, tag, "resultados.json")
        if os.path.isfile(ruta):
            fuera[tag] = json.load(open(ruta))
    return fuera


def tabla(datos):
    """Markdown con los cuatro casos y las dos columnas de XFOIL."""
    xf = next(iter(datos.values()))["xfoil"]
    xf["5"]["Cdv"] = xf["5"]["Cd"] - xf["5"]["Cdp"]
    xf["9"]["Cdv"] = xf["9"]["Cd"] - xf["9"]["Cdp"]

    cab = [e for t, e in CORRIDAS if t in datos]
    print("| | " + " | ".join(cab) + " | XFOIL N5 | XFOIL N9 |")
    print("|---" * (len(cab) + 3) + "|")
    for clave, nombre, fmt, k_xf in FILAS:
        fila = [fmt % datos[t]["nuestro"][clave] for t, _ in CORRIDAS
                if t in datos]
        for n in ("5", "9"):
            v = xf[n].get(k_xf if k_xf else "Cdv")
            fila.append(fmt % v if v is not None else "--")
        print("| %s | %s |" % (nombre, " | ".join(fila)))

    # Error relativo contra el Ncrit equivalente de cada corrida.
    equiv = {"sa": "5", "sabc": "5", "gr_n5": "5", "gr_n9": "9"}
    print("\nError frente al XFOIL del Ncrit equivalente (%):\n")
    print("| | " + " | ".join(cab) + " |")
    print("|---" * (len(cab) + 1) + "|")
    for clave, nombre, _, k_xf in FILAS:
        if k_xf is None:
            k_xf = "Cdv"
        fila = []
        for t, _ in CORRIDAS:
            if t not in datos:
                continue
            ref = xf[equiv[t]][k_xf]
            fila.append("%+.1f" % (100 * (datos[t]["nuestro"][clave] / ref - 1))
                        if ref else "--")
        print("| %s | %s |" % (nombre, " | ".join(fila)))

    xtr = transicion_medida(datos)
    print("\nTransicion (x/c del extrados) y coste:\n")
    print("| | " + " | ".join(cab) + " | XFOIL N5 | XFOIL N9 |")
    print("|---" * (len(cab) + 3) + "|")
    # `gamma` NO sirve para esto y la fila no se imprime: vale 1 en la corriente
    # libre por condicion de contorno, y cerca del morro la capa es mas delgada
    # que la banda de 0.05 c, asi que el maximo en la normal coge flujo no
    # viscoso y el cruce sale en x/c = 0. Quedan las dos que si miden algo:
    # `nu_t/nu` (el efecto sobre SA) y el minimo de `Cf` (lo que mide un ensayo).
    for clave, nombre in (("nut", "x_tr por max(nu_t/nu) = 1"),
                          ("cf", "x_tr por minimo de Cf")):
        fila = ["%.4f" % xtr.get(t, {}).get(clave, float("nan"))
                for t, _ in CORRIDAS if t in datos]
        fila += ["%.4f" % xf["5"]["Tx"], "%.4f" % xf["9"]["Tx"]]
        print("| %s | %s |" % (nombre, " | ".join(fila)))
    fila = ["%.4f" % datos[t]["x_transicion"].get("gamma_pared", float("nan"))
            for t, _ in CORRIDAS if t in datos]
    print("| gamma medio en la pared | %s | -- | -- |" % " | ".join(fila))
    fila = ["%.2f" % (1e3 / datos[t]["nuestro"]["it_s"]) for t, _ in CORRIDAS
            if t in datos]
    print("| ms/paso (con volcado) | %s | -- | -- |" % " | ".join(fila))


def transicion_medida(datos, hasta=0.05):
    """`x/c` de transicion recalculado desde el ultimo campo guardado.

    **No se lee en la primera celda**: con `y+ < 1` ahi `nu_t/nu ~ 0` aunque la
    capa este turbulenta, y `gamma` no puede producirse porque `Re_v = d^2 S/nu`
    tiende a cero. Se toma el **maximo en la normal** dentro de `hasta` cuerdas
    de la pared. La columna `x_tr_*` de `historia.npz` de estas cuatro corridas
    es la version vieja (fila `j=0`) y por eso sale `nan`.

    El minimo de `Cf` va aparte: eso si vive en la pared, y es lo que mide un
    experimento.
    """
    fuera = {}
    for tag, _ in CORRIDAS:
        campos = os.path.join(AQUI, tag, "campos")
        if tag not in datos or not os.path.isdir(campos):
            continue
        m = np.load(os.path.join(AQUI, tag, "malla.npz"))
        met = Metrica(m["X"], m["Y"])
        info = {"perfil": tuple(int(v) for v in m["perfil"])}
        d = tu.distancia_a_pared(met, info)
        marcos = sorted(os.listdir(campos))
        c = np.load(os.path.join(campos, marcos[-1]))
        caso = json.load(open(os.path.join(AQUI, tag, "caso.json")))
        nu = caso["u_inf"] / caso["re"]
        r = {}
        g = c["gamma"] if "gamma" in c else c.get("gamma_eff")
        if g is not None:
            r["gamma"] = tr.punto_de_transicion(met, info, g, 0.5, d, hasta)["sup"]
        r["nut"] = tr.punto_de_transicion(met, info, c["nu_t"] / nu, 1.0, d,
                                          hasta)["sup"]
        pared = os.path.join(AQUI, tag, "pared_final.npz")
        if os.path.isfile(pared):
            w = np.load(pared)
            ar = w["y"] > 0
            xc, cf = w["x_c"][ar], w["cf"][ar]
            orden = np.argsort(xc)
            xc, cf = xc[orden], cf[orden]
            dentro = (xc > 0.02) & (xc < 0.95)
            r["cf"] = float(xc[dentro][np.argmin(cf[dentro])])
        fuera[tag] = r
    return fuera


def figuras(datos, caso):
    re, u_inf = caso["re"], caso["u_inf"]
    fig_cf, ax_cf = plt.subplots(figsize=(7.5, 5.0))
    fig_g, ax_g = plt.subplots(figsize=(7.5, 5.0))
    hay_gamma = False

    for tag, etq in CORRIDAS:
        ruta = os.path.join(AQUI, tag, "pared_final.npz")
        if not os.path.isfile(ruta):
            continue
        d = np.load(ruta)
        xc, cf, y = d["x_c"], d["cf"], d["y"]
        ar = y > 0
        ax_cf.plot(xc[ar], cf[ar], lw=1.3, label=etq)

    # Placa plana: las dos asintotas entre las que tiene que caer la curva.
    x = np.linspace(0.01, 1.0, 200)
    ax_cf.plot(x, 0.664 / np.sqrt(re * x), "k--", lw=1.0,
               label="Blasius $0.664/\\sqrt{Re_x}$")
    ax_cf.plot(x, 0.0576 / (re * x) ** 0.2, "k:", lw=1.0,
               label="turbulenta $0.0576/Re_x^{0.2}$")
    xf = next(iter(datos.values()))["xfoil"]
    for n, color in (("5", "gray"), ("9", "k")):
        ax_cf.axvline(xf[n]["Tx"], ls="-.", lw=.9, color=color, alpha=.7,
                      label="XFOIL N%s: x/c=%.3f" % (n, xf[n]["Tx"]))
    ax_cf.set_yscale("log"); ax_cf.set_xlabel("x/c"); ax_cf.set_ylabel("$C_f$")
    ax_cf.set_title("Friccion en el extrados, NACA 0012, alfa=%g, Re=%.0e"
                    % (caso["alfa"], re))
    ax_cf.grid(alpha=.3); ax_cf.legend(fontsize=7)
    fig_cf.tight_layout()
    fig_cf.savefig(os.path.join(FIG, "cf_comparado.png"), dpi=150)
    plt.close(fig_cf)

    for tag, etq in CORRIDAS:
        campos = os.path.join(AQUI, tag, "campos")
        if not os.path.isdir(campos):
            continue
        marcos = sorted(os.listdir(campos))
        d = np.load(os.path.join(campos, marcos[-1]))
        if "gamma" not in d and "gamma_eff" not in d:
            continue
        hay_gamma = True
        g = d["gamma"] if "gamma" in d else d["gamma_eff"]
        p = np.load(os.path.join(AQUI, tag, "pared_final.npz"))
        m = np.load(os.path.join(AQUI, tag, "malla.npz"))
        i0, i1 = int(m["perfil"][0]), int(m["perfil"][1])
        w = g[0, i0:i1 - 1]
        ar = p["y"] > 0
        ax_g.plot(p["x_c"][ar], w[ar], lw=1.3, label=etq)
    if hay_gamma:
        for n, color in (("5", "gray"), ("9", "k")):
            ax_g.axvline(xf[n]["Tx"], ls="-.", lw=.9, color=color,
                         label="XFOIL N%s: x/c=%.3f" % (n, xf[n]["Tx"]))
        ax_g.set_xlabel("x/c"); ax_g.set_ylabel("$\\gamma$")
        ax_g.set_ylim(-0.05, 1.05); ax_g.grid(alpha=.3); ax_g.legend(fontsize=8)
        ax_g.set_title("Intermitencia en la primera celda del extrados")
        fig_g.tight_layout()
        fig_g.savefig(os.path.join(FIG, "gamma_comparado.png"), dpi=150)
    plt.close(fig_g)


def main():
    os.makedirs(FIG, exist_ok=True)
    datos = carga()
    if not datos:
        raise SystemExit("no hay ningun resultados.json; corre analizar.py antes")
    tag = next(iter(datos))
    caso = json.load(open(os.path.join(AQUI, tag, "caso.json")))
    tabla(datos)
    figuras(datos, caso)
    print("\nfiguras en %s" % FIG)


if __name__ == "__main__":
    main()
