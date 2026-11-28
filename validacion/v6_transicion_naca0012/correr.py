r"""Validacion 6: transicion sobre NACA 0012, alfa = 5, Re = 1e5.

**El caso es el mismo que v3/v4/v5 y la malla tambien** -- NACA_0012_sharp,
alfa = 5, Re = 1e5, paso de pared 8.0e-5, 37 534 celdas, dt = 2.5e-3, float32,
t\* = 20 -- para que la unica variable entre corridas sea el modelo de
transicion. Cuatro corridas:

    correr.py .../sa     transicion=none
    correr.py .../sabc   transicion=sa_bc         tu_inf=0.371
    correr.py .../gr_n5  transicion=gamma_retheta tu_inf=0.371
    correr.py .../gr_n9  transicion=gamma_retheta tu_inf=0.070

`tu_inf` sale del `Ncrit` de XFOIL por la relacion de Mack
`Ncrit = -8.43 - 2.4 ln(Tu)`: **Ncrit 5 -> Tu = 0.371 %** y
**Ncrit 9 -> Tu = 0.070 %**. Los dos `Ncrit` estan en el `resultados.json` de v1
con su punto de transicion (`Tx` 0.2678 y 0.3656), que es contra lo que se
compara.

**`t_final = 20` fijo, `tol_fuerzas = 0`**: el numero que se publica va al tercer
decimal y la parada por fuerzas avisa ella misma de no usarse cuando se comparan
corridas entre si (`curvo.convergencia`).

Este script solo simula y vuelca. Las figuras y el video los hace `analizar.py`
a partir de lo volcado: dibujar dentro del lazo cuesta ~20 s por figura y ademas
bloquea la GPU.
"""

import json
import os
import sys
import time

import numpy as np
import cupy as cp

from curvo import convergencia as cvg, malla as M, fuerzas as fz
from curvo import transicion as tr
from curvo.solver import Solver

AQUI = os.path.dirname(os.path.abspath(__file__))

# La malla ya no pasa `dn_pared`, `n_capas_pared` ni `crecimiento_pared`: desde la
# validacion 1 son los defectos de `curvo.malla`.
# `tol_fuerzas` > 0 para en cuanto Cl y Cd dejan de moverse por encima de esa
# tolerancia (ver `curvo.convergencia`); `t_final` pasa a ser el tope. En 0 se
# corre el presupuesto entero, que es lo que hay que hacer en estudios de malla:
# si cada malla para en un tiempo distinto, el orden observado mide eso y no la
# discretizacion.
CASO = dict(perfil="NACA_0012_sharp", alfa=5.0, re=1.0e5, u_inf=1.0,
            distancia_lejos=None, x_salida=None,
            dt=2.5e-3, t_final=20.0, cada_historia=20, cada_campo=40,
            tol_fuerzas=0.0, transicion="gamma_retheta", tu_inf=0.371,
            malla=None, dtype="float32")  # dtype: "float64" si float32 no basta; kwargs extra para generar_c (dn_pared, base_recta...): ver docs/PROTOCOLO_SIMULACION.md
BC = dict(oeste=None, este=None)


def figura_malla(X, Y, info, cal, caso):
    """Figura de la malla con sus parametros escritos dentro.

    Se hace en cada corrida sin pedirlo: una simulacion sin la imagen de su malla
    no se puede releer meses despues.
    """
    p = {"perfil": caso["perfil"],
         "caso": "alfa=%g  Re=%.0e  dt=%g  t*=%g  transicion=%s (Tu=%g %%)"
                 % (caso["alfa"], caso["re"], caso["dt"], caso["t_final"],
                    caso["transicion"], caso["tu_inf"]),
         "dn_pared": "%.2e c  (%d capas sin crecimiento, razon %.2f)"
                     % (info["dn_pared"], info["n_capas_pared"], info["crecimiento_pared"]),
         "crecimiento": "%.3f normal  |  dn_max %s  |  aspecto_max %g"
                        % (info["crecimiento"], info["dn_max"], info["aspecto_max"]),
         "superficie": "%d puntos de perfil + %d por lado de estela  |  x_salida %.2f c"
                       % (M.N_SUPERFICIE, M.N_ESTELA, info["x_out"]),
         "calidad": "ort_pared %.1f deg  |  oblic_p99 %.4f  |  aspecto_real %.0f  |  "
                    "crec_max %.3f  |  J<=0: %d"
                    % (cal["ortogonalidad_pared_min"], cal["oblicuidad_p99"],
                       cal["aspecto_max"], cal["crecimiento_max"], int(cal["j_negativos"]))}
    if cal["avisos"]:
        p["avisos"] = "; ".join(cal["avisos"])
    return M.dibujar(X, Y, os.path.join(AQUI, "figuras", "malla.png"), rangos=info,
                     titulo="Malla del caso", parametros=p)


def main(carpeta=None, **cambios):
    """Corre el caso. `cambios` sobreescribe `CASO`; `carpeta` elige el destino."""
    global AQUI
    if carpeta is not None:
        AQUI = os.path.abspath(carpeta)
    for sub in ("campos", "figuras", "video"):
        os.makedirs(os.path.join(AQUI, sub), exist_ok=True)
    c = dict(CASO, **cambios)
    nu = c["u_inf"] / c["re"]
    px, py = M.leer_dat(os.path.join("profiles", c["perfil"]))
    kw = {}
    if c["distancia_lejos"] is not None:
        kw["distancia_lejos"] = c["distancia_lejos"]
    if c["x_salida"] is not None:
        kw["x_out"] = c["x_salida"]
    kw.update(c["malla"] or {})
    X, Y, info = M.generar_c(px, py, **kw)
    # `perfil=`, no posicional: posicional cae en `limites` y entonces las metricas
    # de pared se miden sobre el corte de estela y ASPECTO_MAX pisa el umbral de aviso.
    cal = M.calidad(X, Y, perfil=info)
    np.savez_compressed(os.path.join(AQUI, "malla.npz"), X=X, Y=Y,
                        perfil=np.array(info["perfil"]))
    json.dump({k: (v if isinstance(v, (list, str)) else float(v))
               for k, v in cal.items()},
              open(os.path.join(AQUI, "calidad.json"), "w"), indent=1)
    print("malla %s  %d celdas  dominio %.2f x %.2f  ortogonalidad pared %.1f  "
          "oblicuidad p99 %.4f"
          % (X.shape, cal["n_celdas"], X.max() - X.min(), Y.max() - Y.min(),
             cal["ortogonalidad_pared_min"], cal["oblicuidad_p99"]), flush=True)
    figura_malla(X, Y, info, cal, c)

    s = Solver(X, Y, info, nu=nu, u_inf=c["u_inf"], alfa=c["alfa"], dt=c["dt"],
               xp=cp, dtype=np.dtype(c["dtype"]), turbulento=True, cronometro=True,
               transicion=c["transicion"], tu_inf=c["tu_inf"])
    print("transicion %s, Tu = %g %%%s"
          % (c["transicion"], c["tu_inf"],
             "" if s.rethetat is None
             else "  ->  Re_theta_t inf = %.1f" % s.rethetat_inf), flush=True)

    def diagnostico():
        """`(gamma medio en la pared, x/c de transicion por gamma y por nu_t)`.

        Con `gamma` ausente (SA puro o SA-BC) se usa `gamma_eff`, que SA-BC si
        tiene; sin ninguno de los dos salen `nan` y el `x_tr` por `nu_t/nu > 1`
        sigue midiendo, que es lo unico comparable entre los tres modelos.
        """
        g = s.gamma if s.gamma is not None else s.gamma_eff
        i0, i1 = info["perfil"]
        medio = float(g[0, int(i0):int(i1) - 1].mean()) if g is not None else np.nan
        tg = (tr.punto_de_transicion(s.met, info, g, 0.5, s.d_pared)
              if g is not None else {"sup": np.nan, "inf": np.nan})
        tn = tr.punto_de_transicion(s.met, info, s.nu_t / nu, 1.0, s.d_pared)
        return medio, tg["sup"], tg["inf"], tn["sup"], tn["inf"]
    pasos = int(round(c["t_final"] / c["dt"]))
    hist, t0, marco = [], time.time(), 0
    t_prev, k_prev, ciclos = t0, 0, 0
    parada = (cvg.ParadaFuerzas(tol=c["tol_fuerzas"])
              if c["tol_fuerzas"] > 0 else None)
    k_final = pasos

    for k in range(pasos + 1):
        if k % c["cada_historia"] == 0:
            # Ritmo del bloque anterior. `estimadores_de_cl` baja datos a la CPU,
            # asi que la GPU ya esta sincronizada cuando se lee el reloj.
            ahora = time.time()
            it_s = (k - k_prev) / max(ahora - t_prev, 1e-9)
            t_prev, k_prev = ahora, k
            e = fz.estimadores_de_cl(s.met, s.u, s.v, s.p, info, nu,
                                     c["u_inf"], c["alfa"], bc=BC, corte=s.corte)
            f = e["fuerzas"]
            hist.append([k * c["dt"], e["superficie"], e["delta_cp"],
                         e["circulacion"], f["Cd"], f["Cd_presion"],
                         f["Cd_viscoso"], f["Cm"],
                         fz.delta_cp_te(s.met, s.p, info, c["u_inf"]),
                         e["gamma_dispersion"], float(s.nu_t.max()) / nu,
                         s.divergencia(), it_s, ahora - t0, ciclos]
                        + list(diagnostico())
                        + [e["gamma"][r] for r in sorted(e["gamma"])])
            # un NaN no para el solver: sigue a ~0.9 pasos/s con el Poisson al tope de ciclos
            if not abs(e["superficie"]) < 50.0:
                raise FloatingPointError("divergido en t=%.3f: Cl=%r" % (k * c["dt"], e["superficie"]))
            if parada is not None and parada.anotar(k * c["dt"],
                                                    e["superficie"],
                                                    f["Cd"])["ok"]:
                r = parada.resumen()
                print("  fuerzas asentadas en t=%.2f: Cl %.4f (cola %.1e, "
                      "banda %.1e)  Cd %.5f (cola %.1e, banda %.1e)"
                      % (r["t"], r["Cl"], r["cola"]["Cl"], r["banda"]["Cl"],
                         r["Cd"], r["cola"]["Cd"], r["banda"]["Cd"]), flush=True)
                # El marco del instante en que se para, que si no se pierde: el
                # `break` salta el bloque de campos.
                np.savez_compressed(
                    os.path.join(AQUI, "campos", "campo_%04d.npz" % marco),
                    t=k * c["dt"], **s.campos())
                marco += 1
                k_final = k
                break
        if k % c["cada_campo"] == 0:
            np.savez_compressed(
                os.path.join(AQUI, "campos", "campo_%04d.npz" % marco),
                t=k * c["dt"], **s.campos())
            marco += 1
            if marco % 20 == 0:
                print("  t=%5.2f  Cl %.4f  Cd %.5f  nut/nu %5.1f  "
                      "gamma %.3f  x_tr %.3f  %.0fs"
                      % (k * c["dt"], hist[-1][1], hist[-1][4], hist[-1][10],
                         hist[-1][15], hist[-1][16], time.time() - t0),
                      flush=True)
        if k < pasos:
            ciclos = s.paso()["ciclos"]

    cols = ("t Cl_sup Cl_dcp Cl_circ Cd Cd_p Cd_v Cm dCp_TE disp_gamma "
            "nut_nu div it_s segundos ciclos_poisson "
            "gamma_pared x_tr_g_sup x_tr_g_inf x_tr_nut_sup x_tr_nut_inf"
            ).split() + ["circ_%.2f" % r for r in
                         sorted(fz.estimadores_de_cl.__defaults__[-1])]
    np.savez_compressed(os.path.join(AQUI, "historia.npz"),
                        datos=np.array(hist), columnas=np.array(cols))
    c["dominio"] = [float(X.max() - X.min()), float(Y.max() - Y.min())]
    c["celdas"] = int(cal["n_celdas"])
    c["t_corrido"] = k_final * c["dt"]
    if parada is not None:
        json.dump(parada.resumen(),
                  open(os.path.join(AQUI, "convergencia.json"), "w"), indent=1)
    json.dump(c, open(os.path.join(AQUI, "caso.json"), "w"), indent=1)
    json.dump(s.reparto(), open(os.path.join(AQUI, "reparto.json"), "w"), indent=1)
    for n, d in s.reparto().items():
        print("  %-12s %5.1f %%  %6.2f ms/paso" % (n, d["%"], d["ms_por_paso"]))
    ritmo = np.array(hist)[1:, 12]
    print("%d marcos, %d filas de historia, %.0f s  |  %.2f it/s "
          "(mediana %.2f, min %.2f, max %.2f)"
          % (marco, len(hist), time.time() - t0, pasos / (time.time() - t0),
             np.median(ritmo), ritmo.min(), ritmo.max()))


if __name__ == "__main__":
    # correr.py [carpeta] [clave=valor ...]
    args = sys.argv[1:]
    destino = args.pop(0) if args and "=" not in args[0] else None
    cambios = {}
    for a in args:
        k, v = a.split("=", 1)
        cambios[k] = v if k in ("perfil", "transicion") else float(v)
    main(destino, **cambios)
