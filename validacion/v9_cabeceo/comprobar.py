r"""Regresion e invariancia del cabeceo sobre el caso de la validacion 1, en GPU.

    PYTHONPATH=<raiz de un curvo> .venv/bin/python validacion/v9_cabeceo/comprobar.py regresion fijo
    PYTHONPATH=. .venv/bin/python validacion/v9_cabeceo/comprobar.py regresion rampa
    PYTHONPATH=. .venv/bin/python validacion/v9_cabeceo/comprobar.py invariancia

`regresion` corre 400 pasos del caso v1 (NACA 0012, Re 1e5, SA, dt 2.5e-3,
float32) y escribe Cl y Cd. Con `fijo` no pasa `cabeceo`, asi que corre igual
contra el `curvo` de HEAD extraido con `git archive`; con `rampa` usa
`rampa(5, 5)`, alfa_punto = 0. `invariancia` compara el perfil girado 4 grados
con la corriente a 0 contra el perfil sin girar con la corriente a 4. `coste`
mide ms/paso del solver fijo y del oscilando en el **mismo proceso**, por
bloques intercalados de 100 pasos: con la GPU compartida, dos procesos
separados difieren mas entre si que lo que cuesta el cabeceo.
"""

import json
import os
import sys
import time

import cupy as cp
import numpy as np

from curvo import fuerzas as fz, malla as M
from curvo.metrica import Metrica
from curvo.solver import Solver

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(os.path.dirname(AQUI))
PASOS = 400
CASO = dict(nu=1e-5, dt=2.5e-3, xp=cp, dtype=np.float32, turbulento=True)


def correr(X, Y, info, **kw):
    s = Solver(X, Y, info, **CASO, **kw)
    for _ in range(PASOS):
        s.paso()
    return s, fz.fuerzas(s.met, s.u, s.v, s.p, info, s.nu, alfa=s.alfa, bc=s.bc_u)


def main(modo, variante=None):
    px, py = M.leer_dat(os.path.join(RAIZ, "profiles", "NACA_0012_sharp"))
    X, Y, info = M.generar_c(px, py)
    if modo == "coste":
        from curvo import cabeceo as cb
        f = 0.1 / np.pi
        a = Solver(X, Y, info, **CASO, alfa=4.0)
        b = Solver(X, Y, info, **CASO, cabeceo=cb.seno(4.0, 2.0, f))
        for s in (a, b):                # fuera del arranque comprobado
            for _ in range(250):
                s.paso()
        t = {"fijo": [], "seno": []}
        for _ in range(6):
            for n, s in (("fijo", a), ("seno", b)):
                cp.cuda.Stream.null.synchronize()
                t0 = time.perf_counter()
                for _ in range(100):
                    s.paso()
                cp.cuda.Stream.null.synchronize()
                t[n].append(10.0 * (time.perf_counter() - t0))
        # `_mover` solo, que es todo lo que el cabeceo anade al paso
        cp.cuda.Stream.null.synchronize()
        t0 = time.perf_counter()
        for k in range(1000):
            b._mover(5.0 + k * b.dt)
        cp.cuda.Stream.null.synchronize()
        mf, ms = float(np.median(t["fijo"])), float(np.median(t["seno"]))
        out = {"ms_por_paso": t, "mediana_fijo": mf, "mediana_seno": ms,
               "sobrecoste": ms / mf - 1,
               "ms_mover": (time.perf_counter() - t0), "fijos_a": a.fijos,
               "fijos_b": b.fijos}
    elif modo == "regresion":
        if variante == "fijo":
            _, f = correr(X, Y, info, alfa=5.0)
        else:
            from curvo import cabeceo as cb
            _, f = correr(X, Y, info, cabeceo=cb.rampa(5.0, 5.0, 1.0))
        out = {"variante": variante, "curvo": sys.modules["curvo"].__file__,
               "pasos": PASOS, "Cl": f["Cl"], "Cd": f["Cd"], "Cm": f["Cm"]}
    else:
        th = 4.0
        g = fz.geometria_pared(Metrica(X, Y), info)
        x0 = g["x"].min() + 0.25 * g["cuerda"]
        c, s = np.cos(np.radians(-th)), np.sin(np.radians(-th))
        Xr, Yr = x0 + c * (X - x0) - s * Y, s * (X - x0) + c * Y
        _, fa = correr(X, Y, info, alfa=th)
        _, fb = correr(Xr, Yr, info, alfa=0.0)
        r = fb["cuerda"] / fa["cuerda"]     # `fuerzas` mide la cuerda en x
        out = {"pasos": PASOS, "theta": th,
               "Cl_corriente": fa["Cl"], "Cl_girado": fb["Cl"] * r,
               "Cd_corriente": fa["Cd"], "Cd_girado": fb["Cd"] * r,
               "err_Cl": abs(fb["Cl"] * r / fa["Cl"] - 1),
               "err_Cd": abs(fb["Cd"] * r / fa["Cd"] - 1)}
    print(json.dumps(out, indent=1))
    nombre = modo + ("_" + variante + ("_head" if "head" in out.get("curvo", "") else "")
                     if variante else "")
    json.dump(out, open(os.path.join(AQUI, nombre + ".json"), "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
