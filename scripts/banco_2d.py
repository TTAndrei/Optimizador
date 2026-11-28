r"""Banco de it/s de los modulos 2D de la app: corre cada caso N pasos por la ruta de produccion.

    PYTHONPATH=. .venv/bin/python scripts/banco_2d.py --salida validacion/v38_rendimiento_2d/base
    PYTHONPATH=. .venv/bin/python scripts/banco_2d.py --salida /tmp/x --casos inc_sa comp_sa
    PYTHONPATH=. .venv/bin/python scripts/banco_2d.py --comparar DIR_BASE DIR_VARIANTE

Cada caso llama a `correr` del modulo con un `Emisor` en una carpeta temporal, asi que mide lo que
ve el usuario (volcado de campos y fuerzas incluido). it/s = mediana de la segunda mitad de las
muestras de `pps`. Base y variante se miden en la misma sesion (ver `ab_curvo.py`); la base se
corre desde una copia del codigo viejo con `--raiz`.
"""

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

N_INC, N_COMP, N_DUAL = 1200, 1500, 60

CASOS = {
    "inc_sa": ("incompresible", dict(transicion="none", alfa=5.0)),
    "inc_regamma": ("incompresible", dict(alfa=5.0)),
    "inc_cabeceo": ("incompresible_movil", dict()),
    "inc_suelo": ("incompresible", dict(topologia="suelo", hueco=0.2, transicion="none", alfa=0.0)),
    "multielemento": ("multielemento", dict()),
    "comp_sa": ("compresible", dict()),
    "comp_dual": ("compresible_movil", dict()),
}
# fuerzas que pasan por la puerta del 0.05 %
FUERZAS = ("Cl", "Cd", "Cm")


def parametros(mod, extra):
    from estudio.nucleo.esquema import defectos
    p = dict(defectos(mod), **extra)
    if "iters" in p and mod.ID == "compresible":
        p.update(iters=N_COMP, tol_cl=0.0, tol_cd=0.0, cada=50)
    elif mod.ID == "compresible_movil":
        p.update(pasos_ciclo=N_DUAL, ciclos=1, iters=300)
    else:
        p.update(t_final=N_INC * p["dt"], tol_fuerzas=0.0, cada_historia=50, cada_campo=0,
                 guardar_min=1e9)
    return p


def correr_caso(nombre):
    import importlib
    from estudio.nucleo.eventos import Emisor
    mid, extra = CASOS[nombre]
    mod = importlib.import_module("estudio.modulos." + mid)
    p = parametros(mod, extra)
    with tempfile.TemporaryDirectory() as d:
        ev = Emisor(d)
        ev.guardar_s = 1e12
        t0 = time.time()
        mod.correr(p, Path(d), ev)
        seg = time.time() - t0
        ev.cerrar()
    h = [m for m in ev.historia if "pps" in m]
    pps = [m["pps"] for m in h[len(h) // 2:]]
    ult = ev.historia[-1] if ev.historia else {}
    return {"modulo": mid, "it_s": float(np.median(pps)) if pps else float("nan"), "segundos": seg,
            "muestras": len(h), **{k: float(ult[k]) for k in FUERZAS if k in ult}}


def comparar(a, b):
    ra, rb = (json.load(open(os.path.join(d, "banco.json"))) for d in (a, b))
    print("%-14s %9s %9s %7s   %s" % ("caso", "base", "variante", "x", "peor Δ% fuerzas (puerta 0.05)"))
    for c in ra:
        if c not in rb:
            continue
        x, y = ra[c], rb[c]
        d = max((abs(100 * (y[k] - x[k]) / x[k]) for k in FUERZAS if k in x and k in y and abs(x[k]) > 1e-12),
                default=float("nan"))
        print("%-14s %9.2f %9.2f %7.3f   %.4f%s" % (c, x["it_s"], y["it_s"], y["it_s"] / x["it_s"], d,
                                                 "  FUERA" if d > 0.05 else ""))


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--salida")
    a.add_argument("--casos", nargs="*", default=list(CASOS))
    a.add_argument("--raiz", help="codigo a medir (copia de la base); por defecto este repo")
    a.add_argument("--comparar", nargs=2, metavar=("BASE", "VARIANTE"))
    o = a.parse_args()
    if o.comparar:
        return comparar(*o.comparar)
    raiz = os.path.abspath(o.raiz or os.path.join(os.path.dirname(__file__), ".."))
    os.makedirs(o.salida, exist_ok=True)
    ruta = os.path.join(os.path.abspath(o.salida), "banco.json")
    sys.path.insert(0, raiz)
    os.chdir(raiz)
    res = json.load(open(ruta)) if os.path.exists(ruta) else {}
    for c in o.casos:
        print("==", c, flush=True)
        res[c] = correr_caso(c)
        print("  %.2f it/s  %s" % (res[c]["it_s"], {k: res[c].get(k) for k in FUERZAS}), flush=True)
        json.dump(res, open(ruta, "w"), indent=1)


if __name__ == "__main__":
    main()
