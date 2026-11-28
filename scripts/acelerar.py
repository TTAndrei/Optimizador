"""Cuerpo acelerando entre dos Mach: cuasi-estacionario por tramos o transitorio real.

    # tramo cuasi-estacionario (los tramos se reparten con scripts/paralelo.sh)
    PYTHONPATH=. python scripts/acelerar.py cuasi --m0 0.5 --m1 0.7 --salida DIR/cuasi_00
    # transitorio con M(t) lineal en T (unidades c/a_inf), arrancando de un Q guardado
    PYTHONPATH=. python scripts/acelerar.py trans --T 200 --desde DIR/cuasi_00/Q_M0.5000.npy --salida DIR/trans_T200

La rejilla de Mach objetivo es global (--ma, --mb, --dm) para que todos los tramos y
metodos caigan en los mismos fotogramas. Ver curvo/aceleracion.py.
"""
import argparse
import json
import os
import re

import numpy as np

from curvo import aceleracion as A
from curvo import compresible as C


def main():
    p = argparse.ArgumentParser()
    p.add_argument("modo", choices=["cuasi", "trans"])
    p.add_argument("--dat", default="profiles/NACA_0012_sharp")
    p.add_argument("--malla", default="c", choices=["c", "o"])
    p.add_argument("--alfa", type=float, default=1.25)
    p.add_argument("--lejos", type=float, default=100.0)
    p.add_argument("--nivel", type=float, default=1.0)
    p.add_argument("--n-sup", type=int, default=600)
    p.add_argument("--n-estela", type=int, default=250)
    p.add_argument("--crecimiento", type=float, default=1.04)
    p.add_argument("--ventana", type=float, nargs=4, default=(-2.5, 3.5, -1.7, 1.7))
    p.add_argument("--ma", type=float, default=0.5)
    p.add_argument("--mb", type=float, default=2.0)
    p.add_argument("--dm", type=float, default=0.0025)
    p.add_argument("--m0", type=float)
    p.add_argument("--m1", type=float)
    p.add_argument("--iters", type=int, default=4000)
    p.add_argument("--dual", type=float, nargs=2, metavar=("DT", "T"),
                   help="cuasi: cada punto en tiempo dual a M fijo durante T, media del ultimo 25 %%")
    p.add_argument("--cfl", type=float, default=200.0, help="CFL maximo del pseudo-tiempo (cuasi)")
    p.add_argument("--T", type=float, default=200.0)
    p.add_argument("--dt", type=float, default=0.02)
    p.add_argument("--internas", type=int, default=10)
    p.add_argument("--tol-interna", type=float, default=0.0)
    p.add_argument("--desde")
    p.add_argument("--salida", required=True)
    a = p.parse_args()

    os.makedirs(a.salida, exist_ok=True)
    json.dump(vars(a), open(os.path.join(a.salida, "args.json"), "w"), indent=1)
    X, Y, info = A.malla_para(a.dat, a.malla, a.lejos, a.nivel, a.n_sup, a.n_estela, a.crecimiento)
    rejilla = np.round(np.arange(a.ma, a.mb + a.dm / 2, a.dm), 6)
    log = lambda m: print(m, flush=True)   # noqa: E731
    log("malla %s celdas %d" % (X.shape, (X.shape[0] - 1) * (X.shape[1] - 1)))

    if a.modo == "cuasi":
        m0 = a.m0 if a.m0 is not None else a.ma
        m1 = a.m1 if a.m1 is not None else a.mb
        # --desde Q_M<mach>.npy: el solver arranca a ese Mach y el primer objetivo llega escalando
        md = re.search(r"Q_M([\d.]+)\.npy$", a.desde or "")
        s = C.SolverCompresible(X, Y, info, mach=float(md.group(1)) if md else m0, alfa=a.alfa,
                                referencia="a", cfl=a.cfl, internas=a.internas)
        if a.desde:
            s.Q[...] = C.cp.asarray(np.load(a.desde), dtype=s.Q.dtype)
        g = A.Grabador(s, a.salida, a.ventana, rejilla)
        idx = np.flatnonzero((rejilla >= m0 - 1e-9) & (rejilla <= m1 + 1e-9))
        if not a.desde and not any(f["n"] == idx[0] for f in g.man):   # primer punto en frio
            s.correr(3 * a.iters, tol=1e-9, tol_cl=2e-5, tol_cd=2e-6, cada=200)
            d = g.guardar(s, int(idx[0]), convergido=True, iteraciones=int(s.iter), frio=True)
            log("M %.4f (frio) Cl %.5f Cd %.5f it %d" % (s.mach, d["Cl"], d["Cd"], s.iter))
            np.save(os.path.join(a.salida, "Q_M%.4f.npy" % s.mach), s.Q.get())
        A.cuasiestacionario(s, rejilla[idx], g, iters=a.iters, control=a.salida, log=log, indices=idx,
                             dual=a.dual)
    else:
        s = C.SolverCompresible(X, Y, info, mach=a.ma, alfa=a.alfa, referencia="a", dt=a.dt,
                                internas=a.internas, tol_interna=a.tol_interna)
        s.Q[...] = C.cp.asarray(np.load(a.desde), dtype=s.Q.dtype)
        g = A.Grabador(s, a.salida, a.ventana, rejilla)
        if not any(f["n"] == 0 for f in g.man):
            g.guardar(s, 0, t=0.0, internas=0, residuo=0.0)
        A.transitorio(s, a.ma, a.mb, a.T, g, log=log)
    log("fin")


if __name__ == "__main__":
    main()
