r"""Perfil cabeceando con alfa(t) prescrito en el solver curvo.

    PYTHONPATH=. .venv/bin/python scripts/cabeceo_curvo.py --ley rampa \
        --a0 0 --a1 6 --k 0.002 --t0 5 --t-final 32 --salida validacion/v9_cabeceo/rampa
    PYTHONPATH=. .venv/bin/python scripts/cabeceo_curvo.py --ley seno --turbulento \
        --re 1e5 --a0 4 --A 2 --k 0.1 --t0 8 --t-final 50 --dt 2.5e-3 --salida ...

`--k` es la frecuencia reducida `omega c / (2 U)` en el seno y la velocidad de
cabeceo media reducida `(alfa1 - alfa0) c / (2 U T)` en la rampa (fija `T`).
`--t0` es el tiempo que el perfil se queda quieto en `a0` antes de moverse.
`--pasos-max` es un tope duro: la GPU es compartida. `--reanudar` sigue desde el
`estado.npz` de `--salida` (con los mismos argumentos y un `--t-final` mayor), y
la historia se concatena.

Vuelca `historia.npz` (t, alfa, Cl, Cd, Cm), `resumen.json` y las figuras
`cl_alfa.png`, `cd_alfa.png` y `cl_t.png`. Con el seno ajusta el armonico
fundamental del ultimo ciclo completo y lo compara con Theodorsen.
"""

import argparse
import glob
import json
import os
import time

import numpy as np
from scipy.special import hankel2

from curvo import cabeceo as cb, conveccion as cv, fuerzas as fz, malla as M
from curvo.metrica import Metrica
from curvo.solver import Solver

ESTADO = ("u", "v", "p", "m_xi", "m_eta", "u_ant", "v_ant", "nu_tilde", "nu_t",
          "gamma", "rethetat", "gamma_eff")


def argumentos():
    a = argparse.ArgumentParser()
    a.add_argument("--perfil", default="NACA_0012_sharp")
    a.add_argument("--ley", choices=("fijo", "rampa", "seno"), required=True)
    a.add_argument("--a0", type=float, default=0.0)
    a.add_argument("--a1", type=float, default=6.0)
    a.add_argument("--A", type=float, default=2.0)
    a.add_argument("--k", type=float, default=0.1)
    a.add_argument("--t0", type=float, default=0.0)
    a.add_argument("--re", type=float, default=None,
                   help="por defecto nu = AIRE, como resultados_polares_curvo")
    a.add_argument("--turbulento", action="store_true")
    a.add_argument("--dt", type=float, default=2e-3)
    a.add_argument("--t-final", type=float, required=True)
    a.add_argument("--pasos-max", type=int, default=30000)
    a.add_argument("--cada", type=int, default=10)
    a.add_argument("--salida", required=True)
    a.add_argument("--polar", default=None, help="carpeta de resultados_polares_curvo/<perfil>")
    a.add_argument("--estaticos", nargs="*", default=[],
                   help="salidas de este script con --ley fijo, para superponer")
    a.add_argument("--reanudar", action="store_true")
    a.add_argument("--cpu", action="store_true")
    return a.parse_args()


def theodorsen(k, a=-0.5):
    """Cl complejo por radian de alfa, pitch alrededor de x = a*b (a = -1/2: c/4)."""
    C = hankel2(1, k) / (hankel2(1, k) + 1j * hankel2(0, k))
    return np.pi * (1j * k + a * k * k) + 2 * np.pi * C * (1 + 1j * (0.5 - a) * k), C


def armonico(t, y, t0, w):
    """Ajuste y = c0 + c1 cos + c2 sin; devuelve (c0, amplitud compleja respecto al seno)."""
    x = w * (t - t0)
    A = np.stack([np.ones_like(x), np.cos(x), np.sin(x)], axis=1)
    c0, c1, c2 = np.linalg.lstsq(A, y, rcond=None)[0]
    return c0, c2 + 1j * c1


def leer_polar(carpeta):
    filas = []
    for f in sorted(glob.glob(os.path.join(carpeta, "*", "resumen.json"))):
        d = json.load(open(f))
        m = d.get("metricas_finales")
        if m:
            filas.append((d["alfa"], m["Cl"], m["Cd"]))
    return np.array(filas)


def leer_estaticos(carpetas):
    """Media de los ultimos 2 s de cada corrida fija: (alfa, Cl, Cd)."""
    filas = []
    for c in carpetas:
        h = np.load(os.path.join(c, "historia.npz"))
        m = h["t"] >= h["t"][-1] - 2.0
        filas.append((h["alfa"][-1], h["Cl"][m].mean(), h["Cd"][m].mean()))
    return np.array(filas)


def figuras(sal, h, polar, estaticos, titulo, t0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mov = h["t"] >= t0
    for nombre, col in (("cl", 2), ("cd", 3)):
        fig, ax = plt.subplots(figsize=(6, 4.5))
        ax.plot(h["alfa"][mov], h[nombre.capitalize()][mov], lw=1.2, label="cabeceo")
        if polar is not None and len(polar):
            ax.plot(polar[:, 0], polar[:, col - 1], "s", mfc="none",
                    label="resultados_polares_curvo (t*=2)")
        if estaticos is not None and len(estaticos):
            ax.plot(estaticos[:, 0], estaticos[:, col - 1], "o", label="estático (media 2 s finales)")
        lo, hi = h["alfa"][mov].min(), h["alfa"][mov].max()
        ax.set_xlim(lo - 0.5, hi + 0.5)
        y = h[nombre.capitalize()][mov]
        ax.set_ylim(y.min() - 0.1 * np.ptp(y), y.max() + 0.1 * np.ptp(y))
        ax.set_xlabel("α [°]")
        ax.set_ylabel(nombre.capitalize())
        ax.set_title(titulo, fontsize=9)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(sal, "%s_alfa.png" % nombre), dpi=130)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(h["t"], h["Cl"], lw=1.0, label="Cl")
    ax.set_xlabel("t U/c")
    ax.set_ylabel("Cl")
    ax.grid(alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(h["t"], h["alfa"], "k--", lw=0.8, label="α")
    ax2.set_ylabel("α [°]")
    ax.set_title(titulo, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(sal, "cl_t.png"), dpi=130)
    plt.close(fig)


def main():
    os.makedirs(args.salida, exist_ok=True)
    if args.cpu:
        xp, dtype = np, np.float64
    else:
        import cupy as xp
        dtype = np.float32

    px, py = M.leer_dat(os.path.join("profiles", args.perfil))
    X, Y, info = M.generar_c(px, py)
    cuerda = fz.geometria_pared(Metrica(X, Y), info)["cuerda"]
    nu = cv.AIRE["nu"] if args.re is None else 1.0 / args.re
    u_inf = 1.0
    if args.ley == "seno":
        f = args.k * u_inf / (np.pi * cuerda)
        ley = cb.seno(args.a0, args.A, f, args.t0)
    elif args.ley == "rampa":
        T = np.radians(args.a1 - args.a0) * cuerda / (2 * u_inf * args.k)
        ley = cb.rampa(args.a0, args.a1, T, args.t0)
    else:
        ley = None
    s = Solver(X, Y, info, nu=nu, u_inf=u_inf, alfa=args.a0, dt=args.dt, xp=xp,
               dtype=dtype, turbulento=args.turbulento, cabeceo=ley)

    hist = {n: [] for n in ("t", "alfa", "Cl", "Cd", "Cm")}
    estado = os.path.join(args.salida, "estado.npz")
    if args.reanudar:
        e = np.load(estado, allow_pickle=True)
        for n in ESTADO:
            if n in e.files:
                setattr(s, n, xp.asarray(e[n], dtype=dtype))
        s.paso_n = int(e["paso_n"])
        s.fijos = e["fijos"].item()
        h0 = np.load(os.path.join(args.salida, "historia.npz"))
        hist = {n: list(h0[n]) for n in hist}

    def anotar():
        r = fz.fuerzas(s.met, s.u, s.v, s.p, info, s.nu, s.u_inf, s.alfa, bc=s.bc_u)
        for n, v in (("t", s.paso_n * s.dt), ("alfa", s.alfa), ("Cl", r["Cl"]),
                     ("Cd", r["Cd"]), ("Cm", r["Cm"])):
            hist[n].append(v)
        return r

    def volcar():
        np.savez(os.path.join(args.salida, "historia.npz"),
                 **{n: np.array(v) for n, v in hist.items()})
        baja = (lambda a: a.get()) if xp is not np else (lambda a: a)
        np.savez(estado, paso_n=s.paso_n, fijos=np.array(s.fijos, dtype=object),
                 **{n: baja(getattr(s, n)) for n in ESTADO
                    if getattr(s, n, None) is not None})

    pasos = min(int(round(args.t_final / args.dt)) - s.paso_n, args.pasos_max)
    if not args.reanudar:
        anotar()
    t_ini = time.perf_counter()
    t_200 = None
    for k in range(pasos):
        s.paso()
        if k == 199:
            if xp is not np:
                xp.cuda.Stream.null.synchronize()
            t_200 = time.perf_counter()
        if (k + 1) % args.cada == 0 or k == pasos - 1:
            r = anotar()
            if not np.isfinite(r["Cl"]):
                print("NaN en el paso %d" % s.paso_n, flush=True)
                break
        if (k + 1) % 2000 == 0:
            volcar()
            print("t=%.2f alfa=%.3f Cl=%.5f Cd=%.5f  %.1f s" % (
                hist["t"][-1], hist["alfa"][-1], hist["Cl"][-1], hist["Cd"][-1],
                time.perf_counter() - t_ini), flush=True)
    if xp is not np:
        xp.cuda.Stream.null.synchronize()
    t_fin = time.perf_counter()
    volcar()

    h = {n: np.array(v) for n, v in hist.items()}
    res = {"args": vars(args), "cuerda": cuerda, "nu": nu, "re": u_inf * cuerda / nu,
           "pasos_corridos": pasos, "t_final": float(h["t"][-1]),
           "segundos": t_fin - t_ini,
           "ms_por_paso": 1e3 * (t_fin - t_ini) / max(pasos, 1),
           "ms_por_paso_tras_200": (1e3 * (t_fin - t_200) / (pasos - 200)
                                    if t_200 is not None and pasos > 200 else None),
           "divergencia": s.divergencia()}
    prev = os.path.join(args.salida, "resumen.json")
    if args.reanudar and os.path.exists(prev):
        res["segundos_total"] = json.load(open(prev)).get(
            "segundos_total", 0.0) + res["segundos"]
    else:
        res["segundos_total"] = res["segundos"]

    if args.ley == "seno":
        w = 2 * np.pi * f
        T = 1.0 / f
        n_ciclos = int((h["t"][-1] - args.t0) // T)
        if n_ciclos >= 1:
            ini = args.t0 + (n_ciclos - 1) * T
            m = (h["t"] >= ini) & (h["t"] <= ini + T)
            c0, cl1 = armonico(h["t"][m], h["Cl"][m], args.t0, w)
            H = cl1 / np.radians(args.A)
            Ht, C = theodorsen(args.k)
            # area del lazo, positiva si se recorre en sentido antihorario
            area = 0.5 * np.sum(np.radians(h["alfa"][m][:-1]) * np.diff(h["Cl"][m])
                                - np.diff(np.radians(h["alfa"][m])) * h["Cl"][m][:-1])
            res["theodorsen"] = {
                "ciclo_ajustado": n_ciclos, "Cl_medio": c0,
                "cfd_amplitud_por_rad": abs(H), "cfd_fase_grados": np.degrees(np.angle(H)),
                "teo_amplitud_por_rad": abs(Ht), "teo_fase_grados": np.degrees(np.angle(Ht)),
                "C_k": [C.real, C.imag], "area_lazo": area,
                "Cl_min": float(h["Cl"][m].min()), "Cl_max": float(h["Cl"][m].max())}
    json.dump(res, open(prev, "w"), indent=1, default=float)

    polar = leer_polar(args.polar) if args.polar else None
    est = leer_estaticos(args.estaticos) if args.estaticos else None
    titulo = "%s  ley=%s  k=%g  Re=%.3g  %s" % (
        args.perfil, args.ley, args.k, res["re"], "SA" if args.turbulento else "laminar")
    figuras(args.salida, h, polar, est, titulo, args.t0)
    print(json.dumps({k: v for k, v in res.items() if k != "args"}, indent=1,
                     default=float), flush=True)


if __name__ == "__main__":
    args = argumentos()
    main()
