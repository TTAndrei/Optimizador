"""Cuerpo acelerando de un Mach a otro con `SolverCompresible` (referencia 'a': a_inf = 1).

Dos metodos sobre el mismo solver y la misma malla:

- **cuasi-estacionario**: una solucion estacionaria por Mach, cada una arrancando de
  la anterior con la velocidad reescalada (`escalar_velocidad`).
- **transitorio**: tiempo dual BDF2 con la corriente libre M(t) y la fuerza ficticia
  rho dU/dt del sistema que acelera (`SolverCompresible.fijar_corriente(..., dmdt)`).

`Grabador` vuelca un fotograma por Mach objetivo (Mach local y |grad rho| en float16
dentro de una ventana, Cl/Cd/Cm y Cp de pared) para dibujar despues sin parar la GPU.
Valido para cualquier malla de `curvo` (C, O) y cualquier perfil `.dat`.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np

from . import compresible as C
from . import malla as M
from . import malla_o as MO

try:
    import cupy as cp
except ImportError:                                 # pragma: no cover
    cp = None


def malla_para(ruta, tipo="c", distancia_lejos=100.0, nivel=1.0, n_sup=600, n_estela=250,
               crecimiento=1.04, dn_pared=None, x_out=None):
    """Malla C (afilados) u O (romos) de nivel `nivel` (r: x r celdas por direccion)."""
    px, py = M.leer_dat(ruta)
    r = float(nivel)
    if tipo == "o":
        X, Y, info = MO.generar_o(px, py, distancia_lejos=distancia_lejos,
                                  dn_pared=(dn_pared or 5e-3) / r, n_sup=int(n_sup * r),
                                  crecimiento=crecimiento ** (1 / r))
    else:
        X, Y, info = M.generar_c(px, py, distancia_lejos=distancia_lejos, n_sup=int(n_sup * r),
                                 n_estela=int(n_estela * r), crecimiento=crecimiento ** (1 / r),
                                 dn_pared=(dn_pared or M.DN_PARED) / r,
                                 x_out=x_out if x_out is not None else distancia_lejos)
    if M.jacobiano_de_esquina(X, Y).min() <= 0:
        raise ValueError("malla con celdas invertidas")
    return X, Y, info


def escalar_velocidad(s, mach):
    """Pasa la solucion a otro Mach: rho u, rho v x M'/M con p fija, y la corriente libre."""
    k = mach / s.mach
    Q = s.Q
    p = (C.GAMMA - 1) * (Q[3] - 0.5 * (Q[1] ** 2 + Q[2] ** 2) / Q[0])
    Q[1] *= k
    Q[2] *= k
    Q[3] = p / (C.GAMMA - 1) + 0.5 * (Q[1] ** 2 + Q[2] ** 2) / Q[0]
    s.fijar_corriente(mach)


def grad_rho(xc, yc, rho):
    """|grad rho| en centros por regla de la cadena en indices (cupy o numpy)."""
    xp = cp.get_array_module(rho) if cp is not None else np
    xe, xx = xp.gradient(xc)
    ye, yx = xp.gradient(yc)
    re, rx = xp.gradient(rho)
    J = xx * ye - xe * yx
    return xp.hypot((rx * ye - re * yx) / J, (re * xx - rx * xe) / J)


class Grabador:
    """Fotogramas en `carpeta`: geometria.npz una vez y f_<n>.npz por Mach objetivo."""

    def __init__(self, s, carpeta, ventana, machs):
        os.makedirs(carpeta, exist_ok=True)
        self.carpeta, self.machs = carpeta, np.asarray(machs, float)
        xc, yc = s.met.xc.get(), s.met.yc.get()
        x0, x1, y0, y1 = ventana
        mx, my = 0.08 * (x1 - x0), 0.08 * (y1 - y0)
        self.sel = np.flatnonzero(((xc > x0 - mx) & (xc < x1 + mx) & (yc > y0 - my) & (yc < y1 + my)).ravel())
        self.sel_gpu = cp.asarray(self.sel)
        X, Y = s.met.X.get(), s.met.Y.get()
        ruta = os.path.join(carpeta, "geometria.npz")
        if not os.path.exists(ruta):
            np.savez(ruta, xc=xc.ravel()[self.sel], yc=yc.ravel()[self.sel],
                     pared_x=X[0], pared_y=Y[0], perfil=np.array(s.info.get("perfil", (0, X.shape[1]))),
                     ventana=np.array(ventana), forma=np.array(xc.shape))
        self.ruta_man = os.path.join(carpeta, "manifiesto.json")
        self.man = json.load(open(self.ruta_man)) if os.path.exists(self.ruta_man) else []

    def siguiente(self, mach):
        """Indice del objetivo pendiente que `mach` ya alcanzo (o None)."""
        hechos = {f["n"] for f in self.man}
        for n in np.flatnonzero(self.machs <= mach + 1e-9):
            if int(n) not in hechos:
                return int(n)
        return None

    def guardar(self, s, n, **extra):
        r, u, v, p = s.primitivas()
        mach = cp.sqrt((u * u + v * v) * r / (C.GAMMA * p)).ravel()[self.sel_gpu]
        g = grad_rho(s.met.xc, s.met.yc, r).ravel()[self.sel_gpu]
        cl, cd, cm = s.coeficientes()
        x, cpw = s.cp_pared()
        np.savez(os.path.join(self.carpeta, "f_%04d.npz" % n), mach=mach.get().astype(np.float16),
                 grad=g.get().astype(np.float16), cp_x=x, cp=cpw)
        d = dict(n=n, M=float(s.mach), Cl=cl, Cd=cd, Cm=cm, iter=int(s.iter))
        d.update(extra)
        self.man.append(d)
        self.man.sort(key=lambda f: f["n"])
        tmp = self.ruta_man + ".tmp"
        json.dump(self.man, open(tmp, "w"), indent=0)
        os.replace(tmp, self.ruta_man)
        return d


def _finito(s):
    return bool(cp.isfinite(s.Q).all())


def _resolver(s, iters, tol_cl, tol_cd, dual):
    """Pseudo-tiempo con parada por fuerzas o, con `dual=(dt, T)`, tiempo dual a M fijo."""
    if dual is None:
        s.correr(iters, tol=1e-9, tol_cl=tol_cl, tol_cd=tol_cd, cada=200)
        return
    s.dt, s.Qn = dual[0], None
    for k in range(iters):
        if not np.isfinite(s.paso()):
            raise FloatingPointError("divergido en tiempo dual")
        if k % 10 == 9:
            s.historia.append((s.iter, 0.0, 0.0) + s.coeficientes())
    s.dt = None


def cuasiestacionario(s, machs, grab, iters=4000, tol_cl=2e-5, tol_cd=2e-6, control=None,
                      log=print, indices=None, dual=None):
    """Una solucion estacionaria por Mach de `machs`, encadenadas.

    Si un punto diverge vuelve al ultimo bueno y llega en 2, 4, 8 subpasos con el CFL
    maximo a la mitad cada vez; si aun asi no, lo marca y sigue desde el bueno.
    Si agota las iteraciones sin que se paren las fuerzas (ciclo del transonico o de
    aristas vivas), guarda la media del ultimo 25 % de `s.historia` y su banda.
    Con `dual=(dt, T)` cada punto se resuelve en tiempo dual a M fijo durante T (donde el
    pseudo-tiempo cicla aunque haya estacionario, o el flujo no es estacionario) y se guarda
    la media temporal del ultimo 25 %; convergido si su banda de Cl < 1e-3.
    """
    if dual is not None:
        iters = int(round(dual[1] / dual[0]))
    cfl_max = s.cfl_max
    for n, Mo in zip(range(len(machs)) if indices is None else indices, machs):
        n = int(n)
        if any(f["n"] == n for f in grab.man):
            continue
        Q0, M0, t0 = s.Q.copy(), s.mach, time.time()
        it0 = s.iter
        ok = False
        for intento in range(4):
            sub = 2 ** intento
            s.cfl_max = cfl_max / sub
            try:
                for Mi in np.linspace(M0, Mo, sub + 1)[1:]:
                    escalar_velocidad(s, Mi)
                    _resolver(s, iters, tol_cl, tol_cd, dual)
                ok = _finito(s)
            except FloatingPointError:
                ok = False
            if ok:
                break
            log("M %.4f: diverge, intento %d" % (Mo, intento + 1))
            s.Q[...] = Q0
            s.fijar_corriente(M0)
            s.cfl = s.cfl0
        s.cfl_max = cfl_max
        if not ok:
            s.Q[...] = Q0
            escalar_velocidad(s, Mo)
        its = s.iter - it0
        conv = bool(ok and its < iters * (2 ** intento))
        extra = {}
        if ok and not conv:
            h = np.array([e[3:6] for e in s.historia if e[0] > s.iter - iters // 4])
            if len(h):
                extra = dict(Cl=float(h[:, 0].mean()), Cd=float(h[:, 1].mean()), Cm=float(h[:, 2].mean()),
                             banda_cl=float(np.ptp(h[:, 0])), banda_cd=float(np.ptp(h[:, 1])),
                             promediado=True)
                conv = dual is not None and extra["banda_cl"] < 1e-3
        d = grab.guardar(s, n, convergido=conv, iteraciones=its, segundos=round(time.time() - t0, 2),
                         **extra)
        log("M %.4f Cl %.5f Cd %.5f it %d %.1fs%s" % (Mo, d["Cl"], d["Cd"], its, d["segundos"],
                                                      " NO CONVERGE" if not ok else
                                                      "" if conv else " MEDIA"))
        if control and abs(Mo * 10 - round(Mo * 10)) < 1e-6:
            np.save(os.path.join(control, "Q_M%.4f.npy" % Mo), s.Q.get())


def transitorio(s, M0, M1, T, grab, log=print, cada_control=200, t=0.0, pasos=0, al_paso=None):
    """M(t) = M0 + (M1 - M0) t/T en tiempo dual con dt = s.dt. Fotograma al cruzar cada objetivo.

    Ante un no finito vuelve al ultimo control y sigue con dt/2 (rearranque BDF1).
    `t`, `pasos`: para seguir un transitorio reanudado (s ya en su estado). `al_paso(t, pasos)` se
    llama antes de cada paso (punto de reanudacion).
    """
    dmdt = (M1 - M0) / T
    t0 = time.time()
    s.fijar_corriente(M0 + dmdt * t, dmdt=dmdt)
    ctrl = (t, s.Q.copy())
    while t < T * (1 - 1e-9):
        if al_paso is not None:
            al_paso(t, pasos)
        dt = s.dt
        s.fijar_corriente(M0 + dmdt * (t + dt), dmdt=dmdt)
        r = s.paso()
        if not (np.isfinite(r) and _finito(s)):
            t, Q = ctrl
            s.Q[...] = Q
            s.Qn = None
            s.dt = dt / 2
            log("t %.3f: no finito, vuelvo a t %.3f con dt %.4g" % (t + dt, t, s.dt))
            continue
        t += dt
        pasos += 1
        n = grab.siguiente(s.mach)
        while n is not None:
            grab.guardar(s, n, t=t, internas=int(s.internas_usadas), residuo=float(r))
            n = grab.siguiente(s.mach)
        if pasos % cada_control == 0:
            ctrl = (t, s.Q.copy())
            log("t %.2f M %.4f internas %d r %.2e %.0fs" % (t, s.mach, s.internas_usadas, r,
                                                             time.time() - t0))
