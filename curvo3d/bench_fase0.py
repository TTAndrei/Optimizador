r"""Fase 0 del 3D: cuanto cuesta un paso URANS (SA + Re_Gamma) sobre la malla C extruida.

Dos medidas, sumadas:

1. **Solves en lote** (lo que es 3D de verdad): se registran las llamadas al multigrid de
   un paso del solver 2D asentado -- momento, `nu_tilde`, `gamma`, `Re_theta_t` y el PCG de
   presion, con sus conteos fijos de ciclos -- y se reproducen sobre `Sistema` en lote:
   `nb = nz` planos para el transporte (u, v con los gemelos y w aparte) y `nb = nz + 2`
   para el Poisson (parte real e imaginaria de los `nz/2 + 1` modos de Fourier), mas la
   `rfft`/`irfft` en z. La jerarquia se reconstruye cada paso, como en el solver.
2. **Construccion** (matrices, correccion diferida, fuentes de SA y transicion): es
   elemento a elemento, asi que su coste solo depende del numero de celdas. Se mide en una
   malla C 2D con las celdas del 3D: paso total menos lo que pasa dentro del multigrid.
   En 3D hay una componente y una direccion de flujo mas: se escala por `EXTRA_3D`.

No incluye el acoplamiento en z del suavizador del momento (los vecinos aB/aT van en el
lado derecho: un producto mas por barrido). Uso:

    PYTHONPATH=. python curvo3d/bench_fase0.py [nz ...]
"""

import json
import sys
import time

import numpy as np
import cupy as cp

from curvo import conveccion as cv
from curvo import malla as M
from curvo import multigrid as mg
from curvo import proyeccion as pr
from curvo.solver import Solver

RE, ALFA, DT = 1e5, 5.0, 2.5e-3
EXTRA_3D = 1.5          # 3 componentes y 3 direcciones de flujo frente a 2 y 2
PASOS_CASO = 16_000     # t* = 40 con dt = 2.5e-3


def _sync():
    cp.cuda.Stream.null.synchronize()


class Registro:
    """Envuelve `resolver`, `resolver_pcg` y `jerarquia` donde los usa el solver: cronometra
    lo que pasa dentro y, si `grabar`, guarda las llamadas del paso."""

    def __init__(self):
        self.t = 0.0
        self.grabar = False
        self.llamadas = []
        self._orig = (cv.resolver, cv.jerarquia, pr.resolver_pcg, pr.jerarquia)
        cv.resolver = self._envolver(self._orig[0], "mg")
        cv.jerarquia = self._envolver(self._orig[1], None)
        pr.resolver_pcg = self._envolver(self._orig[2], "pcg")
        pr.jerarquia = self._envolver(self._orig[3], None)

    def _envolver(self, f, tipo):
        def g(A, *a, **k):
            _sync()
            t0 = time.perf_counter()
            r = f(A, *a, **k)
            _sync()
            self.t += time.perf_counter() - t0
            if self.grabar and tipo is not None:
                x = a[0] if a else k.get("phi")
                self.llamadas.append(dict(tipo=tipo, A=A, forma=x.shape,
                                          pre=k.get("pre", 2), post=k.get("post", 2),
                                          fijos=r[1]["vciclos"]))
            return r
        return g

    def quitar(self):
        cv.resolver, cv.jerarquia, pr.resolver_pcg, pr.jerarquia = self._orig


def solver(malla_kw):
    px, py = M.leer_dat("profiles/NACA_0012_sharp")
    X, Y, info = M.generar_c(px, py, **malla_kw)
    s = Solver(X, Y, info, nu=1.0 / RE, alfa=ALFA, dt=DT, xp=cp, dtype=np.float32,
               turbulento=True, transicion="gamma_retheta", tu_inf=0.0701)
    return s, (X.shape[0] - 1) * (X.shape[1] - 1)


def asentar(s, pasos):
    """Pasos comprobados para que `fijos` tenga los conteos, y salto al regimen de conteo
    fijo (sin bajar residuos a la CPU) como en una corrida larga."""
    for _ in range(pasos):
        s.paso()
    s.paso_n = max(s.paso_n, 201)


def medir_paso(s, reg, n):
    _sync()
    reg.t = 0.0
    t0 = time.perf_counter()
    for _ in range(n):
        if s.paso_n % s.recalibrar == 0:
            s.paso_n += 1
        s.paso()
    _sync()
    total = (time.perf_counter() - t0) / n
    return total, reg.t / n


def _lote(A, nb):
    pila = lambda a: cp.ascontiguousarray(cp.broadcast_to(a, (nb,) + a.shape))  # noqa: E731
    return mg.Sistema(pila(A.aP), pila(A.aW), pila(A.aE), pila(A.aS), pila(A.aN),
                      pila(A.b), None if A.aC is None else pila(A.aC),
                      activo=A._activo, xi=A.xi)


def solves_en_lote(llamadas, nz, n=5):
    """ms de los solves de un paso 3D y memoria del pool."""
    nb_p = nz + 2
    rng = np.random.default_rng(0)
    preparadas = []
    for c in llamadas:
        nb = nb_p if c["tipo"] == "pcg" else nz
        L = _lote(c["A"], nb)
        L.b = cp.asarray(rng.standard_normal(c["forma"][:-2] + (nb,) + c["forma"][-2:]),
                         dtype=c["A"].aP.dtype)
        preparadas.append((c, L))
        if c["tipo"] == "mg" and len(c["forma"]) == 3:      # u, v -> falta w
            Lw = _lote(c["A"], nb)
            Lw.b = L.b[0].copy()
            preparadas.append((dict(c, forma=c["forma"][1:]), Lw))
    tipo = llamadas[0]["A"].aP.dtype
    campo = cp.asarray(rng.standard_normal((nz,) + llamadas[0]["forma"][-2:]), dtype=tipo)

    def un_paso():
        hechas = {}
        for c, L in preparadas:
            if c["tipo"] == "pcg":
                if "pcg" not in hechas:                       # jerarquia fija: una vez
                    hechas["pcg"] = mg.jerarquia(L)
                f = cp.fft.rfft(campo, axis=0)
                mg.resolver_pcg(L, None, niveles=hechas["pcg"], fijos=c["fijos"])
                cp.fft.irfft(f, n=nz, axis=0)
            else:
                clave = id(c["A"])                           # u, v y w comparten matriz
                if clave not in hechas:                      # matriz nueva cada paso
                    hechas[clave] = mg.jerarquia(L)
                x = cp.zeros_like(L.b)
                mg.resolver(L, x, niveles=hechas[clave], pre=c["pre"], post=c["post"],
                            fijos=c["fijos"])

    un_paso()
    _sync()
    t0 = time.perf_counter()
    for _ in range(n):
        un_paso()
    _sync()
    return (time.perf_counter() - t0) / n, cp.get_default_memory_pool().total_bytes()


def malla_de(celdas_obj, base):
    """kwargs de `generar_c` que dan ~`celdas_obj` celdas: mas puntos en superficie y
    estela, y crecimiento menor (mas capas)."""
    f = np.sqrt(celdas_obj / base)
    return dict(M.malla_para_re(RE), n_sup=int(M.N_SUPERFICIE * f),
                n_estela=int(M.N_ESTELA * f), crecimiento=1.0 + (M.CRECIMIENTO - 1.0) / f)


def main(nzs):
    dev = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"].decode()
    reg = Registro()
    s, n2d = solver(M.malla_para_re(RE))
    asentar(s, 300)
    t2d, ts2d = medir_paso(s, reg, 40)
    reg.grabar, reg.llamadas = True, []
    s.paso()
    reg.grabar = False
    llamadas = reg.llamadas
    print([(c["tipo"], c["forma"], c["fijos"]) for c in llamadas], flush=True)
    print("%s | 2D %d celdas: %.1f ms/paso (solves %.1f) | %d llamadas al multigrid"
          % (dev, n2d, 1e3 * t2d, 1e3 * ts2d, len(llamadas)), flush=True)
    del s
    out = dict(gpu=dev, celdas_2d=n2d, ms_2d=1e3 * t2d, filas=[])
    for nz in nzs:
        cp.get_default_memory_pool().free_all_blocks()
        t_sol, mem_sol = solves_en_lote(llamadas, nz)
        cp.get_default_memory_pool().free_all_blocks()
        sb, nb = solver(malla_de(nz * n2d, n2d))
        asentar(sb, 3)
        tb, tsb = medir_paso(sb, reg, 8)
        mem_b = cp.get_default_memory_pool().total_bytes()
        del sb
        t_con = EXTRA_3D * (tb - tsb) * (nz * n2d) / nb
        paso = t_sol + t_con
        fila = dict(nz=nz, celdas=nz * n2d, ms_solves=1e3 * t_sol, ms_construccion=1e3 * t_con,
                    ms_paso=1e3 * paso, horas_caso=paso * PASOS_CASO / 3600,
                    gb_estimado=(mem_sol + EXTRA_3D * mem_b * nz * n2d / nb) / 2**30)
        out["filas"].append(fila)
        print("nz %3d  %.2fM celdas | solves %.0f ms + construccion %.0f ms = %.0f ms/paso"
              " | %.1f h por caso (t*=40) | ~%.1f GB"
              % (nz, fila["celdas"] / 1e6, fila["ms_solves"], fila["ms_construccion"],
                 fila["ms_paso"], fila["horas_caso"], fila["gb_estimado"]), flush=True)
    reg.quitar()
    return out


if __name__ == "__main__":
    nzs = [int(a) for a in sys.argv[1:]] or [16, 32, 64]
    r = main(nzs)
    print(json.dumps(r))
