"""El CUDA Graph del paso da lo mismo que kernel a kernel, tambien si se tocan
atributos a mitad de corrida (re-enlazar un array, cambiar dt o la corriente):
la huella de `Solver._huella` tiene que forzar la regrabacion."""

import os

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from curvo import malla as M                    # noqa: E402
from curvo import solver as S                   # noqa: E402

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

try:
    cp.cuda.runtime.getDeviceCount()
except cp.cuda.runtime.CUDARuntimeError:        # pragma: no cover
    pytest.skip("sin GPU", allow_module_level=True)


def pareja():
    px, py = M.leer_dat(os.path.join(RAIZ, "profiles", "NACA_0012_sharp"))
    X, Y, info = M.generar_c(px, py)
    kw = dict(nu=1e-5, alfa=5.0, dt=2.5e-3, xp=cp, dtype=np.float32, turbulento=True, transicion="none")
    con, sin = S.Solver(X, Y, info, **kw), S.Solver(X, Y, info, **kw)
    sin._grafos = None                          # kernel a kernel
    return con, sin


def avanzar(ss, n):
    for _ in range(n):
        for s in ss:
            s.paso()


@pytest.mark.skipif(not S.GRAFO, reason="CURVO_GRAFO=0")
def test_grafo_sigue_los_cambios_de_atributos():
    con, sin = pareja()
    avanzar((con, sin), S.ARRANQUE + 20)
    assert con._grafos, "no llego a grabar"
    for s in (con, sin):
        s.dt *= 0.5                             # escalar grabado en el grafo
        a = np.radians(7.0)
        s.U, s.V = float(np.cos(a)), float(np.sin(a))
    avanzar((con, sin), 20)
    for s in (con, sin):                        # array re-enlazado fuera del estado
        s.rx_dummy = cp.zeros(3)
        s.bc_u = dict(s.bc_u)
    avanzar((con, sin), 20)
    for k in ("u", "v", "p", "nu_tilde"):
        assert float(cp.abs(getattr(con, k) - getattr(sin, k)).max()) == 0.0, k
