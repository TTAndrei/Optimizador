import numpy as np
import pytest

from curvo import operadores as op
from curvo.malla_o import generar_o
from curvo.metrica import Metrica
from curvo.solver import Solver


def _esfera(n=64):
    t = np.linspace(0, 2 * np.pi, 401)          # cerrado: vertice en theta = 0 y pi
    return generar_o(0.5 * np.cos(t), 0.5 * np.sin(t), dn_pared=5e-3, n_sup=n,
                     distancia_lejos=10.0)


def test_metrica_axisim_gcl_y_aro():
    """Corriente uniforme en x sin divergencia; la suma de r n_y por celda es el area
    plana (con signo de la mitad): es lo que cuadra la presion del aro."""
    X, Y, _ = _esfera()
    m = Metrica(X, Y, periodico=True, axisim=True)
    assert np.abs(op.divergencia(*m.flujo_uniforme(1.0, 0.0))).max() < 1e-12
    d = op.divergencia(m.Sy_xi, m.Sy_eta)
    assert np.abs(d - m.signo_y * m.J2).max() < 1e-10
    # p uniforme no empuja: gradiente nulo pese al aro
    gx, gy = op.gradiente(m, np.ones_like(m.J))
    assert np.abs(gx).max() < 1e-10 and np.abs(gy).max() < 1e-9


def test_celda_que_cruza_el_eje_se_rechaza():
    t = np.linspace(0, 2 * np.pi, 400, endpoint=False) + 0.01
    X, Y, _ = generar_o(0.5 * np.cos(t), 0.5 * np.sin(t), dn_pared=5e-3, n_sup=64,
                        distancia_lejos=10.0)
    with pytest.raises(ValueError, match="cruzan el eje"):
        Metrica(X, Y, periodico=True, axisim=True)


def test_esfera_potencial():
    """El arranque es el flujo potencial: en el ecuador u = 1.5 U (cilindro: 2)."""
    X, Y, info = _esfera(128)
    s = Solver(X, Y, info, nu=1e-2, dt=5e-3, axisim=True, presion_directa=True)
    xc, yc = s.met.xc[0], s.met.yc[0]
    th = np.arctan2(np.abs(yc), -xc)
    k = np.argsort(np.abs(th - np.pi / 2))[:2]
    assert np.allclose(np.hypot(s.u[0], s.v[0])[k], 1.5, rtol=0.01)
    assert s.divergencia() < 1e-9
