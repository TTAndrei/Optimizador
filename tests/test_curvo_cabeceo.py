"""Cabeceo prescrito: leyes, regresion, invariancia y conservacion geometrica."""
import os

import numpy as np
import pytest

from curvo import cabeceo as cb
from curvo import fuerzas as fz
from curvo import malla as M
from curvo import operadores as op
from curvo.metrica import Metrica
from curvo.solver import Solver

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def gruesa():
    px, py = M.leer_dat(os.path.join(RAIZ, "profiles", "NACA_0012_sharp"))
    return M.generar_c(px, py, n_sup=60, n_estela=40, dn_pared=2e-3,
                       n_capas_pared=0, distancia_lejos=6.0, x_out=6.0)


def _pivote(X, Y, info):
    g = fz.geometria_pared(Metrica(X, Y), info)
    return g["x"].min() + 0.25 * g["cuerda"], 0.0


def _girar(X, Y, theta, x0, y0):
    """Gira la malla `theta` grados a encabritar (horario) alrededor de (x0, y0)."""
    c, s = np.cos(np.radians(-theta)), np.sin(np.radians(-theta))
    dx, dy = X - x0, Y - y0
    return x0 + c * dx - s * dy, y0 + s * dx + c * dy


@pytest.mark.parametrize("ley", [cb.rampa(1.0, 7.0, 2.0, t0=0.5),
                                 cb.seno(4.0, 2.0, 0.3, t0=0.5)])
def test_las_derivadas_de_las_leyes_son_las_del_angulo(ley):
    h = 1e-5
    for t in (0.7, 1.3, 2.1):
        a_m, a_p = ley(t - h)[0], ley(t + h)[0]
        _, d1, d2 = ley(t)
        assert np.radians(a_p - a_m) / (2 * h) == pytest.approx(d1, rel=1e-6)
        assert (ley(t + h)[1] - ley(t - h)[1]) / (2 * h) == pytest.approx(d2, rel=1e-5)
    assert ley(0.0) == (ley(0.5)[0], 0.0, 0.0)


def test_la_rampa_llega_y_se_queda():
    ley = cb.rampa(2.0, 6.0, 1.5, t0=1.0)
    assert ley(1.0)[0] == 2.0 and ley(2.5)[0] == 6.0 and ley(9.0) == (6.0, 0.0, 0.0)
    assert ley(1.75)[0] == pytest.approx(4.0)


def test_sin_velocidad_angular_es_el_solver_de_siempre(gruesa):
    X, Y, info = gruesa
    a = Solver(X, Y, info, nu=1e-3, alfa=5.0, dt=5e-3, turbulento=True)
    b = Solver(X, Y, info, nu=1e-3, dt=5e-3, turbulento=True,
               cabeceo=cb.rampa(5.0, 5.0, 1.0))
    for _ in range(5):
        a.paso()
        b.paso()
    for n in ("u", "v", "p", "m_xi", "m_eta", "nu_tilde"):
        assert np.array_equal(getattr(a, n), getattr(b, n)), n


def test_girar_el_perfil_es_girar_la_corriente(gruesa):
    X, Y, info = gruesa
    theta = 4.0
    x0, y0 = _pivote(X, Y, info)
    Xr, Yr = _girar(X, Y, theta, x0, y0)
    a = Solver(X, Y, info, nu=1e-3, alfa=theta, dt=5e-3)
    b = Solver(Xr, Yr, info, nu=1e-3, alfa=0.0, dt=5e-3)
    # El arranque es lineal (proyeccion del potencial): girado, el mismo campo.
    c, s = np.cos(np.radians(-theta)), np.sin(np.radians(-theta))
    assert np.abs(c * a.u - s * a.v - b.u).max() < 1e-12
    assert np.abs(s * a.u + c * a.v - b.v).max() < 1e-12
    for _ in range(20):
        a.paso()
        b.paso()
    fa = fz.fuerzas(a.met, a.u, a.v, a.p, info, a.nu, alfa=theta, bc=a.bc_u)
    fb = fz.fuerzas(b.met, b.u, b.v, b.p, info, b.nu, alfa=0.0, bc=b.bc_u)
    # `fuerzas` mide la cuerda como la extension en x, que en la malla girada
    # es la proyeccion: se adimensionaliza con la cuerda verdadera.
    # Tras los pasos ya no es redondeo: el limitador de Van Leer actua sobre las
    # componentes cartesianas de la velocidad, y eso no es invariante bajo giro.
    # Es error de truncacion del esquema (sin el limitador baja x20); en esta
    # malla gruesa es del 0.26 % en Cl.
    r = fb["cuerda"] / fa["cuerda"]
    for k in ("Cl", "Cd"):
        assert abs(fb[k] * r - fa[k]) < 5e-3 * abs(fa[k]), k


def test_la_conservacion_geometrica_con_la_malla_girada_y_en_movimiento(gruesa):
    X, Y, info = gruesa
    x0, y0 = _pivote(X, Y, info)
    Xr, Yr = _girar(X, Y, 7.0, x0, y0)
    met = Metrica(Xr, Yr)
    mu_xi, mu_eta = met.flujo_uniforme(np.cos(0.3), np.sin(0.3))
    mr_xi, mr_eta = met.flujo_rotacion(0.37, x0, y0)
    esc = np.abs(mu_xi).max()
    assert np.abs(op.divergencia(mu_xi, mu_eta)).max() < 1e-14 * esc
    assert np.abs(op.divergencia(mr_xi, mr_eta)).max() < 1e-14 * esc
    assert np.abs(op.divergencia(mu_xi - mr_xi, mu_eta - mr_eta)).max() < 1e-14 * esc

    # El flujo de rotacion por dt es el area barrida por la cara al girar.
    dt, om = 1e-3, 0.37
    X1, Y1 = _girar(Xr, Yr, -np.degrees(om * dt), x0, y0)
    xa, ya, xb, yb = Xr[-1, :-1], Yr[-1, :-1], Xr[-1, 1:], Yr[-1, 1:]
    xc, yc, xd, yd = X1[-1, 1:], Y1[-1, 1:], X1[-1, :-1], Y1[-1, :-1]
    barrida = 0.5 * ((xa - xc) * (yb - yd) - (xb - xd) * (ya - yc))
    assert np.allclose(mr_eta[-1] * dt, barrida, rtol=1e-5, atol=1e-14)


def test_cabeceando_la_divergencia_sigue_en_el_ruido(gruesa):
    X, Y, info = gruesa
    s = Solver(X, Y, info, nu=1e-3, dt=5e-3, turbulento=True,
               cabeceo=cb.seno(4.0, 5.0, 0.2))
    fijo = Solver(X, Y, info, nu=1e-3, alfa=4.0, dt=5e-3, turbulento=True)
    alfas = []
    for _ in range(20):
        s.paso()
        fijo.paso()
        alfas.append(s.alfa)
    assert np.ptp(alfas) > 0.5
    assert s.divergencia() < 3.0 * fijo.divergencia()
    assert np.isfinite(s.coeficientes()).all()
