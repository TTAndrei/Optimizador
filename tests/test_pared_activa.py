import numpy as np

from curvo import pared_activa as pa
from curvo.fuerzas import geometria_pared
from curvo.malla_o import generar_o
from curvo.solver import Solver


def _cilindro(n=64):
    t = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    return generar_o(0.5 * np.cos(t), 0.5 * np.sin(t), dn_pared=5e-3, n_sup=n,
                     distancia_lejos=10.0)


def test_fuente_radial_analitica():
    """Cilindro que sopla en fluido en reposo. El arranque (proyeccion del soplado)
    tiene que dar el potencial u_r = Q/(2 pi r); marchando, el caudal sale entero por
    el borde lejano. Mas alla del arranque el error lo pone la salida de gradiente
    nulo (u_r cae como 1/r), no la pared: 0.1 % en el paso 0, 4 % en r 5-9 a t = 4."""
    X, Y, info = _cilindro()
    s = Solver(X, Y, info, nu=1.0 / 40, u_inf=0.0)
    vn = 0.1
    s = Solver(X, Y, info, nu=1.0 / 40, u_inf=0.0, dt=2e-2, pared=pa.normal(s.met, info, vn))
    Q = vn * np.pi                                    # 2 pi R vn con R = 0.5
    r = np.hypot(s.met.xc, s.met.yc)
    ur = (s.u * s.met.xc + s.v * s.met.yc) / r
    m = (r > 1.0) & (r < 9.0)
    assert np.abs(ur[m] * 2 * np.pi * r[m] / Q - 1.0).max() < 0.005
    for _ in range(20):
        s.paso()
    Qw = vn * geometria_pared(s.met, info)["ds"].sum()   # el poligono, no 2 pi R
    assert abs(float(s.m_eta[0].sum()) - Qw) < 1e-9 * Qw
    assert abs(float(s.m_eta[-1].sum()) - Qw) < 1e-6 * Qw
    assert s.divergencia() < 1e-6


def test_ventilador_conserva_masa_y_fuerza_de_chorro():
    """Q_in = Q_out: divergencia nula y el chorro trasero empuja hacia delante."""
    X, Y, info = _cilindro()
    s0 = Solver(X, Y, info, nu=1.0 / 40, dt=1e-2)
    g = geometria_pared(s0.met, info)
    sel_in = g["ny"] < -0.9                          # abajo
    sel_out = g["nx"] > 0.9                          # detras
    Q = 0.05
    pared = pa.ventilador(s0.met, info, sel_in, sel_out, Q)
    assert abs(pa.caudal(s0.met, info, pared, sel_in) + Q) < 1e-12
    assert abs(pa.caudal(s0.met, info, pared, sel_out) - Q) < 1e-12
    s = Solver(X, Y, info, nu=1.0 / 40, dt=1e-2, pared=pared)
    for _ in range(50):
        s.paso()
    assert s.divergencia() < 1e-6                    # PCG en la O, no LU
    from curvo import fuerzas as fz
    f = fz.fuerzas(s.met, s.u, s.v, s.p, info, s.nu, bc=s.bc_u, bc_v=s.bc_v)
    vj = Q / g["ds"][sel_out].sum()
    assert f["F_chorro"][0] < 0.0                    # empuje hacia -x
    assert abs(f["F_chorro"][0] + vj * Q) < 0.05 * vj * Q


def test_giro_tangencial_e_impermeable():
    X, Y, info = _cilindro()
    s0 = Solver(X, Y, info, nu=1.0 / 40)
    u, v = pa.giro(s0.met, info, 2.0, (0.0, 0.0))
    g = geometria_pared(s0.met, info)
    from curvo.fuerzas import _celdas_perfil
    c = _celdas_perfil(info)
    u, v = u[c], v[c]
    assert np.allclose(np.hypot(u, v), 2.0 * np.hypot(g["x"], g["y"]))
    # los puntos remuestreados no caen exactos en el circulo: 5e-4 de 1
    assert np.abs(u * g["nx"] + v * g["ny"]).max() < 2e-3


def test_fuente_de_masa_en_volumen():
    """Q repartido en la primera fila de celdas del cilindro: fuera, u_r = Q/(2 pi r),
    y lo que sale por el borde lejano es Q."""
    X, Y, info = _cilindro()
    Q = 0.1 * np.pi

    def anillo(s):
        q = s.xp.zeros_like(s.met.J)
        q[0] = Q * s.met.J[0] / s.met.J[0].sum()
        return q

    s = Solver(X, Y, info, nu=1.0 / 40, u_inf=0.0, dt=2e-2, fuente_masa=anillo)
    for _ in range(100):
        s.paso()
    assert s.divergencia() < 1e-6
    assert abs(float(s.m_eta[-1].sum()) - Q) < 1e-6 * Q
    r = np.hypot(s.met.xc, s.met.yc)
    ur = (s.u * s.met.xc + s.v * s.met.yc) / r
    m = (r > 1.0) & (r < 5.0)
    assert np.abs(ur[m] * 2 * np.pi * r[m] / Q - 1.0).max() < 0.03


def test_fuga_lateral_ancho_infinito_es_2d():
    from curvo.malla_suelo import generar_suelo
    t = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    X, Y, info = generar_suelo(0.5 * np.cos(t), 0.5 * np.sin(t), -0.7, dn_pared=2e-3,
                               entrada=8.0, salida=8.0, techo=8.0, n_lado=48)
    s = Solver(X, Y, info, nu=1.0 / 40, dt=1e-2)
    f = pa.fuga_lateral(s.met, info, np.inf)
    assert int(f.mascara.sum()) > 0
    assert float(np.abs(f(s)).max()) == 0.0
