import numpy as np

from curvo.malla import calidad
from curvo.malla_o import generar_o


def test_cilindro_malla_o_valida_y_cerrada():
    t = np.linspace(0, 2 * np.pi, 200, endpoint=False)          # antihorario, como Selig
    X, Y, info = generar_o(0.5 * np.cos(t), 0.5 * np.sin(t), dn_pared=1e-4, n_sup=128)
    q = calidad(X, Y, perfil=info)
    assert q["valida"] and q["j_negativos"] == 0
    assert np.allclose(X[:, 0], X[:, -1]) and np.allclose(Y[:, 0], Y[:, -1])
    r = np.hypot(X[-1], Y[-1])
    assert r.min() > 7.0                       # llega al campo lejano por todas partes


def _cilindro(n=64):
    t = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    return generar_o(0.5 * np.cos(t), 0.5 * np.sin(t), dn_pared=5e-3, n_sup=n,
                     distancia_lejos=10.0)


def test_arranque_potencial_cilindro():
    """La proyeccion de arranque en O da el potencial: |u| de pared -> 2 U_inf."""
    from curvo.solver import Solver
    X, Y, info = _cilindro()
    s = Solver(X, Y, info, nu=1.0 / 40)
    assert s.divergencia() < 1e-9
    assert abs(float(np.hypot(s.u[0], s.v[0]).max()) - 2.0) < 0.03
    assert abs(float(s.u[0].min())) < 0.05          # remansos delante y detras


def test_costura_invariante():
    """Mover la costura (rodar las columnas) no cambia la fisica."""
    from curvo.solver import Solver
    X, Y, info = _cilindro()
    k = 10
    Xr = np.hstack([np.roll(X[:, :-1], k, axis=1), np.roll(X[:, :-1], k, axis=1)[:, :1]])
    Yr = np.hstack([np.roll(Y[:, :-1], k, axis=1), np.roll(Y[:, :-1], k, axis=1)[:, :1]])
    res = []
    for x, y in ((X, Y), (Xr, Yr)):
        s = Solver(x, y, info, nu=1.0 / 40, dt=0.02)
        for _ in range(20):
            s.paso()
        res.append((s.coeficientes(), np.roll(s.u, k if x is X else 0, axis=1)))
    (c0, u0), (c1, u1) = res
    assert np.allclose(c0, c1, rtol=1e-10, atol=1e-12), (c0, c1)
    assert np.abs(u0 - u1).max() < 1e-12            # medido: 2e-15
