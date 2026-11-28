import numpy as np

from curvo.chimera import Chimera, pesos
from curvo.malla_o import generar_o
from curvo.solver import Solver


def test_pesos_exactos_en_lineal():
    rng = np.random.default_rng(0)
    xd, yd = rng.uniform(0, 1, 400), rng.uniform(0, 1, 400)
    xq, yq = rng.uniform(0.2, 0.8, 50), rng.uniform(0.2, 0.8, 50)
    W = pesos(xd, yd, np.ones(400, bool), xq, yq)
    f = lambda x, y: 2 * x - 3 * y + 1      # noqa: E731
    assert np.allclose(W @ f(xd, yd), f(xq, yq))
    assert np.allclose(np.asarray(W.sum(1)).ravel(), 1.0)


def _par(dy=6.0):
    t = np.linspace(0, 2 * np.pi, 401)
    XA, YA, iA = generar_o(0.5 * np.cos(t), 0.5 * np.sin(t), dn_pared=1e-2, n_sup=128,
                           distancia_lejos=20.0)
    XB, YB, iB = generar_o(0.5 * np.cos(t), 0.5 * np.sin(t) + dy, dn_pared=1e-2, n_sup=64,
                           distancia_lejos=2.0)
    kw = dict(nu=1 / 40.0, dt=1e-2, presion_directa=True)
    return Solver(XA, YA, iA, **kw), Solver(XB, YB, iB, **kw)


def test_agujero_franja_y_paso():
    a, b = _par()
    ch = Chimera([a, b])
    t = ch.tipo[0]
    assert (t == 2).sum() > 0 and (t == 1).sum() > 0
    assert (t[0] == 0).all()                         # la pared de A no se toca
    assert (ch.tipo[1][-2:] == 1).all() and (ch.tipo[1][:-2] == 0).all()
    for _ in range(20):
        ch.paso()
    assert all(d < 1e-8 for d in ch.desequilibrio())
    assert np.isfinite(a.u).all() and np.isfinite(b.u).all()


def test_una_malla_paso_igual():
    """`paso` partido en predictor/corrector: lo mismo que antes, bit a bit."""
    a, _ = _par()
    a2, _ = _par()
    for _ in range(5):
        a.paso()
        e = a2._predictor()
        from curvo import proyeccion as pr
        a2.m_xi, a2.m_eta, phi, info = pr.proyectar(
            a2.met, e["mx"], e["me"], dt=a2.dt, bc=a2.bc_p, corte=a2.corte,
            correcciones=a2.correcciones_p, sis=a2.sis_p, fijos=e["fijos"]["presion"],
            directo=a2.directo, fuente=a2.q)
        a2._corrector(e, phi, info)
    assert np.array_equal(a.u, a2.u) and np.array_equal(a.p, a2.p)


# ---- componente que gira -------------------------------------------------
def _naca0012(n=81):
    b = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n)))
    yt = 0.6 * (0.2969 * np.sqrt(b) - 0.1260 * b - 0.3516 * b**2 + 0.2843 * b**3 - 0.1036 * b**4)
    return np.r_[b[::-1], b[1:]], np.r_[yt[::-1], -yt[1:]]


def _perfil_y_flap(ley=None):
    from curvo.malla import generar_c
    px, py = _naca0012()
    X0, Y0, i0 = generar_c(px, py, n_sup=120, n_estela=40, distancia_lejos=6.0, x_out=5.0,
                           dn_pared=4e-3, dn_max=0.05)
    X1, Y1, i1 = generar_c(px, py, n_sup=80, n_estela=24, distancia_lejos=1.0, x_out=1.5,
                           dn_pared=4e-3)
    X1, Y1 = 1.1 + 0.4 * X1, -0.06 + 0.4 * Y1          # flap de cuerda 0.4 detras
    kw = dict(nu=1e-3, dt=5e-3, presion_directa=True)
    piv = (1.1 + 0.4 * 0.25, -0.06)
    b = (Solver(X1, Y1, i1, cabeceo=ley, pivote=piv, **kw) if ley is not None
         else Solver(X1, Y1, i1, **kw))
    return Solver(X0, Y0, i0, **kw), b


def test_marcos_ida_y_vuelta():
    from curvo.chimera import a_componente, a_fondo, girar
    rng = np.random.default_rng(1)
    x, y, u, v = rng.normal(size=(4, 50))
    P, d, om = (0.3, -0.1), 0.4, -0.7
    xr, yr = girar(*girar(x, y, P, d), P, -d)
    assert np.allclose(xr, x) and np.allclose(yr, y)
    ur, vr = a_componente(*a_fondo(u, v, x, y, P, d, om), x, y, P, d, om)
    assert np.allclose(ur, u) and np.allclose(vr, v)
    # un punto quieto en el componente se mueve en el fondo con Omega x r
    uf, vf = a_fondo(0.0 * u, 0.0 * v, x, y, P, d, om)
    assert np.allclose(uf, -om * (y - P[1])) and np.allclose(vf, om * (x - P[0]))


def test_movil_con_delta_cero_igual_que_fija():
    a, b = _perfil_y_flap()
    a2, b2 = _perfil_y_flap(lambda t: (0.0, 0.0, 0.0))
    ch, ch2 = Chimera([a, b]), Chimera([a2, b2])
    ch2.umbral = -1.0                                 # re-corta en cada paso aunque no gire
    assert ch2.movil == {1}
    for _ in range(4):
        ch.paso()
        ch2.paso()
    assert ch2.n_cortes == 5
    for x, y in ((a, a2), (b, b2)):
        assert np.array_equal(x.u, y.u) and np.array_equal(x.p, y.p)


def test_flap_que_gira_recorta_sin_huerfanos():
    from curvo.cabeceo import rampa
    a, b = _perfil_y_flap(rampa(0.0, -10.0, 0.05))
    ch = Chimera([a, b], umbral=0.5)
    t0 = [x.copy() for x in ch.tipo]
    for _ in range(12):
        ch.paso()
    assert ch.sueltos_max <= 0.05
    assert any((x != y).any() for x, y in zip(t0, ch.tipo))      # el corte se ha movido
    assert np.isfinite(a.u).all() and np.isfinite(b.u).all()
    assert max(ch.desequilibrio()) < 1e-8


def test_componentes_que_se_solapan_entre_si():
    """Dos componentes con los anillos pisandose: cada uno toma su franja de la malla con la pared mas
    cerca (tambien del otro componente), el cuerpo del otro es agujero y el acople avanza estable."""
    t = np.linspace(0, 2 * np.pi, 401)
    XA, YA, iA = generar_o(0.5 * np.cos(t), 0.5 * np.sin(t), dn_pared=1e-2, n_sup=128, distancia_lejos=20.0)
    kw = dict(nu=1 / 40.0, dt=1e-2, presion_directa=True)
    comps = []
    for x0 in (-0.7, 0.7):                      # separados 1.4 D, mallas de 2 D: se pisan
        X, Y, i = generar_o(x0 + 0.5 * np.cos(t), 6.0 + 0.5 * np.sin(t), dn_pared=1e-2, n_sup=64,
                            distancia_lejos=2.0)
        comps.append(Solver(X, Y, i, **kw))
    ch = Chimera([Solver(XA, YA, iA, **kw)] + comps)
    cruzados = [(g, h) for g, _, h, _, _ in ch.enlaces if g and h]
    assert (1, 2) in cruzados and (2, 1) in cruzados
    for g, otro in ((1, 2), (2, 1)):
        xc, yc = ch.centros_en_fondo(g)
        dentro = np.hypot(np.ravel(xc) - (0.7 if otro == 2 else -0.7), np.ravel(yc) - 6.0) < 0.45
        assert dentro.any() and (ch.tipo[g].ravel()[dentro] == 2).all()
    for _ in range(20):
        ch.paso()
    assert all(d < 1e-8 for d in ch.desequilibrio())
    assert all(np.isfinite(x.u).all() for x in ch.s)
