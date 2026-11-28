"""Solver compresible: preservacion de corriente libre, conservacion, Sod y lineas DPLR."""
import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from curvo import compresible as C  # noqa: E402

G = C.GAMMA


def _rect(nx, ny, lx=1.0, ly=1.0, onda=0.0):
    x, y = np.meshgrid(np.linspace(0, lx, nx + 1), np.linspace(0, ly, ny + 1))
    return x + onda * np.sin(2 * y) * np.sin(3 * x), y + onda * np.sin(2 * x)


def sod_exacto(x, t, x0=0.5, L=(1.0, 0.0, 1.0), R=(0.125, 0.0, 0.1)):
    """Solucion exacta del problema de Riemann (Toro, cap. 4). Devuelve rho, u, p."""
    rl, ul, pl = L
    rr, ur, pr = R
    cl, cr = np.sqrt(G * pl / rl), np.sqrt(G * pr / rr)

    def f(p, rk, pk, ck):
        if p > pk:
            A, B = 2 / ((G + 1) * rk), (G - 1) / (G + 1) * pk
            return (p - pk) * np.sqrt(A / (p + B))
        return 2 * ck / (G - 1) * ((p / pk) ** ((G - 1) / (2 * G)) - 1)
    lo, hi = 1e-8, 10.0
    for _ in range(200):
        p = 0.5 * (lo + hi)
        if f(p, rl, pl, cl) + f(p, rr, pr, cr) + ur - ul > 0:
            hi = p
        else:
            lo = p
    us = 0.5 * (ul + ur) + 0.5 * (f(p, rr, pr, cr) - f(p, rl, pl, cl))
    s = (x - x0) / t
    rho, u, pp = np.empty_like(x), np.empty_like(x), np.empty_like(x)
    # izquierda: rarefaccion; derecha: choque (caso Sod)
    rsl = rl * (p / pl) ** (1 / G)
    csl = cl * (p / pl) ** ((G - 1) / (2 * G))
    rsr = rr * ((p / pr + (G - 1) / (G + 1)) / ((G - 1) / (G + 1) * p / pr + 1))
    sh = ur + cr * np.sqrt((G + 1) / (2 * G) * p / pr + (G - 1) / (2 * G))
    for n, si in enumerate(s):
        if si < ul - cl:
            rho[n], u[n], pp[n] = rl, ul, pl
        elif si < us - csl:
            uu = 2 / (G + 1) * (cl + (G - 1) / 2 * ul + si)
            cc = 2 / (G + 1) * (cl + (G - 1) / 2 * (ul - si))
            rho[n], u[n], pp[n] = rl * (cc / cl) ** (2 / (G - 1)), uu, pl * (cc / cl) ** (2 * G / (G - 1))
        elif si < us:
            rho[n], u[n], pp[n] = rsl, us, p
        elif si < sh:
            rho[n], u[n], pp[n] = rsr, us, p
        else:
            rho[n], u[n], pp[n] = rr, ur, pr
    return rho, u, pp


def _sod(nx, t=0.2):
    X, Y = _rect(nx, 4, ly=4.0 / nx)
    s = C.SolverCompresible(X, Y, mach=1.0, dtype=np.float64,
                            contorno=dict(sur=C.SIMETRIA, norte=C.SIMETRIA,
                                          oeste=C.EXTRAPOLA, este=C.EXTRAPOLA))
    xc = cp.asnumpy(s.met.xc[0])
    izq = cp.asarray(xc < 0.5)
    r = cp.where(izq, 1.0, 0.125)
    p = cp.where(izq, 1.0, 0.1)
    s.Q[:] = 0
    s.Q[0] = r
    s.Q[3] = p / (G - 1)
    tt = 0.0
    while tt < t - 1e-12:
        s._residuo()
        dt = min(0.5 * float((s.met.J / (2 * s.D)).min()) * 2, t - tt)
        Q0 = s.Q.copy()
        for a, b in ((1.0, 0.0), (0.25, 0.75), (2 / 3, 1 / 3)):
            s._residuo()
            s.Q = b * Q0 + a * (s.Q - dt * s.R / s.met.J)
        tt += dt
    rho = cp.asnumpy(s.Q[0, 1])
    return xc, rho


def test_corriente_libre_se_preserva():
    X, Y = _rect(60, 40, 3, 2, onda=0.1)
    for M in (0.8, 2.0):
        s = C.SolverCompresible(X, Y, mach=M, alfa=3, dtype=np.float64,
                                contorno=dict(sur=C.LEJANO))
        s._residuo()
        assert float(cp.abs(s.R).max()) < 1e-12


def test_conservacion_interior():
    """Con todo periodico/simetria la suma de residuos es cero: lo que sale entra en la vecina."""
    X, Y = _rect(40, 30, onda=0.05)
    s = C.SolverCompresible(X, Y, mach=0.7, dtype=np.float64,
                            contorno=dict(sur=C.SIMETRIA, norte=C.SIMETRIA,
                                          oeste=C.SIMETRIA, este=C.SIMETRIA))
    rng = np.random.default_rng(0)
    s.Q[0] *= cp.asarray(1 + 0.1 * rng.random(s.Q[0].shape))
    s._residuo()
    tot = cp.asnumpy(s.R.sum(axis=(1, 2)))
    assert abs(tot[0]) < 1e-12 and abs(tot[3]) < 1e-12


def test_sod_converge_a_la_exacta():
    err = []
    for nx in (100, 200, 400):
        xc, rho = _sod(nx)
        ex, _, _ = sod_exacto(xc, 0.2)
        err.append(np.abs(rho - ex).mean())
    orden = np.log2(err[0] / err[1]), np.log2(err[1] / err[2])
    assert err[-1] < 4e-3
    assert min(orden) > 0.8, (err, orden)


def test_lineas_resuelven_el_tridiagonal():
    """Una sola linea (nx = 1) con la vecina xi en frontera: el DPLR es solve directo."""
    X, Y = _rect(1, 30, 0.1, 1.0)
    s = C.SolverCompresible(X, Y, mach=0.5, dtype=np.float64,
                            contorno=dict(sur=C.LEJANO, norte=C.LEJANO,
                                          oeste=C.LEJANO, este=C.LEJANO))
    rng = np.random.default_rng(1)
    s.Q *= cp.asarray(1 + 0.05 * rng.random(s.Q.shape))
    s._residuo(cfl=3.0)
    s.barridos = 1
    s._implicito = s._implicito  # noqa: B018
    m = s.met
    Q0 = s.Q.copy()
    s._implicito(3.0)
    s.Q = Q0
    s._residuo(cfl=3.0)
    # matriz densa con los mismos bloques, montada en numpy
    ny = s.ny
    W = cp.asnumpy(s.W[:, 2:-2, 2])
    Sxe, Sye = cp.asnumpy(m.Sx_eta[:, 0]), cp.asnumpy(m.Sy_eta[:, 0])
    le, D = cp.asnumpy(s.le[:, 0]), cp.asnumpy(s.D[:, 0])

    def jac(w, sx, sy):
        r, u, v, p = w
        vn, q2 = u * sx + v * sy, u * u + v * v
        ph, H = 0.5 * (G - 1) * q2, G / (G - 1) * p / r + 0.5 * q2
        return np.array([[0, sx, sy, 0],
                         [ph * sx - u * vn, vn - (G - 2) * u * sx, u * sy - (G - 1) * v * sx, (G - 1) * sx],
                         [ph * sy - v * vn, v * sx - (G - 1) * u * sy, vn - (G - 2) * v * sy, (G - 1) * sy],
                         [vn * (ph - H), H * sx - (G - 1) * u * vn, H * sy - (G - 1) * v * vn, G * vn]])
    A = np.zeros((4 * ny, 4 * ny))
    for j in range(ny):
        A[4 * j:4 * j + 4, 4 * j:4 * j + 4] = D[j] * np.eye(4)
        if j > 0:
            A[4 * j:4 * j + 4, 4 * j - 4:4 * j] = 0.5 * jac(W[:, j - 1], -Sxe[j], -Sye[j]) - le[j] * np.eye(4)
        if j < ny - 1:
            A[4 * j:4 * j + 4, 4 * j + 4:4 * j + 8] = 0.5 * jac(W[:, j + 1], Sxe[j + 1], Sye[j + 1]) - le[j + 1] * np.eye(4)
    b = -cp.asnumpy(s.R[:, :, 0]).T.ravel()
    x = np.linalg.solve(A, b)
    assert np.allclose(cp.asnumpy(s.dQ[:, :, 0]).T.ravel(), x, rtol=1e-10, atol=1e-14)


def test_corriente_libre_viscosa():
    """Con viscosidad y Sutherland, el campo uniforme sigue sin residuo (gradientes nulos)."""
    X, Y = _rect(60, 40, 3, 2, onda=0.1)
    s = C.SolverCompresible(X, Y, mach=0.8, re=1e5, alfa=3, dtype=np.float64,
                            contorno=dict(sur=C.LEJANO))
    s._residuo()
    assert float(cp.abs(s.R).max()) < 1e-12


def test_sa_placa_plana_tmr():
    """Placa plana ZPG del NASA TMR (M 0.2, Re 5e6): Cf(x = 0.97) SA = 0.00271."""
    dn, ny, crec = 3e-6, 150, 1.08
    x = np.concatenate([np.linspace(-0.33, 0, 34)[:-1], 2 * np.linspace(0, 1, 170) ** 1.5])
    X, Y = np.meshgrid(x, dn * (crec ** np.arange(ny + 1) - 1) / (crec - 1))
    xc = 0.5 * (x[1:] + x[:-1])
    s = C.SolverCompresible(X, Y, mach=0.2, re=5e6, turbulento=True,
                            contorno=dict(sur=np.where(xc < 0, C.SIMETRIA, C.PARED),
                                          norte=C.LEJANO, oeste=C.LEJANO, este=C.LEJANO))
    for _ in range(2000):
        s.paso()
    w = s.pared()
    cf = w["cf"][np.argmin(abs(xc - 0.97))]
    assert abs(cf / 0.00271 - 1) < 0.02
    assert w["y_mas"][xc > 0.01].max() < 1


def test_sa_urans_con_dt_grande_da_el_estacionario():
    """URANS-SA (tiempo dual) con dt -> infinito es el estacionario; con dt pequeno, una
    perturbacion de nu_tilde decae paso a paso (signo del termino temporal)."""
    dn, ny, crec = 3e-6, 150, 1.08
    x = np.concatenate([np.linspace(-0.33, 0, 34)[:-1], 2 * np.linspace(0, 1, 170) ** 1.5])
    X, Y = np.meshgrid(x, dn * (crec ** np.arange(ny + 1) - 1) / (crec - 1))
    xc = 0.5 * (x[1:] + x[:-1])
    kw = dict(mach=0.2, re=5e6, turbulento=True,
              contorno=dict(sur=np.where(xc < 0, C.SIMETRIA, C.PARED), norte=C.LEJANO,
                            oeste=C.LEJANO, este=C.LEJANO))
    s = C.SolverCompresible(X, Y, **kw)
    for _ in range(2000):
        s.paso()
    u = C.SolverCompresible(X, Y, dt=1e4, internas=25, **kw)
    for _ in range(80):
        u.paso()
    i = np.argmin(abs(xc - 0.97))
    assert abs(u.pared()["cf"][i] / s.pared()["cf"][i] - 1) < 5e-3
    v = C.SolverCompresible(X, Y, dt=0.02, internas=25, **kw)
    v.Q[...] = u.Q
    v.NT[...] = u.NT
    ref = u.NT[2:-2, 2:-2].copy()
    v.NT[2:-2, 2:-2] *= 1.3
    v.primitivas(); v._fantasmas_mean(); v._mut()
    err = [float(cp.abs(v.NT[2:-2, 2:-2] - ref).max())]
    for _ in range(5):
        v.paso()
        err.append(float(cp.abs(v.NT[2:-2, 2:-2] - ref).max()))
    assert all(np.isfinite(err)) and all(b < a for a, b in zip(err, err[1:]))


def _naca_gruesa():
    from curvo import malla as M
    px, py = M.leer_dat("profiles/NACA_0012_sharp")
    return M.generar_c(px, py, distancia_lejos=15, n_sup=160, n_estela=48, crecimiento=1.15)


def test_referencia_sonido_da_las_mismas_fuerzas():
    X, Y, info = _naca_gruesa()
    f = []
    for ref in ("u", "a"):
        s = C.SolverCompresible(X, Y, info, mach=0.8, alfa=1.25, referencia=ref)
        s.correr(3000, tol=1e-6)
        f.append(np.array(s.coeficientes()))
    assert np.abs(f[0] - f[1]).max() < 2e-4


def test_corriente_libre_acelerada_es_exacta():
    """Sin cuerpo, U(t) = U0 + a t con rho y p fijos es solucion de la ecuacion con la fuerza
    ficticia. Queda solo el error O(a^2 dt^2) del primer paso BDF1 en la energia; sin la
    fuerza el contorno tiene que empujar el aire y el error es O(a) (x50 mayor)."""
    X, Y = _rect(30, 20, 3, 2, onda=0.1)
    M0, dmdt, dt = 0.6, 0.05, 0.1
    a = np.radians(3)
    err = []
    for fuerza in (dmdt, 0.0):
        s = C.SolverCompresible(X, Y, mach=M0, alfa=3, dtype=np.float64, referencia="a", dt=dt,
                                internas=30, contorno=dict(sur=C.LEJANO))
        for n in range(1, 11):
            s.fijar_corriente(M0 + dmdt * n * dt, dmdt=fuerza)
            s.paso()
        r, u, v, p = (x.get() for x in s.primitivas())
        Mf = M0 + dmdt * 10 * dt
        err.append(max(np.abs(r - 1).max(), np.abs(p - 1 / G).max(),
                       np.abs(u - Mf * np.cos(a)).max(), np.abs(v - Mf * np.sin(a)).max()))
    assert err[0] < 5e-5 and err[1] > 50 * err[0]


def test_continuacion_en_mach_igual_que_arranque_en_frio():
    from curvo import aceleracion as A
    X, Y, info = _naca_gruesa()
    frio = C.SolverCompresible(X, Y, info, mach=0.75, alfa=1.25, referencia="a")
    frio.correr(3000, tol=1e-6)
    s = C.SolverCompresible(X, Y, info, mach=0.7, alfa=1.25, referencia="a")
    s.correr(3000, tol=1e-6)
    A.escalar_velocidad(s, 0.75)
    s.correr(3000, tol=1e-6)
    assert np.abs(np.array(frio.coeficientes()) - np.array(s.coeficientes())).max() < 2e-4


def test_punto_que_cicla_guarda_la_media():
    """Si un punto agota las iteraciones, el fotograma lleva la media del ultimo 25 % y la banda."""
    from curvo import aceleracion as A

    class Ciclo:                                   # Cl = 0.3 + 0.1 sin(iter): nunca se para
        def __init__(self):
            self.Q, self.mach, self.cfl_max, self.cfl0 = cp.ones((4, 2, 2)), 0.8, 10.0, 1.0
            self.iter, self.historia = 0, []

        def fijar_corriente(self, mach, alfa=None, dmdt=0.0):
            self.mach = mach

        def correr(self, iters, **kw):
            for _ in range(iters // 10):
                self.iter += 10
                self.historia.append((self.iter, 1.0, 1.0, 0.3 + 0.1 * np.sin(self.iter), 0.05, 0.0))

    class Grab:
        man, guardados = [], []

        def guardar(self, s, n, **extra):
            self.guardados.append(extra)
            return dict(Cl=extra.get("Cl", 0.0), Cd=0.0, segundos=0.0)

    g = Grab()
    A.cuasiestacionario(Ciclo(), [0.81], g, iters=4000, log=lambda m: None)
    e = g.guardados[0]
    assert e["promediado"] and not e["convergido"]
    assert abs(e["Cl"] - 0.3) < 5e-3 and 0.19 < e["banda_cl"] <= 0.2


def test_cuasi_en_tiempo_dual_promedia_en_el_tiempo():
    """Con `dual` cada punto se marcha en tiempo dual a M fijo: media temporal y convergido si quieto."""
    from curvo import aceleracion as A

    class Quieto:
        def __init__(self):
            self.Q, self.mach, self.cfl_max, self.cfl0 = cp.ones((4, 2, 2)), 0.7, 10.0, 1.0
            self.iter, self.historia, self.dt, self.Qn = 0, [], None, None

        def fijar_corriente(self, mach, alfa=None, dmdt=0.0):
            self.mach = mach

        def paso(self):
            assert self.dt == 0.02
            self.iter += 1
            return 1e-3

        def coeficientes(self):
            return 0.3 + 1e-4 * np.sin(self.iter), 0.01, 0.0

    class Grab:
        man, guardados = [], []

        def guardar(self, s, n, **extra):
            self.guardados.append(extra)
            return dict(Cl=extra["Cl"], Cd=0.0, segundos=0.0)

    g, s = Grab(), Quieto()
    A.cuasiestacionario(s, [0.7], g, log=lambda m: None, dual=(0.02, 4.0))
    e = g.guardados[0]
    assert s.iter == 200 and s.dt is None
    assert e["promediado"] and e["convergido"] and abs(e["Cl"] - 0.3) < 1e-4


def test_cabeceo_con_ley_constante_es_lo_mismo():
    X, Y = _rect(30, 20, 3, 2, onda=0.1)
    kw = dict(mach=0.6, dtype=np.float64, dt=0.1, internas=5, contorno=dict(sur=C.LEJANO))
    a = C.SolverCompresible(X, Y, alfa=2.0, **kw)
    b = C.SolverCompresible(X, Y, cabeceo=lambda t: (2.0, 0.0, 0.0), pivote=(1.5, 1.0), **kw)
    for s in (a, b):
        s.Q[1] += 0.01 * cp.sin(s.met.xc)          # algo que se mueva
        for _ in range(3):
            s.paso()
    assert cp.array_equal(a.Q, b.Q)


def test_corriente_libre_en_ejes_que_giran_es_exacta(monkeypatch):
    """Sin cuerpo, aire quieto visto desde ejes que giran (Omega_z = -alfa_punto): w = U(alfa(t))
    - Omega x r con rho y p fijos es solucion. Sin Coriolis ni centrifuga, el error es x10 mayor."""
    X, Y = _rect(30, 20, 3, 2, onda=0.1)
    P, a0, vel = (1.5, 1.0), 2.0, 5.0                  # 5 grados por unidad de tiempo
    ley = lambda t: (a0 + vel * t, np.radians(vel), 0.0)   # noqa: E731
    om = -np.radians(vel)

    def exacta(s, t):
        a = np.radians(a0 + vel * t)
        rx, ry = s.met.xc.get() - P[0], s.met.yc.get() - P[1]
        return np.cos(a) + om * ry, np.sin(a) - om * rx

    err = []
    for fuente in (True, False):
        if not fuente:
            monkeypatch.setattr(C, "_fuente_giro", lambda *a: None)
        # arranca uniforme en ejes quietos (om = 0); el primer paso pasa a los que giran
        s = C.SolverCompresible(X, Y, mach=0.6, dtype=np.float64, dt=0.05, internas=30,
                                cabeceo=ley, pivote=P, contorno=dict(sur=C.LEJANO))
        for _ in range(20):
            s.paso()
        r_, u_, v_, p_ = (x.get() for x in s.primitivas())
        ue, ve = exacta(s, s.t)
        err.append(max(np.abs(u_ - ue).max(), np.abs(v_ - ve).max(), np.abs(r_ - 1).max()))
    assert err[0] < 2e-3 and err[1] > 10 * err[0], err


def test_cabeceo_seno_en_dominio_grande_sin_deriva():
    """La ley `seno` arranca con alfa_punto maximo: el salto de Omega se pasa re-expresando el
    estado, no con el termino de Euler (que metia vorticidad uniforme y derivaba un 3 %)."""
    from curvo.cabeceo import seno
    x, y = np.meshgrid(np.linspace(-100, 100, 41), np.linspace(-100, 100, 41))
    T = 2 * np.pi / 0.1628
    ley = seno(0.016, 2.51, 1 / T)
    s = C.SolverCompresible(x, y, mach=0.755, dtype=np.float64, dt=T / 200, internas=10,
                            cabeceo=ley, pivote=(0.0, 0.0), contorno=dict(sur=C.LEJANO))
    for _ in range(60):
        s.paso()
    _, u, v, _ = (q.get() for q in s.primitivas())
    a, a_p, _ = ley(s.t)
    a, om = np.radians(a), -a_p
    xc, yc = s.met.xc.get(), s.met.yc.get()
    e = np.hypot(u - np.cos(a) - om * yc, v - np.sin(a) + om * xc)
    assert e[np.hypot(xc, yc) < 15].max() < 1e-4 and e.max() < 1e-2
