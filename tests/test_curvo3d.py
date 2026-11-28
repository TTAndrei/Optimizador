"""Solver 3D por piezas (curvo3d): geometria, Poisson, interpolacion de quimera y paso."""
import numpy as np
import pytest

from curvo3d.metrica3d import Metrica3D
from curvo3d import piezas as pz
from curvo3d.quimera3d import pesos_ls

cp = pytest.importorskip("cupy")


def _caja(n, estira=1.0):
    t = np.linspace(0, 1, n + 1) ** estira
    Z, Y, X = np.meshgrid(t * 0.7, t, t * 1.3, indexing="ij")
    return X, Y, Z


def test_gcl_extruida_retorcida_y_revolucion():
    from curvo import malla as M
    px, py = M.leer_dat("profiles/NACA_0012_sharp")
    X2, Y2, _ = M.generar_c(px, py, distancia_lejos=1.0, x_out=2.0, n_sup=96, n_estela=24)
    nk = 4
    tw = np.radians(np.linspace(0, 8, nk + 1))[:, None, None]
    X = 0.25 + (X2 - 0.25) * np.cos(tw) + Y2 * np.sin(tw)
    Y = -(X2 - 0.25) * np.sin(tw) + Y2 * np.cos(tw)
    Z = np.broadcast_to(np.linspace(0, 1, nk + 1)[:, None, None], X.shape)
    m = Metrica3D(X, Y, np.ascontiguousarray(Z))
    assert m.V.min() > 0 and m.gcl() < 1e-10
    e = pz.esfera(0.5, n_mer=24, n_theta=8, dn=0.01, distancia=0.5)
    m = Metrica3D(e["X"], e["Y"], e["Z"])
    assert m.V.min() > 0 and m.gcl() < 1e-10
    # semiesfera: volumen de la corona r in [0.5, r_ext], z >= 0
    r1 = np.hypot(np.hypot(e["X"][0, -1], e["Y"][0, -1]), e["Z"][0, -1]).max()
    v = 2.0 / 3.0 * np.pi * (r1 ** 3 - 0.5 ** 3)
    assert abs(m.V.sum() / v - 1) < 0.04       # facetado: 8 planos theta dan ~2.5 %


def test_poisson_manufacturado_orden_2():
    from curvo3d import conveccion3d as c3, multigrid3d as mg3
    err = []
    for n in (8, 16):
        X, Y, Z = _caja(n, 1.3)
        m = Metrica3D(X, Y, Z).a_tipo(cp, np.float64)
        f = lambda x, y, z: np.sin(2 * x) * np.cos(y) * np.exp(z)   # noqa: E731
        lap = lambda x, y, z: -4 * f(x, y, z)                       # -4 -1 +1 = -4
        cc = [cp.asnumpy(c) for c in m.cc]
        # Dirichlet por cara con el valor exacto en el centro de la cara
        bc = {}
        for lado, (eje, cual) in dict(i0=(2, 0), i1=(2, 1), j0=(1, 0), j1=(1, 1), k0=(0, 0), k1=(0, 1)).items():
            d = {"i0": 0, "i1": 0, "j0": 1, "j1": 1, "k0": 2, "k1": 2}[lado]
            cf = Metrica3D(X, Y, Z).cf[d]
            s = [slice(None)] * 3
            s[eje] = slice(0, 1) if cual == 0 else slice(-1, None)
            v = cf[tuple(s)]
            bc[lado] = cp.asarray(f(v[..., 0], v[..., 1], v[..., 2]))
        M = c3.sistema(m, [cp.zeros_like(a) for a in m.a], 1.0, bc, xi=True)
        s = c3.a_sistema(M)
        s.b = c3.b_frontera(M, bc) - cp.asarray(lap(*cc)) * m.V
        phi, _ = mg3.resolver_pcg(s, None, tol=1e-12, ciclos=60)
        for _ in range(4):
            s.b = c3.b_frontera(M, bc) - cp.asarray(lap(*cc)) * m.V + c3.diferida(m, phi, None, 1.0, bc, conv=False)
            phi, _ = mg3.resolver_pcg(s, phi, tol=1e-12, ciclos=60)
        err.append(float(np.abs(cp.asnumpy(phi) - f(*cc)).max()))
    assert np.log2(err[0] / err[1]) > 1.6


def test_interpolacion_ls_exacta_para_lineales():
    e = pz.esfera(0.5, n_mer=32, n_theta=12, dn=0.01, distancia=1.0)
    m = Metrica3D(e["X"], e["Y"], e["Z"])
    act = np.ones(m.V.shape, bool)
    act[:, -2:] = False
    rng = np.random.default_rng(0)
    c = m.c.reshape(-1, 3)
    k, j, i = np.meshgrid(np.arange(1, 11), np.arange(1, 20), np.arange(2, 30), indexing="ij")
    sel = rng.choice(np.ravel_multi_index((k.ravel(), j.ravel(), i.ravel()), m.V.shape), 500)
    q = c[sel] + 0.002 * rng.standard_normal((500, 3))
    idx, w, _ = pesos_ls(m.c, act, q)
    f = lambda p: 1 + 2 * p[..., 0] - 3 * p[..., 1]   # noqa: E731
    assert np.abs((f(c)[idx] * w).sum(1) - f(q)).max() < 1e-6
    assert act.ravel()[idx][w != 0].all()


def test_bloque_extruido_periodico_igual_que_2d():
    """Unos pasos de SA: el bloque 3D periodico en z da el Cl y Cd del Solver 2D."""
    from curvo import malla as M, conveccion as cv
    from curvo.solver import Solver
    from curvo3d.bloque import Bloque
    px, py = M.leer_dat("profiles/NACA_0012_sharp")
    X2, Y2, info = M.generar_c(px, py, n_sup=128, n_estela=32, distancia_lejos=4.0, x_out=6.0)
    s2 = Solver(X2, Y2, info, nu=1e-5, alfa=5.0, dt=2.5e-3, xp=cp, dtype=np.float64,
                turbulento=True, rhie_chow=False)
    nk, nx = 2, X2.shape[1] - 1
    X = np.broadcast_to(X2, (nk + 1,) + X2.shape).copy()
    Y = np.broadcast_to(Y2, X.shape).copy()
    Z = np.broadcast_to(np.linspace(0, 0.2, nk + 1)[:, None, None], X.shape).copy()
    corte = np.broadcast_to(np.asarray(cv.corte_de_estela(info, nx), bool), (nk, nx))
    b = Bloque(X, Y, Z, dict(i0="salida", i1="salida", j0="pared", j1="lejano", k0="per", k1="per"),
               nu=1e-5, alfa=5.0, dt=2.5e-3, corte=corte, rhie_chow=False, dtype=np.float64)
    b.poner_distancia(cp.broadcast_to(s2.d_pared, (nk,) + s2.d_pared.shape))
    for _ in range(40):
        s2.paso()
        b.paso()
    cl, cd = s2.coeficientes()
    Fp, Fv = b.fuerzas()
    F = Fp + Fv
    a = np.radians(5.0)
    cl3 = (-F[0] * np.sin(a) + F[1] * np.cos(a)) / (0.5 * 0.2)
    cd3 = (F[0] * np.cos(a) + F[1] * np.sin(a)) / (0.5 * 0.2)
    assert abs(cl3 / cl - 1) < 2e-3 and abs(cd3 / cd - 1) < 5e-3


def test_quimera_con_caja_de_refino_interpola_exacto():
    """Esfera + caja de refino anidada + fondo: ninguna franja sin donante y un campo lineal
    (sin z: el plano de simetria lo anula) pasa exacto a todas las franjas."""
    from curvo3d import aeronave as ae
    q, _ = ae.construir(dict(ae.cargar("esfera"), refino=1, gpus=[0]))
    assert q.huerfanas == 0 and [x.nombre for x in q.b] == ["esfera", "refino_esfera", "fondo"]
    xp = q.b[0].xp
    for x in q.b:
        x.p = xp.asarray(1.0 + 2 * x.m64.c[..., 0] - 3 * x.m64.c[..., 1], dtype=x.dtype)
    for g, x in enumerate(q.b):
        v = q._interp(g, lambda h: q.b[h].p)
        err = float(xp.abs(xp.where(q.tipo_gpu(g) == 1, v - x.p, 0.0)).max())
        assert err < 5e-4 * float(xp.abs(x.p).max()), (x.nombre, err)


def test_quimera_sin_solver_igual_que_la_real():
    """El corte en CPU de la vista previa (Mallado 3D) da los mismos tipos que la quimera del solver."""
    from curvo3d import aeronave as ae
    from curvo3d.quimera3d import tipos_sin_solver
    cfg = dict(ae.cargar("esfera"), refino=1, gpus=[0])
    piezas, _, _ = ae.piezas_de(dict(cfg))
    tipos, huerfanas = tipos_sin_solver(piezas)
    q, _ = ae.construir(cfg)
    assert huerfanas == q.huerfanas == 0
    assert all((a == b).all() for a, b in zip(tipos, q.tipo))


def test_regamma_extruido_igual_que_2d():
    """Re_Gamma 3D (curvo3d/transicion3d.py) en un bloque periodico frente al Solver 2D."""
    from curvo import malla as M, conveccion as cv, transicion as tr
    from curvo.solver import Solver
    from curvo3d.bloque import Bloque
    tu_ = tr.tu_de_ncrit(9.0)
    px, py = M.leer_dat("profiles/NACA_0012_sharp")
    X2, Y2, info = M.generar_c(px, py, n_sup=96, n_estela=32, distancia_lejos=4.0, x_out=6.0)
    kw = dict(nu=1e-5, alfa=5.0, dt=2.5e-3, rhie_chow=False, transicion="gamma_retheta", tu_inf=tu_)
    s2 = Solver(X2, Y2, info, xp=cp, dtype=np.float64, turbulento=True, **kw)
    nk, nx = 2, X2.shape[1] - 1
    X = np.broadcast_to(X2, (nk + 1,) + X2.shape).copy()
    Y = np.broadcast_to(Y2, X.shape).copy()
    Z = np.broadcast_to(np.linspace(0, 0.2, nk + 1)[:, None, None], X.shape).copy()
    corte = np.broadcast_to(np.asarray(cv.corte_de_estela(info, nx), bool), (nk, nx))
    b = Bloque(X, Y, Z, dict(i0="salida", i1="salida", j0="pared", j1="lejano", k0="per", k1="per"),
               corte=corte, dtype=np.float64, **kw)
    b.poner_distancia(cp.broadcast_to(s2.d_pared, (nk,) + s2.d_pared.shape))
    for _ in range(40):
        s2.paso()
        b.paso()
    cl, cd = s2.coeficientes()
    Fp, Fv = b.fuerzas()
    F = Fp + Fv
    a = np.radians(5.0)
    cl3 = (-F[0] * np.sin(a) + F[1] * np.cos(a)) / (0.5 * 0.2)
    cd3 = (F[0] * np.cos(a) + F[1] * np.sin(a)) / (0.5 * 0.2)
    assert float(b.gamma.min()) < 0.5           # hay zona laminar
    assert abs(cl3 / cl - 1) < 2e-3 and abs(cd3 / cd - 1) < 5e-3


def test_dos_gpus_mismo_resultado():
    if cp.cuda.runtime.getDeviceCount() < 2:
        pytest.skip("una sola GPU")
    from curvo3d import aeronave as ae
    cds = []
    for gpus in ([0], [0, 1]):
        q, cfg = ae.construir(dict(ae.cargar("esfera"), gpus=gpus))
        assert len({x.dev.id for x in q.b}) == len(gpus)
        for _ in range(30):
            q.paso()
        cds.append(q.coeficientes(cfg["s_ref"])["CD"])
    # Gauss-Seidel (1 GPU) frente a Jacobi (2) en el Schwarz: mismo punto fijo, transitorio cercano
    assert abs(cds[1] / cds[0] - 1) < 2e-3
