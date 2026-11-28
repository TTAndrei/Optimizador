"""El camino GPU da lo mismo que el de CPU, pieza a pieza.

Los modulos de `curvo/` trabajan con el `xp` del array que reciben, asi que la
misma funcion corre en numpy y en cupy. Lo que estos tests fijan es que eso no
es una promesa sino una igualdad medida: mismas metricas, misma matriz, mismo
engrosado, mismo suavizado, mismo ciclo y mismo resultado.

Merece la pena comprobarlo pieza a pieza y no solo al final: el suavizador y la
aglomeracion en GPU **no son las mismas operaciones de array** que en CPU, son
kernels escritos aparte (`_FUENTE` en `multigrid.py`). Un kernel con un signo
cambiado converge igual de bien a la solucion equivocada.

float32 va aparte. El solver corre en float32 porque la 3070 Ti hace fp64 a 1/64
de fp32; lo que se comprueba es que la respuesta es la misma dentro del epsilon
de la precision, no que sea identica.
"""

import os

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from curvo import malla as M                                    # noqa: E402
from curvo import conveccion as cv                              # noqa: E402
from curvo import operadores as op                              # noqa: E402
from curvo import proyeccion as pr                              # noqa: E402
from curvo.metrica import Metrica                               # noqa: E402
from curvo import multigrid as mg                               # noqa: E402
from curvo.multigrid import ciclo_v, jerarquia, resolver_pcg    # noqa: E402

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

try:
    cp.cuda.runtime.getDeviceCount()
except cp.cuda.runtime.CUDARuntimeError:                        # pragma: no cover
    pytest.skip("sin GPU", allow_module_level=True)

BC_P = dict(oeste=0.0, este=0.0, sur=None, norte=None)
BC_PHI = dict(oeste=None, este=None, sur=1.0, norte=1.0)
NU = cv.AIRE["nu"]


def maxabs(a):
    return float(cp.abs(cp.asarray(a)).max())


@pytest.fixture(scope="module")
def par():
    """La misma malla C en CPU (float64) y en GPU (float64)."""
    px, py = M.leer_dat(os.path.join(RAIZ, "profiles", "NACA_0012_sharp"))
    X, Y, info = M.generar_c(px, py)
    cpu = Metrica(X, Y), cv.corte_de_estela(info, X.shape[1] - 1)
    gpu = (Metrica(cp.asarray(X), cp.asarray(Y)),
           cv.corte_de_estela(info, X.shape[1] - 1, xp=cp))
    return cpu, gpu


def sistemas(par, tipo="presion"):
    (mc, cc), (mg, cg) = par
    if tipo == "presion":
        return (pr.sistema_presion(mc, BC_P, cc)[0],
                pr.sistema_presion(mg, BC_P, cg)[0])
    corriente = lambda x, y: (x * 0 + 1.0, x * 0)               # noqa: E731
    a = cv.sistema(mc, *cv.flujos_de_campo(mc, corriente), nu=NU, dt=0.01,
                   bc=BC_PHI, corte=cc)[0]
    b = cv.sistema(mg, *cv.flujos_de_campo(mg, corriente), nu=NU, dt=0.01,
                   bc=BC_PHI, corte=cg)[0]
    return a, b


# ---------------------------------------------------------------------------
# Piezas
# ---------------------------------------------------------------------------
def test_las_metricas_coinciden(par):
    (mc, _), (mg, _) = par
    for nombre in ("Sx_xi", "Sy_xi", "Sx_eta", "Sy_eta", "J", "a_xi", "b_xi",
                   "a_eta", "b_eta"):
        a = getattr(mc, nombre)
        assert maxabs(getattr(mg, nombre) - cp.asarray(a)) / maxabs(a) < 1e-14


@pytest.mark.parametrize("tipo", ["presion", "conveccion"])
def test_la_matriz_coincide(par, tipo):
    a, b = sistemas(par, tipo)
    for nombre in ("aP", "aW", "aE", "aS", "aN", "aC"):
        x = getattr(a, nombre)
        assert maxabs(getattr(b, nombre) - cp.asarray(x)) / maxabs(x) < 1e-13


@pytest.mark.parametrize("tipo", ["presion", "conveccion"])
def test_el_engrosado_coincide_en_todos_los_niveles(par, tipo):
    """La aglomeracion en GPU es un kernel de recoleccion, no `bincount`.

    Cada hilo suma las <=4 celdas finas de su bloque aprovechando que los mapas
    son tramos contiguos. Es codigo distinto del de CPU, asi que se compara en
    los siete niveles, `aC` incluido: el corte es lo que mas facil se desalinea.
    """
    a, b = sistemas(par, tipo)
    nc, ng = jerarquia(a), jerarquia(b)
    assert len(nc) == len(ng) >= 5
    for (fc, _, _), (fg, _, _) in zip(nc, ng):
        assert fc.aP.shape == fg.aP.shape
        for nombre in ("aP", "aW", "aE", "aS", "aN", "aC"):
            x = getattr(fc, nombre)
            if x is None:
                assert getattr(fg, nombre) is None
                continue
            # `aS` y `aN` son todo ceros en el nivel mas grueso (ny = 1)
            assert maxabs(getattr(fg, nombre) - cp.asarray(x)) < 1e-11 * max(maxabs(x), 1.0)


@pytest.mark.parametrize("tipo", ["presion", "conveccion"])
def test_el_suavizador_coincide(par, tipo):
    """Incluye las lineas eta que cruzan el corte, que son un kernel aparte."""
    a, b = sistemas(par, tipo)
    rng = np.random.default_rng(0)
    rhs = rng.standard_normal(a.aP.shape)
    a.b, b.b = rhs.copy(), cp.asarray(rhs)
    pc = np.zeros_like(a.aP)
    pg = cp.zeros_like(b.aP)
    for _ in range(3):
        a.suavizar(pc, 1)
        b.suavizar(pg, 1)
        assert maxabs(pg - cp.asarray(pc)) / maxabs(pc) < 1e-12


@pytest.mark.parametrize("tipo", ["presion", "conveccion"])
def test_el_suavizador_de_dos_campos_coincide(par, tipo):
    """Los kernels fundidos contra la rama CPU, que recorre los campos en bucle.

    Es el oraculo de los gemelos de dos campos: en GPU un hilo arrastra las dos
    recursiones de Thomas a la vez, en CPU son dos barridos independientes.
    """
    a, b = sistemas(par, tipo)
    rng = np.random.default_rng(2)
    rhs = rng.standard_normal((2,) + a.aP.shape)
    a.b, b.b = rhs.copy(), cp.asarray(rhs)
    pc = np.zeros_like(rhs)
    pg = cp.zeros_like(b.b)
    for _ in range(3):
        a.suavizar(pc, 1)
        b.suavizar(pg, 1)
        assert maxabs(pg - cp.asarray(pc)) / maxabs(pc) < 1e-12
    # `aplicar` sobre un campo dado, no sobre el suavizado: el residuo de un
    # Poisson es una resta con cancelacion y amplificaria el error del campo.
    x = rng.standard_normal(rhs.shape)
    assert maxabs(b.aplicar(cp.asarray(x)) - cp.asarray(a.aplicar(x))) \
        / maxabs(a.aplicar(x)) < 1e-12


@pytest.mark.parametrize("tipo", ["presion", "conveccion"])
@pytest.mark.parametrize("campos", [1, 2])
def test_la_reduccion_ciclica_da_lo_mismo_que_thomas(par, tipo, campos):
    """Los kernels PCR contra los de Thomas, sobre la misma matriz.

    Son dos algoritmos distintos para la misma tridiagonal: Thomas la recorre en
    serie con un hilo y la reduccion ciclica la resuelve con un bloque entero en
    log2(n) pasos. En float64 tienen que coincidir salvo redondeo; en el float32
    del solver la diferencia sube a ~5e-5, que es redondeo tambien y no mueve el
    factor del PCG (0.0223 con PCR, 0.0280 con Thomas).

    Es un test aparte del de CPU contra GPU porque el umbral `PCR_MINIMO` decide
    por longitud de linea: en los niveles gruesos de la jerarquia se sigue yendo
    por Thomas, y este test fija justo el camino que el otro no distingue.
    """
    _, b = sistemas(par, tipo)
    assert mg._pcr(b.nx) and mg._pcr(b.ny), "la malla C tiene que entrar en PCR"
    rng = np.random.default_rng(3)
    forma = ((campos,) if campos > 1 else ()) + b.aP.shape
    b.b = cp.asarray(rng.standard_normal(forma))
    phi0 = cp.asarray(rng.standard_normal(forma))

    minimo = mg.PCR_MINIMO
    try:
        for paridad in (0, 1):
            for barrido in ("_lineas_eta", "_lineas_xi"):
                if barrido == "_lineas_xi" and campos == 2:
                    continue            # la conveccion no barre xi con 2 campos
                pcr, thomas = phi0.copy(), phi0.copy()
                mg.PCR_MINIMO = minimo
                getattr(b, barrido)(pcr, paridad)
                mg.PCR_MINIMO = 10 ** 9
                getattr(b, barrido)(thomas, paridad)
                assert maxabs(pcr - thomas) / maxabs(thomas) < 1e-12
    finally:
        mg.PCR_MINIMO = minimo


def test_dos_campos_dan_lo_mismo_que_dos_llamadas(par):
    """Fundir no acopla: la aritmetica de cada campo es la de resolverlo solo.

    La unica desviacion admisible sale del peso de Rayleigh, que con dos campos
    se reduce por ejes en vez de entero y cupy no garantiza el mismo orden de
    suma; queda por debajo del epsilon de la precision.
    """
    _, b = sistemas(par, "conveccion")
    rng = np.random.default_rng(3)
    rhs = cp.asarray(rng.standard_normal((2,) + b.aP.shape))
    niveles = jerarquia(b)

    solos = []
    for q in range(2):
        b.b = rhs[q].copy()
        x = cp.zeros_like(b.aP)
        ciclo_v(niveles, x)
        solos.append(x)
    b.b = rhs.copy()
    juntos = cp.zeros_like(rhs)
    ciclo_v(niveles, juntos)
    for q in range(2):
        assert maxabs(juntos[q] - solos[q]) / maxabs(solos[q]) < 1e-14


def test_el_ciclo_v_coincide(par):
    a, b = sistemas(par, "presion")
    rng = np.random.default_rng(1)
    rhs = rng.standard_normal(a.aP.shape)
    a.b, b.b = rhs.copy(), cp.asarray(rhs)
    nc, ng = jerarquia(a), jerarquia(b)
    pc = np.zeros_like(a.aP)
    pg = cp.zeros_like(b.aP)
    for _ in range(3):
        ciclo_v(nc, pc, w=2.0)
        ciclo_v(ng, pg, w=2.0)
        assert maxabs(pg - cp.asarray(pc)) / maxabs(pc) < 1e-11


def test_el_pcg_converge_igual(par):
    a, b = sistemas(par, "presion")
    rng = np.random.default_rng(2)
    rhs = rng.standard_normal(a.aP.shape)
    a.b, b.b = rhs.copy(), cp.asarray(rhs)
    xc, ic = resolver_pcg(a, None, tol=1e-10, ciclos=80, niveles=jerarquia(a))
    xg, ig = resolver_pcg(b, None, tol=1e-10, ciclos=80, niveles=jerarquia(b))
    assert maxabs(xg - cp.asarray(xc)) / maxabs(xc) < 1e-8
    assert ig["factor"] < 0.3


# ---------------------------------------------------------------------------
# Extremo a extremo
# ---------------------------------------------------------------------------
def test_la_proyeccion_en_gpu_da_lo_mismo(par):
    (mc, cc), (mg, cg) = par
    corriente = lambda x, y: (x * 0 + 1.0, x * 0)               # noqa: E731
    fuera = []
    for met, corte in ((mc, cc), (mg, cg)):
        xp = met.xp
        m_xi, m_eta = cv.flujos_de_campo(met, corriente)
        m_eta = m_eta.copy()
        m_eta[0] = xp.where(corte, m_eta[0], 0.0)
        fuera.append(pr.proyectar(met, m_xi, m_eta, bc=BC_P, corte=corte,
                                  correcciones=4))
    (_, _, pc, _), (mxg, meg, pg, _) = fuera
    assert maxabs(pg - cp.asarray(pc)) / maxabs(pc) < 1e-9
    assert maxabs(pg - pg[:, ::-1]) / maxabs(pg) < 1e-12        # Cl = 0 exacto
    assert maxabs(meg[0][cg] + meg[0][::-1][cg]) == 0.0         # el corte cierra


@pytest.mark.parametrize("u0", [1.0, 10.0])
def test_la_corriente_libre_se_preserva_en_gpu(par, u0):
    (_, _), (met, corte) = par
    m_xi, m_eta = cv.flujos_de_campo(
        met, lambda x, y: (u0 * cp.ones_like(x), cp.zeros_like(x)))
    phi, _ = cv.avanzar(met, cp.ones_like(met.J), m_xi, m_eta, dt=0.01,
                        nu=NU, bc=BC_PHI, corte=corte)
    assert maxabs(phi - 1.0) < 1e-13


def test_las_fronteras_admiten_arrays_y_parejas(par):
    """Una frontera puede ser un escalar, un array por cara o la pareja `(u, v)`.

    La pareja es lo que usa `flujos_de_velocidad`, y en GPU hay que entrar en la
    tupla en vez de convertirla entera: `cupy.asarray` de una tupla de arrays de
    cupy revienta. Salio al montar la placa plana, donde la pared es movil aguas
    arriba del borde de ataque y por tanto la frontera sur es un array.
    """
    (_, _), (met, corte) = par
    perfil = cp.linspace(0.0, 1.0, met.nx)
    m_xi, m_eta = pr.flujos_de_velocidad(
        met, cp.ones_like(met.J), cp.zeros_like(met.J),
        dict(oeste=(1.0, 0.0), este=None, sur=(perfil, 0.0),
             norte=(1.0, 0.0)), corte)
    assert cp.isfinite(m_xi).all() and cp.isfinite(m_eta).all()
    phi, _ = cv.avanzar(met, cp.ones_like(met.J), m_xi, m_eta, dt=0.01, nu=NU,
                        bc=dict(oeste=None, este=None, sur=perfil, norte=1.0),
                        corte=corte)
    assert cp.isfinite(phi).all()


def test_un_termino_independiente_nulo_no_da_nan(par):
    """Un campo ya solenoidal es el arranque del solver, y tiene `b = 0`.

    Con `b = 0` el residuo inicial es cero, y el PCG hacia `beta = rz/rz` = 0/0.
    En CPU no salia porque comprueba la convergencia en cada iteracion y sale
    antes de llegar ahi; en GPU la comprueba cada dos para no sincronizar. Lo
    destapo la placa plana de Blasius, donde la corriente uniforme de arranque ya
    cumple el balance.
    """
    (_, _), (met, corte) = par
    t = cp.linspace(0.0, 1.0, met.nx + 1)
    psi = cp.sin(cp.pi * t)[None, :] * cp.sin(cp.pi * cp.linspace(
        0.0, 1.0, met.ny + 1))[:, None]
    m_xi, m_eta = cv.flujos_de_corriente(psi)
    mx, me, p, info = pr.proyectar(met, m_xi, m_eta, bc=BC_P, corte=corte,
                                   correcciones=2)
    assert cp.isfinite(p).all()
    assert cp.isfinite(mx).all() and cp.isfinite(me).all()


def test_float32_da_la_misma_respuesta():
    """La precision con la que corre el solver. Lo que se pide es el epsilon de f32.

    La 3070 Ti hace fp64 a 1/64 de fp32, asi que float64 en GPU es mas lento que
    la CPU y float32 es la unica opcion util. F1 ya midio que la conservacion
    aguanta (5.1e-8); aqui se comprueba que tambien aguantan la matriz, el
    multigrid y la proyeccion completa.
    """
    px, py = M.leer_dat(os.path.join(RAIZ, "profiles", "NACA_0012_sharp"))
    X, Y, info = M.generar_c(px, py)
    salida = {}
    for tipo in (np.float64, np.float32):
        met = Metrica(cp.asarray(X, dtype=tipo), cp.asarray(Y, dtype=tipo))
        corte = cv.corte_de_estela(info, met.nx, xp=cp)
        m_xi, m_eta = cv.flujos_de_campo(
            met, lambda x, y: (cp.ones_like(x), cp.zeros_like(x)))
        m_eta = m_eta.copy()
        m_eta[0] = cp.where(corte, m_eta[0], 0.0)
        # q=4 deja 3.3e-9 en f64 por el retraso de los terminos cruzados; q=6 baja a 1.6e-11
        mx, me, p, _ = pr.proyectar(met, m_xi, m_eta, bc=BC_P, corte=corte,
                                    correcciones=6)
        d = op.divergencia(mx, me)
        esc = (cp.abs(mx[:, 1:]) + cp.abs(mx[:, :-1])
               + cp.abs(me[1:]) + cp.abs(me[:-1]))
        salida[tipo] = (p, float(cp.abs(d / cp.maximum(esc, 1e-30)).max()),
                        float(cp.abs(d).max() / esc.max()))

    p64, div64, _ = salida[np.float64]
    p32, _, glob32 = salida[np.float32]
    assert div64 < 1e-9
    # f32 no baja de eps*|b|: en celdas de pared con flujo 1e-4 el residuo relativo local
    # llega al 1 % (2.4e-6 absoluto); lo que se pide es el redondeo frente a la escala global
    assert glob32 < 1e-5
    # medido 1.2e-4 (2026-11-25): eps de f32 por el numero de condicion del Poisson
    assert maxabs(p32.astype(cp.float64) - p64) / maxabs(p64) < 5e-4


# ---------------------------------------------------------------------------
# Lote de planos (3D extruido)
# ---------------------------------------------------------------------------
def _lote(planos):
    """Apila sistemas 2D con la misma topologia en un `Sistema` en lote."""
    a = planos[0]
    pila = lambda k: cp.stack([getattr(s, k) for s in planos])       # noqa: E731
    return mg.Sistema(pila("aP"), pila("aW"), pila("aE"), pila("aS"), pila("aN"),
                      pila("b"), None if a.aC is None else pila("aC"),
                      activo=a._activo, xi=a.xi)


def _planos(par, tipo, nb=3):
    """`nb` sistemas distintos: el de `tipo` con la diagonal desplazada por plano (el
    Helmholtz de cada modo de Fourier en z, o un 1/dt distinto en el momento)."""
    _, b = sistemas(par, tipo)
    J = par[1][0].J
    planos = []
    for k in range(nb):
        s = mg.Sistema(b.aP + (0.7 * k) ** 2 * J, b.aW, b.aE, b.aS, b.aN,
                       cp.zeros_like(b.aP), b.aC, activo=b._activo, xi=b.xi)
        planos.append(s)
    return planos


@pytest.mark.parametrize("tipo,campos", [("presion", 1), ("conveccion", 1),
                                         ("conveccion", 2)])
def test_el_lote_da_lo_mismo_que_cada_plano(par, tipo, campos):
    """Cada plano del lote hace la aritmetica de resolverlo solo. Solo el peso de
    Rayleigh (conveccion) se reduce por ejes y puede cambiar el orden de suma."""
    planos = _planos(par, tipo)
    w = 2.0 if tipo == "presion" else None
    rng = np.random.default_rng(5)
    forma = ((campos,) if campos > 1 else ()) + planos[0].aP.shape
    rhs = [cp.asarray(rng.standard_normal(forma)) for _ in planos]
    solos = []
    for s, r in zip(planos, rhs):
        s.b = r.copy()
        x = cp.zeros_like(r)
        ciclo_v(jerarquia(s), x, w=w)
        solos.append(x)
    lote = _lote(planos)
    eje = 1 if campos > 1 else 0
    lote.b = cp.stack(rhs, axis=eje)
    x = cp.zeros_like(lote.b)
    ciclo_v(jerarquia(lote), x, w=w)
    tol = 0.0 if w is not None else 1e-14
    for k, sol in enumerate(solos):
        xk = x[:, k] if campos > 1 else x[k]
        assert maxabs(xk - sol) <= tol * maxabs(sol)


def test_el_pcg_en_lote_converge(par):
    """Un solo PCG sobre el lote (sistema diagonal por bloques): mismo factor que en 2D."""
    planos = _planos(par, "presion", nb=4)
    rng = np.random.default_rng(6)
    lote = _lote(planos)
    lote.b = cp.asarray(rng.standard_normal(lote.aP.shape))
    x, info = resolver_pcg(lote, None, tol=1e-10, ciclos=80)
    assert info["factor"] < 0.3
    assert maxabs(lote.residuo(x)) < 1e-9 * maxabs(lote.b)
