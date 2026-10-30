"""Transicion gamma-Re_theta acoplada a SA.

Igual que los de turbulencia: el modelo se comprueba **sin resolver ningun
flujo**. Tres bloques.

- **Las correlaciones**, que son transcripcion pura de un paper y por tanto lo
  que mas facil es equivocar. Se comprueban los valores, los signos del efecto
  del gradiente de presion y la continuidad en los cortes de los polinomios a
  trozos -- con la tolerancia que la correlacion publicada permite, que en
  `Re_theta_c` no es cero.
- **`Re_omega`**, que es la unica decision de modelado del acoplo gamma-SA: SA
  no tiene `omega` y hay que reconstruirlo. El test compara contra el `omega` de
  SST en sus dos limites analiticos y **falla con la alternativa facil**
  (`|omega_z|/sqrt(beta*)` a secas).
- **El acoplado**, que solo comprueba robustez: que `gamma` no se sale de [0,1]
  ni con un `dt` absurdo, y que apagar el modelo deja la ruta de SA intacta bit
  a bit.
"""

import os

import numpy as np
import pytest

from curvo import malla as M
from curvo import transicion as tr
from curvo import turbulencia as tu
from curvo.solver import Solver

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
C = tr.CONSTANTES


@pytest.fixture(scope="module")
def perfil():
    px, py = M.leer_dat(os.path.join(RAIZ, "profiles", "NACA_0012_sharp"))
    return M.generar_c(px, py)


# ---------------------------------------------------------------------------
# Las correlaciones
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("tu_pct, esperado", [
    (0.07, 1177.1),    # tunel limpio, Ncrit ~ 9 por la relacion de Mack
    (0.371, 957.0),    # Ncrit ~ 5
    (1.0, 584.3),
    (3.0, 182.5),      # bypass, rama de Tu > 1.3
])
def test_re_theta_t_sin_gradiente(tu_pct, esperado):
    """La correlacion sin gradiente de presion, contra la forma publicada."""
    assert tr.re_theta_t(tu_pct, 0.0) == pytest.approx(esperado, rel=1e-3)


def test_el_gradiente_adverso_adelanta_la_transicion():
    """`lambda < 0` baja `Re_theta_t` y `lambda > 0` lo sube. El signo importa.

    Es la diferencia entre gamma-Re_theta y una correlacion que solo mire `Tu`:
    sobre un perfil el gradiente de presion manda mas que la turbulencia libre.
    """
    lam = np.array([-0.1, -0.05, 0.0, 0.05, 0.1])
    r = tr.re_theta_t(0.371, lam)
    assert np.all(np.diff(r) > 0.0)
    assert r[0] < 0.7 * r[2]        # adverso fuerte: al menos un 30 % antes
    assert r[-1] > 1.1 * r[2]       # favorable fuerte: al menos un 10 % despues


def test_los_recortes_del_modelo_estan_activos():
    """`lambda` a +-0.1 y `Tu` con suelo: sin ellos la correlacion diverge."""
    assert tr.re_theta_t(0.371, 5.0) == tr.re_theta_t(0.371, 0.1)
    assert tr.re_theta_t(0.371, -5.0) == tr.re_theta_t(0.371, -0.1)
    assert tr.re_theta_t(0.0, 0.0) == tr.re_theta_t(C["tu_min"], 0.0)
    assert np.isfinite(tr.re_theta_t(0.0, 0.0))


def test_re_theta_c_es_menor_que_re_theta_t_y_casi_continua():
    """`Re_theta_c < Re_theta_t` siempre, y el salto en 1870 es el del paper.

    Las dos ramas del polinomio valen 591.8 y 593.11 en el corte: **0.22 % de
    salto, y esta en la correlacion publicada**. Se comprueba con esa tolerancia
    a proposito; exigir cero seria comprobar una transcripcion que nadie escribio.
    """
    r = np.linspace(20.0, 3000.0, 4001)
    rec = tr.re_theta_c(r)
    assert np.all(rec < r)
    assert np.all(rec > 0.0)
    izq, der = tr.re_theta_c(np.array([1870.0 - 1e-6, 1870.0 + 1e-6]))
    assert abs(izq - der) / der < 3e-3


@pytest.mark.parametrize("corte", [400.0, 596.0, 1200.0])
def test_f_length_empalma_en_los_cortes(corte):
    """Los tres cortes del polinomio a trozos, con `Re_omega` alto (sin subcapa)."""
    r = np.array([corte - 1e-4, corte + 1e-4])
    f = tr.f_length(r, np.full(2, 1.0e6))
    assert abs(f[0] - f[1]) / f[1] < 1e-2


def test_f_length_sube_a_40_en_la_subcapa():
    """`F_sublayer` lleva `F_length` a 40 donde `Re_omega` es pequeno.

    Sin eso la intermitencia se queda pegada a cero dentro de la capa viscosa y
    la transicion no arranca nunca, por bien que este el resto.
    """
    r = np.full(3, 1500.0)          # ahi la correlacion sola vale 0.3188
    f = tr.f_length(r, np.array([1.0, 200.0, 1.0e6]))
    assert f[0] == pytest.approx(C["f_length_subcapa"], rel=1e-2)
    assert f[2] == pytest.approx(0.3188, rel=1e-3)
    assert f[0] > f[1] > f[2]


# ---------------------------------------------------------------------------
# `Re_omega`: el `omega` que SA no tiene
# ---------------------------------------------------------------------------
def _capa_de_pared(y_mas, u_tau, nu):
    """`|omega_z|` del perfil de equilibrio: subcapa lineal + ley logaritmica.

    Subcapa `u+ = y+`      -> `du/dy = u_tau^2/nu`
    Log     `u+ = ln(y+)/k`-> `du/dy = u_tau/(kappa y)`
    """
    y = y_mas * nu / u_tau
    lineal = u_tau ** 2 / nu
    log = u_tau / (0.41 * y)
    return y, np.where(y_mas < 11.0, lineal, log)


def test_re_omega_reproduce_sst_en_la_subcapa():
    """`Re_omega = 6/beta1 = 80` dentro de la subcapa viscosa.

    SST tiene ahi `omega = 6 nu/(beta1 y^2)`, que da `Re_omega` **constante**.
    Este es el limite que la alternativa facil `|omega_z|/sqrt(beta*)` rompe:
    con ella `Re_omega = 3.33 y+^2`, o sea 333 en y+ = 10 en vez de 80, y
    `F_sublayer` se apaga cuatro veces antes de tiempo.
    """
    nu, u_tau = 1.0e-5, 0.05
    y_mas = np.array([0.3, 1.0, 2.0, 4.0])
    y, om = _capa_de_pared(y_mas, u_tau, nu)
    reom = tr.re_omega(om, y, nu)
    assert reom == pytest.approx(6.0 / C["beta1"], rel=1e-2)


def test_re_omega_reproduce_sst_en_la_capa_logaritmica():
    """`Re_omega = y+/(sqrt(beta*) kappa) = 8.13 y+` en la capa log."""
    nu, u_tau = 1.0e-5, 0.05
    y_mas = np.array([50.0, 100.0, 200.0, 500.0])
    y, om = _capa_de_pared(y_mas, u_tau, nu)
    reom = tr.re_omega(om, y, nu)
    esperado = y_mas / (np.sqrt(C["beta_est"]) * 0.41)
    assert reom == pytest.approx(esperado, rel=2e-2)


def test_las_dos_ramas_de_re_omega_se_cruzan_en_el_borde_de_la_subcapa():
    """El cruce cae en y+ ~ 4.9 sin ajustar nada. Es lo que valida la eleccion."""
    nu, u_tau = 1.0e-5, 0.05
    y_mas = np.linspace(0.5, 30.0, 3000)
    y = y_mas * nu / u_tau
    om_lineal = np.full_like(y, u_tau ** 2 / nu)
    pared = 6.0 * nu / (C["beta1"] * y * y)
    log = om_lineal / np.sqrt(C["beta_est"])
    cruce = y_mas[np.argmin(np.abs(pared - log))]
    assert 4.0 < cruce < 6.0


# ---------------------------------------------------------------------------
# Los terminos fuente
# ---------------------------------------------------------------------------
def test_la_fuente_de_gamma_acota_en_cero_uno_con_dt_absurdo():
    """`(g + dt S_p)/(1 + dt S_c)` en [0,1] para cualquier `dt`.

    Es la propiedad por la que las fuentes van como produccion mas sumidero
    lineal y no explicitas: cerca de la pared `F_length c_a1 S ~ 2e4`, o sea ~50
    en unidades del `dt` de trabajo.
    """
    rng = np.random.default_rng(0)
    n = 5000
    g = rng.uniform(0.0, 1.0, n)
    ret = rng.uniform(20.0, 2000.0, n)
    s = rng.uniform(1e-3, 1e5, n)
    om = s * rng.uniform(0.5, 1.5, n)
    d = rng.uniform(1e-6, 1.0, n)
    nu, nu_t = 1e-5, rng.uniform(0.0, 1e-3, n)
    reom = tr.re_omega(om, d, nu)

    sp, sc, _, _ = tr.fuentes_gamma(g, ret, s, om, d, nu, nu_t, reom)
    assert np.all(sp >= 0.0) and np.all(sc >= 0.0)
    for dt in (1e-6, 2.5e-3, 1.0, 1e3):
        nuevo = (g + dt * sp) / (1.0 + dt * sc)
        assert np.all(nuevo >= 0.0)
        assert np.all(nuevo <= 1.0 + 1e-12)


def test_la_fuente_de_rethetat_no_saca_el_campo_de_su_rango():
    """`Re~_theta_t` se queda entre su valor viejo y el de la correlacion."""
    rng = np.random.default_rng(1)
    n = 5000
    u = rng.uniform(-1.0, 2.0, n)
    v = rng.uniform(-1.0, 1.0, n)
    g = rng.uniform(0.0, 1.0, n)
    ret = rng.uniform(20.0, 2000.0, n)
    om = rng.uniform(1e-3, 1e5, n)
    d = rng.uniform(1e-6, 1.0, n)
    lam = rng.uniform(-0.1, 0.1, n)
    nu = 1e-5
    reom = tr.re_omega(om, d, nu)

    sp, sc, f = tr.fuentes_rethetat(u, v, g, ret, om, d, nu, reom, lam, 0.371)
    assert np.all(sc >= 0.0) and np.all(sp >= 0.0)
    assert np.all(f >= 0.0) and np.all(f <= 1.0)
    objetivo = tr.re_theta_t(0.371, lam)
    for dt in (1e-6, 2.5e-3, 1.0):
        nuevo = (ret + dt * sp) / (1.0 + dt * sc)
        assert np.all(nuevo >= np.minimum(ret, objetivo) - 1e-9)
        assert np.all(nuevo <= np.maximum(ret, objetivo) + 1e-9)


def test_el_suelo_laminar_de_gamma_es_uno_partido_por_ce2():
    """Sin `F_onset`, `gamma` se asienta en `1/c_e2 = 0.02`, no en cero.

    Es el cero del termino de destruccion: `-B g (c_e2 g - 1)` es negativo por
    encima de 1/50 y **positivo por debajo**. Ver un 0.02 uniforme en la pared
    laminar es el modelo funcionando, no el modelo apagado -- y confundirlo con
    lo segundo cuesta una tarde.
    """
    n = 2000
    g = np.linspace(1e-4, 1.0, n)
    ret = np.full(n, 600.0)
    d, nu = np.full(n, 1e-4), 1e-5
    om = np.full(n, 100.0)
    # `s` pequeno para que Re_v = d^2 S/nu deje F_onset en cero, como en la pared.
    s = np.full(n, 1e-3)
    reom = tr.re_omega(om, d, nu)
    sp, sc, f_on, _ = tr.fuentes_gamma(g, ret, s, om, d, nu, np.zeros(n), reom)
    assert np.all(f_on == 0.0)
    fijo = g
    for _ in range(400):
        fijo = (fijo + 1.0 * sp) / (1.0 + 1.0 * sc)
        sp, sc, _, _ = tr.fuentes_gamma(fijo, ret, s, om, d, nu, np.zeros(n), reom)
    assert fijo == pytest.approx(1.0 / C["ce2"], rel=1e-3)


def test_gamma_no_se_produce_en_la_pared():
    """`Re_v = d^2 S/nu -> 0` con `d`, asi que `F_onset = 0` en la primera celda.

    El campo se produce **dentro** de la capa y baja a la pared por difusion. En
    region laminar `nu_t = 0`, o sea difunde con `nu` sola: `delta^2/nu ~ 10`
    tiempos convectivos a Re = 1e5. Por eso un transitorio corto no dice nada.
    """
    ret = np.full(3, 600.0)
    s = np.full(3, 250.0)
    om, nu = s, 1e-5
    d = np.array([1e-6, 1e-4, 1e-2])          # pared, dentro de la capa, fuera
    reom = tr.re_omega(om, d, nu)
    _, _, f_on, _ = tr.fuentes_gamma(np.full(3, 0.02), ret, s, om, d, nu,
                                     np.zeros(3), reom)
    assert f_on[0] == 0.0
    assert f_on[2] > 0.0


def test_gamma_sep_solo_se_enciende_con_cizalla_de_sobra():
    """La rama de separacion pide `Re_v > 3.235 Re_theta_c`, no menos.

    Es la rama que importa a Re = 1e5: la transicion natural no dispara ahi
    (`Re_theta ~ 120` frente a `Re_theta_t ~ 1000`), y lo que transiciona es la
    burbuja.
    """
    nu, d, ret = 1e-5, 1e-3, np.float64(300.0)
    rec = float(tr.re_theta_c(ret))
    for factor, encendida in ((0.5, False), (1.0, False), (10.0, True)):
        s = factor * 3.235 * rec * nu / (d * d)
        g = tr.gamma_efectiva(np.float64(0.0), ret, s, d, nu,
                              np.float64(0.0), np.float64(1.0))
        assert (float(g) > 1e-6) is encendida


# ---------------------------------------------------------------------------
# Acoplo a Spalart-Allmaras
# ---------------------------------------------------------------------------
def test_sin_intermitencia_la_ruta_de_sa_es_bit_a_bit_la_de_siempre():
    """Sin factores, `fuente_logistica` tiene que quedar intacta."""
    rng = np.random.default_rng(2)
    nt = rng.uniform(0.0, 1e-3, 4000)
    om = rng.uniform(1e-3, 1e5, 4000)
    d = rng.uniform(1e-6, 1.0, 4000)
    a = tu.fuente_logistica(nt, om, d, 1e-5, 2.5e-3)
    b = tu.fuente_logistica(nt, om, d, 1e-5, 2.5e-3, g_prod=None, g_dest=None)
    assert np.array_equal(a, b)


def test_gamma_uno_deja_sa_igual_y_gamma_cero_apaga_la_produccion():
    """Los dos limites del acoplo de Medida-Baeder.

    `gamma_eff = 1` tiene que devolver exactamente SA. `gamma_eff = 0` anula la
    produccion y deja la destruccion al 10 %: `nu_tilde` decae, no se dispara.
    """
    rng = np.random.default_rng(3)
    nt = rng.uniform(1e-8, 1e-3, 4000)
    om = rng.uniform(1e-3, 1e5, 4000)
    d = rng.uniform(1e-6, 1.0, 4000)
    uno = np.ones_like(nt)
    base = tu.fuente_logistica(nt, om, d, 1e-5, 2.5e-3)
    unos = tr.factores_gamma_retheta(uno)
    assert tu.fuente_logistica(nt, om, d, 1e-5, 2.5e-3, np,
                               *unos) == pytest.approx(base, rel=1e-12)
    ceros = tr.factores_gamma_retheta(np.zeros_like(nt))
    apagada = tu.fuente_logistica(nt, om, d, 1e-5, 2.5e-3, np, *ceros)
    assert np.all(apagada <= nt * (1.0 + 1e-12))
    assert np.all(apagada > 0.0)


def test_gamma_no_se_sale_de_cero_uno_con_el_solver(perfil):
    """Acoplado y con `dt` 200 veces el de trabajo. Solo robustez."""
    X, Y, info = perfil
    s = Solver(X, Y, info, nu=1e-5, alfa=5.0, dt=0.5, turbulento=True,
               transicion="gamma_retheta", tu_inf=0.371)
    for _ in range(5):
        s.paso()
        assert np.all(np.isfinite(s.gamma))
        assert s.gamma.min() >= 0.0 and s.gamma.max() <= 1.0
        assert np.all(np.isfinite(s.rethetat))
        assert s.rethetat.min() >= C["rethetat_min"] - 1e-9
        assert np.all(np.isfinite(s.nu_tilde)) and s.nu_tilde.min() >= 0.0
