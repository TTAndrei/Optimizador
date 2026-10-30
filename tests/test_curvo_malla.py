"""Tests del generador de malla C body-fitted (`curvo/malla.py`).

Sin GPU. El test que manda es el de conservacion geometrica: si la divergencia
discreta de una corriente uniforme no sale cero en maquina, hay un error de
metrica y todo lo que se construya encima esta mal.
"""

import os

import numpy as np
import pytest

from curvo import malla as M

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PERFILES = ["NACA_0012_sharp", "s1014.dat", "E387.dat", "SD7037.dat", "SG6043.dat",
            "GM15", "AG24", "NACA_0012", "MH32.dat"]

# Los tres de base roma del repo, que solo se mallan con la cola de cierre
# (COLA_TE). AG24 gap 9.7e-4 c, NACA_0012 gap 2.4e-3 c, MH32 gap 0.
PERFILES_ROMOS = ["AG24", "NACA_0012"]


def _perfil(nombre):
    return M.leer_dat(os.path.join(RAIZ, "profiles", nombre))


@pytest.fixture(scope="module")
def malla_naca():
    px, py = _perfil("NACA_0012_sharp")
    return M.generar_c(px, py)


# ---------------------------------------------------------------------------
# Conservacion geometrica
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("dn_pared", [2.0e-3, 1.0e-3, 1.9e-4])
@pytest.mark.parametrize("alpha", [0.0, 0.1, -0.35])
def test_corriente_uniforme_se_conserva(dn_pared, alpha):
    """div(u_inf) = 0 en maquina, a cualquier resolucion y cualquier angulo.

    Es exacto por construccion porque los vectores de area de cara salen del
    segmento recto entre vertices y telescopan sobre el cuadrilatero cerrado.
    Calcular las metricas diferenciando centros de celda rompe esto: medido,
    |div| pasa de 1e-16 a 2.4e-2 con celdas de area 2e-4.
    """
    px, py = _perfil("NACA_0012_sharp")
    X, Y, _ = M.generar_c(px, py, dn_pared=dn_pared)
    met = M.metricas(X, Y)
    div, escala = M.divergencia_uniforme(met, np.cos(alpha), np.sin(alpha))
    assert np.max(np.abs(div) / np.maximum(escala, 1e-300)) < 1e-13


def test_areas_de_cara_cierran_el_volumen(malla_naca):
    """Suma de los vectores de area de las 4 caras de cada celda = 0."""
    X, Y, _ = malla_naca
    m = M.metricas(X, Y)
    sx = m["Sx_xi"][:, 1:] - m["Sx_xi"][:, :-1] + m["Sx_eta"][1:, :] - m["Sx_eta"][:-1, :]
    sy = m["Sy_xi"][:, 1:] - m["Sy_xi"][:, :-1] + m["Sy_eta"][1:, :] - m["Sy_eta"][:-1, :]
    escala = np.abs(m["Sx_xi"][:, 1:]) + np.abs(m["Sy_xi"][:, 1:]) + 1e-300
    assert np.max(np.abs(sx) / escala) < 1e-13
    assert np.max(np.abs(sy) / escala) < 1e-13


# ---------------------------------------------------------------------------
# Validez geometrica
# ---------------------------------------------------------------------------
def test_pajarita_con_area_positiva_cuenta_como_plegada():
    """Un cuadrilatero cruzado puede tener area neta positiva; `calidad()` cuenta
    las celdas plegadas con `jacobiano_de_esquina`, que si lo caza."""
    X = np.array([[0.0, 4.0], [1.0, 0.0]])
    Y = np.array([[0.0, 0.0], [2.0, 1.0]])
    assert M.metricas(X, Y)["J"][0, 0] > 0.0
    assert M.jacobiano_de_esquina(X, Y)[0, 0] < 0.0


@pytest.mark.parametrize("nombre", PERFILES)
def test_perfiles_reales_dan_malla_utilizable(nombre):
    """Los perfiles reales del repo se mallan sin celdas cruzadas."""
    px, py = _perfil(nombre)
    X, Y, _ = M.generar_c(px, py)
    q = M.calidad(X, Y)
    assert q["j_negativos"] == 0, q["fallos"]
    assert q["valida"], q["fallos"]


@pytest.mark.parametrize("nombre", PERFILES_ROMOS)
def test_base_roma_sin_cola_no_se_malla(nombre):
    """La marcha sola no malla la base plana; la base recta (parche eliptico) si.

    Colgar el corte de estela del punto medio de la base plana (`cola_te = 0`)
    deja una esquina concava de 90 grados a cada lado que la marcha hiperbolica
    no resuelve: celdas plegadas en las dos uniones base-estela. Ver BASE_RECTA.

    El test fija el mecanismo, no solo el sintoma: comprueba que las celdas
    plegadas de la marcha sola estan **en el borde de salida**, no en el morro.
    """
    px, py = _perfil(nombre)
    X, Y, info = M.generar_c(px, py, cola_te=0.0, base_recta=False)
    malas = np.argwhere(M.jacobiano_de_esquina(X, Y) <= 0.0)
    assert len(malas), "sin cola la base plana tiene que plegar la marcha"
    i0, i1 = info["perfil"]
    assert all(abs(i - i0) < 16 or abs(i - (i1 - 1)) < 16 for _, i in malas), malas

    X, Y, info = M.generar_c(px, py)
    assert info["te_modelo"] == "recta" and info["cola_rel"] == 0.0
    q = M.calidad(X, Y, perfil=info)
    assert q["j_negativos"] == 0, q["fallos"]
    assert q["valida"], q["fallos"]


@pytest.mark.parametrize("nombre", PERFILES_ROMOS)
def test_cola_no_mueve_ningun_punto_del_perfil(nombre):
    """La cola solo anade: las dos esquinas reales del TE siguen donde estaban.

    Es la diferencia con afilar al punto medio, que las desplaza gap/2 aguas
    arriba. Lo que se compara es el contorno con y sin cola quitando los puntos
    de la cola: tienen que ser el mismo punto a punto.
    """
    px, py = _perfil(nombre)
    sx, sy, info = M.redistribuir_superficie(px, py)
    sx0, sy0, info0 = M.redistribuir_superficie(px, py, cola_te=0.0)
    nb = info["n_base"]
    assert nb == info0["n_base"] and nb > 0
    assert np.allclose(sx[nb:-nb], sx0[nb:-nb], atol=0, rtol=0)
    assert np.allclose(sy[nb:-nb], sy0[nb:-nb], atol=0, rtol=0)


def test_te_afilado_no_pasa_por_la_cola():
    """Un perfil de TE afilado sale identico con cualquier `cola_te`.

    La rama de base roma no se toca cuando `gap = 0`, asi que el cambio no
    puede haber tocado los seis perfiles que ya mallaban.
    """
    px, py = _perfil("NACA_0012_sharp")
    X0, Y0, i0 = M.generar_c(px, py, cola_te=0.0)
    X1, Y1, i1 = M.generar_c(px, py, cola_te=8.0)
    X2, Y2, i2 = M.generar_c(px, py, base_recta=False)
    assert i0["n_base"] == 0 and i1["cola_rel"] == 0.0 and i0["te_modelo"] == "afilado"
    assert np.array_equal(X0, X1) and np.array_equal(Y0, Y1)
    assert np.array_equal(X0, X2) and np.array_equal(Y0, Y2)


@pytest.mark.parametrize("nombre", PERFILES_ROMOS)
def test_base_recta_es_la_base_real(nombre):
    """j=0 es la base plana entre las dos esquinas reales, y la primera capa
    sobre ella tiene el paso de pared pedido (el y+ no cambia)."""
    px, py = _perfil(nombre)
    X, Y, info = M.generar_c(px, py)
    i0, i1 = info["perfil"]
    nb = info["n_base"]
    assert np.hypot(X[0, i0 + nb] - px[-1], Y[0, i0 + nb] - py[-1]) < 1e-12   # esquina intrados
    assert np.hypot(X[0, i1 - 1 - nb] - px[0], Y[0, i1 - 1 - nb] - py[0]) < 1e-12
    base = np.column_stack([X[0, i0:i0 + nb + 1], Y[0, i0:i0 + nb + 1]])
    d = base[-1] - base[0]
    assert np.abs(d[0] * (base[:, 1] - base[0, 1]) - d[1] * (base[:, 0] - base[0, 0])).max() < 1e-15
    dn = np.hypot(X[1, i0 + 1:i0 + nb] - X[0, i0 + 1:i0 + nb], Y[1, i0 + 1:i0 + nb] - Y[0, i0 + 1:i0 + nb])
    assert np.allclose(dn, M.DN_PARED, rtol=1e-6)


def test_base_recta_mantiene_la_simetria():
    """NACA_0012 romo: la malla sigue siendo espejo, asi que Cl = 0 a alfa = 0 es exacto."""
    X, Y, info = M.generar_c(*_perfil("NACA_0012"))
    assert info["te_modelo"] == "recta"
    assert np.abs(Y + Y[:, ::-1]).max() < 1e-11
    assert np.abs(X - X[:, ::-1]).max() < 1e-11


def test_base_gruesa_vuelve_a_la_cola():
    """Por encima de GAP_RECTA_MAX la base recta no es valida y se usa la cola, avisando."""
    px, py = _perfil("NACA_0012")
    x0 = px.min()
    py = py + np.sign(py) * 0.5 * 1.0e-2 * (px - x0) / (px.max() - x0)   # gap ~1.2 % de cuerda
    X, Y, info = M.generar_c(px, py)
    assert info["gap_rel"] > M.GAP_RECTA_MAX
    assert info["te_modelo"] == "cola" and info["cola_rel"] > 0.0


def test_paso_de_pared_es_el_pedido(malla_naca):
    """Sobre el perfil, y solo sobre el perfil: en la estela `dn` crece a proposito.

    El tope no es `dn_pared` sino `max(dn_pared, ds/aspecto_max)`: con el defecto
    de 8.0e-5 el suelo de ASPECTO_MAX manda en el centro de la cuerda, donde `ds`
    vale ~1.3e-2, y el paso realizado sube ahi a 1.3e-4. Eso es el diseno, no una
    desviacion -- ver ASPECTO_MAX. Lo que se comprueba es que **el minimo es el
    pedido** y que el maximo no se pasa del suelo de aspecto.
    """
    X, Y, info = malla_naca
    q = M.calidad(X, Y, perfil=info)
    i0, i1 = info["perfil"]
    ds = np.hypot(np.diff(X[0]), np.diff(Y[0]))[i0:i1]
    techo = max(info["dn_pared"], float(ds.max()) / info["aspecto_max"])
    assert q["dn_pared_min"] == pytest.approx(info["dn_pared"], rel=0.25)
    assert q["dn_pared_max"] == pytest.approx(techo, rel=0.25)


@pytest.mark.parametrize("dn_pared", [2.0e-3, 1.9e-4])
def test_el_tope_de_aspecto_no_toca_el_perfil(dn_pared):
    """ASPECTO_MAX baja la relacion de aspecto sin aflojar la pared del cuerpo.

    La celda mala estaba en el corte de estela: `dn` seguia siendo el de pared 18
    cuerdas aguas abajo, donde `ds` ya vale 1.73. Medido a y+=1: 9142 sin tope,
    507 con tope, y el espaciado de pared sobre el perfil sin tocar.
    """
    px, py = _perfil("NACA_0012_sharp")
    kw = dict(dn_pared=dn_pared, n_capas_pared=15, crecimiento_pared=1.0)
    X0, Y0, i0 = M.generar_c(px, py, aspecto_max=np.inf, **kw)
    X1, Y1, i1 = M.generar_c(px, py, **kw)
    q0, q1 = M.calidad(X0, Y0, perfil=i0), M.calidad(X1, Y1, perfil=i1)

    assert q1["aspecto_max"] < 0.6 * q0["aspecto_max"]
    assert q1["dn_pared_max"] == pytest.approx(q0["dn_pared_max"], rel=1e-3)
    assert q1["j_negativos"] == 0
    assert q1["ortogonalidad_pared_min"] == pytest.approx(
        q0["ortogonalidad_pared_min"], abs=0.5)
    assert q1["valida"], q1["fallos"]


def test_los_pasos_por_columna_suman_lo_mismo():
    """Todas las columnas llegan al campo lejano: frente comun, sin cizallamiento."""
    ds = np.linspace(1e-3, 2.0, 200)
    pasos = M.pasos_por_columna(ds, dn_pared=2.0e-3, aspecto_max=100.0)
    total = pasos.sum(axis=0)
    np.testing.assert_allclose(total, total[0], rtol=1e-12)
    assert (pasos[0] >= 2.0e-3 * 0.9).all()
    assert pasos[0, -1] > 9.0 * pasos[0, 0]          # la estela arranca gruesa


@pytest.mark.parametrize("dn_max", [0.5, 0.2, 0.05])
def test_dn_max_acota_el_espaciado_normal(dn_max):
    """Con tope, ninguna capa lo supera, y la malla sigue llegando al campo lejano.

    Sin tope el espaciado normal crece x514 con los valores por defecto (de
    1.78e-3 a 0.914). No es patologico -- el crecimiento es autosemejante -- pero
    no estaba acotado por diseno. Poner el tope cuesta capas: el avance pasa de
    geometrico a lineal en cuanto se alcanza.
    """
    px, py = _perfil("NACA_0012_sharp")
    X, Y, info = M.generar_c(px, py, dn_max=dn_max)
    q = M.calidad(X, Y)
    # 5 % de holgura: el tope va sobre el paso prescrito y la marcha impone
    # ortogonalidad y volumen, no distancia. Medido, se pasa un 1.6 %.
    assert q["dn_max"] <= dn_max * 1.05
    assert q["j_negativos"] == 0
    assert np.abs(Y).max() > 0.9 * M.DISTANCIA_LEJOS      # llega al campo lejano


def test_dn_max_infinito_no_cambia_nada(malla_naca):
    """El defecto es sin tope: la malla tiene que salir identica."""
    X, Y, _ = malla_naca
    px, py = _perfil("NACA_0012_sharp")
    X2, Y2, _ = M.generar_c(px, py, dn_max=np.inf)
    np.testing.assert_array_equal(X, X2)
    np.testing.assert_array_equal(Y, Y2)


def test_plan_de_pasos_respeta_la_capa_de_pared():
    """Los primeros n_capas_pared pasos son constantes; despues crece."""
    pasos = M.plan_de_pasos(dn_pared=2.0e-3, n_capas_pared=15, crecimiento_pared=1.0)
    np.testing.assert_allclose(pasos[:15], 2.0e-3, rtol=0, atol=1e-15)
    assert pasos[16] > pasos[15]
    assert pasos.sum() >= M.DISTANCIA_LEJOS


def test_la_capa_de_pared_mete_mas_celdas_en_la_capa_limite():
    """Mas capas dentro de 0.07c (espesor medido de la capa limite a x/c=0.5), y
    con espaciado uniforme en el tramo donde esta el grueso del cizallamiento.

    El criterio no puede ser el `dn` maximo dentro de 0.07c: con el paso de pared
    de etapa 2 las 15 capas solo cubren 2.9e-3, asi que casi todo ese tramo lo
    pone el crecimiento geometrico en los dos casos y el maximo sale igual (se
    midio: 7.049e-3 frente a 7.045e-3). Lo que compra el bloque de pared es la
    **uniformidad dentro de el**, y eso es lo que se mide.
    """
    px, py = _perfil("NACA_0012_sharp")

    def dentro_de(**kw):
        X, Y, info = M.generar_c(px, py, **kw)
        i0, i1 = info["perfil"]
        l_eta = np.hypot(X[1:, :-1] - X[:-1, :-1], Y[1:, :-1] - Y[:-1, :-1])
        d = l_eta[:, i0:i1].mean(axis=1)
        n = int((np.cumsum(d) < 0.07).sum())
        return n, float(d[:15].max() / d[:15].min())

    n_sin, razon_sin = dentro_de(n_capas_pared=0)
    n_con, razon_con = dentro_de(n_capas_pared=15, crecimiento_pared=1.0)
    assert n_con > n_sin
    # No es 1.0 en maquina: `crecimiento_pared=1.0` fija el paso **prescrito**,
    # pero la marcha impone ortogonalidad y volumen, no distancia, y el espaciado
    # realizado se desvia algo. Medido sobre el perfil: 6.8e-3 con dn=2.0e-3,
    # 1.6e-4 con 1.9e-4 y 2.6e-5 con el defecto de 8.0e-5 -- cuanto mas fina la
    # capa, mejor la reproduce. El `abs=1e-6` de antes no lo cumplia ningun caso.
    assert razon_con == pytest.approx(1.0, abs=1e-3)     # espaciado constante
    # Sin bloque de pared el crecimiento geometrico daria 1.12^14 = 4.9, pero el
    # suelo `ds/aspecto_max` aplana las primeras capas de la mayoria de columnas y
    # la media sobre el perfil baja a 3.74 (4.88 con `aspecto_max=inf`).
    assert razon_sin > 3.0


def test_sin_capa_de_pared_la_malla_no_cambia():
    """`n_capas_pared = 0` tiene que ser una no-operacion.

    Ya no es el defecto -- desde la validacion 1 el defecto es 15 capas de
    espaciado constante -- asi que las dos mallas se piden explicitamente.
    """
    px, py = _perfil("NACA_0012_sharp")
    X, Y, _ = M.generar_c(px, py, n_capas_pared=0, crecimiento_pared=1.5)
    X2, Y2, _ = M.generar_c(px, py, n_capas_pared=0)
    np.testing.assert_array_equal(X, X2)
    np.testing.assert_array_equal(Y, Y2)


def test_crecimiento_normal_acotado(malla_naca):
    X, Y, info = malla_naca
    q = M.calidad(X, Y)
    assert q["crecimiento_max"] < 1.30 * info["crecimiento"]


# ---------------------------------------------------------------------------
# Topologia del corte de estela
# ---------------------------------------------------------------------------
def test_corte_de_estela_es_espejo_exacto(malla_naca):
    """En j=0, la celda i y la N-1-i de la estela son el mismo punto fisico.

    De esto depende que el emparejamiento del corte dentro del solver sea una
    permutacion de indices exacta y no una interpolacion.
    """
    X, Y, info = malla_naca
    a, b = info["estela_inf"]
    N = X.shape[1]
    np.testing.assert_allclose(X[0, a:b], X[0, N - b:N - a][::-1], rtol=0, atol=1e-14)
    np.testing.assert_allclose(Y[0, a:b], Y[0, N - b:N - a][::-1], rtol=0, atol=1e-14)


def test_la_estela_esta_en_la_linea_del_te(malla_naca):
    X, Y, info = malla_naca
    a, b = info["estela_inf"]
    y_te = Y[0, info["perfil"][0]]
    np.testing.assert_allclose(Y[0, a:b], y_te, atol=1e-14)
    assert X[0, a] == pytest.approx(info["x_out"])


# ---------------------------------------------------------------------------
# Simetria
# ---------------------------------------------------------------------------
def test_perfil_simetrico_da_malla_simetrica():
    """NACA 0012 a alpha=0: la malla tiene que ser simetrica respecto a y=0.

    En malla adaptada el angulo de ataque se aplica a la corriente, no a la
    geometria, asi que esta simetria es la que hace exacto el test de Cl = 0.
    """
    px, py = _perfil("NACA_0012_sharp")
    X, Y, info = M.generar_c(px, py)
    N = X.shape[1]
    esc = max(np.abs(X).max(), np.abs(Y).max())
    assert np.max(np.abs(X - X[:, ::-1])) / esc < 1e-9
    assert np.max(np.abs(Y + Y[:, ::-1])) / esc < 1e-9


# ---------------------------------------------------------------------------
# Borde de salida romo
# ---------------------------------------------------------------------------
def test_base_subcelda_se_afila_y_se_reporta():
    """Una base mas fina que el paso de pared no se puede resolver: se afila.

    Lo importante es que quede constancia: `te_afilado` es la bandera que
    distingue una geometria respetada de una modificada a proposito.
    """
    px, py = _perfil("NACA_0012_sharp")
    p = np.column_stack([px, py])
    p[0, 1] += 3.0e-4                            # abre una base de 6e-4
    p[-1, 1] -= 3.0e-4
    _, rangos = M.curva_inicial(p[:, 0], p[:, 1], dn_pared=2.0e-3)
    assert rangos["gap_te"] > 5.0e-4
    assert rangos["te_afilado"] is True
    assert rangos["n_base"] == 0


def test_te_afilado_no_se_marca_como_romo():
    px, py = _perfil("NACA_0012_sharp")
    _, rangos = M.curva_inicial(px, py)
    assert rangos["gap_te"] == 0.0
    assert rangos["te_afilado"] is False


# ---------------------------------------------------------------------------
# Distribucion de superficie
# ---------------------------------------------------------------------------
def test_la_superficie_pasa_por_la_geometria():
    """Los puntos redistribuidos caen sobre el contorno original.

    Con tolerancia de la flecha del spline: lo que se comprueba es que la
    redistribucion no deforma el perfil, no que interpole los puntos dados.
    """
    px, py = _perfil("E387.dat")
    sx, sy, _ = M.redistribuir_superficie(px, py, 256)
    a = np.column_stack([px, py])[:-1]
    b = np.column_stack([px, py])[1:]
    ab = b - a
    largo = np.maximum((ab * ab).sum(1), 1e-300)
    pt = np.column_stack([sx, sy])
    t = np.clip(((pt[:, None] - a[None]) * ab[None]).sum(2) / largo[None], 0.0, 1.0)
    proy = a[None] + t[..., None] * ab[None]
    d = np.min(np.hypot(*(pt[:, None] - proy).transpose(2, 0, 1)), axis=1)
    assert d.max() < 1.0e-3


def test_agrupamiento_en_le_y_te():
    px, py = _perfil("NACA_0012_sharp")
    sx, sy, info = M.redistribuir_superficie(px, py, 256)
    d = np.hypot(np.diff(sx), np.diff(sy))
    i_le = info["i_le"]
    assert d[0] < 0.4 * d.max()                  # TE agrupado
    assert d[i_le] < 0.4 * d.max()               # LE agrupado


# ---------------------------------------------------------------------------
# Coste
# ---------------------------------------------------------------------------
def test_generar_es_barato():
    """El GA paga ~12 min por evaluacion CFD: mallar tiene que ser ruido."""
    import time
    px, py = _perfil("NACA_0012_sharp")
    M.generar_c(px, py)                          # calentar scipy
    t0 = time.time()
    for _ in range(5):
        M.generar_c(px, py)
    assert (time.time() - t0) / 5.0 < 1.0


def test_dibujar_escribe_la_figura(tmp_path):
    """Humo: la figura se genera y no es un fichero vacio."""
    px, py = _perfil("NACA_0012_sharp")
    X, Y, info = M.generar_c(px, py)
    destino = tmp_path / "malla.png"
    M.dibujar(X, Y, str(destino), rangos=info, titulo="prueba")
    assert destino.exists() and destino.stat().st_size > 10_000
