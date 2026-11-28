"""Malla C con suelo movil (`malla_suelo`) y Poisson directo."""
import numpy as np
import pytest

from curvo import operadores as op
from curvo import proyeccion as pr
from curvo.malla_suelo import ENTRADA, SALIDA, SUELO, generar_suelo
from curvo.metrica import Metrica
from curvo.solver import Solver


def _cilindro(hueco, n_lado=48):
    t = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    return generar_suelo(0.5 * np.cos(t), 0.5 * np.sin(t), -0.5 - hueco, dn_pared=2e-3,
                         entrada=8, salida=8, techo=8, n_lado=n_lado)


@pytest.mark.parametrize("hueco", [0.2, 2.0])
def test_malla_valida_y_fronteras(hueco):
    X, Y, info = _cilindro(hueco)
    assert Metrica(X, Y).J.min() > 0
    tipos = set(np.unique(info["norte"]))
    assert {ENTRADA, SALIDA, SUELO} <= tipos
    yc = 0.5 * (Y[-1, :-1] + Y[-1, 1:])
    assert np.allclose(yc[info["norte"] == SUELO], -0.5 - hueco)
    # el corte solo va detras: las celdas de pared son un tramo contiguo en el centro
    p = np.flatnonzero(info["pared"])
    assert np.all(np.diff(p) == 1) and p[0] == info["n_corte"][0]


def test_contorno_horario_igual_que_antihorario():
    t = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    x, y = 0.5 * np.cos(t), 0.5 * np.sin(t)
    a = generar_suelo(x, y, -1.0, dn_pared=2e-3, entrada=8, salida=8, techo=8, n_lado=48)
    b = generar_suelo(x[::-1], y[::-1], -1.0, dn_pared=2e-3, entrada=8, salida=8, techo=8,
                      n_lado=48)
    assert np.allclose(a[0], b[0]) and np.allclose(a[1], b[1])


def test_poisson_directo_proyecta_exacto():
    X, Y, info = _cilindro(0.2)
    s = Solver(X, Y, info, nu=1 / 40, dt=0.01)
    assert s.directo is not None
    mx, me = s.met.flujo_uniforme(1.0, 0.0)
    me = me.copy()
    me[0] = np.where(s.corte, me[0], 0.0)
    mx, me, _, _ = pr.proyectar(s.met, mx, me, bc=s.bc_p, corte=s.corte, directo=s.directo)
    assert np.abs(op.divergencia(mx, me)).max() < 1e-12


def test_suelo_mueve_el_fluido_pegado():
    """Unos pasos: la fila junto al suelo va a u_inf (suelo movil), no a 0."""
    X, Y, info = _cilindro(0.5)
    s = Solver(X, Y, info, nu=1 / 40, dt=0.01)
    for _ in range(20):
        s.paso()
    suelo = np.asarray(info["norte"]) == SUELO
    assert np.isfinite(s.u).all()
    assert np.abs(s.u[-1][suelo] - 1.0).max() < 0.2


@pytest.mark.parametrize("rc", [True, False])
def test_rhie_chow_amortigua_tablero(rc):
    """Un tablero puro en p: con Rhie-Chow lo ven los flujos y la proyeccion lo quita."""
    X, Y, info = _cilindro(0.5)
    s = Solver(X, Y, info, nu=1 / 40, dt=0.01, dt_rc=0.01, rhie_chow=rc)   # RC con el dt del test
    j, i = np.indices(s.p.shape)
    tablero = 1e-2 * (-1.0) ** (i + j)
    s.p = s.p + tablero

    def amp():
        return abs(np.mean((s.p[5:-5, 5:-5] - np.mean(s.p[5:-5, 5:-5])) * tablero[5:-5, 5:-5]))

    a0 = amp()
    for _ in range(5):
        s.paso()
    if rc:
        assert amp() < 0.1 * a0
    else:
        assert amp() > 0.5 * a0          # sin RC nada lo ve: se queda


@pytest.mark.parametrize("h", [2.0, 4.0])
def test_alerón_alto_columnas_normales(h):
    """Malla v2: la columna de Laplace se remuestrea antes de mezclarla con la normal.
    Antes llegaba al suelo a 58-80° de la normal a h/c 2-4 y la presión reventaba."""
    import sys
    sys.path.insert(0, "scripts")
    from bateria_mallas import naca
    from curvo import malla as M
    px, py = naca("4412", 0.0)
    X, Y, info = generar_suelo(px, -py, -py.max() - h, **M.malla_para_re(5e5))
    s = info["norte"] == SUELO
    i = np.flatnonzero(s[:-1] & s[1:]) + 1        # vertices interiores del suelo (no las esquinas)
    dx, dy = X[-1, i] - X[-2, i], Y[-1, i] - Y[-2, i]
    desvio = np.degrees(np.arctan2(np.abs(dx), np.abs(dy)))
    assert desvio.max() < 5.0
    q = M.calidad(X, Y, perfil=info)
    assert q["ortogonalidad_p50"] > 70.0 and q["ortogonalidad_pared_min"] > 45.0
