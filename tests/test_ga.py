"""GA sobre el curvo: genotipo, restricciones estructurales, generacion y puente al solver."""
import glob
import json
import os

import numpy as np
import pytest

import curvo.malla as M
from ga import geometria as G
from ga import optimizador as O

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PERFILES = sorted(p for p in glob.glob(os.path.join(RAIZ, "profiles", "*")) if "cilindro" not in p)


def base(nombre="AG24"):
    return G.Base(*M.leer_dat(os.path.join(RAIZ, "profiles", nombre)), nombre=nombre)


@pytest.mark.parametrize("ruta", PERFILES, ids=os.path.basename)
def test_base_se_reconstruye_valida_y_malla(ruta):
    b = G.Base(*M.leer_dat(ruta))
    g = b.genes_cero()
    g[-1] = b.prop["gap"]                       # el gap del .dat, sin llevarlo a rango
    x, c, t = b.forma(g)
    assert np.allclose(t, b.t, atol=1e-12) and np.allclose(c, b.c, atol=1e-12)
    ok, motivos, _ = b.validar(b.genes_cero())
    assert ok, motivos
    assert G.mallable(*b.contorno(b.genes_cero()))[0]


def test_cuerda_fija_y_sin_cuspides_en_toda_la_caja():
    """LE en (0,0), TE medio en (1,0), y el radio solo escala por exp(2 dt(0))."""
    b = base()
    rng = np.random.default_rng(1)
    for _ in range(300):
        g = b.acotar(b.genes_cero() + rng.uniform(-1, 1, G.N_GENES) * np.r_[
            [G.DT_MAX] * G.N_CTRL, [G.DC_MAX] * (G.N_CTRL - 2), [3e-3]])
        x, c, t = b.forma(g)
        assert x[0] == 0.0 and t[0] == 0.0 and c[0] == pytest.approx(b.c[0], abs=1e-15)
        assert c[-1] == pytest.approx(b.c[-1], abs=1e-15)
        # el ajuste del radio mira x < 0.01, donde dt ya no vale exactamente dt(0):
        # se comprueba la cota, que es lo que impide la cuspide
        r = G.propiedades(x, c, t)["r_le"]
        assert r >= 0.25 * b.prop["r_le"]
        assert np.all(t[1:] > 0)


def test_restricciones_rechazan_lo_que_deben():
    b = base()
    n = G.N_CTRL
    L = G.LIMITES

    def motivo(g, **lim):
        return " | ".join(b.validar(g, lim)[1])

    g = b.genes_cero()
    g[:n] = np.log(L["f_inercia"] ** (1 / 3)) - 0.05    # uniforme: I x (0.95^3 f)
    assert "inercia" in motivo(g)
    g = b.genes_cero()
    g[:n] = np.log(0.9 * L["f_cajon"])                  # fuera de la caja de genes a proposito
    assert "cajon" in motivo(g, f_inercia=0.0)
    g = b.genes_cero()
    g[0] = -0.5                                         # radio x0.37: AG24 r/t2 0.79 -> 0.29
    assert "morro agudo" in motivo(g)
    g = b.genes_cero()
    g[1:n - 1] = 0.5                                    # cuerpo inflado sin tocar la punta
    assert "morro" in motivo(g)
    g = b.genes_cero()
    g[n:-1] = G.DC_MAX * (-1.0) ** np.arange(n - 2)     # alternos al tope: Bernstein no ondula
    assert motivo(g) == ""
    x = b.x                                             # el guarda, sobre una cara con 2 periodos
    assert G.inflexiones(x, b.c + 0.01 * np.sin(4 * np.pi * x), b.t)[0] >= 3
    g = b.genes_cero()
    g[-1] = 1e-3
    assert "gap" in motivo(g)
    g = b.genes_cero()
    g[:n] = 0.2                                         # mas grueso: valido
    assert motivo(g) == ""
    g = b.genes_cero()
    g[:n] = np.log(L["f_inercia"] ** (1 / 3)) + 0.03    # justo encima del suelo: valido
    assert motivo(g) == ""


def test_gap_del_te_es_el_gen():
    b = base()
    rng = np.random.default_rng(2)
    for _ in range(50):
        g = b.acotar(O.mutar(b.genes_cero(), rng, O.CONFIG, 3.0))
        assert b.forma(g)[2][-1] == pytest.approx(g[-1], abs=1e-15)


def test_cruce_no_es_contractivo():
    cfg = dict(O.CONFIG)
    rng = np.random.default_rng(0)
    g1, g2 = np.zeros(G.N_GENES), np.ones(G.N_GENES)
    h = np.array([O.cruzar(g1, g2, rng, cfg) for _ in range(2000)])
    assert h.min() < -0.2 and h.max() > 1.2
    assert h.var() > 1.0 / 12                   # mas que la uniforme entre padres


def test_generacion_completa_es_valida_y_mallable():
    """Lo que entra en la poblacion pasa restricciones y malla; los elites no se tocan."""
    b = base()
    cfg = dict(O.CONFIG, poblacion=8, elites=2)
    rng = np.random.default_rng(3)
    descartes = {}
    pob = O.poblacion_inicial(b, rng, cfg, descartes)
    assert len(pob) == 8 and np.allclose(pob[0].genes, b.genes_cero())
    for k, ind in enumerate(pob):               # fitness de mentira: el mas grueso gana
        ind.fitness, ind.evaluado, ind.malla = float(ind.genes[3]), True, None
    pob[-1].fitness = None                      # una simulacion fallida
    hijos = O.nueva_generacion(b, pob, rng, cfg, descartes)
    assert len(hijos) == 8
    elites = sorted(pob, key=O.Individuo.clave, reverse=True)[:2]
    assert hijos[0] is not elites[0] and np.array_equal(hijos[0].genes, elites[0].genes)
    assert hijos[0].evaluado and hijos[0].fitness == elites[0].fitness
    for h in hijos[2:]:
        assert not h.evaluado
        assert b.validar(h.genes, cfg["limites"])[0]
        X, Y, info = h.malla
        assert M.calidad(X, Y, perfil=info)["valida"] and info["te_modelo"] != "cola"


def test_checkpoint_ida_y_vuelta(tmp_path):
    b = base()
    ind = O.Individuo(b.genes_cero())
    ind.fitness, ind.evaluado, ind.resultados = 12.5, True, {"4.0": {"ld": 12.5}}
    ruta = str(tmp_path / "estado.json")
    O.guardar_estado(ruta, dict(O.CONFIG), 3, [ind], ind, [{"gen": 0}], 1)
    e = json.load(open(ruta))
    r = O.Individuo.de_dict(e["poblacion"][0])
    assert np.array_equal(r.genes, ind.genes) and r.fitness == 12.5 and r.evaluado
    assert e["gen"] == 3 and e["sin_mejora"] == 1


def test_simular_en_gpu_corto():
    """Puente GA -> curvo: corre, devuelve fuerzas finitas y dice por que paro (< 1 min)."""
    pytest.importorskip("cupy")
    b = base()
    ok, X, Y, info, _ = G.mallable(*b.contorno(b.genes_cero()))
    assert ok
    cfg = dict(O.CONFIG, t_final=0.5)
    f = O.simular(X, Y, info, 4.0, cfg)
    assert "fallo" not in f, f
    assert np.isfinite(f["cl"]) and np.isfinite(f["cd"]) and f["cd"] > 0
    assert f["parada"] == "tope t_final" and not f["convergida"]
    assert f["t"] == pytest.approx(0.5, abs=cfg["dt"] * cfg["cada"])


def test_bucle_para_reanuda_y_se_estanca(tmp_path, monkeypatch):
    """main() entero con un evaluador falso: STOP a mitad, reanudacion sin repetir, estancamiento."""
    llamadas = []

    def falso(X, Y, info, alfa, cfg):
        llamadas.append(1)
        if len(llamadas) == 3:
            open(os.path.join(cfg["salida"], "STOP"), "w").close()
        return dict(cl=0.5, cd=0.02, ld=25.0, convergida=True, parada="convergida",
                    t=1.0, segundos=0.0)

    monkeypatch.setattr(O, "simular", falso)
    cfg = dict(base="profiles/AG24", salida=str(tmp_path), poblacion=4, elites=1,
               generaciones=20, paciencia=2, gpus=[0], por_gpu=1)   # serie: el falso no cruza procesos
    r = O.main(cfg)
    assert r["parado"] and len(llamadas) == 3
    r = O.main(cfg)                     # el STOP que quedo no para la reanudacion
    # 1 que faltaba de la gen 1 + 3 hijos por generacion; fitness plano -> para a la 3.a
    assert len(r["historial"]) == 3 and len(llamadas) == 4 + 3 + 3
    assert len(open(tmp_path / "evaluaciones.jsonl").readlines()) == len(llamadas)
    assert os.path.exists(tmp_path / "mejor.dat")


def test_paralelo_reparte_entre_gpus(tmp_path):
    """Mas tareas (3 ind x 2 alfas) que huecos (2): todas acaban, en las dos GPUs, una fila por ind."""
    pytest.importorskip("cupy")
    cfg = dict(base="profiles/AG24", salida=str(tmp_path), poblacion=3, elites=1,
               generaciones=1, alfas=[2.0, 4.0], t_final=0.1, gpus=[0, 1], por_gpu=1)
    r = O.main(cfg)
    filas = [json.loads(l) for l in open(tmp_path / "evaluaciones.jsonl")]
    assert len(filas) == 3 and all(f["fitness"] is not None for f in filas)
    gpus = {res["gpu"] for f in filas for res in f["resultados"].values()}
    assert gpus == {0, 1}
    assert r["mejor"].fitness == max(f["fitness"] for f in filas)


def test_c_min_rechaza_camber_negativo():
    b = base("NACA_0012")
    g = b.genes_cero()
    g[G.N_CTRL:-1] = -0.01
    assert b.validar(g)[0]
    ok, motivos, _ = b.validar(g, dict(c_min=0.0))
    assert not ok and motivos[0].startswith("camber")
    g[G.N_CTRL:-1] = 0.01
    assert b.validar(g, dict(c_min=0.0))[0]


def test_t_min_es_suelo_absoluto():
    b = base("NACA_0012")
    lim = dict(f_inercia=0.0, f_cajon=0.0, r_le_min=2e-4, r_t2_min=0.15, t_min=0.04)
    g = b.genes_cero()
    g[:G.N_CTRL] = np.log(0.35)                 # 4.2 %
    assert b.validar(g, lim)[0]
    g[:G.N_CTRL] = np.log(0.30)                 # 3.6 %
    ok, motivos, _ = b.validar(g, lim)
    assert not ok and motivos[0].startswith("espesor")
