"""Estudio: contrato de modulos, esquema, CLI, MCP y un run de extremo a extremo en CPU."""
import json

import pytest

from estudio import cli, mcp_servidor
from estudio.nucleo import esquema, registro, runs, trabajador

MODULOS = registro.modulos()


def test_registro_tiene_los_analisis():
    assert {"incompresible", "incompresible_movil", "multielemento", "compresible", "compresible_movil",
            "optimizacion"} <= set(MODULOS)


@pytest.mark.parametrize("mid", list(MODULOS))
def test_contrato_y_defectos_validos(mid):
    m = MODULOS[mid]
    claves = [p.clave for p in esquema.params_de(m)]
    assert len(claves) == len(set(claves)), "claves repetidas"
    for p in esquema.params_de(m):
        assert p.tipo in esquema.TIPOS and p.nivel in ("basico", "avanzado")
        if p.tipo == "c":
            assert p.defecto in p.valores_opcion()
        for k in (p.visible_si or {}):
            assert k in claves, f"{p.clave}: visible_si sobre {k} desconocida"
    _, avisos = esquema.comprobar(m, esquema.defectos(m))
    assert not [a for a in avisos if a.nivel == "error"], avisos
    json.dumps(esquema.describir(m))
    for nombre, preset in getattr(m, "PRESETS", {}).items():
        assert set(preset) <= set(claves), f"preset {nombre} con claves desconocidas"


def test_sugerir_sigue_el_protocolo():
    s = cli.sugerir("incompresible", {"re": 1e5})
    assert s["dn_pared"] == pytest.approx(4.5e-5) and s["dtype"] == "float32" and s["dt"] == 2.5e-3
    assert cli.sugerir("incompresible", {"re": 1e7})["dtype"] == "float64"


def test_validar_bloquea_combinaciones_que_el_solver_rechaza():
    r = cli.validar("incompresible_movil", {"movimiento": "seno", "topologia": "O", "transicion": "none"})
    assert not r["valido"] and any(a["clave"] == "topologia" for a in r["avisos"])
    r = cli.validar("incompresible", {"topologia": "suelo", "alfa": 4.0, "transicion": "none"})
    assert any(a["clave"] == "alfa" and a["nivel"] == "error" for a in r["avisos"])


def test_listas_y_lotes():
    m = MODULOS["incompresible"]
    p, avisos = esquema.comprobar(m, esquema.completar(m, {"alfa": ["0", "4"], "re": [1e5, 2e5]}))
    assert not [a for a in avisos if a.nivel == "error"]
    assert len(esquema.expandir(m, p)) == 4
    _, avisos = esquema.comprobar(m, esquema.completar(m, {"dt": [1e-3, 2e-3]}))
    assert any(a.clave == "dt" and a.nivel == "error" for a in avisos)


def test_opciones_con_texto_none_no_son_vacio():
    m = MODULOS["incompresible"]
    p, avisos = esquema.comprobar(m, esquema.completar(m, {"transicion": "none", "dn_max": "none"}))
    assert p["transicion"] == "none" and p["dn_max"] is None


def test_mcp_lista_y_llama():
    r = mcp_servidor.atender({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert {"lanzar", "describir", "estado"} <= {t["name"] for t in r["result"]["tools"]}
    r = mcp_servidor.atender({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                              "params": {"name": "validar", "arguments": {"modulo": "incompresible"}}})
    assert not r["result"]["isError"] and json.loads(r["result"]["content"][0]["text"])["valido"]
    assert mcp_servidor.atender({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None


def test_run_de_extremo_a_extremo_en_cpu(tmp_path, monkeypatch):
    monkeypatch.setattr(runs, "RUNS", tmp_path)
    p = dict(perfil="profiles/NACA_0012_sharp", re=1000.0, alfa=4.0, turbulento=False, n_sup=96, n_estela=32,
             distancia_lejos=4.0, x_out=6.0, dn_pared=2e-3, n_capas_pared=4, aspecto_max=100.0, t_final=0.01,
             dt=5e-3, cada_historia=1, cada_campo=0, backend="numpy", dtype="float64", tol_fuerzas=0.0)
    carpeta = runs.crear("incompresible", p, "prueba")
    assert trabajador.correr(carpeta) == 0
    est = runs.estado(carpeta)
    assert est["estado"] == "terminado"
    res = runs.resultados(carpeta)
    assert res["pasos"] == 2 and 0 < res["y_mas_max"] < 1
    assert (carpeta / "vivo.npz").exists() and (carpeta / "historia.npz").exists()


def test_cada_estudio_malla_por_su_cuenta():
    # sin pagina de malla aparte: cada estudio trae sus parametros de malla, su 'sugerido' y su vista previa
    assert "mallado" not in MODULOS and "mallado3d" not in MODULOS
    ex = cli.sugerir("incompresible", {"re": 1e5, "exactitud": True})
    assert (ex["n_sup"], ex["n_estela"], ex["crecimiento"]) == (512, 128, 1.08)
    assert cli.sugerir("compresible", {"re": 1e6, "topologia": "C"})["distancia_lejos"] == 100.0
    for mid in ("incompresible", "incompresible_movil", "compresible", "compresible_movil"):
        assert "dn_pared" in {q.clave for q in esquema.params_de(MODULOS[mid])}, mid
    assert hasattr(MODULOS["incompresible3d"], "previsualizar")


def test_multielemento_lista_editable():
    from curvo.cabeceo import tabla
    m = MODULOS["multielemento"]
    ley = tabla(m.puntos("0:0, 15:0, 25:25, 40:25, 50:0"))
    assert ley(5)[0] == 0 and ley(25)[0] == 25 and abs(ley(20)[0] - 12.5) < 1e-9 and ley(60)[0] == 0
    assert ley(45)[1] < 0 and ley(25)[1] == 0
    with pytest.raises(ValueError):
        m.puntos("0:0, 10:5, 5:0")
    els = [dict(e) for e in m.ELEMENTOS_DEFECTO]
    # la tabla llega como JSON (CLI/MCP), se rellenan columnas y se comprueban rangos por fila
    p, av = esquema.comprobar(m, esquema.completar(m, {"elementos": json.dumps([{**els[0]}, {"perfil": "0012"}])}))
    assert not [a for a in av if a.nivel == "error"] and p["elementos"][1]["mov"] == "fijo"
    p, av = esquema.comprobar(m, esquema.completar(m, {"elementos": [els[0], {**els[1], "cuerda": -1}]}))
    assert any(a.nivel == "error" and "fila 2" in a.texto for a in av)
    p, av = esquema.comprobar(m, esquema.completar(m, {"elementos": [els[0], {**els[1], "mov": "tabla",
                                                                                 "puntos": "0:0 10"}]}))
    assert any(a.nivel == "error" and "fila 2" in a.texto for a in av)
    # dos elementos cerca: sus mallas se solapan (vale, se reparten el hueco)
    tres = els + [{**els[1], "nombre": "otro", "y": -0.25}]
    p, _ = esquema.comprobar(m, esquema.completar(m, {"elementos": tres}))
    X, Y, info, q = m.previsualizar(p)
    assert q["valida"] and any("se solapan" in a for a in q["avisos"]) and len(info["mallas_extra"]) == 2
    # uno dentro de otro: imposible
    p, _ = esquema.comprobar(m, esquema.completar(m, {"elementos": els + [{**els[1], "y": -0.04}]}))
    assert not m.previsualizar(p)[3]["valida"]


@pytest.mark.parametrize("mod,extra", [("incompresible", {"turbulento": True, "re": 1e4}),
                                       ("incompresible_movil", {"movimiento": "seno", "turbulento": False})])
def test_pausar_y_reanudar_bit_a_bit(tmp_path, monkeypatch, mod, extra):
    """Seguido == pausa a mitad + reanudar: misma historia exacta, y el run acaba 'terminado'."""
    import numpy as np
    from estudio.nucleo import eventos
    monkeypatch.setattr(runs, "RUNS", tmp_path)
    p = {**dict(perfil="profiles/NACA_0012_sharp", re=1000.0, alfa=4.0, n_sup=96, n_estela=32, distancia_lejos=4.0,
                x_out=6.0, dn_pared=2e-3, n_capas_pared=4, aspecto_max=100.0, t_final=0.06, dt=5e-3,
                cada_historia=2, cada_campo=0, backend="numpy", dtype="float64", tol_fuerzas=0.0), **extra}

    def historia(c):
        z = np.load(c / "historia.npz")
        cols = list(z["columnas"])
        return z["datos"][:, [cols.index(k) for k in ("t", "Cl", "Cd")]]

    seguido = runs.crear(mod, p, "seguido")
    assert trabajador.correr(seguido) == 0

    cortado = runs.crear(mod, p, "cortado")
    original = eventos.Emisor.pausa_pedida
    monkeypatch.setattr(eventos.Emisor, "pausa_pedida", lambda self: len(self.historia) >= 3)
    assert trabajador.correr(cortado) == 0
    assert runs.estado(cortado)["estado"] == "pausado" and (cortado / eventos.PUNTO).exists()
    monkeypatch.setattr(eventos.Emisor, "pausa_pedida", original)
    assert trabajador.correr(cortado) == 0
    assert runs.estado(cortado)["estado"] == "terminado"
    a, b = historia(seguido), historia(cortado)
    assert a.shape == b.shape and np.array_equal(a, b), (a, b)


def test_emisor_calcula_it_s(tmp_path):
    """it/s sale del contador de pasos de cualquier modulo ("paso" o "iter") si el modulo no lo da."""
    import time
    from estudio.nucleo.eventos import Emisor
    ev = Emisor(tmp_path)
    ev.metricas(iter=10, Cl=0.1)
    time.sleep(0.05)
    ev.metricas(iter=20, Cl=0.1)
    assert "pps" not in ev.historia[0] and 50 < ev.historia[1]["pps"] < 250
    ev.metricas(paso=5, pps=7.0)
    assert ev.historia[2]["pps"] == 7.0
