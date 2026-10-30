"""Pestana de optimizacion: seguimiento de una campana por sus ficheros, sin GPU."""
import json
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6 import QtWidgets  # noqa: E402

from ga import optimizador as O  # noqa: E402
from gui.campana import PanelCampana  # noqa: E402

APP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _fila(fitness, gen, ld=None):
    res = ({"4.0": dict(cl=0.5, cd=0.5 / ld, ld=ld, convergida=True, parada="convergida",
                        t=12.0, segundos=500.0)} if ld else {"4.0": dict(fallo="no finito")})
    return dict(genes=[0.0] * 13, fitness=fitness, evaluado=True, resultados=res,
                prop=dict(t_max=0.084, c_max=0.02), gen=gen,
                perfil=[[1, 0], [0, 0], [1, 0]])


def test_sigue_campana_por_ficheros(tmp_path):
    cfg = dict(O.CONFIG, salida=str(tmp_path), poblacion=5, generaciones=7, paciencia=3)
    (tmp_path / "estado.json").write_text(json.dumps(dict(
        config=cfg, gen=1, sin_mejora=1, historial=[dict(descartes={"malla:": 2})])))
    filas = [_fila(20.0, 0, 20.0), _fila(None, 0), _fila(22.5, 1, 22.5)]
    texto = "".join(json.dumps(f) + "\n" for f in filas)
    (tmp_path / "evaluaciones.jsonl").write_text(texto + texto[:30])   # ultima a medias
    (tmp_path / "ga.log").write_text("[ga] generacion 2/7\n")

    p = PanelCampana()
    p._salida_edit.setText(str(tmp_path))
    p._refrescar()
    L = {k: v.text() for k, v in p._labels.items()}
    assert p._tabla.rowCount() == 3
    assert L["evals"] == "3 (1 fallos)" and L["mejor"] == "22.500" and L["base"] == "20.000"
    assert L["estado"] == "parado, se puede reanudar" and L["sin_mejora"] == "1 / 3"
    # la configuracion de pantalla es la de la campana, que es con la que se reanuda
    assert p._editores["poblacion"][0].text() == "5" and p._b_lanzar.text() == "Reanudar"
    assert p._leer()["generaciones"] == 7

    with open(tmp_path / "evaluaciones.jsonl", "a") as f:     # el GA acaba la linea
        f.write(texto[30:].splitlines()[0] + "\n")
    p._refrescar()
    assert p._tabla.rowCount() == 4
    p._tabla.selectRow(1)                                     # pinta sin romper con un fallo
