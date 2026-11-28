"""Resultados: todos los runs de runs/estudio, filtrables; detalle, figuras, comparacion y relanzar."""
import json
import subprocess
import zipfile
from pathlib import Path

import numpy as np
from PyQt6 import QtCore, QtGui, QtWidgets

from estudio.gui import tema
from estudio.gui.paginas.inicio import ICONOS_ESTADO
from estudio.gui.visor import CpPared, Grafica, Visor
from estudio.nucleo import registro, runs

COLUMNAS = ("Fecha", "Análisis", "Nombre", "Estado", "Cl", "Cd", "L/D", "y+ max", "t*")


def historia(carpeta):
    try:
        with open(Path(carpeta) / "eventos.jsonl", encoding="utf-8") as f:
            return [json.loads(l) for l in f if '"metricas"' in l]
    except OSError:
        return []


class PaginaResultados(QtWidgets.QWidget):
    relanzar = QtCore.pyqtSignal(str, dict)
    reanudado = QtCore.pyqtSignal(str)

    def __init__(self):
        super().__init__()
        raiz = QtWidgets.QVBoxLayout(self)
        raiz.setContentsMargins(24, 20, 24, 20)
        raiz.setSpacing(14)
        cab = QtWidgets.QHBoxLayout()
        t = QtWidgets.QVBoxLayout()
        t.addWidget(tema.etiqueta("Resultados", "titulo_pagina"))
        t.addWidget(tema.etiqueta("Cada run vive en runs/estudio/<id>: lo lanzado desde la GUI, la CLI o un agente.",
                                  "subtitulo"))
        cab.addLayout(t, 1)
        self.filtro_mod = QtWidgets.QComboBox()
        self.filtro_mod.addItem("Todos los análisis", None)
        for m in registro.modulos().values():
            self.filtro_mod.addItem(m.NOMBRE, m.ID)
        self.filtro_mod.currentIndexChanged.connect(self._pintar)
        cab.addWidget(self.filtro_mod)
        self.buscar = QtWidgets.QLineEdit()
        self.buscar.setPlaceholderText("buscar…")
        self.buscar.textChanged.connect(self._pintar)
        cab.addWidget(self.buscar)
        raiz.addLayout(cab)

        div = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        self.tabla = QtWidgets.QTableWidget(0, len(COLUMNAS))
        self.tabla.setHorizontalHeaderLabels(COLUMNAS)
        self.tabla.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.tabla.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tabla.verticalHeader().setVisible(False)
        self.tabla.setAlternatingRowColors(True)
        self.tabla.setShowGrid(False)
        self.tabla.setSortingEnabled(True)
        self.tabla.horizontalHeader().setStretchLastSection(True)
        self.tabla.itemSelectionChanged.connect(self._seleccion)
        div.addWidget(self.tabla)

        det = QtWidgets.QWidget()
        dl = QtWidgets.QHBoxLayout(det)
        dl.setContentsMargins(0, 0, 0, 0)
        dl.setSpacing(14)
        info, il = tema.tarjeta()
        self.d_titulo = tema.etiqueta("Elige un run", "titulo_tarjeta")
        il.addWidget(self.d_titulo)
        self.d_texto = tema.etiqueta("Selecciona varios para comparar sus fuerzas.", "mono", ajustar=True)
        self.d_texto.setAlignment(QtCore.Qt.AlignmentFlag.AlignTop | QtCore.Qt.AlignmentFlag.AlignLeft)
        self.d_texto.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        sc = QtWidgets.QScrollArea()
        sc.setWidgetResizable(True)
        sc.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        sc.setWidget(self.d_texto)
        il.addWidget(sc, 1)
        botones = QtWidgets.QGridLayout()       # 3 x 2: en una fila no caben en la tarjeta estrecha
        for k, (texto, f, obj) in enumerate( (("Abrir carpeta", self._abrir, None), ("Relanzar…", self._relanzar, None),
                              ("Pausar", self._pausar, None), ("Reanudar", self._reanudar, "primario"),
                              ("Parar", self._parar, "peligro"), ("Borrar", self._borrar, "peligro"))):
            b = QtWidgets.QPushButton(texto)
            if obj:
                b.setObjectName(obj)
            b.clicked.connect(f)
            botones.addWidget(b, k // 3, k % 3)
        il.addLayout(botones)
        info.setMinimumWidth(380)
        dl.addWidget(info, 1)
        vis, vl = tema.tarjeta(margen=10)
        self.tabs = QtWidgets.QTabWidget()
        self.grafica = Grafica()
        self.tabs.addTab(self.grafica, "Fuerzas")
        self.cp = CpPared()
        self.tabs.addTab(self.cp, "Cp")
        self.visor = Visor()
        self.tabs.addTab(self.visor, "Campo final")
        self.figuras = QtWidgets.QLabel()
        self.figuras.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        fsc = QtWidgets.QScrollArea()
        fsc.setWidgetResizable(True)
        fsc.setWidget(self.figuras)
        self.tabs.addTab(fsc, "Figuras")
        vl.addWidget(self.tabs)
        dl.addWidget(vis, 2)
        div.addWidget(det)
        div.setSizes([320, 420])
        raiz.addWidget(div, 1)
        self.lista = []

    def actualizar(self, lista):
        if [(e["id"], e.get("estado"), e.get("progreso")) for e in lista] == \
           [(e["id"], e.get("estado"), e.get("progreso")) for e in self.lista]:
            return
        self.lista = lista
        self._pintar()

    def _pintar(self):
        sel = {self.tabla.item(i.row(), 0).data(QtCore.Qt.ItemDataRole.UserRole) for i in self.tabla.selectedIndexes()}
        mod, txt = self.filtro_mod.currentData(), self.buscar.text().lower()
        filas = [e for e in self.lista if (mod is None or e.get("modulo") == mod)
                 and (not txt or txt in json.dumps(e, default=str).lower())]
        self.tabla.setSortingEnabled(False)
        self.tabla.blockSignals(True)
        self.tabla.setRowCount(len(filas))
        nombres = {m.ID: m.NOMBRE for m in registro.modulos().values()}
        for i, e in enumerate(filas):
            r = e.get("resumen") or e.get("ultimas") or {}
            fecha = e["id"][:15].replace("_", " ")
            fecha = f"{fecha[6:8]}/{fecha[4:6]} {fecha[9:11]}:{fecha[11:13]}" if len(fecha) >= 13 else fecha
            vals = [fecha, nombres.get(e.get("modulo"), e.get("modulo")),
                    (e.get("nombre") or "") + (f"  (lote de {len(e.get('hijos', []))})" if e.get("lote") else ""),
                    ICONOS_ESTADO.get(e.get("estado"), (e.get("estado"),))[0]]
            vals += [r.get(k) for k in ("Cl", "Cd", "L_D", "y_mas_max", "t")]
            for j, v in enumerate(vals):
                it = QtWidgets.QTableWidgetItem()
                if isinstance(v, (int, float)):
                    it.setData(QtCore.Qt.ItemDataRole.DisplayRole, float(f"{v:.5g}"))
                else:
                    it.setText("" if v is None else str(v))
                if j == 0:
                    it.setData(QtCore.Qt.ItemDataRole.UserRole, e["id"])
                if j == 7 and isinstance(v, (int, float)) and v >= 1:
                    it.setForeground(QtGui.QColor(tema.color("aviso")))
                    it.setToolTip("y+ >= 1: el caso no vale según el protocolo")
                self.tabla.setItem(i, j, it)
            if e["id"] in sel:
                self.tabla.selectRow(i)
        self.tabla.blockSignals(False)
        self.tabla.setSortingEnabled(True)
        self.tabla.resizeColumnsToContents()

    def _ids(self):
        filas = sorted({i.row() for i in self.tabla.selectedIndexes()})
        return [self.tabla.item(f, 0).data(QtCore.Qt.ItemDataRole.UserRole) for f in filas]

    def _seleccion(self):
        ids = self._ids()
        if not ids:
            return
        if len(ids) > 1:
            self.d_titulo.setText(f"Comparando {len(ids)} runs")
            self.d_texto.setText("\n".join(ids))
            self.grafica.comparar([(i[16:], historia(runs.ruta(i))) for i in ids])
            self.tabs.setCurrentIndex(0)
            return
        self.mostrar(ids[0])

    def mostrar(self, id_):
        c = runs.ruta(id_)
        est = runs.estado(c)
        caso = json.loads((c / "caso.json").read_text(encoding="utf-8"))
        self.d_titulo.setText(f"{est.get('nombre') or id_}")
        res = runs.resultados(c) or {}
        lineas = [f"estado      {est.get('estado')}  {est.get('texto') or ''}", f"carpeta     {c}", ""]
        lineas += [f"{k:<18} {v:.6g}" if isinstance(v, float) else f"{k:<18} {v}" for k, v in res.items()
                   if not isinstance(v, (dict, list))]
        for a in est.get("avisos", []):
            lineas.append(f"{'⚠' if a['nivel'] != 'error' else '✕'} {a['texto']}")
        lineas += ["", "parametros:"] + [f"  {k:<18} {v}" for k, v in caso.get("params", {}).items()]
        if est.get("lote"):
            lineas += ["", "casos del lote:"] + [f"  {h['id']}  {h['estado']}" for h in est.get("hijos", [])]
            series = [(h["id"], historia(c / h["id"])) for h in est.get("hijos", [])]
            self.grafica.comparar(series)
        else:
            self.grafica.poner(historia(c))
        self.cp.cargar(c)
        self.d_texto.setText("\n".join(lineas))
        self._mostrar_final(c)
        figs = sorted((c / "figuras").glob("*.png")) if (c / "figuras").exists() else []
        if figs:            # todas, una debajo de otra
            pms = [QtGui.QPixmap(str(f)) for f in figs]
            pms = [pm.scaledToWidth(min(pm.width(), 1100), QtCore.Qt.TransformationMode.SmoothTransformation)
                   for pm in pms]
            todo = QtGui.QPixmap(max(pm.width() for pm in pms), sum(pm.height() + 12 for pm in pms))
            todo.fill(QtGui.QColor(0, 0, 0, 0))
            pintor, y = QtGui.QPainter(todo), 0
            for pm in pms:
                pintor.drawPixmap(0, y, pm)
                y += pm.height() + 12
            pintor.end()
            self.figuras.setPixmap(todo)
        else:
            self.figuras.setText("sin figuras")

    def _mostrar_final(self, c):
        if (c / "campos" / "indice.json").exists():          # estudio 3D (curvo3d)
            if getattr(self, "visor3d", None) is None:
                from estudio.gui.visor3d import Visor3D
                self.visor3d = Visor3D()
                self.tabs.addTab(self.visor3d, "Campo 3D")
            self.visor3d.cargar(c, "campos")
            self.tabs.setCurrentWidget(self.visor3d)
            return
        try:
            with np.load(c / "vivo.npz") as d:
                datos = {k: d[k] for k in d.files}
            with np.load(c / "malla.npz") as m:
                self.visor.poner_contorno(m["X"], m["Y"], {"perfil": tuple(m["perfil"])})
            self.visor.mostrar_vivo(datos)
            self.visor.ver_cuerpo()
        except (OSError, KeyError, ValueError, EOFError, zipfile.BadZipFile):   # npz a medio escribir
            pass

    def _actual(self):
        ids = self._ids()
        return runs.ruta(ids[0]) if ids else None

    def _abrir(self):
        c = self._actual()
        if c:
            subprocess.Popen(["xdg-open", str(c)])

    def _relanzar(self):
        c = self._actual()
        if c:
            caso = json.loads((c / "caso.json").read_text(encoding="utf-8"))
            params = caso.get("params") or {}
            est = runs.estado(c)
            if est.get("lote") and est.get("hijos"):
                params = json.loads((c / est["hijos"][0]["id"] / "caso.json").read_text())["params"]
            self.relanzar.emit(caso["modulo"], params)

    def _parar(self):
        for i in self._ids():
            runs.parar(runs.ruta(i))

    def _pausar(self):
        for i in self._ids():
            runs.pausar(runs.ruta(i))

    def _reanudar(self):
        for i in self._ids():
            try:
                runs.reanudar(runs.ruta(i))
            except ValueError as e:
                QtWidgets.QMessageBox.information(self, "Reanudar", str(e))
                continue
            self.reanudado.emit(i)

    def _borrar(self):
        ids = self._ids()
        if not ids or QtWidgets.QMessageBox.question(
                self, "Borrar", f"¿Borrar {len(ids)} run(s) y todos sus ficheros? No se puede deshacer."
        ) != QtWidgets.QMessageBox.StandardButton.Yes:
            return
        for i in ids:
            try:
                runs.borrar(runs.ruta(i))
            except (RuntimeError, ValueError) as e:
                QtWidgets.QMessageBox.warning(self, "No se borro", f"{i}: {e}")
        self.lista = []
