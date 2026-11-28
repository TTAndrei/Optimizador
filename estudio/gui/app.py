"""Ventana principal: navegacion lateral generada del registro de modulos + paginas."""
import os
import sys

from PyQt6 import QtCore, QtGui, QtWidgets

from estudio.gui import tema
from estudio.nucleo import registro, runs


class _Lista(QtCore.QThread):
    lista = QtCore.pyqtSignal(list)

    def run(self):
        self.lista.emit(runs.listar(200))


class Ventana(QtWidgets.QMainWindow):
    def __init__(self, ajustes):
        super().__init__()
        from estudio.gui.paginas.ajustes import PaginaAjustes
        from estudio.gui.paginas.analisis import PaginaAnalisis
        from estudio.gui.paginas.inicio import PaginaInicio
        from estudio.gui.guia import PaginaGuia
        from estudio.gui.paginas.resultados import PaginaResultados
        self.ajustes = ajustes
        self.setWindowTitle("Estudio · simulador curvo")
        self.resize(1560, 940)
        raiz = QtWidgets.QWidget()
        raiz.setObjectName("raiz")
        h = QtWidgets.QHBoxLayout(raiz)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(0)

        lado = QtWidgets.QWidget()
        lado.setFixedWidth(230)
        ll = QtWidgets.QVBoxLayout(lado)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.setSpacing(0)
        ll.addWidget(tema.etiqueta("Estudio", "marca"))
        ll.addWidget(tema.etiqueta("simulador curvo", "marca_sub"))
        self.nav = QtWidgets.QTreeWidget()
        self.nav.setObjectName("nav")
        self.nav.setHeaderHidden(True)
        self.nav.setIndentation(0)         # la rama de Qt se pinta con el acento al elegir: sangria en el texto
        self.nav.setRootIsDecorated(False)
        ll.addWidget(self.nav, 1)
        h.addWidget(lado)
        self.pila = QtWidgets.QStackedWidget()
        h.addWidget(self.pila, 1)
        self.setCentralWidget(raiz)

        self.inicio = PaginaInicio()
        self._pagina("⌂   Inicio", self.inicio)
        self.analisis = {}
        carpetas = {}
        for d in ("2D", "3D"):       # estudios agrupados por dimension, plegables
            c = QtWidgets.QTreeWidgetItem(self.nav, [f"▾   Estudios {d}"])
            c.setFlags(QtCore.Qt.ItemFlag.ItemIsEnabled)
            c.setSizeHint(0, QtCore.QSize(200, 42))
            carpetas[d] = c
        for m in registro.modulos().values():
            if hasattr(m, "pagina"):
                pag = m.pagina()               # un modulo puede traer su propia pagina (p. ej. el GA)
            else:
                pag = PaginaAnalisis(m)
                pag.run_lanzado.connect(lambda _id: self.refrescar())
            self.analisis[m.ID] = pag
            self._pagina(f"{getattr(m, 'ICONO_NAV', '◇')}   {m.NOMBRE}", pag,
                         carpetas["3D" if getattr(m, "VISOR", "2d") == "3d" else "2D"])
        for c in carpetas.values():
            c.setExpanded(True)
        self.resultados = PaginaResultados()
        self._pagina("☰   Resultados", self.resultados)
        self._pagina("?   Guía", PaginaGuia())
        self.ajustes_p = PaginaAjustes(ajustes)
        self._pagina("⚙   Ajustes", self.ajustes_p)
        self.nav.currentItemChanged.connect(self._elegido)
        self.nav.itemClicked.connect(self._plegar)
        self._ir(self.inicio)

        self.inicio.abrir_modulo.connect(self.ir_a_modulo)
        self.inicio.abrir_run.connect(self.ir_a_run)
        self.resultados.relanzar.connect(self._relanzar)
        self.resultados.reanudado.connect(self.ir_a_run)     # la pagina del estudio lo sigue en Vista
        self.ajustes_p.tema_cambiado.connect(lambda m, a: tema.aplicar(QtWidgets.QApplication.instance(), m, a))

        self._hilo = None
        self.t = QtCore.QTimer(self, interval=1500, timeout=self.refrescar)
        self.t.start()
        self.refrescar()
        for i, (n, _) in enumerate(list(self.analisis.items())[:9]):
            QtGui.QShortcut(QtGui.QKeySequence(f"Ctrl+{i + 1}"), self, activated=lambda n=n: self.ir_a_modulo(n))

    def _pagina(self, texto, w, carpeta=None):
        self.pila.addWidget(w)
        it = QtWidgets.QTreeWidgetItem([("      " if carpeta is not None else "") + texto])
        it.setData(0, QtCore.Qt.ItemDataRole.UserRole, w)
        it.setSizeHint(0, QtCore.QSize(200, 42))
        (carpeta.addChild(it) if carpeta is not None else self.nav.addTopLevelItem(it))

    def _elegido(self, it, _prev=None):
        w = it.data(0, QtCore.Qt.ItemDataRole.UserRole) if it is not None else None
        if w is not None:
            self.pila.setCurrentWidget(w)

    def _plegar(self, it):
        if it.childCount():
            it.setExpanded(not it.isExpanded())
            it.setText(0, ("▾" if it.isExpanded() else "▸") + it.text(0)[1:])

    def _ir(self, w):
        it = next(i for i in self._items() if i.data(0, QtCore.Qt.ItemDataRole.UserRole) is w)
        if it.parent() is not None and not it.parent().isExpanded():
            self._plegar(it.parent())
        self.nav.setCurrentItem(it)

    def _items(self):
        it = QtWidgets.QTreeWidgetItemIterator(self.nav)
        while it.value():
            yield it.value()
            it += 1

    def closeEvent(self, e):
        for v in self.findChildren(QtWidgets.QWidget):      # visores 3D: VTK antes que Qt
            if getattr(v, "es_3d", False):
                v.cerrar()
        super().closeEvent(e)

    def ir_a_modulo(self, id_):
        self._ir(self.analisis[id_])

    def ir_a_run(self, id_):
        est = runs.estado(runs.ruta(id_))
        pag = self.analisis.get(est.get("modulo"))
        if pag is not None and hasattr(pag, "seguir") and not est.get("lote"):
            self.ir_a_modulo(est["modulo"])
            pag.seguir(runs.ruta(id_))
        else:
            self._ir(self.resultados)
            self.resultados.mostrar(id_)

    def _relanzar(self, mod, params):
        if mod in self.analisis and hasattr(self.analisis[mod], "poner_params"):
            self.analisis[mod].poner_params(params)
            self.ir_a_modulo(mod)

    def refrescar(self):
        if self._hilo is not None and self._hilo.isRunning():
            return
        self._hilo = _Lista()
        self._hilo.lista.connect(self._lista)
        self._hilo.start()

    def _lista(self, lista):
        self.inicio.actualizar(lista)
        self.resultados.actualizar(lista)


def main():
    # El terminal de VS Code snap exporta sus esquemas GSettings viejos y el tema GTK de Qt aborta
    # ("no contiene la clave antialiasing"); el snap guarda los valores originales en *_VSCODE_SNAP_ORIG.
    for k in [k for k in os.environ if k.endswith("_VSCODE_SNAP_ORIG")]:
        orig = os.environ.pop(k)
        if orig:
            os.environ[k[:-len("_VSCODE_SNAP_ORIG")]] = orig
        else:
            os.environ.pop(k[:-len("_VSCODE_SNAP_ORIG")], None)
    QtWidgets.QApplication.setApplicationName("Estudio")
    app = QtWidgets.QApplication(sys.argv)
    QtCore.QLocale.setDefault(QtCore.QLocale.c())   # punto decimal, como en los formularios y la CLI
    ajustes = QtCore.QSettings("TTAndrei", "Estudio")
    tema.aplicar(app, ajustes.value("tema", "oscuro"), ajustes.value("acento", "verde"))
    from estudio.nucleo import runs
    runs.limpiar_pruebas()
    v = Ventana(ajustes)
    v.show()
    sys.exit(app.exec())
