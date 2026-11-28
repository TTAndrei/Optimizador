"""Formulario generado del esquema de un modulo: una tarjeta por bloque, una fila por parametro.

Cada fila: etiqueta + unidad, editor, boton 'sugerido' (solo si el protocolo propone otro valor)
y la linea de aviso del parametro. El texto de ayuda largo va al panel lateral al enfocar.
"""
import json
import math

from PyQt6 import QtCore, QtWidgets

from estudio import comun as K
from estudio.nucleo import esquema
from estudio.gui import tema


def formatear(v):
    if v is None:
        return ""
    if isinstance(v, list):
        return ", ".join(formatear(x) for x in v)
    if isinstance(v, float):
        return "inf" if math.isinf(v) else f"{v:.6g}"
    return str(v)


class Fila(QtWidgets.QWidget):
    cambiado = QtCore.pyqtSignal()
    enfocado = QtCore.pyqtSignal(object)

    def __init__(self, p):
        super().__init__()
        self.p = p
        self._sugerido = None
        g = QtWidgets.QGridLayout(self)
        g.setContentsMargins(0, 2, 0, 2)
        g.setHorizontalSpacing(10)
        g.setVerticalSpacing(2)
        texto = p.etiqueta + (f"  <span style='color:{tema.color('texto_2')}'>[{p.unidad}]</span>" if p.unidad else "")
        self.lbl = QtWidgets.QLabel(texto)
        self.lbl.setObjectName("etiqueta")
        self.lbl.setToolTip(p.ayuda)
        self.lbl.setMinimumWidth(150)
        g.addWidget(self.lbl, 0, 0)
        self.editor = self._crear_editor()
        self.editor.setToolTip(p.ayuda)
        self.editor.installEventFilter(self)
        if p.tipo == "tabla":
            g.addWidget(self.editor, 2, 0, 1, 3)
        else:
            g.addWidget(self.editor, 0, 1)
        self.btn = QtWidgets.QPushButton("↺")
        self.btn.setObjectName("sugerido")
        self.btn.setVisible(False)
        self.btn.clicked.connect(self._aplicar_sugerido)
        g.addWidget(self.btn, 0, 2)
        self.aviso = QtWidgets.QLabel()
        self.aviso.setWordWrap(True)
        self.aviso.setVisible(False)
        g.addWidget(self.aviso, 1, 0, 1, 3)
        g.setColumnStretch(1, 1)

    def _crear_editor(self):
        p = self.p
        if p.tipo == "tabla":
            e = EditorTabla(p)
            e.cambiado.connect(self.cambiado)
            e.enfocado.connect(self.enfocado)
            return e
        if p.tipo == "b":
            e = QtWidgets.QCheckBox("No")
            e.toggled.connect(lambda si: e.setText("Sí" if si else "No"))
            e.toggled.connect(self.cambiado)
            return e
        if p.tipo in ("c", "perfil"):
            e = QtWidgets.QComboBox()
            if p.tipo == "perfil":
                e.setEditable(True)
                e.addItems(K.geometrias())
                e.currentTextChanged.connect(self.cambiado)
            else:
                for o in p.opciones:
                    v, t = o if isinstance(o, tuple) else (o, str(o))
                    e.addItem(t, v)
                e.currentIndexChanged.connect(self.cambiado)
            e.setMinimumWidth(170)
            return e
        e = QtWidgets.QLineEdit()
        e.setPlaceholderText("vacio" if p.opcional else "")
        if p.barrible:
            e.setPlaceholderText("valor, o lista: 0, 4, 8")
        e.textEdited.connect(self.cambiado)
        return e

    def eventFilter(self, obj, ev):
        if ev.type() == QtCore.QEvent.Type.FocusIn:
            self.enfocado.emit(self.p)
        return False

    def valor(self):
        p, e = self.p, self.editor
        if p.tipo == "tabla":
            return e.valor()
        if p.tipo == "b":
            return e.isChecked()
        if p.tipo == "perfil":
            return e.currentText()
        if p.tipo == "c":
            return e.currentData()
        t = e.text().strip()
        if p.barrible and "," in t:
            return [x.strip() for x in t.split(",") if x.strip()]
        return t

    def poner(self, v):
        p, e = self.p, self.editor
        if p.tipo == "tabla":
            e.poner(v)
            return
        with QtCore.QSignalBlocker(e):
            if p.tipo == "b":
                e.setChecked(bool(v))
                e.setText("Sí" if v else "No")
            elif p.tipo == "perfil":
                e.setCurrentText(str(v))
                e.lineEdit().setCursorPosition(0)
            elif p.tipo == "c":
                i = e.findData(v)
                e.setCurrentIndex(max(i, 0))
            else:
                e.setText(formatear(v))

    def sugerir(self, v):
        if self.p.tipo == "tabla":
            return
        self._sugerido = v
        try:
            actual = esquema.convertir(self.p, self.valor()) if not isinstance(self.valor(), list) else None
        except ValueError:
            actual = None
        distinto = v is not None and not _igual(actual, v)
        self.btn.setVisible(distinto)
        self.btn.setText(f"↺ {formatear(v)}")
        self.btn.setToolTip("Valor sugerido por el protocolo para este caso. Pulsa para aplicarlo.")

    def _aplicar_sugerido(self):
        self.poner(self._sugerido)
        self.btn.setVisible(False)
        self.cambiado.emit()

    def avisar(self, avisos):
        if not avisos:
            self.aviso.setVisible(False)
            estado = ""
        else:
            peor = "error" if any(a.nivel == "error" for a in avisos) else avisos[0].nivel
            icono = {"error": "✕", "aviso": "⚠", "info": "ℹ"}[peor]
            self.aviso.setObjectName(f"aviso_{peor}")
            self.aviso.setText(f"{icono} " + "  ·  ".join(a.texto for a in avisos))
            self.aviso.setVisible(True)
            tema.repulir(self.aviso)
            estado = peor if peor != "info" else ""
        if isinstance(self.editor, QtWidgets.QLineEdit):
            self.editor.setProperty("estado", estado)
            tema.repulir(self.editor)


def _igual(a, b):
    if isinstance(a, float) and isinstance(b, float):
        return math.isclose(a, b, rel_tol=1e-3) or (math.isinf(a) and math.isinf(b))
    return a == b


class EditorTabla(QtWidgets.QWidget):
    """Parametro `tabla`: lista de filas (añadir, duplicar, quitar, mover) y la ficha de la fila elegida,
    con una `Fila` por columna; el visible_si de cada columna mira los valores de esa fila."""
    cambiado = QtCore.pyqtSignal()
    enfocado = QtCore.pyqtSignal(object)

    def __init__(self, p):
        super().__init__()
        self.p, self.filas, self.avanzado = p, [], False
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 4, 0, 0)
        self.lista = QtWidgets.QListWidget()
        self.lista.setObjectName("tabla")
        self.lista.setMaximumHeight(150)
        self.lista.currentRowChanged.connect(self._elegir)
        lay.addWidget(self.lista)
        botones = QtWidgets.QHBoxLayout()
        for texto, f, ayuda in (("+ Añadir", self._anadir, "Fila nueva con los valores por defecto"),
                                ("Duplicar", self._duplicar, "Copia de la fila elegida, justo debajo"),
                                ("Quitar", self._quitar, "Borra la fila elegida"),
                                ("↑", lambda: self._mover(-1), "Sube la fila"),
                                ("↓", lambda: self._mover(1), "Baja la fila")):
            b = QtWidgets.QPushButton(texto)
            b.setObjectName("plano")
            b.setToolTip(ayuda)
            b.clicked.connect(f)
            botones.addWidget(b)
        botones.addStretch()
        lay.addLayout(botones)
        self.ficha = {}
        for c in p.columnas:
            f = Fila(c)
            f.cambiado.connect(self._editado)
            f.enfocado.connect(self.enfocado)
            lay.addWidget(f)
            self.ficha[c.clave] = f

    def _nombre(self, n):
        f = self.filas[n]
        return f"{n + 1}. {f.get('nombre') or 'fila'}" + (f"  ·  {f['perfil']}" if f.get("perfil") else "")

    def _refrescar_lista(self, elegir):
        with QtCore.QSignalBlocker(self.lista):
            self.lista.clear()
            self.lista.addItems([self._nombre(n) for n in range(len(self.filas))])
            self.lista.setCurrentRow(min(max(elegir, 0), len(self.filas) - 1))
        self._elegir(self.lista.currentRow())

    def _elegir(self, n):
        if n < 0:
            return
        for k, f in self.ficha.items():
            f.poner(self.filas[n].get(k, f.p.defecto))
        self.visibilidad()

    def _editado(self):
        n = self.lista.currentRow()
        if n < 0:
            return
        for k, f in self.ficha.items():
            try:
                self.filas[n][k] = esquema.convertir(f.p, f.valor())
            except (TypeError, ValueError):
                self.filas[n][k] = f.valor()
        self.lista.item(n).setText(self._nombre(n))
        self.visibilidad()
        self.cambiado.emit()

    def _anadir(self):
        self.filas.append({c.clave: c.defecto for c in self.p.columnas} | {"nombre": f"elemento {len(self.filas) + 1}"})
        self._refrescar_lista(len(self.filas) - 1)
        self.cambiado.emit()

    def _duplicar(self):
        n = self.lista.currentRow()
        if n >= 0:
            self.filas.insert(n + 1, dict(self.filas[n], nombre=f"{self.filas[n].get('nombre', 'fila')} (copia)"))
            self._refrescar_lista(n + 1)
            self.cambiado.emit()

    def _quitar(self):
        n = self.lista.currentRow()
        if n >= 0 and len(self.filas) > 1:
            del self.filas[n]
            self._refrescar_lista(n)
            self.cambiado.emit()

    def _mover(self, d):
        n = self.lista.currentRow()
        if 0 <= n + d < len(self.filas):
            self.filas[n], self.filas[n + d] = self.filas[n + d], self.filas[n]
            self._refrescar_lista(n + d)
            self.cambiado.emit()

    def visibilidad(self):
        n = self.lista.currentRow()
        fila = self.filas[n] if n >= 0 else {}
        for f in self.ficha.values():
            f.setVisible(esquema.visible(f.p, fila) and (self.avanzado or f.p.nivel == "basico"))

    def valor(self):
        return [dict(f) for f in self.filas]

    def poner(self, v):
        try:
            v = json.loads(v) if isinstance(v, str) else v
        except ValueError:
            return
        self.filas = [dict(f) for f in (v or [])]
        self._refrescar_lista(0)


class Formulario(QtWidgets.QScrollArea):
    cambiado = QtCore.pyqtSignal()
    enfocado = QtCore.pyqtSignal(object)

    def __init__(self, mod):
        super().__init__()
        self.mod = mod
        self.avanzado = False
        self.setWidgetResizable(True)
        self.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        cont = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(cont)
        lay.setContentsMargins(0, 0, 8, 0)
        lay.setSpacing(12)
        self.filas, self.tarjetas = {}, []
        for b in mod.BLOQUES:
            card, cl = tema.tarjeta(espacio=6)
            cab = QtWidgets.QHBoxLayout()
            cab.addWidget(tema.etiqueta(b.nombre, "titulo_tarjeta"))
            cab.addStretch()
            cl.addLayout(cab)
            if b.descripcion:
                cl.addWidget(tema.etiqueta(b.descripcion, "desc", ajustar=True))
            filas = []
            for p in b.params:
                f = Fila(p)
                f.cambiado.connect(self._cambio)
                f.enfocado.connect(self.enfocado)
                cl.addWidget(f)
                self.filas[p.clave] = f
                filas.append(f)
            self.tarjetas.append((card, filas))
            lay.addWidget(card)
        lay.addStretch()
        self.setWidget(cont)
        self.poner(esquema.defectos(mod))

    def _cambio(self):
        self.visibilidad()
        self.cambiado.emit()

    def valores(self):
        return {k: f.valor() for k, f in self.filas.items()}

    def valores_convertidos(self):
        """Lo que se puede convertir ya; lo demas tal cual (lo marcara `comprobar`)."""
        out = {}
        for k, f in self.filas.items():
            v = f.valor()
            try:
                lista = isinstance(v, list) and f.p.tipo != "tabla"
                out[k] = [esquema.convertir(f.p, x) for x in v] if lista else esquema.convertir(f.p, v)
            except (TypeError, ValueError):
                out[k] = v
        return out

    def poner(self, valores):
        for k, v in valores.items():
            if k in self.filas:
                self.filas[k].poner(v)
        self.visibilidad()

    def set_avanzado(self, si):
        self.avanzado = si
        self.visibilidad()

    def visibilidad(self):
        vals = self.valores_convertidos()
        for card, filas in self.tarjetas:
            alguna = False
            for f in filas:
                if f.p.tipo == "tabla":
                    f.editor.avanzado = self.avanzado
                    f.editor.visibilidad()
                ver = esquema.visible(f.p, vals) and (self.avanzado or f.p.nivel == "basico")
                f.setVisible(ver)
                alguna |= ver
            card.setVisible(alguna)

    def sugerir(self, sugeridos):
        for k, f in self.filas.items():
            f.sugerir(sugeridos.get(k))

    def avisar(self, avisos):
        por = {}
        for a in avisos:
            por.setdefault(a.clave, []).append(a)
        for k, f in self.filas.items():
            f.avisar(por.get(k, []))
        # un parametro con aviso nunca se queda escondido en "avanzado"
        for k in por:
            if k in self.filas and not self.filas[k].isVisible() and esquema.visible(self.filas[k].p, self.valores_convertidos()):
                self.filas[k].setVisible(True)
                for card, filas in self.tarjetas:
                    if self.filas[k] in filas:
                        card.setVisible(True)
