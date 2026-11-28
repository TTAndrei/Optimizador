"""Ajustes: apariencia (como Personalizacion de App_Finanzas) y como conectar un agente."""
from PyQt6 import QtCore, QtWidgets

from estudio.gui import tema
from estudio.nucleo import runs

MCP = """claude mcp add estudio -- {py} -m estudio.mcp_servidor"""


class PaginaAjustes(QtWidgets.QScrollArea):
    tema_cambiado = QtCore.pyqtSignal(str, str)

    def __init__(self, ajustes):
        super().__init__()
        self.ajustes = ajustes
        self.setWidgetResizable(True)
        self.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        cont = QtWidgets.QWidget()
        cont.setObjectName("raiz")
        lay = QtWidgets.QVBoxLayout(cont)
        lay.setContentsMargins(32, 28, 32, 28)
        lay.setSpacing(18)
        lay.addWidget(tema.etiqueta("Ajustes", "titulo_pagina"))

        ap, al = tema.tarjeta()
        al.addWidget(tema.etiqueta("Apariencia", "titulo_tarjeta"))
        fila = QtWidgets.QHBoxLayout()
        fila.addWidget(tema.etiqueta("Tema", "etiqueta"))
        self.modos = QtWidgets.QButtonGroup(self)
        actual = ajustes.value("tema", "oscuro")
        for clave, texto in (("sistema", "Sistema"), ("claro", "Claro"), ("oscuro", "Oscuro")):
            b = QtWidgets.QPushButton(texto)
            b.setObjectName("segmento")
            b.setCheckable(True)
            b.setChecked(clave == actual)
            b.setProperty("clave", clave)
            self.modos.addButton(b)
            fila.addWidget(b)
        fila.addStretch()
        al.addLayout(fila)
        fila = QtWidgets.QHBoxLayout()
        fila.addWidget(tema.etiqueta("Color", "etiqueta"))
        self.acentos = QtWidgets.QButtonGroup(self)
        acento = ajustes.value("acento", "verde")
        for clave, (osc, _) in tema.ACENTOS.items():
            b = QtWidgets.QPushButton("✓" if clave == acento else "")
            b.setCheckable(True)
            b.setChecked(clave == acento)
            b.setFixedSize(40, 40)
            b.setToolTip(clave.capitalize())
            b.setProperty("clave", clave)
            b.setStyleSheet(f"QPushButton {{ background: {osc[0]}; border-radius: 20px; color: {osc[1]}; "
                            f"font-weight: 700; border: none; }} QPushButton:checked {{ border: 3px solid {tema.color('texto')}; }}")
            self.acentos.addButton(b)
            fila.addWidget(b)
        fila.addStretch()
        al.addLayout(fila)
        al.addWidget(tema.etiqueta("Las gráficas ya abiertas toman los colores nuevos al reabrir la app.", "desc"))
        self.modos.buttonClicked.connect(self._cambio)
        self.acentos.buttonClicked.connect(self._cambio)
        lay.addWidget(ap)

        ag, gl = tema.tarjeta()
        gl.addWidget(tema.etiqueta("Agentes de IA", "titulo_tarjeta"))
        gl.addWidget(tema.etiqueta(
            "Todo lo que hace la app lo hace también la CLI (salida JSON) y el servidor MCP, sobre el mismo núcleo. "
            "Los runs que lance un agente aparecen aquí en vivo. Para registrar el servidor en Claude Code:",
            "desc", ajustar=True))
        orden = MCP.format(py=runs.PY)
        t = tema.etiqueta(orden, "mono", ajustar=True)
        t.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        gl.addWidget(t)
        gl.addWidget(tema.etiqueta(
            "Herramientas: módulos, describir, sugerir, validar, malla, lanzar, estado, parar, resultados, runs.\n"
            "CLI equivalente: python -m estudio --help", "mono", ajustar=True))
        lay.addWidget(ag)

        dat, dl = tema.tarjeta()
        dl.addWidget(tema.etiqueta("Datos", "titulo_tarjeta"))
        dl.addWidget(tema.etiqueta(f"Runs en {runs.RUNS}\nProtocolo en docs/PROTOCOLO_SIMULACION.md · "
                                   "Añadir un análisis: docs/MODULOS.md", "mono", ajustar=True))
        lay.addWidget(dat)
        lay.addStretch()
        self.setWidget(cont)

    def _cambio(self, *_):
        modo = self.modos.checkedButton().property("clave")
        acento = self.acentos.checkedButton().property("clave")
        for b in self.acentos.buttons():
            b.setText("✓" if b.isChecked() else "")
        self.ajustes.setValue("tema", modo)
        self.ajustes.setValue("acento", acento)
        self.tema_cambiado.emit(modo, acento)
