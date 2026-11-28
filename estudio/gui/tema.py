"""Tema visual: los tokens de App_Finanzas (core/theme/Color.kt, Shape.kt, Spacing.kt) llevados a QSS.

Grafito casi negro, superficies escalonadas, un acento (verde por defecto), radios 8/12/16/22 y
espaciado 4/8/16/24/32. Los estados llevan siempre icono + texto, nunca solo color.
"""
from PyQt6 import QtGui, QtWidgets

OSCURO = dict(
    fondo="#0D0F12", sup_baja="#13161A", sup="#171A1F", sup_alta="#1E2228", sup_max="#262B32",
    contorno="#3A4049", contorno_suave="#2A2F36", texto="#ECEEF2", texto_2="#9AA1AC",
    secundario="#A9B4FF", aviso="#FFC56B", error="#FF7A7A", ok="#7FE3B5",
)
CLARO = dict(
    fondo="#F6F7F9", sup_baja="#FFFFFF", sup="#FFFFFF", sup_alta="#EEF0F3", sup_max="#E6E9ED",
    contorno="#C3C8CF", contorno_suave="#DDE1E6", texto="#111418", texto_2="#5B626D",
    secundario="#3F4DB8", aviso="#B87300", error="#C62E2E", ok="#0F8A5B",
)
# (oscuro, claro) por paleta: primary, onPrimary, container
ACENTOS = {
    "verde": (("#7FE3B5", "#00301F", "#1C3A2E"), ("#0F7A52", "#FFFFFF", "#CDEFDF")),
    "azul": (("#7DB7FF", "#002A55", "#1B2E45"), ("#2F74D0", "#FFFFFF", "#D6E6FA")),
    "morado": (("#D1A3FF", "#2E0B55", "#33244A"), ("#8A4FC7", "#FFFFFF", "#EBDDF8")),
    "naranja": (("#FFB074", "#4A2000", "#45301F"), ("#D9731F", "#FFFFFF", "#FBE3CF")),
}
FUENTE = "Ubuntu"
MONO = "Noto Sans Mono"

_actual = dict(OSCURO, acento="#7FE3B5", sobre_acento="#00301F", acento_suave="#1C3A2E", oscuro=True)


def color(nombre):
    return _actual[nombre]


def es_oscuro():
    return _actual["oscuro"]


def resolver(modo, app):
    if modo == "sistema":
        from PyQt6.QtCore import Qt
        return app.styleHints().colorScheme() != Qt.ColorScheme.Light
    return modo == "oscuro"


def aplicar(app, modo="oscuro", acento="verde"):
    oscuro = resolver(modo, app)
    base = OSCURO if oscuro else CLARO
    a = ACENTOS.get(acento, ACENTOS["verde"])[0 if oscuro else 1]
    _actual.clear()
    _actual.update(base, acento=a[0], sobre_acento=a[1], acento_suave=a[2], oscuro=oscuro)
    app.setFont(QtGui.QFont(FUENTE, 10))
    app.setStyle("Fusion")
    app.setStyleSheet(qss(_actual))
    import pyqtgraph as pg
    pg.setConfigOptions(antialias=True, background=_actual["sup"], foreground=_actual["texto_2"])


def qss(c):
    return f"""
* {{ color: {c['texto']}; font-family: "{FUENTE}"; font-size: 10pt; }}
QMainWindow, QWidget#raiz, QStackedWidget, QScrollArea, QScrollArea > QWidget > QWidget {{ background: {c['fondo']}; }}
QToolTip {{ background: {c['sup_max']}; color: {c['texto']}; border: 1px solid {c['contorno']}; padding: 8px; border-radius: 8px; }}

/* navegacion lateral */
QTreeWidget#nav {{ background: {c['sup_baja']}; border: none; padding: 12px 8px; outline: 0; }}
QTreeWidget#nav::item {{ padding: 10px 6px; margin: 2px 0; border-radius: 12px; color: {c['texto_2']}; }}
QTreeWidget#nav::item:hover {{ background: {c['sup_alta']}; color: {c['texto']}; }}
QTreeWidget#nav::item:selected {{ background: {c['acento_suave']}; color: {c['acento']}; font-weight: 600; }}
QTreeWidget#nav::branch, QTreeWidget#nav::branch:selected {{ background: transparent; border: none; }}
QLabel#marca {{ font-size: 15pt; font-weight: 700; padding: 18px 20px 6px 22px; background: {c['sup_baja']}; }}
QLabel#marca_sub {{ color: {c['texto_2']}; padding: 0 20px 12px 22px; background: {c['sup_baja']}; font-size: 9pt; }}

/* tarjetas */
QFrame#tarjeta {{ background: {c['sup']}; border: 1px solid {c['contorno_suave']}; border-radius: 16px; }}
QFrame#tarjeta_acento {{ background: {c['acento_suave']}; border: none; border-radius: 22px; }}
QFrame#barra {{ background: {c['sup_baja']}; border-top: 1px solid {c['contorno_suave']}; }}
QLabel#titulo_pagina {{ font-size: 20pt; font-weight: 600; }}
QLabel#subtitulo {{ color: {c['texto_2']}; font-size: 10pt; }}
QLabel#titulo_tarjeta {{ font-size: 12pt; font-weight: 600; }}
QLabel#desc {{ color: {c['texto_2']}; font-size: 9pt; }}
QLabel#etiqueta {{ color: {c['texto']}; }}
QLabel#unidad {{ color: {c['texto_2']}; font-size: 9pt; }}
QLabel#cifra {{ font-family: "{MONO}"; font-size: 22pt; font-weight: 600; }}
QLabel#cifra_peq {{ font-family: "{MONO}"; font-size: 13pt; font-weight: 600; }}
QLabel#cifra_etq {{ color: {c['texto_2']}; font-size: 9pt; }}
QLabel#mono {{ font-family: "{MONO}"; font-size: 9pt; color: {c['texto_2']}; }}
QLabel#aviso_error {{ color: {c['error']}; font-size: 9pt; }}
QLabel#aviso_aviso {{ color: {c['aviso']}; font-size: 9pt; }}
QLabel#aviso_info {{ color: {c['texto_2']}; font-size: 9pt; }}
QLabel#chip_ok, QLabel#chip_aviso, QLabel#chip_error, QLabel#chip {{ border-radius: 10px; padding: 2px 10px; font-size: 9pt; font-weight: 600; }}
QLabel#chip_ok {{ background: {c['acento_suave']}; color: {c['ok']}; }}
QLabel#chip_aviso {{ background: {c['sup_max']}; color: {c['aviso']}; }}
QLabel#chip_error {{ background: {c['sup_max']}; color: {c['error']}; }}
QLabel#chip {{ background: {c['sup_max']}; color: {c['texto_2']}; }}

QListWidget#tabla {{ background: {c['sup_alta']}; border: 1px solid {c['contorno_suave']}; border-radius: 8px;
  color: {c['texto']}; padding: 4px; }}
QListWidget#tabla::item {{ padding: 4px 6px; border-radius: 6px; }}
QListWidget#tabla::item:selected {{ background: {c['acento_suave']}; color: {c['acento']}; }}
QTextBrowser#guia {{ background: transparent; border: none; color: {c['texto_2']}; }}

/* entradas */
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit {{
  background: {c['sup_alta']}; border: 1px solid {c['contorno_suave']}; border-radius: 8px; padding: 6px 10px;
  selection-background-color: {c['acento']}; selection-color: {c['sobre_acento']}; }}
QLineEdit:focus, QComboBox:focus, QPlainTextEdit:focus {{ border: 1px solid {c['acento']}; }}
QLineEdit[estado="error"] {{ border: 1px solid {c['error']}; }}
QLineEdit[estado="aviso"] {{ border: 1px solid {c['aviso']}; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox QAbstractItemView {{ background: {c['sup_alta']}; border: 1px solid {c['contorno']}; border-radius: 8px;
  selection-background-color: {c['acento_suave']}; selection-color: {c['acento']}; padding: 4px; }}
QCheckBox {{ spacing: 8px; }}
QCheckBox::indicator {{ width: 34px; height: 18px; border-radius: 9px; background: {c['sup_max']}; border: 1px solid {c['contorno']}; }}
QCheckBox::indicator:checked {{ background: {c['acento']}; border: 1px solid {c['acento']}; }}

/* botones */
QPushButton {{ background: {c['sup_alta']}; border: 1px solid {c['contorno_suave']}; border-radius: 12px; padding: 8px 16px; font-weight: 500; }}
QPushButton:hover {{ background: {c['sup_max']}; }}
QPushButton:disabled {{ color: {c['texto_2']}; background: {c['sup']}; }}
QPushButton#primario {{ background: {c['acento']}; color: {c['sobre_acento']}; border: none; font-weight: 700; padding: 10px 22px; }}
QPushButton#primario:hover {{ background: {c['acento']}; border: 2px solid {c['texto']}; }}
QPushButton#peligro {{ color: {c['error']}; }}
QPushButton#plano, QToolButton#plano {{ background: transparent; border: none; color: {c['texto_2']}; padding: 4px 8px; }}
QPushButton#plano:hover, QToolButton#plano:hover {{ color: {c['acento']}; }}
QPushButton#sugerido {{ background: {c['acento_suave']}; color: {c['acento']}; border: none; border-radius: 8px; padding: 3px 8px; font-size: 9pt; }}
QPushButton#segmento {{ border-radius: 10px; padding: 5px 14px; background: {c['sup_alta']}; color: {c['texto_2']}; }}
QPushButton#segmento:checked {{ background: {c['acento_suave']}; color: {c['acento']}; font-weight: 600; border: none; }}

/* pestanas, tablas, barras */
QTabWidget::pane {{ border: none; }}
QTabBar::tab {{ background: transparent; color: {c['texto_2']}; padding: 8px 16px; border: none; border-bottom: 2px solid transparent; }}
QTabBar::tab:selected {{ color: {c['acento']}; border-bottom: 2px solid {c['acento']}; font-weight: 600; }}
QTableWidget {{ background: {c['sup']}; border: 1px solid {c['contorno_suave']}; border-radius: 12px; gridline-color: {c['contorno_suave']};
  selection-background-color: {c['acento_suave']}; selection-color: {c['texto']}; alternate-background-color: {c['sup_baja']}; }}
QHeaderView::section {{ background: {c['sup_alta']}; color: {c['texto_2']}; border: none; padding: 6px 8px; font-weight: 600; }}
QProgressBar {{ background: {c['sup_max']}; border: none; border-radius: 4px; height: 8px; text-align: center; color: transparent; }}
QProgressBar::chunk {{ background: {c['acento']}; border-radius: 4px; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {c['sup_max']}; border-radius: 4px; min-height: 30px; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: {c['sup_max']}; border-radius: 4px; min-width: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QSplitter::handle {{ background: {c['fondo']}; }}
"""


def tarjeta(objeto="tarjeta", margen=16, espacio=10):
    f = QtWidgets.QFrame()
    f.setObjectName(objeto)
    lay = QtWidgets.QVBoxLayout(f)
    lay.setContentsMargins(margen, margen, margen, margen)
    lay.setSpacing(espacio)
    return f, lay


def etiqueta(texto, objeto=None, ajustar=False):
    l = QtWidgets.QLabel(texto)
    if objeto:
        l.setObjectName(objeto)
    l.setWordWrap(ajustar)
    return l


def chip(texto, tipo=""):
    """tipo: ok | aviso | error | '' (neutro). El texto lleva su propio icono."""
    icono = {"ok": "✓ ", "aviso": "⚠ ", "error": "✕ "}.get(tipo, "")
    return etiqueta(icono + texto, f"chip_{tipo}" if tipo else "chip")


def repulir(w):
    w.style().unpolish(w)
    w.style().polish(w)
