"""docs/ESTUDIOS.md dentro de la app: la pagina Guia entera y la seccion de cada estudio en su Ayuda."""
from PyQt6 import QtWidgets

from estudio import comun as K
from estudio.gui import tema

RUTA = K.RAIZ / "docs" / "ESTUDIOS.md"


def texto():
    try:
        return RUTA.read_text(encoding="utf-8")
    except OSError:
        return "No se encuentra docs/ESTUDIOS.md."


def seccion(id_):
    """La seccion '## Nombre (`id`)' hasta la siguiente de nivel 2."""
    out, dentro = [], False
    for linea in texto().splitlines():
        if linea.startswith("## "):
            if dentro:
                break
            dentro = f"(`{id_}`)" in linea
            continue
        if dentro:
            out.append(linea)
    return "\n".join(out).strip()


def lector():
    t = QtWidgets.QTextBrowser()
    t.setOpenExternalLinks(True)
    t.setObjectName("guia")
    return t


class PaginaGuia(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(24, 20, 24, 20)
        v.addWidget(tema.etiqueta("Guía de estudios", "titulo_pagina"))
        v.addWidget(tema.etiqueta("Ficheros de entrada y salida, malla según el estudio y cómo configurar cada "
                                  "uno. Es docs/ESTUDIOS.md.", "subtitulo", ajustar=True))
        caja, cl = tema.tarjeta()
        self.t = lector()
        cl.addWidget(self.t)
        v.addWidget(caja, 1)

    def showEvent(self, e):
        self.t.setMarkdown(texto())       # se relee: editar el .md se ve sin reiniciar
        super().showEvent(e)
