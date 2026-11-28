"""Visor 3D (pyvista/VTK en Qt) para los estudios con `VISOR = "3d"`.

Dos modos con la misma interfaz que `Visor` (`mostrar_malla`, `mostrar_vivo`):
- malla (Mallado 3D, sin GPU): bloques en aristas, caras o plano de simetría, el sólido con su malla,
  y cortes de la malla coloreados por bloque, por tipo de quimera (activa/franja/agujero) o por tamaño
  de celda;
- campo (resultados o vista en vivo): además, campo en los cortes, isosuperficie y líneas de corriente.

Barra superior con vistas, encuadre, proyección paralela, ejes, sonda (tecla P sobre un punto: bloque,
celda (i, j, k), tipo y valores) y captura. Panel lateral plegable por secciones. Leer los .vts y
fusionar el fluido va en un hilo; las aristas y caras de cada bloque se cachean."""
import os

os.environ.setdefault("QT_API", "pyqt6")

import numpy as np  # noqa: E402
from PyQt6 import QtCore, QtGui, QtWidgets  # noqa: E402

from estudio.gui import tema  # noqa: E402

CAMPOS = ("U", "Cp", "p", "omega", "Q", "nu_t_nu", "gamma", "h", "refino")
COLORES_BLOQUE = ("#4C9BE8", "#E8A04C", "#7FE3B5", "#D1A3FF", "#FF7A7A", "#6FD6D9", "#FFC56B")
COLOR_FRANJA, COLOR_AGUJERO = "#FF5A5A", "#6B717C"
SOLIDO = (("Gris", None), ("Cp", "Cp"), ("|ω| en pared", "omega"), ("γ", "gamma"), ("νt/ν", "nu_t_nu"),
          ("Tamaño de celda", "h"))
REPRESENTACION = ("Aristas", "Caras exteriores", "Plano de simetría", "Ninguna")
COLOR_CORTE = ("Campo", "Bloque", "Quimera (activa · franja · agujero)", "Tamaño de celda")


class _Carga(QtCore.QThread):
    lista = QtCore.pyqtSignal(object)

    def __init__(self, carpeta, dir_):
        super().__init__()
        self.carpeta, self.dir_ = carpeta, dir_

    def run(self):
        from curvo3d import vista as V
        try:
            d = V.cargar(self.carpeta, self.dir_)
            V.fluido(d)
            self.lista.emit(d)
        except Exception as e:  # volcado a medias o carpeta sin campos: se avisa, no se cae
            self.lista.emit(e)


class _Seccion(QtWidgets.QWidget):
    """Cabecera plegable + contenido."""

    def __init__(self, titulo, abierta=True):
        super().__init__()
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(0, 4, 0, 4)
        v.setSpacing(6)
        self.cab = QtWidgets.QToolButton()
        self.cab.setCheckable(True)
        self.cab.setChecked(abierta)
        self.cab.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextOnly)
        self.cab.setStyleSheet("QToolButton { border: none; font-weight: 600; text-align: left; padding: 2px 0; }")
        self.cab.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Fixed)
        self.titulo = titulo
        self.cuerpo = QtWidgets.QWidget()
        self.lay = QtWidgets.QVBoxLayout(self.cuerpo)
        self.lay.setContentsMargins(4, 0, 0, 0)
        self.lay.setSpacing(6)
        v.addWidget(self.cab)
        v.addWidget(self.cuerpo)
        self.cab.toggled.connect(self._plegar)
        self._plegar(abierta)

    def _plegar(self, si):
        self.cuerpo.setVisible(si)
        self.cab.setText(("▾  " if si else "▸  ") + self.titulo)


def _fila(*ws):
    h = QtWidgets.QHBoxLayout()
    h.setSpacing(6)
    for w in ws:
        h.addWidget(w) if isinstance(w, QtWidgets.QWidget) else h.addStretch()
    return h


def _aristas(g):
    """Las 12 aristas del bloque estructurado (lo que se ve del bloque sin taparlo)."""
    import pyvista as pv
    n = g.dimensions
    partes = []
    for a in range(3):
        b, c = [x for x in range(3) if x != a]
        for u in (0, n[b] - 1):
            for w in (0, n[c] - 1):
                voi = [0] * 6
                voi[2 * a + 1] = n[a] - 1
                voi[2 * b] = voi[2 * b + 1] = u
                voi[2 * c] = voi[2 * c + 1] = w
                partes.append(g.extract_subset(voi))
    return pv.merge(partes)


def _caras(g, paso):
    """Las 6 caras del bloque en alambre, una línea de cada `paso` (la del borde siempre)."""
    import pyvista as pv
    n = g.dimensions
    partes = []
    for a in range(3):
        if n[a] == 1:
            continue
        for v0 in (0, n[a] - 1):
            voi = [0, n[0] - 1, 0, n[1] - 1, 0, n[2] - 1]
            voi[2 * a] = voi[2 * a + 1] = v0
            r = [paso] * 3
            r[a] = 1
            partes.append(g.extract_subset(voi, rate=tuple(r)))
    return pv.merge(partes)


class Visor3D(QtWidgets.QWidget):
    es_3d = True

    def __init__(self):
        super().__init__()
        from pyvistaqt import QtInteractor
        self.datos = None
        self._hilo = None
        self._cache = {}
        self._sonda_txt = ""
        raiz = QtWidgets.QHBoxLayout(self)
        raiz.setContentsMargins(0, 0, 0, 0)
        raiz.setSpacing(0)

        izq = QtWidgets.QVBoxLayout()
        izq.setContentsMargins(0, 0, 0, 0)
        izq.setSpacing(6)
        izq.addLayout(self._barra())
        self.pl = QtInteractor(self)
        self.pl.set_background(tema.color("fondo") if tema.es_oscuro() else "white")
        self.pl.add_axes(color=tema.color("texto"), line_width=2)
        izq.addWidget(self.pl.interactor, 1)
        # rotulo bajo la vista y recortable: la sonda da lineas largas y no debe ensanchar la ventana
        self.rotulo = tema.etiqueta("", "mono")
        self.rotulo.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed)
        self.rotulo.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        izq.addWidget(self.rotulo)
        raiz.addLayout(izq, 1)

        panel = self._panel()
        b = QtWidgets.QToolButton()
        b.setText("›")
        b.setToolTip("Plegar / desplegar el panel")
        b.setCheckable(True)
        b.setChecked(True)
        b.setSizePolicy(QtWidgets.QSizePolicy.Policy.Fixed, QtWidgets.QSizePolicy.Policy.Expanding)
        b.toggled.connect(lambda si: (panel.setVisible(si), b.setText("›" if si else "‹")))
        raiz.addWidget(b)
        raiz.addWidget(panel)
        self._redibujar_t = QtCore.QTimer(self, singleShot=True, interval=120, timeout=self.dibujar)

    # ------------------------------------------------------------------ barra superior
    def _barra(self):
        h = QtWidgets.QHBoxLayout()
        h.setSpacing(4)

        def boton(texto, f, ayuda, marcable=False, si=False):
            b = QtWidgets.QPushButton(texto)
            b.setObjectName("plano")
            b.setToolTip(ayuda)
            if marcable:
                b.setCheckable(True)
                b.setChecked(si)
                b.toggled.connect(f)
            else:
                b.clicked.connect(f)
            h.addWidget(b)
            return b

        for texto, cual, ayuda in (("Iso", "iso", "Vista isométrica"), ("Planta", "planta", "Desde arriba (+y)"),
                                   ("Frente", "frente", "Desde aguas arriba (−x)"),
                                   ("Lado", "lado", "Desde el costado (+z)")):
            boton(texto, lambda _=False, c=cual: self.vista(c), ayuda)
        h.addSpacing(6)
        boton("⤢ Cuerpo", lambda: self.encuadrar(False), "Encuadrar el cuerpo")
        boton("⤢ Dominio", lambda: self.encuadrar(True), "Encuadrar el dominio entero (lejano)")
        h.addSpacing(6)
        boton("∥", self._paralela, "Proyección paralela (medidas sin perspectiva)", True)
        boton("Ejes", self._ejes, "Triedro de ejes", True, True)
        self.b_sonda = boton("Sonda", self._sonda_on, "Pulsa P sobre un punto: bloque, celda (i, j, k), "
                             "tipo de quimera, tamaño de celda y valores del campo", True)
        h.addStretch()
        boton("PNG", self._captura, "Guardar la vista en PNG")
        return h

    # ------------------------------------------------------------------ panel
    def _panel(self):
        caja = QtWidgets.QScrollArea()
        caja.setWidgetResizable(True)
        caja.setMinimumWidth(240)
        caja.setMaximumWidth(340)
        caja.setSizePolicy(QtWidgets.QSizePolicy.Policy.Preferred, QtWidgets.QSizePolicy.Policy.Expanding)
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        v.setSpacing(2)
        cambio = self._cambio

        def check(texto, si=False, ayuda=""):
            c = QtWidgets.QCheckBox(texto)
            c.setChecked(si)
            c.setToolTip(ayuda)
            c.toggled.connect(cambio)
            return c

        def combo(opciones, actual=None):
            c = QtWidgets.QComboBox()
            for o in opciones:
                c.addItem(o)
            if actual:
                c.setCurrentText(actual)
            c.currentTextChanged.connect(cambio)
            return c

        def real(v0, lo=-1e6, hi=1e6, dec=3):
            s = QtWidgets.QDoubleSpinBox()
            s.setRange(lo, hi)
            s.setDecimals(dec)
            s.setValue(v0)
            s.setKeyboardTracking(False)
            s.valueChanged.connect(cambio)
            return s

        def deslizador(v0):
            s = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
            s.setRange(0, 1000)
            s.setValue(v0)
            s.valueChanged.connect(cambio)
            return s

        # --- bloques
        sec = _Seccion("Bloques de malla")
        self.tabla = QtWidgets.QTableWidget(0, 3)
        self.tabla.setHorizontalHeaderLabels(["Bloque", "Celdas", "A · F · Ag"])
        self.tabla.horizontalHeaderItem(2).setToolTip("Celdas activas · franja (interpoladas) · agujero (fuera)")
        self.tabla.verticalHeader().setVisible(False)
        self.tabla.horizontalHeader().setStretchLastSection(True)
        self.tabla.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tabla.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.NoSelection)
        self.tabla.setMaximumHeight(150)
        self.tabla.setMinimumWidth(0)
        self.tabla.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.tabla.itemChanged.connect(cambio)
        sec.lay.addWidget(self.tabla)
        self.rep = combo(REPRESENTACION, "Aristas")
        self.rep.setToolTip("Aristas: el contorno de cada bloque. Caras exteriores: su malla en las 6 caras "
                            "(una línea de cada 'densidad'). Plano de simetría: la malla en z = 0.")
        self.densidad = QtWidgets.QSpinBox()
        self.densidad.setRange(1, 32)
        self.densidad.setValue(4)
        self.densidad.setPrefix("1 de ")
        self.densidad.setToolTip("Una línea de malla de cada N en las caras exteriores")
        self.densidad.valueChanged.connect(cambio)
        sec.lay.addLayout(_fila(self.rep, self.densidad))
        self.c_dominio = check("Dominio entero (hasta el lejano)", False,
                               "Sin marcar, los bloques se recortan a la zona del cuerpo y su estela")
        self.c_espejo = check("Espejo (modelo entero)", True, "Refleja el semimodelo en z = 0")
        sec.lay.addWidget(self.c_dominio)
        sec.lay.addWidget(self.c_espejo)
        v.addWidget(sec)

        # --- solido
        sec = _Seccion("Sólido")
        self.c_solido = check("Mostrar", True)
        self.c_malla_sol = check("Malla", True)
        sec.lay.addLayout(_fila(self.c_solido, self.c_malla_sol))
        self.sol_campo = combo([n for n, _ in SOLIDO], "Gris")
        self.sol_opac = deslizador(1000)
        sec.lay.addLayout(_fila(QtWidgets.QLabel("color"), self.sol_campo))
        sec.lay.addLayout(_fila(QtWidgets.QLabel("opacidad"), self.sol_opac))
        v.addWidget(sec)

        # --- campo
        self.sec_campo = sec = _Seccion("Campo")
        self.campo = combo(CAMPOS, "U")
        sec.lay.addWidget(self.campo)
        self.auto = check("Rango automático", True)
        self.vmin, self.vmax = real(0.0), real(1.0)
        sec.lay.addWidget(self.auto)
        sec.lay.addLayout(_fila(QtWidgets.QLabel("min"), self.vmin, QtWidgets.QLabel("max"), self.vmax))
        v.addWidget(sec)

        # --- cortes
        sec = _Seccion("Planos de corte")
        self.color_corte = combo(COLOR_CORTE, "Campo")
        self.color_corte.setToolTip("Campo: el del panel Campo. Bloque: la malla de cada bloque en su color, "
                                    "para ver solapes. Quimera: celdas activas (color del bloque), franja "
                                    "(rojo) y agujero (gris). Tamaño de celda: dónde la malla es gruesa.")
        sec.lay.addLayout(_fila(QtWidgets.QLabel("color"), self.color_corte))
        self.cortes = []
        for n, (eje, si, v0) in enumerate((("z", True, 120), ("x", False, 300), ("y", False, 500))):
            c = check(f"Corte {n + 1}", si)
            e = combo(("x", "y", "z"), eje)
            m = check("▦", False, "Malla sobre el corte")
            pos = deslizador(v0)
            et = tema.etiqueta("", "mono")
            et.setFixedWidth(84)
            sec.lay.addLayout(_fila(c, e, m))
            sec.lay.addLayout(_fila(pos, et))
            self.cortes.append((c, e, pos, m, et))
        v.addWidget(sec)

        # --- isosuperficie
        self.sec_iso = sec = _Seccion("Isosuperficie", False)
        self.c_iso = check("Mostrar", False)
        self.iso_campo = combo(("Q", "U", "omega", "Cp", "nu_t_nu", "gamma"), "Q")
        self.iso_valor = real(1.0, -1e6, 1e6, 4)
        self.iso_color = combo(CAMPOS, "U")
        self.iso_opac = deslizador(1000)
        sec.lay.addWidget(self.c_iso)
        sec.lay.addLayout(_fila(self.iso_campo, self.iso_valor))
        sec.lay.addLayout(_fila(QtWidgets.QLabel("color"), self.iso_color))
        sec.lay.addLayout(_fila(QtWidgets.QLabel("opacidad"), self.iso_opac))
        v.addWidget(sec)

        # --- lineas de corriente
        self.sec_lineas = sec = _Seccion("Líneas de corriente", False)
        self.c_lineas = check("Mostrar", False)
        self.l_n = QtWidgets.QSpinBox()
        self.l_n.setRange(2, 400)
        self.l_n.setValue(40)
        self.l_n.setKeyboardTracking(False)
        self.l_n.valueChanged.connect(cambio)
        self.l_tubos = check("tubos", True)
        self.l_dir = combo(("Aguas abajo", "Aguas arriba", "Ambas"), "Aguas abajo")
        # la linea de semillas: de A a B, n semillas repartidas (se dibuja en blanco)
        self.l_a = [real(v, dec=2) for v in (-0.5, 0.0, 0.02)]
        self.l_b = [real(v, dec=2) for v in (-0.5, 0.0, 3.3)]
        sec.lay.addWidget(self.c_lineas)
        sec.lay.addLayout(_fila(QtWidgets.QLabel("semillas"), self.l_n, self.l_tubos))
        sec.lay.addWidget(self.l_dir)
        sec.lay.addWidget(tema.etiqueta("Línea de semillas, x · y · z (blanca en la vista):", "secundario",
                                        ajustar=True))
        sec.lay.addLayout(_fila(QtWidgets.QLabel("A"), *self.l_a))
        sec.lay.addLayout(_fila(QtWidgets.QLabel("B"), *self.l_b))
        v.addWidget(sec)

        sec = _Seccion("Información")
        self.estado = tema.etiqueta("Sin datos: genera la malla (Mallado 3D),\nlanza el caso o abre un resultado.",
                                    "mono", ajustar=True)
        self.estado.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        sec.lay.addWidget(self.estado)
        v.addWidget(sec)
        v.addStretch()
        caja.setWidget(w)
        return caja

    def _cambio(self, *_):
        self._redibujar_t.start()

    def cerrar(self):
        """Suelta VTK antes de que Qt borre el contexto OpenGL (si no: 'QOpenGLContext has been deleted')."""
        self.pl.close()

    # ------------------------------------------------------------------ interfaz de Visor
    def poner_contorno(self, *_a, **_k):
        pass

    def ver_cuerpo(self):
        self.vista("iso")

    def mostrar_malla(self, piezas, _y=None, info=None, texto=""):
        """Vista previa sin GPU: bloques tal cual, con el tipo de quimera si `info` lo trae."""
        import pyvista as pv
        bloques, sup = [], []
        tipos = (info or {}).get("tipo")
        for n, a in enumerate(piezas):
            # [k, j, i] -> (i, j, k), el orden de los .vts; las celdas salen con i rapido = ravel C de [k, j, i]
            g = pv.StructuredGrid(*(np.asarray(a[c], np.float32).T for c in "XYZ"))
            if tipos is not None:
                g.cell_data["tipo"] = np.asarray(tipos[n]).ravel().astype(np.float32)
            pared = a["tipo"] not in ("fondo", "refino")
            bloques.append((a["nombre"], g, {"pared": pared, "tipo": a["tipo"]}))
            if pared:
                corte = a.get("corte")
                ip = np.flatnonzero(~np.asarray(corte)[-1]) if corte is not None else None
                i0, i1 = (int(ip[0]), int(ip[-1]) + 1) if ip is not None and len(ip) else (0, g.dimensions[0] - 1)
                sup.append((a["nombre"], g.extract_subset((i0, i1, 0, 0, 0, g.dimensions[2] - 1))))
        primera = self.datos is None
        self._poner_datos(dict(bloques=bloques, superficies=sup, t=None, malla=True))
        lineas = []
        if info:
            lineas.append(f"{sum(c for _, _, c in info['bloques']):,} celdas · GPU ≈ {info['gb']:.2f} GB")
            if info.get("huerfanas"):
                lineas.append(f"✕ {info['huerfanas']} celdas de franja sin donante")
            for r in info.get("refinos") or []:
                c = r["caja"]
                lineas.append(f"{r['nombre']}: h {r['h']:.4f}\n  x [{c[0]:.2f}, {c[1]:.2f}] y [{c[2]:.2f}, {c[3]:.2f}]"
                              f" z [{c[4]:.2f}, {c[5]:.2f}]")
        self.estado.setText("\n".join(lineas) or texto)
        if primera:
            self.color_corte.setCurrentText("Quimera (activa · franja · agujero)" if tipos is not None else "Bloque")
        self.dibujar()
        if primera:
            self.vista("iso")

    def mostrar_vivo(self, datos):
        if "carpeta3d" in datos:
            self.cargar(datos["carpeta3d"], datos.get("dir", "vivo"))

    def cargar(self, carpeta, dir_="campos"):
        if self._hilo is not None and self._hilo.isRunning():
            self._pendiente = (carpeta, dir_)     # el seguidor no lo repite hasta el siguiente volcado
            return
        self._pendiente = None
        self.rotulo.setText("cargando campo…")
        self._hilo = _Carga(str(carpeta), dir_)
        self._hilo.lista.connect(self._cargado)
        self._hilo.start()

    def _cargado(self, d):
        if getattr(self, "_pendiente", None):
            QtCore.QTimer.singleShot(0, lambda a=self._pendiente: self.cargar(*a))
        if isinstance(d, Exception):
            self.rotulo.setText(f"sin campo: {d}")
            return
        primera = self.datos is None or self.datos.get("malla")
        self._poner_datos(d)
        f = d["fluido"]
        self.estado.setText(f"{f.n_cells:,} celdas activas en {len(d['bloques'])} bloques")
        if primera:
            b = self._caja()
            x0, y0 = round(b[0] - 0.5 * max(b[1] - b[0], 0.5), 2), round(0.5 * (b[2] + b[3]), 2)
            for s, v in zip(self.l_a + self.l_b, (x0, y0, 0.02, x0, y0, round(1.1 * b[5], 2))):
                s.blockSignals(True)
                s.setValue(v)
                s.blockSignals(False)
            from curvo3d import vista as V
            self.iso_valor.setValue(V.q_auto(d) or 1.0)
            self.color_corte.setCurrentText("Campo")
            if "Cp" in [n for s in d["superficies"] for n in s[1].array_names]:
                self.sol_campo.setCurrentText("Cp")
        self.dibujar()
        if primera:
            self.vista("iso")

    def _poner_datos(self, d):
        self.datos = d
        self._cache = {}
        malla = bool(d.get("malla"))
        for s in (self.sec_campo, self.sec_iso, self.sec_lineas):
            s.setVisible(not malla)
        i = self.color_corte.findText("Campo")
        self.color_corte.model().item(i).setEnabled(not malla)
        if malla and self.color_corte.currentText() == "Campo":
            self.color_corte.setCurrentText("Bloque")
        # tabla de bloques: visible (marca), color, celdas y reparto de la quimera
        t = self.tabla
        t.blockSignals(True)
        t.setRowCount(len(d["bloques"]))
        for n, (nombre, g, _) in enumerate(d["bloques"]):
            it = QtWidgets.QTableWidgetItem(nombre)
            it.setFlags(QtCore.Qt.ItemFlag.ItemIsEnabled | QtCore.Qt.ItemFlag.ItemIsUserCheckable)
            it.setCheckState(QtCore.Qt.CheckState.Checked)
            it.setForeground(QtGui.QColor(COLORES_BLOQUE[n % 7]))
            t.setItem(n, 0, it)
            t.setItem(n, 1, QtWidgets.QTableWidgetItem(f"{g.n_cells:,}"))
            tp = g.cell_data["tipo"] if "tipo" in g.cell_data else None
            rep = "—" if tp is None else " · ".join(f"{100 * (tp == k).mean():.0f}%" for k in (0, 1, 2))
            t.setItem(n, 2, QtWidgets.QTableWidgetItem(rep))
        t.resizeColumnsToContents()
        t.blockSignals(False)

    # ------------------------------------------------------------------ dibujo
    def _caja(self):
        from curvo3d import vista as V
        return V.caja_cuerpo(self.datos)

    def _dominio(self):
        b = np.array([g.bounds for _, g, _ in self.datos["bloques"]])
        return np.r_[b[:, 0].min(), b[:, 1].max(), b[:, 2].min(), b[:, 3].max(), b[:, 4].min(), b[:, 5].max()]

    def _visible(self, n):
        it = self.tabla.item(n, 0)
        return it is None or it.checkState() == QtCore.Qt.CheckState.Checked

    def _clim(self, m, campo):
        from curvo3d import vista as V
        if not self.auto.isChecked():
            return (self.vmin.value(), self.vmax.value())
        if campo == "omega":
            return (0.0, V.OMEGA_MAX)
        r = V.rango(m, campo) if campo in m.array_names else None
        if r is not None:
            for s, x in ((self.vmin, r[0]), (self.vmax, r[1])):
                s.blockSignals(True)
                s.setValue(float(x))
                s.blockSignals(False)
        return r

    def _barra_args(self, titulo):
        """Barras verticales a la derecha, una al lado de otra (sólido, corte, iso...)."""
        k = len(self.pl.scalar_bars)
        return dict(title=titulo, color=tema.color("texto"), vertical=True, position_x=0.92 - 0.09 * k,
                    position_y=0.2, height=0.6, width=0.035, title_font_size=13, label_font_size=11, fmt="%.3g")

    def _representacion(self, n, g, rep):
        clave = (n, rep, self.densidad.value())
        if clave not in self._cache:
            if rep == "Aristas":
                m = _aristas(g)
            elif rep == "Caras exteriores":
                m = _caras(g, self.densidad.value())
            else:
                m = g.extract_subset((0, g.dimensions[0] - 1, 0, g.dimensions[1] - 1, 0, 0))
            self._cache[clave] = m
        return self._cache[clave]

    def dibujar(self):
        import pyvista as pv
        from curvo3d import vista as V
        pl = self.pl
        pl.clear_actors()
        for nombre in list(pl.scalar_bars.keys()):
            pl.remove_scalar_bar(nombre)
        d = self.datos
        if d is None:
            return
        esp = self.c_espejo.isChecked()
        recorte = not self.c_dominio.isChecked()
        malla = bool(d.get("malla"))
        nombres_fluido = [] if malla else V.fluido(d).array_names
        campo = self.campo.currentText()
        if not malla and campo not in nombres_fluido:
            campo = "h" if "h" in nombres_fluido else campo      # volcado de Mallado 3D

        def con_espejo(m, si=True):
            return V.espejo(m, esp and si)

        # sólido
        if self.c_solido.isChecked():
            sc = dict(SOLIDO)[self.sol_campo.currentText()]
            for _, s in d["superficies"]:
                kw = dict(color="#b9bec6")
                if sc and sc in s.array_names:
                    clim = (-1.2, 1.0) if sc == "Cp" else (0.0, 1.0) if sc == "gamma" else V.rango(s, sc)
                    kw = dict(scalars=sc, cmap=V.MAPAS.get(sc, "viridis"), clim=clim,
                              scalar_bar_args=self._barra_args(f"{V.NOMBRES.get(sc, sc)} (sólido)"),
                              show_scalar_bar=True)
                pl.add_mesh(con_espejo(s), show_edges=self.c_malla_sol.isChecked(), edge_color="#202020",
                            line_width=0.5, opacity=self.sol_opac.value() / 1000, **kw)

        # bloques
        rep = self.rep.currentText()
        for n, (_, g, _) in enumerate(d["bloques"]):
            if rep == "Ninguna" or not self._visible(n):
                continue
            m = self._representacion(n, g, rep)
            if recorte:
                m = V.recortar(d, m)
            if m.n_points:
                pl.add_mesh(con_espejo(m, rep != "Plano de simetría"), style="wireframe",
                            color=COLORES_BLOQUE[n % 7], line_width=1.6 if rep == "Aristas" else 0.6)

        # cortes
        z = np.reshape(self._dominio() if not recorte else V.zona(d), (3, 2))
        if not recorte:
            z[2, 0] = 0.0
        modo = self.color_corte.currentText()
        for c, e, pos, mm, et in self.cortes:
            ax = "xyz".index(e.currentText())
            o = [0.0, 0.0, 0.0]
            o[ax] = z[ax, 0] + (z[ax, 1] - z[ax, 0]) * pos.value() / 1000.0
            if ax == 2:
                o[2] = max(o[2], 1e-3)
            et.setText(f"{e.currentText()} = {o[ax]:+.3f}")
            if not c.isChecked():
                continue
            esp_c = ax != 2
            if modo == "Campo" and not malla:
                s = V.cortar(d, e.currentText(), o, recorte)
                if s.n_points:
                    pl.add_mesh(con_espejo(s, esp_c), scalars=campo, cmap=V.MAPAS.get(campo, "viridis"),
                                clim=self._clim(s, campo), show_edges=mm.isChecked(), edge_color="black",
                                edge_opacity=0.35, line_width=0.4,
                                scalar_bar_args=self._barra_args(V.NOMBRES.get(campo, campo)),
                                show_scalar_bar=True)
                continue
            # por bloque: cada uno con su malla completa (sin quitar agujeros), para ver la quimera
            hs = []
            for n, (_, g, _) in enumerate(d["bloques"]):
                if not self._visible(n):
                    continue
                s = g.slice(normal=e.currentText(), origin=o, generate_triangles=False)
                if recorte:
                    s = V.recortar(d, s)
                if not s.n_points:
                    continue
                col = COLORES_BLOQUE[n % 7]
                if modo.startswith("Quimera") and "tipo" in s.cell_data:
                    tp = np.asarray(s.cell_data["tipo"])
                    for k, color, op in ((0, col, 0.55), (1, COLOR_FRANJA, 0.9), (2, COLOR_AGUJERO, 0.35)):
                        sub = s.extract_cells(np.flatnonzero(tp == k))
                        if sub.n_cells:
                            pl.add_mesh(con_espejo(sub, esp_c), color=color, opacity=op, show_edges=True,
                                        edge_color=col if k else "#0d0f12", line_width=0.4)
                elif modo == "Tamaño de celda":
                    s.cell_data["h_corte"] = np.sqrt(np.abs(s.compute_cell_sizes(length=False, volume=False)
                                                            .cell_data["Area"]))
                    hs.append((n, s))
                else:
                    pl.add_mesh(con_espejo(s, esp_c), style="wireframe", color=col, line_width=0.6)
            if hs:
                todo = np.concatenate([s.cell_data["h_corte"] for _, s in hs])
                clim = (float(np.percentile(todo, 1)), float(np.percentile(todo, 99)))
                for n, s in hs:        # el más fino encima: ordena por h medio descendente
                    pl.add_mesh(con_espejo(s, esp_c), scalars="h_corte", cmap="turbo", clim=clim, log_scale=True,
                                show_edges=mm.isChecked(), edge_color=COLORES_BLOQUE[n % 7], line_width=0.4,
                                scalar_bar_args=self._barra_args("h (corte)"), show_scalar_bar=True)

        if not malla:
            b = self._caja()
            if self.c_iso.isChecked():
                ic = self.iso_campo.currentText()
                if ic in nombres_fluido:
                    s = V.iso(d, ic, self.iso_valor.value(), recorte)
                    cc = self.iso_color.currentText()
                    if s.n_points:
                        pl.add_mesh(con_espejo(s), scalars=cc if cc in s.array_names else None,
                                    cmap=V.MAPAS.get(cc, "coolwarm"), clim=self._clim(s, cc), smooth_shading=True,
                                    opacity=self.iso_opac.value() / 1000,
                                    scalar_bar_args=self._barra_args(f"{V.NOMBRES.get(cc, cc)} (iso {ic})"),
                                    show_scalar_bar=True)
            if self.c_lineas.isChecked():
                a, bb = [tuple(s.value() for s in w) for w in (self.l_a, self.l_b)]
                pl.add_mesh(con_espejo(pv.Line(a, bb, resolution=max(self.l_n.value() - 1, 1))), color="white",
                            line_width=2, point_size=6, render_points_as_spheres=True, show_vertices=True)
                direccion = {"Aguas abajo": "forward", "Aguas arriba": "backward"}.get(self.l_dir.currentText(),
                                                                                     "both")
                s = V.corrientes(d, a, bb, n=self.l_n.value(), direccion=direccion)
                if s.n_points:
                    if self.l_tubos.isChecked():
                        s = s.tube(radius=0.004 * max(b[1] - b[0], 1.0))
                    pl.add_mesh(con_espejo(s), scalars="U", cmap="coolwarm", clim=self._clim(s, "U"),
                                scalar_bar_args=self._barra_args(V.NOMBRES["U"]), show_scalar_bar=True)
        self._rotulo()
        pl.render()

    def _rotulo(self):
        d = self.datos
        if d.get("malla"):
            txt = f"malla · {sum(g.n_cells for _, g, _ in d['bloques']):,} celdas"
        else:
            txt = (f"t* = {d['t']:.2f} · " if d.get("t") is not None else "") + \
                  f"{d['fluido'].n_cells:,} celdas activas"
        self.rotulo.setText(txt + (f"   |   {self._sonda_txt}" if self._sonda_txt else ""))

    # ------------------------------------------------------------------ cámara y herramientas
    def vista(self, cual):
        from curvo3d import vista as V
        if self.datos is None:
            return
        b = self._caja()
        c = 0.5 * (b[0::2] + b[1::2])
        c[2] = 0.0
        d = np.asarray(V.DIRECCIONES[cual], float)
        d /= np.linalg.norm(d)
        self.pl.camera_position = [tuple(c + 10.0 * d), tuple(c), (1, 0, 0) if cual == "planta" else (0, 1, 0)]
        self.encuadrar(False)

    def encuadrar(self, dominio):
        if self.datos is None:
            return
        b = self._dominio() if dominio else self._caja()
        if self.c_espejo.isChecked():
            b[4] = -b[5]
        self.pl.reset_camera(bounds=tuple(b))
        self.pl.render()

    def _paralela(self, si):
        (self.pl.enable_parallel_projection if si else self.pl.disable_parallel_projection)()
        self.pl.render()

    def _ejes(self, si):
        (self.pl.show_axes if si else self.pl.hide_axes)()
        self.pl.render()

    def _sonda_on(self, si):
        if si:
            self.pl.enable_point_picking(callback=self._sonda, show_message=False, left_clicking=False,
                                         show_point=True, color=tema.color("texto"), point_size=12)
        else:
            self.pl.disable_picking()
            self._sonda_txt = ""
            if self.datos is not None:
                self._rotulo()

    def _sonda(self, p):
        """Bloque y celda que contienen el punto (el primero que lo tenga dentro, en orden de bloques)."""
        if self.datos is None or p is None:
            return
        p = np.asarray(p, float)
        p[2] = abs(p[2])                 # el espejo: z < 0 es la imagen de z > 0
        lineas = []
        for nombre, g, _ in self.datos["bloques"]:
            b = g.bounds
            if not all(b[2 * a] <= p[a] <= b[2 * a + 1] for a in range(3)):
                continue
            c = int(g.find_containing_cell(p))
            if c < 0:
                continue
            ni, nj = g.dimensions[0] - 1, g.dimensions[1] - 1
            i, j, k = c % ni, (c // ni) % nj, c // (ni * nj)
            partes = [f"{nombre} ({i},{j},{k})"]
            for clave, et in (("tipo", ""), ("h", "h"), ("U", "|U|"), ("Cp", "Cp"), ("nu_t_nu", "νt/ν"),
                              ("gamma", "γ")):
                if clave in g.cell_data:
                    x = float(g.cell_data[clave][c])
                    partes.append(("activa", "franja", "agujero")[int(x)] if clave == "tipo" else f"{et} {x:.4g}")
            if "h" not in g.cell_data:
                partes.append(f"h {float(g.extract_cells([c]).compute_cell_sizes().cell_data['Volume'][0]) ** (1 / 3):.4g}")
            lineas.append(" · ".join(partes))
        self._sonda_txt = f"({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f})  " + ("  ||  ".join(lineas) or "fuera de la malla")
        self._rotulo()

    def _captura(self):
        ruta, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Captura", "vista3d.png", "PNG (*.png)")
        if ruta:
            self.pl.screenshot(ruta)
