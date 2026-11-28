"""Pagina generica de un analisis, construida entera desde el modulo (esquema, presets, vistas).

    [ formulario por tarjetas ] [ pestañas: Malla | run 1 | run 2 ... ] [ ayuda + avisos ]
    [ barra: nombre · GPU · guardar · copiar orden CLI · previsualizar · lanzar ]

Cada lanzamiento abre su pestaña (`PanelRun`: Vista / Fuerzas / Cp, cifras y sus botones), como un
navegador: se pueden tener varias simulaciones a la vez. Cerrar la pestaña deja de seguirla; el run
sigue en segundo plano.
"""
import json
import shlex
import time
import zipfile
from pathlib import Path

from PyQt6 import QtCore, QtGui, QtWidgets

from estudio import cli
from estudio.comun import CLAVES_MALLA
from estudio.gui import guia, tema
from estudio.gui.formulario import Formulario, formatear
from estudio.gui.visor import FUERZAS, CpPared, Grafica, Seguidor, Visor
from estudio.nucleo import esquema, runs



class _Malla(QtCore.QThread):
    lista = QtCore.pyqtSignal(int, object)

    def __init__(self, mod, p, n):
        super().__init__()
        self.mod, self.p, self.n = mod, p, n

    def run(self):
        from estudio import comun as K
        try:
            if hasattr(self.mod, "previsualizar"):
                self.lista.emit(self.n, self.mod.previsualizar(self.p))
                return
            X, Y, info = K.generar_malla(self.p)
            self.lista.emit(self.n, (X, Y, info, K.calidad(X, Y, info)))
        except Exception as e:  # el generador avisa con ValueError; se muestra, no se cae la GUI
            self.lista.emit(self.n, e)


def _visor(mod):
    if getattr(mod, "VISOR", "2d") == "3d":
        from estudio.gui.visor3d import Visor3D
        return Visor3D()
    return Visor()


class PanelRun(QtWidgets.QWidget):
    """Un run en vivo: Vista / Fuerzas / Cp, sus cifras y Pausar / Reanudar / Parar."""
    titulo = QtCore.pyqtSignal(object, str, str)     # panel, texto de la pestaña, tooltip

    def __init__(self, mod, carpeta):
        super().__init__()
        self.carpeta = Path(carpeta)
        est = runs.estado(self.carpeta)
        self.nombre = est.get("nombre") or time.strftime("%H:%M:%S", time.localtime(est.get("creado") or time.time()))
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 6, 0, 0)
        self.tabs = QtWidgets.QTabWidget()
        self.visor = _visor(mod)
        self.tabs.addTab(self.visor, "Vista")
        self.grafica = Grafica(getattr(mod, "GRÁFICAS", FUERZAS))
        self.tabs.addTab(self.grafica, "Fuerzas")
        self.cp = CpPared()
        self.tabs.addTab(self.cp, "Cp")
        lay.addWidget(self.tabs, 1)
        fila = QtWidgets.QHBoxLayout()
        self.metricas = QtWidgets.QHBoxLayout()
        fila.addLayout(self.metricas, 1)
        self.estado_run = tema.etiqueta("", "desc")
        fila.addWidget(self.estado_run)
        self.progreso = QtWidgets.QProgressBar()
        self.progreso.setMaximumWidth(160)
        self.progreso.setRange(0, 1000)
        fila.addWidget(self.progreso)
        self.b_pausar = QtWidgets.QPushButton("Pausar")
        self.b_pausar.setToolTip("Guarda el estado y sale. Puedes apagar el PC y seguir luego con Reanudar "
                                 "(apagar sin pausar también guarda).")
        self.b_pausar.clicked.connect(self._pausar)
        self.b_reanudar = QtWidgets.QPushButton("Reanudar")
        self.b_reanudar.setObjectName("primario")
        self.b_reanudar.setToolTip("Sigue desde el último punto guardado, no desde cero.")
        self.b_reanudar.clicked.connect(self._reanudar)
        self.b_parar = QtWidgets.QPushButton("Parar")
        self.b_parar.setObjectName("peligro")
        self.b_parar.setToolTip("Termina ya y saca resultados con lo que lleve (no se puede seguir).")
        self.b_parar.clicked.connect(self._parar)
        for b in (self.b_pausar, self.b_reanudar, self.b_parar):
            b.setVisible(False)
            fila.addWidget(b)
        lay.addLayout(fila)
        self.seguidor = Seguidor(self)
        self.seguidor.estado.connect(self._estado_run)
        self.seguidor.metricas.connect(self.grafica.poner)
        self.seguidor.vivo.connect(self.visor.mostrar_vivo)
        self.seguidor.pared.connect(self.cp.poner)
        self._contorno_cargado = False
        self._cargar_contorno()
        self.seguidor.seguir(self.carpeta)

    def cerrar(self):
        self.seguidor.dejar()
        if hasattr(self.visor, "cerrar"):
            self.visor.cerrar()

    def _cargar_contorno(self):
        import numpy as np
        try:
            with np.load(self.carpeta / "malla.npz") as d:
                self.visor.poner_contorno(d["X"], d["Y"], {"perfil": tuple(d["perfil"])})
            self._contorno_cargado = True
        except (OSError, KeyError, ValueError, EOFError, zipfile.BadZipFile):   # npz a medio escribir
            pass

    def _parar(self):
        runs.parar(self.carpeta)
        self.estado_run.setText("parada pedida…")

    def _pausar(self):
        runs.pausar(self.carpeta)
        self.estado_run.setText("guardando para pausar…")

    def _reanudar(self):
        runs.reanudar(self.carpeta)
        self.estado_run.setText("reanudando…")
        self.seguidor.seguir(self.carpeta)

    def _estado_run(self, est):
        if not self._contorno_cargado:
            self._cargar_contorno()
        e = est.get("estado")
        vivo = e in ("corriendo", "en_cola")
        self.b_parar.setVisible(vivo)
        self.b_pausar.setVisible(vivo)
        self.b_reanudar.setVisible(e in runs.REANUDABLES)
        self.progreso.setVisible(vivo)
        self.progreso.setValue(int(1000 * (est.get("progreso") or 0)))
        icono = {"corriendo": "●", "terminado": "✓", "error": "✕", "parado": "■", "en_cola": "…", "pausado": "⏸",
                 "interrumpido": "⏸"}.get(e, "")
        texto = est.get("texto") or ""
        if est.get("lote"):
            hechos = sum(h["estado"] in ("terminado", "error", "parado") for h in est.get("hijos", []))
            texto = f"lote {hechos}/{len(est.get('hijos', []))}"
        self.estado_run.setText(f"{icono} {e} · {texto}"[:120])
        self.titulo.emit(self, f"{icono} {self.nombre}", f"{self.carpeta.name}\n{e} {texto}")
        self._pintar_metricas(est.get("ultimas") or est.get("resumen") or {})

    def _pintar_metricas(self, m):
        while self.metricas.count():
            w = self.metricas.takeAt(0).widget()
            if w:
                w.deleteLater()
        for k, et in (("Cl", "Cl"), ("Cd", "Cd"), ("CL", "CL"), ("CD", "CD"), ("Cm", "Cm"), ("L_D", "L/D"),
                      ("y_mas_max", "y+ max"), ("y_mas", "y+ max"), ("t", "t*"), ("iter", "iter"),
                      ("pps", "it/s")):
            if m.get(k) is None:
                continue
            w = QtWidgets.QWidget()
            l = QtWidgets.QVBoxLayout(w)
            l.setContentsMargins(6, 0, 18, 0)
            l.setSpacing(0)
            l.addWidget(tema.etiqueta(et, "cifra_etq"))
            l.addWidget(tema.etiqueta(f"{m[k]:.4g}" if isinstance(m[k], float) else str(m[k]), "cifra_peq"))
            self.metricas.addWidget(w)
        self.metricas.addStretch()


class PaginaAnalisis(QtWidgets.QWidget):
    run_lanzado = QtCore.pyqtSignal(str)

    def __init__(self, mod):
        super().__init__()
        self.mod = mod
        self._n_malla, self._hilos = 0, []
        self._pedida = False
        raiz = QtWidgets.QVBoxLayout(self)
        raiz.setContentsMargins(24, 20, 24, 0)
        raiz.setSpacing(14)

        # cabecera
        cab = QtWidgets.QHBoxLayout()
        tit = QtWidgets.QVBoxLayout()
        tit.addWidget(tema.etiqueta(mod.NOMBRE, "titulo_pagina"))
        tit.addWidget(tema.etiqueta(mod.DESCRIPCION, "subtitulo", ajustar=True))
        cab.addLayout(tit, 1)
        self.presets = QtWidgets.QComboBox()
        self.presets.addItem("Ejemplos…")
        for n in getattr(mod, "PRESETS", {}):
            self.presets.addItem(n)
        self.presets.activated.connect(self._preset)
        cab.addWidget(self.presets)
        self.seg_basico = self._segmento("Básico", True)
        self.seg_avanzado = self._segmento("Avanzado", False)
        g = QtWidgets.QButtonGroup(self)
        g.addButton(self.seg_basico)
        g.addButton(self.seg_avanzado)
        self.seg_avanzado.toggled.connect(lambda si: self.form.set_avanzado(si))
        cab.addWidget(self.seg_basico)
        cab.addWidget(self.seg_avanzado)
        for texto, f in (("Abrir…", self._abrir), ("Guardar…", self._guardar), ("Restablecer", self._restablecer)):
            b = QtWidgets.QPushButton(texto)
            b.setObjectName("plano")
            b.clicked.connect(f)
            cab.addWidget(b)
        raiz.addLayout(cab)

        # cuerpo
        div = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        self.form = Formulario(mod)
        self.form.setMinimumWidth(380)
        self.form.cambiado.connect(self._cambio)
        self.form.enfocado.connect(self._ayuda)
        div.addWidget(self.form)

        centro, cl = tema.tarjeta(margen=12)
        # pestañas tipo navegador: la 0 es la malla que se prepara; cada run lanzado abre la suya
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.setDocumentMode(True)
        self.tabs.setTabsClosable(True)
        self.tabs.setMovable(True)
        self.tabs.tabCloseRequested.connect(self._cerrar_tab)
        self.visor = _visor(mod)
        self.tabs.addTab(self.visor, "Malla")
        for lado in (QtWidgets.QTabBar.ButtonPosition.LeftSide, QtWidgets.QTabBar.ButtonPosition.RightSide):
            self.tabs.tabBar().setTabButton(0, lado, None)      # la de malla no se cierra
        cl.addWidget(self.tabs, 1)
        div.addWidget(centro)

        lado = QtWidgets.QWidget()
        ll = QtWidgets.QVBoxLayout(lado)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.setSpacing(12)
        ay, al = tema.tarjeta()
        fila = QtWidgets.QHBoxLayout()
        self.ay_titulo = tema.etiqueta("Ayuda", "titulo_tarjeta")
        fila.addWidget(self.ay_titulo, 1)
        b = QtWidgets.QPushButton("Ver guía")
        b.setObjectName("plano")
        b.setToolTip("Como se configura este estudio, que ficheros usa y que deja (docs/ESTUDIOS.md)")
        b.clicked.connect(self._guia)
        fila.addWidget(b)
        self.ay_texto = guia.lector()
        self.ay_meta = tema.etiqueta("", "mono", ajustar=True)
        al.addLayout(fila)
        al.addWidget(self.ay_texto)
        al.addWidget(self.ay_meta)
        ll.addWidget(ay, 3)
        av, avl = tema.tarjeta()
        avl.addWidget(tema.etiqueta("Comprobaciones", "titulo_tarjeta"))
        self.avisos = tema.etiqueta("", "desc", ajustar=True)
        self.avisos.setTextFormat(QtCore.Qt.TextFormat.RichText)
        avl.addWidget(self.avisos)
        self.calidad = tema.etiqueta("", "mono", ajustar=True)
        avl.addWidget(self.calidad)
        avl.addStretch()
        ll.addWidget(av, 2)
        lado.setMinimumWidth(260)
        div.addWidget(lado)
        # 3D: el visor lleva su propio panel de capas, necesita mas ancho
        div.setSizes([360, 1100, 260] if getattr(mod, "VISOR", "2d") == "3d" else [420, 760, 300])
        # plegar las columnas laterales para dar sitio a la vista
        for texto, w, i in (("◧ Parámetros", self.form, 1), ("Guía ◨", lado, -1)):
            b = QtWidgets.QPushButton(texto)
            b.setObjectName("plano")
            b.setCheckable(True)
            b.setChecked(True)
            b.setToolTip("Mostrar / ocultar la columna")
            b.toggled.connect(w.setVisible)
            cab.insertWidget(i, b)
        div.setStretchFactor(1, 1)
        raiz.addWidget(div, 1)

        # barra inferior
        barra = QtWidgets.QFrame()
        barra.setObjectName("barra")
        bl = QtWidgets.QHBoxLayout(barra)
        bl.setContentsMargins(4, 10, 4, 14)
        self.nombre = QtWidgets.QLineEdit()
        self.nombre.setPlaceholderText("nombre del caso (opcional)")
        self.nombre.setToolTip("Es el título de su pestaña: p. ej. «SA» y «Re_Gamma» para comparar dos a la vez.")
        self.nombre.setMaximumWidth(240)
        bl.addWidget(self.nombre)
        self.gpu = QtWidgets.QComboBox()
        self.gpu.addItem("GPU automática", None)
        from estudio.nucleo import cola, runs as runs_
        for g_ in cola.gpus():
            self.gpu.addItem(f"GPU {g_}", g_)
        self.gpu.setToolTip("Automática: un caso suelto va a la 3070 Ti. Un lote se reparte solo en las dos (MPS).")
        bl.addWidget(self.gpu)
        self.guardar = QtWidgets.QComboBox()
        for clave, texto in runs_.GUARDAR:
            self.guardar.addItem(texto, clave)
        self.guardar.setToolTip("Todo: campos cada N pasos + punto de reanudación.\n"
                                "Solo resultados: sin campos intermedios ni puntos periódicos (pausar sigue guardando).\n"
                                "Prueba: igual, y el run se borra al volver a abrir la app.")
        bl.addWidget(self.guardar)
        self.resumen = tema.etiqueta("", "desc")
        bl.addWidget(self.resumen)
        bl.addStretch()
        b = QtWidgets.QPushButton("Copiar orden CLI")
        b.setObjectName("plano")
        b.setToolTip("La orden equivalente, para pegarla en una terminal o pasarsela a un agente.")
        b.clicked.connect(self._copiar_cli)
        bl.addWidget(b)
        self.auto_malla = QtWidgets.QCheckBox("Malla en vivo")
        self.auto_malla.setChecked(True)
        self.auto_malla.setToolTip("Regenera la vista previa de la malla al cambiar un parámetro de malla.")
        bl.addWidget(self.auto_malla)
        self.b_malla = QtWidgets.QPushButton("Previsualizar malla")
        self.b_malla.clicked.connect(lambda: self.previsualizar(pedida=True))
        bl.addWidget(self.b_malla)
        self.auto_malla.setVisible(self._tiene_malla())
        self.b_malla.setVisible(self._tiene_malla())
        self.b_lanzar = QtWidgets.QPushButton("Lanzar")
        self.b_lanzar.setObjectName("primario")
        self.b_lanzar.clicked.connect(self._lanzar)
        bl.addWidget(self.b_lanzar)
        raiz.addWidget(barra)

        self.t_validar = QtCore.QTimer(self, singleShot=True, interval=250, timeout=self._validar)
        self.t_malla = QtCore.QTimer(self, singleShot=True, interval=700, timeout=self.previsualizar)
        self._ultima_malla = None
        self._guia()
        self._validar()
        QtCore.QTimer.singleShot(300, self.previsualizar)

    def _segmento(self, texto, marcado):
        b = QtWidgets.QPushButton(texto)
        b.setObjectName("segmento")
        b.setCheckable(True)
        b.setChecked(marcado)
        return b

    # ----------------------------------------------------------------- formulario
    def _cambio(self):
        self.t_validar.start()
        if self.auto_malla.isChecked() and self._tiene_malla():
            if self._clave_malla() != self._ultima_malla:
                self.t_malla.start()

    def _tiene_malla(self):
        return "dn_pared" in self.form.filas or hasattr(self.mod, "previsualizar")

    def _clave_malla(self):
        v = self.form.valores()
        return json.dumps({k: v.get(k) for k in self._claves_previa()}, default=str)

    def _claves_previa(self):
        return getattr(self.mod, "CLAVES_PREVIA", ["perfil", "topologia", *CLAVES_MALLA])

    def params(self):
        return self.form.valores_convertidos()

    def _validar(self):
        p, avisos = esquema.comprobar(self.mod, esquema.completar(self.mod, self.params()))
        sug = {}
        if hasattr(self.mod, "sugerir") and not any(a.nivel == "error" and a.clave in ("re", "perfil") for a in avisos):
            try:
                sug = self.mod.sugerir(p)
            except Exception:  # una sugerencia que falla no debe impedir editar
                sug = {}
        self.form.sugerir(sug)
        self.form.avisar(avisos)
        errores = [a for a in avisos if a.nivel == "error"]
        colores = {"error": tema.color("error"), "aviso": tema.color("aviso"), "info": tema.color("texto_2")}
        iconos = {"error": "✕", "aviso": "⚠", "info": "ℹ"}
        if avisos:
            self.avisos.setText("<br>".join(f"<span style='color:{colores[a.nivel]}'>{iconos[a.nivel]} {a.texto}</span>"
                                            for a in avisos))
        else:
            self.avisos.setText(f"<span style='color:{tema.color('ok')}'>✓ Todo en orden según el protocolo</span>")
        n = len(esquema.expandir(self.mod, p)) if not errores else 0
        self.resumen.setText(f"{n} casos · lote en 2 GPUs" if n > 1 else ("1 caso" if n else ""))
        self.b_lanzar.setEnabled(not errores)
        self.b_lanzar.setText(f"Lanzar lote ({n})" if n > 1 else "Lanzar")
        self.b_lanzar.setToolTip("; ".join(a.texto for a in errores) if errores else "")
        return p, avisos

    def _guia(self):
        self.ay_titulo.setText("Guía del estudio")
        self.ay_texto.setMarkdown(guia.seccion(self.mod.ID) or self.mod.DESCRIPCION)
        self.ay_meta.setText("Enfoca un parámetro para ver qué hace, su rango y el sugerido (↺).")

    def _ayuda(self, p):
        self.ay_titulo.setText(p.etiqueta)
        self.ay_texto.setPlainText(p.ayuda or "—")
        meta = [f"clave  {p.clave}", f"defecto  {formatear(p.defecto) or 'vacio'}"]
        if p.rango:
            meta.append(f"rango  [{formatear(p.rango[0]) or '-∞'}, {formatear(p.rango[1]) or '∞'}] {p.unidad}")
        if p.barrible:
            meta.append("admite lista → lote")
        fila = self.form.filas.get(p.clave)       # las columnas de una tabla no tienen fila propia
        sug = fila._sugerido if fila else None
        if sug is not None:
            meta.append(f"sugerido  {formatear(sug)}")
        self.ay_meta.setText("\n".join(meta))

    def _preset(self, i):
        if i <= 0:
            return
        nombre = self.presets.itemText(i)
        self.form.poner({**esquema.defectos(self.mod), **self.mod.PRESETS[nombre]})
        self.nombre.setText(nombre.split("·")[0].strip())
        self.presets.setCurrentIndex(0)
        self._cambio()

    def _restablecer(self):
        self.form.poner(esquema.defectos(self.mod))
        self._cambio()

    def fusionar(self, params):
        """Cambia solo estos valores y deja el resto del formulario como esta."""
        self.form.poner(params)
        self._cambio()

    def poner_params(self, params):
        self.form.poner({**esquema.defectos(self.mod), **params})
        self._cambio()

    def _abrir(self):
        ruta, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Abrir caso", str(runs.RAIZ), "Caso (*.json)")
        if ruta:
            d = json.loads(open(ruta, encoding="utf-8").read())
            self.poner_params(d.get("params", d))

    def _guardar(self):
        ruta, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Guardar caso", str(runs.RAIZ / "caso.json"), "Caso (*.json)")
        if ruta:
            with open(ruta, "w", encoding="utf-8") as f:
                json.dump({"modulo": self.mod.ID, "version": 1, "params": self.params()}, f, indent=1, ensure_ascii=False)

    def _copiar_cli(self):
        d = esquema.defectos(self.mod)
        cambios = {k: v for k, v in self.params().items() if v != d.get(k)}
        partes = ["PYTHONPATH=. .venv/bin/python -m estudio lanzar", self.mod.ID]
        partes += [f"-p {shlex.quote(k + '=' + json.dumps(v, ensure_ascii=False))}" for k, v in cambios.items()]
        if self.nombre.text().strip():
            partes.append(f"--nombre {shlex.quote(self.nombre.text().strip())}")
        QtGui.QGuiApplication.clipboard().setText(" ".join(partes))
        self.estado_run.setText("orden copiada al portapapeles")

    # ----------------------------------------------------------------- malla
    def previsualizar(self, pedida=False):
        if not self._tiene_malla():
            return
        self._pedida = pedida
        p, avisos = esquema.comprobar(self.mod, esquema.completar(self.mod, self.params()))
        claves = set(self._claves_previa())
        if any(a.nivel == "error" and a.clave in claves for a in avisos):
            return
        self._ultima_malla = self._clave_malla()
        self._n_malla += 1
        self.calidad.setText("generando malla…")
        h = _Malla(self.mod, esquema.expandir(self.mod, p)[0], self._n_malla)
        h.lista.connect(self._malla_lista)
        h.finished.connect(lambda: self._hilos.remove(h))
        self._hilos.append(h)
        h.start()

    def _malla_lista(self, n, r):
        if n != self._n_malla:
            return      # llego tarde: ya se pidio otra
        if isinstance(r, Exception):
            self.calidad.setText(f"✕ el generador no pudo: {r}")
            return
        if r is None:
            return
        X, Y, info, q = r
        texto = (f"{q['n_celdas']:,} celdas" if getattr(self.visor, "es_3d", False) else
                 f"{X.shape[0]}×{X.shape[1]} · {q['n_celdas']:,} celdas" if q.get("n_celdas") else "contorno")
        self.visor.mostrar_malla(X, Y, info, texto)
        if self._pedida:
            self.tabs.setCurrentIndex(0)
        if not q.get("n_celdas"):
            self.calidad.setText("contorno del perfil")
            return
        lineas = ["✓ malla válida" if q["valida"] else "✕ malla NO válida"]
        lineas += [f"✕ {f}" for f in q.get("fallos", [])] + [f"⚠ {f}" for f in q.get("avisos", [])]
        for k, et in (("ortogonalidad_pared_min", "ortog. pared min"), ("oblicuidad_p99", "oblicuidad p99"),
                      ("crecimiento_max", "crecimiento max"), ("aspecto_max", "aspecto max")):
            if k in q:
                lineas.append(f"{et:<17} {q[k]:.3g}")
        from estudio import comun as K
        yp = K.ymas_estimado(self.params())
        if yp is not None:
            lineas.append(f"{'y+ estimado':<17} {yp:.2f}  {'✓' if yp < 1 else '⚠ ≥ 1'}")
        self.calidad.setText("\n".join(lineas))

    # ----------------------------------------------------------------- run
    def _lanzar(self):
        if not self.b_lanzar.isEnabled():
            return
        p, avisos = self._validar()
        if any(a.nivel == "error" for a in avisos):
            return
        avisos_ = [a.texto for a in avisos if a.nivel == "aviso"]
        if avisos_ and QtWidgets.QMessageBox.question(
                self, "Lanzar con avisos", "Hay avisos:\n\n· " + "\n· ".join(avisos_) + "\n\n¿Lanzar igualmente?"
        ) != QtWidgets.QMessageBox.StandardButton.Yes:
            return
        self._bloquear_lanzar(True, "lanzando…")
        r = cli.lanzar(self.mod.ID, p, self.nombre.text().strip() or None, self.gpu.currentData(),
                       self.guardar.currentData())
        if not r.get("lanzado"):
            self._bloquear_lanzar(False)
            QtWidgets.QMessageBox.warning(self, "No se lanzo", json.dumps(r.get("errores"), ensure_ascii=False, indent=1))
            return
        self.seguir(r["carpeta"])
        self.run_lanzado.emit(r["id"])

    def seguir(self, carpeta):
        """Abre (o trae al frente) la pestaña del run."""
        carpeta = Path(carpeta)
        for k in range(1, self.tabs.count()):
            if self.tabs.widget(k).carpeta == carpeta:
                self.tabs.setCurrentIndex(k)
                return
        panel = PanelRun(self.mod, carpeta)
        panel.titulo.connect(self._titulo)
        k = self.tabs.addTab(panel, panel.nombre)
        self.tabs.setCurrentIndex(k)
        self._bloquear_lanzar(False)

    def _titulo(self, panel, texto, ayuda):
        k = self.tabs.indexOf(panel)
        if k > 0:
            self.tabs.setTabText(k, texto)
            self.tabs.setTabToolTip(k, ayuda + "\nCerrar la pestaña no para el run.")

    def _cerrar_tab(self, k):
        if k == 0:
            return
        panel = self.tabs.widget(k)
        panel.cerrar()
        self.tabs.removeTab(k)
        panel.deleteLater()

    def _bloquear_lanzar(self, si, motivo=""):
        self.b_lanzar.setEnabled(not si)
        self.b_lanzar.setToolTip(motivo if si else "")
