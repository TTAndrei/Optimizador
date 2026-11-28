"""Vista de malla y campos con pyqtgraph (mucho mas rapido que matplotlib en vivo), graficas de
historia y el seguidor que lee la carpeta de un run (estado.json, eventos.jsonl, vivo.npz)."""
import json
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PyQt6 import QtCore, QtWidgets

from estudio.gui import tema

NOMBRES = {"vel": "|U| / U∞", "p": "p", "cp": "Cp", "nu_t": "νt / ν", "gamma": "γ", "mach": "Mach",
           "rho": "ρ", "vort": "ω", "malla": "Malla"}
DIVERGENTES = {"p", "cp", "vort"}
EJES = {"t": "t*", "mov": "α / δ [°]", "mach": "Mach"}
FUERZAS = (("t", "Cl"), ("t", "Cd"), ("t", "L/D"), ("t", "div_max"))
ETIQUETAS = {"div_max": "div máx (rel.)", "div_rms": "div rms [U/c]"}


def _valor(h, y):
    """Columna `y` de una fila de historia; L/D se deriva de Cl/Cd (o CL/CD en 3D)."""
    if y == "L/D":
        cl, cd = h.get("Cl", h.get("CL")), h.get("Cd", h.get("CD"))
        return cl / cd if cl is not None and cd else np.nan
    return h.get(y, np.nan)


def _lineas(X, Y, max_i=140, max_j=70):
    """Lineas de malla decimadas en un solo trazo (NaN separa)."""
    ny, nx = X.shape
    si, sj = max(1, nx // max_i), max(1, ny // max_j)
    xs, ys = [], []
    for j in list(range(0, ny, sj)) + [ny - 1]:
        xs += [X[j], [np.nan]]
        ys += [Y[j], [np.nan]]
    for i in list(range(0, nx, si)) + [nx - 1]:
        xs += [X[:, i], [np.nan]]
        ys += [Y[:, i], [np.nan]]
    return np.concatenate(xs), np.concatenate(ys)



class _EjeCoef(pg.AxisItem):
    """Coeficientes tal cual con 4 decimales, sin el factor de escala (x0.001) de pyqtgraph."""

    def __init__(self, **k):
        super().__init__(**k)
        self.enableAutoSIPrefix(False)
        self.setWidth(72)

    def tickStrings(self, valores, escala, paso):
        # 4 decimales; mas solo si el paso de las marcas es mas fino (si no, se repiten)
        d = max(4, int(np.ceil(-np.log10(paso))) if paso > 0 else 4)
        return [f"{v:.{d}f}" if abs(v) < 1e3 else f"{v:.4g}" for v in valores]

class _EjeLog(pg.AxisItem):
    """Eje log: solo las potencias de 10 llevan etiqueta (1e-4), sin prefijo SI."""

    def __init__(self, **k):
        super().__init__(**k)
        self.enableAutoSIPrefix(False)
        self.setWidth(72)

    def logTickStrings(self, valores, escala, paso):
        return [f"1e{round(v)}" if abs(v - round(v)) < 1e-6 else "" for v in valores]


class Visor(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        barra = QtWidgets.QHBoxLayout()
        self.grupo = QtWidgets.QButtonGroup(self)
        self.grupo.setExclusive(True)
        self.botones = QtWidgets.QHBoxLayout()
        barra.addLayout(self.botones)
        barra.addStretch()
        self.info = tema.etiqueta("", "mono")
        barra.addWidget(self.info)
        for texto, f in (("Cuerpo", self.ver_cuerpo), ("Todo", self.ver_todo)):
            b = QtWidgets.QPushButton(texto)
            b.setObjectName("plano")
            b.clicked.connect(f)
            barra.addWidget(b)
        lay.addLayout(barra)
        self.plot = pg.PlotWidget()
        self.plot.setAspectLocked(True)
        self.plot.showGrid(x=False, y=False)
        self.plot.getPlotItem().hideButtons()
        lay.addWidget(self.plot, 1)
        self.lineas = pg.PlotDataItem(pen=pg.mkPen(tema.color("texto_2") + "80", width=0.6), connect="finite")
        self.contorno = pg.PlotDataItem(pen=pg.mkPen(tema.color("texto"), width=1.6))
        self.lineas2 = pg.PlotDataItem(pen=pg.mkPen(tema.color("acento") + "90", width=0.6), connect="finite")
        self.fantasma = pg.PlotDataItem(pen=pg.mkPen(tema.color("aviso"), width=1.0,
                                                     style=QtCore.Qt.PenStyle.DashLine), connect="finite")
        self.malla_item = None
        self.barra_color = None
        # relleno de los cuerpos: tapa celdas de otra malla que caen dentro (quimera)
        self.imagen = pg.ImageItem()            # detalle a resolucion completa (mallas grandes)
        self.imagen.setZValue(-50)
        self.imagen.setVisible(False)
        self.plot.addItem(self.imagen)
        self.relleno = QtWidgets.QGraphicsPathItem()
        self.relleno.setBrush(pg.mkBrush(tema.color("sup")))
        self.relleno.setPen(pg.mkPen(None))
        self.relleno.setZValue(-1)
        self.plot.addItem(self.relleno)
        for it in (self.lineas, self.lineas2, self.fantasma, self.contorno):
            self.plot.addItem(it)
        self.campos, self.actual = {}, "malla"
        self.X = self.Y = None
        self.imgs, self.ventana = {}, None
        self.piezas, self.items_piezas = [], []     # quimera: (X, Y, campos) de cada elemento, encima del fondo
        self._cuerpo = (np.array([]), np.array([]))
        self._centro = (0.5, 0.0, 1.0)
        self._poner_botones(["malla"])

    # --------------------------------------------------------------- botones
    def _poner_botones(self, nombres):
        if [b.property("clave") for b in self.grupo.buttons()] == nombres:
            return
        for b in self.grupo.buttons():
            self.grupo.removeButton(b)
            b.deleteLater()
        for n in nombres:
            b = QtWidgets.QPushButton(NOMBRES.get(n, n))
            b.setObjectName("segmento")
            b.setCheckable(True)
            b.setProperty("clave", n)
            b.setChecked(n == self.actual)
            b.clicked.connect(lambda _=False, n=n: self.elegir(n))
            self.grupo.addButton(b)
            self.botones.addWidget(b)

    def elegir(self, nombre):
        self.actual = nombre
        for b in self.grupo.buttons():
            b.setChecked(b.property("clave") == nombre)
        self._pintar()

    # --------------------------------------------------------------- datos
    def mostrar_malla(self, X, Y, info=None, texto=""):
        # re-mallar con la vista puesta: el encuadre se queda (para ver cambios pequeños cerca del cuerpo)
        previo = self.plot.viewRange() if getattr(self, "_hay_malla", False) else None
        self._hay_malla = True
        self.X, self.Y = np.asarray(X), np.asarray(Y)
        self.campos, self.piezas, self.imgs = {}, [], {}
        self.actual = "malla"
        self._poner_botones(["malla"])
        self._contorno(self.X, self.Y, info)
        self.info.setText(texto or f"{X.shape[0]}×{X.shape[1]} vértices")
        self._pintar()
        if previo is None:
            self.ver_cuerpo()
        else:
            self.plot.setRange(xRange=previo[0], yRange=previo[1], padding=0)

    def poner_contorno(self, X, Y, info):
        self._contorno(np.asarray(X), np.asarray(Y), info)

    def _contorno(self, X, Y, info):
        i0, i1 = (info or {}).get("perfil", (0, X.shape[1]))
        cx, cy = X[0, int(i0):int(i1)], Y[0, int(i0):int(i1)]
        self._cuerpo = (cx, cy)
        for ex, ey in (info or {}).get("extra", ()):      # otros cuerpos (p. ej. el flap de la quimera)
            cx, cy = np.r_[cx, np.nan, ex], np.r_[cy, np.nan, ey]
        self._dibujar_contorno(cx, cy)
        # quimera: mallas de los elementos encima y su contorno en los giros extremos
        xs, ys = [np.array([])], [np.array([])]
        for X2, Y2 in (info or {}).get("mallas_extra", ()):
            a, b = _lineas(np.asarray(X2), np.asarray(Y2))
            xs += [a, [np.nan]]
            ys += [b, [np.nan]]
        self.lineas2.setData(np.concatenate(xs), np.concatenate(ys))
        fx, fy = [np.array([])], [np.array([])]
        for a, b in (info or {}).get("fantasmas", ()):
            fx += [a, [np.nan]]
            fy += [b, [np.nan]]
        self.fantasma.setData(np.concatenate(fx), np.concatenate(fy))
        x0, x1, y0, y1 = np.nanmin(cx), np.nanmax(cx), np.nanmin(cy), np.nanmax(cy)
        L = max(x1 - x0, y1 - y0, 1e-6)
        self._centro = (float(0.5 * (x0 + x1)), float(0.5 * (y0 + y1)), float(L))

    def mostrar_vivo(self, datos):
        self.X, self.Y = datos["X"], datos["Y"]
        self.campos = {k[2:]: datos[k] for k in datos if k.startswith("f_")}
        self.imgs = {k[4:]: datos[k] for k in datos if k.startswith("img_") and k != "img_ventana"}
        self.ventana = datos.get("img_ventana")
        self.piezas, paredes = [], []
        g = 1
        while f"X{g}" in datos:
            pre = f"f{g}_"
            self.piezas.append((datos[f"X{g}"], datos[f"Y{g}"],
                                {k[len(pre):]: datos[k] for k in datos if k.startswith(pre)}))
            if f"pared{g}" in datos:
                paredes.append(datos[f"pared{g}"])
            g += 1
        if paredes:     # contornos de los elementos en su posicion actual (giran)
            cx, cy = self._cuerpo
            for px, py in paredes:
                cx, cy = np.r_[cx, np.nan, px, px[:1]], np.r_[cy, np.nan, py, py[:1]]
            self._dibujar_contorno(cx, cy)
            self.fantasma.setData([], [])
        nombres = ["malla"] + list(self.campos)
        if self.actual == "malla" and self.campos:
            self.actual = "vel" if "vel" in self.campos else next(iter(self.campos))
        if self.actual not in nombres:
            self.actual = "malla"
        self._poner_botones(nombres)
        t = float(datos.get("t", np.nan))
        texto = "" if np.isnan(t) else f"t* = {t:.2f}"
        if bool(datos.get("reducida", False)):
            texto += ("   ·   " if texto else "") + "vista reducida" + (", detalle completo junto al cuerpo"
                                                                       if self.imgs else "")
        self.info.setText(texto)
        self.info.setToolTip(f"La previsualización no usa toda la resolución de la malla "
                             f"({int(datos['celdas_malla']):,} celdas): al terminar, el campo final completo "
                             f"queda en Figuras y en campo_final.npz." if bool(datos.get("reducida", False)) else "")
        self._pintar()

    def _dibujar_contorno(self, cx, cy):
        self.contorno.setData(cx, cy, connect="finite")
        self.relleno.setPath(pg.arrayToQPath(np.nan_to_num(cx), np.nan_to_num(cy), connect=np.isfinite(cx)))

    def _pintar(self):
        if self.X is None:
            return
        if self.actual == "malla" or self.actual not in self.campos:
            x, y = _lineas(self.X, self.Y)
            self.lineas.setData(x, y)
            self.lineas.setVisible(True)
            if self.piezas:
                xs, ys = zip(*[_lineas(X, Y) for X, Y, _ in self.piezas])
                self.lineas2.setData(np.concatenate(xs), np.concatenate(ys))
            for it in [self.malla_item, *self.items_piezas]:
                if it is not None:
                    it.setVisible(False)
            if self.barra_color is not None:
                self.barra_color.setVisible(False)
            self.imagen.setVisible(False)
            return
        self.lineas.setVisible(False)
        if self.piezas:
            self.lineas2.setData([], [])
        capas = [(self.X, self.Y, self.campos[self.actual])]
        capas += [(X, Y, c[self.actual]) for X, Y, c in self.piezas if self.actual in c]
        fin = np.concatenate([Z[np.isfinite(Z)] for _, _, Z in capas])
        lo, hi = (np.percentile(fin, [1, 99]) if fin.size else (0.0, 1.0))
        if self.actual in DIVERGENTES:
            m = max(abs(lo), abs(hi))
            lo, hi = -m, m
        mapa = pg.colormap.get("CET-D1" if self.actual in DIVERGENTES else "viridis")
        if len(self.items_piezas) != len(capas) - 1:
            for it in self.items_piezas:
                self.plot.removeItem(it)
            self.items_piezas = []
        for n, (X, Y, Z) in enumerate(capas):
            ny, nx = X.shape
            Z = Z[:ny - 1, :nx - 1]
            X, Y = X[:Z.shape[0] + 1, :Z.shape[1] + 1], Y[:Z.shape[0] + 1, :Z.shape[1] + 1]
            it = self.malla_item if n == 0 else (self.items_piezas[n - 1] if n <= len(self.items_piezas) else None)
            if it is None:
                it = pg.PColorMeshItem(X, Y, Z, colorMap=mapa, levels=(lo, hi), enableAutoLevels=False)
                it.setZValue(-100 + n)       # capas en orden: la ultima, encima
                self.plot.addItem(it)
                if n == 0:
                    self.malla_item = it
                    self.barra_color = pg.ColorBarItem(values=(lo, hi), colorMap=mapa, interactive=False, width=14)
                    self.barra_color.setImageItem(it, insert_in=self.plot.getPlotItem())
                else:
                    self.items_piezas.append(it)
            else:
                it.setData(X, Y, Z)
                it.setColorMap(mapa)
                it.setLevels((lo, hi))
            it.setVisible(True)
        self.barra_color.setColorMap(mapa)
        self.barra_color.setLevels((lo, hi))
        self.barra_color.setVisible(True)
        img = self.imgs.get(self.actual)
        if img is not None:
            x0, x1, y0, y1 = self.ventana
            # ImageItem: primer indice = x; NaN (cuerpo) transparente
            self.imagen.setImage(img.astype(np.float32).T, levels=(lo, hi), lut=mapa.getLookupTable(nPts=256))
            self.imagen.setRect(QtCore.QRectF(x0, y0, x1 - x0, y1 - y0))
        self.imagen.setVisible(img is not None)

    def ver_cuerpo(self):
        cx, cy, L = self._centro
        self.plot.setRange(xRange=(cx - 1.1 * L, cx + 1.4 * L), yRange=(cy - 0.8 * L, cy + 0.8 * L), padding=0)

    def ver_todo(self):
        if self.X is not None:
            self.plot.setRange(xRange=(np.nanmin(self.X), np.nanmax(self.X)),
                               yRange=(np.nanmin(self.Y), np.nanmax(self.Y)))


class Grafica(QtWidgets.QWidget):
    """Series de la historia: pares (x, y) por panel, p. ej. [('t','Cl'), ('t','Cd')] o [('alfa','Cl')]."""

    def __init__(self, pares=FUERZAS):
        super().__init__()
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.w = pg.GraphicsLayoutWidget()
        lay.addWidget(self.w)
        self.pares = list(pares)
        self.curvas, self.plots = [], []
        colores = [tema.color("acento"), tema.color("secundario"), tema.color("aviso"), tema.color("error")]
        for k, (x, y) in enumerate(self.pares):
            log = y.startswith("div")           # residuos: escala log
            p = self.w.addPlot(row=k, col=0, axisItems={"left": (_EjeLog if log else _EjeCoef)(orientation="left")})
            p.setLogMode(y=log)
            p.showGrid(x=True, y=True, alpha=0.15)
            p.setLabel("left", ETIQUETAS.get(y, y))
            p.setLabel("bottom", EJES.get(x, x))
            p.hideButtons()
            if k and self.pares[0][0] == x:
                p.setXLink(self.plots[0])
            self.plots.append(p)
            self.curvas.append(p.plot(pen=pg.mkPen(colores[k % 4], width=1.8)))
        self.extra = []

    def poner(self, historia):
        for (x, y), c, p in zip(self.pares, self.curvas, self.plots):
            xs = np.array([h.get(x, np.nan) for h in historia], float)
            ys = np.array([_valor(h, y) for h in historia], float)
            c.setData(xs, ys, connect="finite")
            p.setVisible(not historia or bool(np.isfinite(ys).any()))   # p. ej. sin divergencia en compresible

    def comparar(self, series):
        """series: [(etiqueta, historia)] superpuestas (comparacion de runs)."""
        for c in self.extra:
            c.scene() and c.getViewBox().removeItem(c)
        self.extra = []
        colores = ["#7FE3B5", "#A9B4FF", "#FFC56B", "#FF7A7A", "#6FD6D9", "#D1A3FF", "#FF9CCB", "#B3BAC4"]
        for p in self.plots:
            p.addLegend(offset=(-10, 10)) if p.legend is None else p.legend.clear()
        for k, (et, hist) in enumerate(series):
            for (x, y), p in zip(self.pares, self.plots):
                xs = np.array([h.get(x, np.nan) for h in hist], float)
                ys = np.array([_valor(h, y) for h in hist], float)
                self.extra.append(p.plot(xs, ys, pen=pg.mkPen(colores[k % 8], width=1.5), name=et))
        for c in self.curvas:
            c.setData([], [])


class CpPared(QtWidgets.QWidget):
    """Cp(x/c) de intrados y extrados (pared.npz), con Cp negativo arriba como es costumbre."""

    def __init__(self):
        super().__init__()
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.w = pg.PlotWidget()
        lay.addWidget(self.w)
        p = self.w.getPlotItem()
        p.invertY(True)
        p.showGrid(x=True, y=True, alpha=0.15)
        p.setLabel("left", "Cp")
        p.setLabel("bottom", "x / c")
        p.addLegend(offset=(-10, 10))
        self.extr = p.plot(pen=pg.mkPen(tema.color("acento"), width=1.8), name="extradós")
        self.intr = p.plot(pen=pg.mkPen(tema.color("secundario"), width=1.8), name="intradós")
        self.aviso = pg.TextItem("sin Cp (solo mallas C con perfil)", color=tema.color("aviso"))
        p.addItem(self.aviso)

    def poner(self, d):
        if "cp_extr" not in d and "cp" in d:    # compresible: toda la pared en orden, se parte en el BA
            x, y, cp = (np.asarray(d[k], float) for k in ("x", "y", "cp"))
            le = int(np.argmin(x))
            a, b = slice(None, le + 1), slice(le, None)
            if np.mean(y[a]) > 0:
                a, b = b, a
            xc = (x - x.min()) / max(np.ptp(x), 1e-30)
            d = {"x_intr": xc[a], "cp_intr": cp[a], "x_extr": xc[b], "cp_extr": cp[b]}
        hay = "cp_extr" in d
        self.aviso.setVisible(not hay)
        self.extr.setData(d.get("x_extr", []), d.get("cp_extr", []))
        self.intr.setData(d.get("x_intr", []), d.get("cp_intr", []))

    def cargar(self, carpeta):
        try:
            with np.load(Path(carpeta) / "pared.npz") as d:
                self.poner({k: d[k] for k in d.files})
        except (OSError, ValueError, EOFError):
            self.poner({})


class Seguidor(QtCore.QObject):
    """Sigue la carpeta de un run sin bloquear: lee solo lo nuevo de eventos.jsonl."""
    estado = QtCore.pyqtSignal(dict)
    metricas = QtCore.pyqtSignal(list)
    vivo = QtCore.pyqtSignal(dict)
    pared = QtCore.pyqtSignal(dict)

    def __init__(self, parent=None, ms=700):
        super().__init__(parent)
        self.carpeta = None
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._leer)
        self.timer.setInterval(ms)

    def seguir(self, carpeta):
        self.carpeta = Path(carpeta)
        self._off, self._mtime, self._mtime_pared, self.historia = 0, 0.0, 0.0, []
        self._leer()
        self.timer.start()

    def dejar(self):
        self.timer.stop()
        self.carpeta = None

    def _leer(self):
        c = self.carpeta
        if c is None:
            return
        from estudio.nucleo import runs
        est = runs.estado(c)
        ev = c / "eventos.jsonl"
        if ev.exists():
            if ev.stat().st_size < self._off:       # reanudado: el trabajador recorto lo no guardado
                self._off, self.historia = 0, []
            with open(ev, encoding="utf-8") as f:
                f.seek(self._off)
                nuevas = [json.loads(l) for l in f.read().splitlines() if l.strip().startswith("{")]
                self._off = f.tell()
            ms = [n for n in nuevas if n.get("tipo") == "metricas"]
            if ms:
                self.historia += ms
                self.metricas.emit(self.historia)
        # 3D (curvo3d): volcado submuestreado en vivo/ y completo en campos/ al acabar; el mas nuevo
        nuevos = [(i.stat().st_mtime, d) for d in ("campos", "vivo") if (i := c / d / "indice.json").exists()]
        if nuevos:
            m, d = max(nuevos)
            if m != self._mtime:
                self._mtime = m
                self.vivo.emit({"carpeta3d": str(c), "dir": d})
        vivo = c / "vivo.npz"
        try:
            m = vivo.stat().st_mtime
            if m != self._mtime:
                self._mtime = m
                with np.load(vivo) as d:
                    self.vivo.emit({k: d[k] for k in d.files})
        except (OSError, ValueError, EOFError):
            pass
        try:
            m = (c / "pared.npz").stat().st_mtime
            if m != self._mtime_pared:
                self._mtime_pared = m
                with np.load(c / "pared.npz") as d:
                    self.pared.emit({k: d[k] for k in d.files})
        except (OSError, ValueError, EOFError):
            pass
        self.estado.emit(est)
        if est.get("estado") not in ("corriendo", "en_cola", "preparado") and not est.get("lote"):
            self.timer.stop()
