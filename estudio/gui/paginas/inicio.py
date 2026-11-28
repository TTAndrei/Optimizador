"""Inicio: lo que esta corriendo, el estado de las GPUs, los ultimos resultados y accesos rapidos."""
import subprocess
import time

from PyQt6 import QtCore, QtWidgets

from estudio.gui import tema
from estudio.nucleo import registro, runs

ICONOS_ESTADO = {"corriendo": ("● corriendo", "ok"), "en_cola": ("… en cola", ""), "terminado": ("✓ terminado", "ok"),
                 "error": ("✕ error", "error"), "parado": ("■ parado", "aviso"), "preparado": ("preparado", ""),
                 "pausado": ("⏸ pausado", "aviso"), "interrumpido": ("⏸ interrumpido", "aviso")}


class _GPUs(QtCore.QThread):
    lista = QtCore.pyqtSignal(list)

    def run(self):
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
                                  "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
            self.lista.emit([[x.strip() for x in l.split(",")] for l in out.strip().splitlines()])
        except (OSError, subprocess.TimeoutExpired):
            self.lista.emit([])


def cifra(valor, etiqueta, grande=True):
    w = QtWidgets.QWidget()
    l = QtWidgets.QVBoxLayout(w)
    l.setContentsMargins(0, 0, 0, 0)
    l.setSpacing(2)
    l.addWidget(tema.etiqueta(etiqueta, "cifra_etq"))
    v = tema.etiqueta(valor, "cifra" if grande else "cifra_peq")
    l.addWidget(v)
    return w, v


class PaginaInicio(QtWidgets.QScrollArea):
    abrir_modulo = QtCore.pyqtSignal(str)
    abrir_run = QtCore.pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.setWidgetResizable(True)
        self.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        cont = QtWidgets.QWidget()
        cont.setObjectName("raiz")
        self.lay = QtWidgets.QVBoxLayout(cont)
        self.lay.setContentsMargins(32, 28, 32, 28)
        self.lay.setSpacing(18)
        hora = time.localtime().tm_hour
        saludo = "Buenos días" if 6 <= hora < 14 else ("Buenas tardes" if hora < 21 else "Buenas noches")
        self.lay.addWidget(tema.etiqueta(saludo, "titulo_pagina"))
        self.lay.addWidget(tema.etiqueta("Simulador curvo · mallado, incompresible y compresible, fijo o en movimiento",
                                         "subtitulo"))

        # tarjeta hero: actividad
        hero, hl = tema.tarjeta("tarjeta_acento", margen=24)
        fila = QtWidgets.QHBoxLayout()
        w, self.n_activos = cifra("0", "Simulaciones en marcha")
        fila.addWidget(w)
        fila.addSpacing(40)
        w, self.n_hoy = cifra("0", "Terminadas hoy")
        fila.addWidget(w)
        fila.addSpacing(40)
        w, self.n_error = cifra("0", "Con error (últimas 50)", grande=True)
        fila.addWidget(w)
        fila.addStretch()
        hl.addLayout(fila)
        self.activos = QtWidgets.QVBoxLayout()
        hl.addLayout(self.activos)
        self.lay.addWidget(hero)

        # GPUs + accesos
        medio = QtWidgets.QHBoxLayout()
        medio.setSpacing(18)
        gpu, self.gpu_l = tema.tarjeta()
        self.gpu_l.addWidget(tema.etiqueta("GPUs", "titulo_tarjeta"))
        self.gpu_l.addWidget(tema.etiqueta("Un lote usa las dos con MPS: 4 casos por GPU en float32, 6 en float64. "
                                           "Antes de un lote se descargan los modelos locales.", "desc", ajustar=True))
        self.gpu_filas = QtWidgets.QVBoxLayout()
        self.gpu_l.addLayout(self.gpu_filas)
        self.gpu_l.addStretch()
        medio.addWidget(gpu, 1)
        acc, al = tema.tarjeta()
        al.addWidget(tema.etiqueta("Nuevo análisis", "titulo_tarjeta"))
        rejilla = QtWidgets.QGridLayout()
        rejilla.setSpacing(10)
        for k, m in enumerate(registro.modulos().values()):
            b = QtWidgets.QPushButton(m.NOMBRE)
            b.setToolTip(m.DESCRIPCION)
            b.setMinimumHeight(44)
            b.clicked.connect(lambda _=False, i=m.ID: self.abrir_modulo.emit(i))
            rejilla.addWidget(b, k // 3, k % 3)
        al.addLayout(rejilla)
        al.addStretch()
        medio.addWidget(acc, 1)
        self.lay.addLayout(medio)

        rec, self.rec_l = tema.tarjeta()
        self.rec_l.addWidget(tema.etiqueta("Últimos resultados", "titulo_tarjeta"))
        self.recientes = QtWidgets.QVBoxLayout()
        self.recientes.setSpacing(4)
        self.rec_l.addLayout(self.recientes)
        self.lay.addWidget(rec)
        self.lay.addStretch()
        self.setWidget(cont)

        self._hilo = None
        self.t_gpu = QtCore.QTimer(self, interval=5000, timeout=self._pedir_gpus)
        self.t_gpu.start()
        self._pedir_gpus()

    def _pedir_gpus(self):
        if self._hilo is not None and self._hilo.isRunning() or not self.isVisible() and self._hilo is not None:
            return
        self._hilo = _GPUs()
        self._hilo.lista.connect(self._gpus)
        self._hilo.start()

    def _gpus(self, filas):
        _vaciar(self.gpu_filas)
        if not filas:
            self.gpu_filas.addWidget(tema.chip("nvidia-smi no responde", "aviso"))
        for idx, nombre, usada, total, util in filas:
            w = QtWidgets.QWidget()
            l = QtWidgets.QGridLayout(w)
            l.setContentsMargins(0, 6, 0, 6)
            l.addWidget(tema.etiqueta(f"GPU {idx} · {nombre.replace('NVIDIA GeForce ', '')}", "etiqueta"), 0, 0)
            l.addWidget(tema.etiqueta(f"{util} % uso · {int(usada) / 1024:.1f}/{int(total) / 1024:.1f} GB", "mono"), 0, 1,
                        QtCore.Qt.AlignmentFlag.AlignRight)
            b = QtWidgets.QProgressBar()
            b.setRange(0, int(total))
            b.setValue(int(usada))
            l.addWidget(b, 1, 0, 1, 2)
            self.gpu_filas.addWidget(w)

    def actualizar(self, lista):
        hoy = time.strftime("%Y%m%d")
        activos = [e for e in lista if e.get("estado") in ("corriendo", "en_cola")]
        self.n_activos.setText(str(len(activos)))
        self.n_hoy.setText(str(sum(e.get("estado") == "terminado" and e["id"].startswith(hoy) for e in lista)))
        self.n_error.setText(str(sum(e.get("estado") == "error" for e in lista[:50])))
        _vaciar(self.activos)
        for e in activos[:6]:
            self.activos.addWidget(self._fila_run(e, progreso=True))
        pausados = [e for e in lista if e.get("estado") in runs.REANUDABLES]
        if pausados:
            fila = QtWidgets.QHBoxLayout()
            fila.addWidget(tema.etiqueta(f"⏸ {len(pausados)} pausada(s) o cortada(s) por un apagado: siguen desde su "
                                         "último punto guardado", "desc", ajustar=True), 1)
            b = QtWidgets.QPushButton(f"Reanudar todas ({len(pausados)})")
            b.setObjectName("primario")
            b.clicked.connect(lambda _=False, ps=[e["carpeta"] for e in pausados]: [runs.reanudar(c) for c in ps])
            fila.addWidget(b)
            caja = QtWidgets.QWidget()
            caja.setLayout(fila)
            self.activos.addWidget(caja)
            for e in pausados[:6]:
                self.activos.addWidget(self._fila_run(e))
        _vaciar(self.recientes)
        hechos = [e for e in lista if e.get("estado") in ("terminado", "error", "parado")][:8]
        if not hechos:
            self.recientes.addWidget(tema.etiqueta("Aún no hay resultados. Empieza por un ejemplo en cualquier análisis.",
                                                   "desc"))
        for e in hechos:
            self.recientes.addWidget(self._fila_run(e))

    def _fila_run(self, e, progreso=False):
        w = QtWidgets.QPushButton()
        w.setObjectName("plano")
        w.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        w.clicked.connect(lambda _=False, i=e["id"]: self.abrir_run.emit(i))
        l = QtWidgets.QHBoxLayout(w)
        l.setContentsMargins(8, 6, 8, 6)
        mod = registro.modulos().get(e.get("modulo"))
        l.addWidget(tema.etiqueta(f"{mod.NOMBRE if mod else e.get('modulo')} · {e.get('nombre') or e['id'][:15]}",
                                  "etiqueta"))
        l.addStretch()
        r = e.get("resumen") or e.get("ultimas") or {}
        partes = [f"{k} {r[k]:.4g}" for k in ("Cl", "Cd", "L_D") if isinstance(r.get(k), (int, float))]
        if partes:
            l.addWidget(tema.etiqueta("   ".join(partes).replace("L_D", "L/D"), "mono"))
        yp = r.get("y_mas_max")
        if isinstance(yp, (int, float)):
            l.addWidget(tema.chip(f"y+ {yp:.2f}", "ok" if yp < 1 else "aviso"))
        if progreso:
            b = QtWidgets.QProgressBar()
            b.setRange(0, 1000)
            b.setValue(int(1000 * (e.get("progreso") or 0)))
            b.setMaximumWidth(160)
            l.addWidget(b)
        texto, tipo = ICONOS_ESTADO.get(e.get("estado"), (e.get("estado", ""), ""))
        c = tema.etiqueta(texto, f"chip_{tipo}" if tipo else "chip")
        l.addWidget(c)
        w.setMinimumHeight(40)
        return w


def _vaciar(lay):
    while lay.count():
        it = lay.takeAt(0)
        if it.widget():
            it.widget().deleteLater()
