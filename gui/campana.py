"""Pestana de optimizacion: lanza `ga.optimizador` y lo sigue por sus ficheros.

El GA corre en su propia sesion de proceso, con la salida en `ga.log`: cerrar la
GUI no lo mata, y una campana lanzada desde la terminal se sigue igual abriendo
su carpeta. Todo lo que se pinta sale de `evaluaciones.jsonl`, `estado.json` y
`ga.log`, que son los que el GA ya escribe para reanudarse.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import sys

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PyQt6 import QtCore, QtWidgets

from ga import optimizador as O

ROOT = Path(__file__).resolve().parents[1]

# (clave de CONFIG, etiqueta, tipo, ayuda); tipo "f", "i", "fo" (float o vacio), "alfas"
CAMPOS = (
    ("Campana", (
        ("alfas", "Alfas [grados]", "alfas",
         "Fitness = L/D medio en estos angulos, separados por espacios. Cada uno es una "
         "simulacion por individuo."),
        ("poblacion", "Poblacion", "i", "Individuos por generacion."),
        ("generaciones", "Generaciones", "i", "Tope de generaciones."),
        ("paciencia", "Paciencia", "i",
         "Generaciones seguidas sin mejorar mas de 'tol. mejora' antes de parar."),
        ("tol_mejora", "Tol. mejora [L/D]", "f", "Mejora minima que reinicia la paciencia."),
        ("elites", "Elites", "i", "Mejores que pasan intactos a la siguiente generacion."),
        ("semilla", "Semilla", "i", "Semilla del generador aleatorio."),
    )),
    ("Cada simulacion", (
        ("re", "Re", "f", "Reynolds con la cuerda."),
        ("ncrit", "Ncrit", "f", "Ncrit de la transicion Re_Gamma (9 = tunel limpio)."),
        ("t_final", "t* tope", "f",
         "Tope en tiempos convectivos si Cl y Cd no convergen antes. ~48 s de GPU por t*=1."),
        ("tol_cl", "Tol. Cl", "f", "Parada por fuerzas: variacion admitida del Cl."),
        ("tol_cd", "Tol. Cd", "f", "Parada por fuerzas: variacion admitida del Cd."),
        ("max_segundos", "Tope reloj [s]", "fo",
         "Tope de reloj por simulacion. Vacio = sin tope (solo para pruebas)."),
    )),
    ("Topes del GA", (
        ("tiempo_limite_s", "Tope total [h]", "horas",
         "El GA no empieza otra generacion pasado este tiempo. Vacio = sin tope."),
    )),
)


def _vivo(pid):
    """El pid existe y es un GA (no un pid reciclado)."""
    try:
        return "ga.optimizador" in Path(f"/proc/{pid}/cmdline").read_bytes().decode(errors="ignore")
    except OSError:
        return False


class _Tail:
    """Lectura incremental de un fichero que otro proceso va alargando."""

    def __init__(self, ruta):
        self.ruta, self.pos = Path(ruta), 0

    def nuevas(self):
        try:
            with open(self.ruta, "rb") as f:
                f.seek(self.pos)
                datos = f.read()
        except OSError:
            return []
        fin = datos.rfind(b"\n") + 1            # una linea a medio escribir se lee la proxima vez
        self.pos += fin
        return datos[:fin].decode(errors="replace").splitlines()


class GraficaCampana(FigureCanvasQTAgg):
    def __init__(self):
        self.fig = Figure(figsize=(9, 3.6), tight_layout=True, facecolor="#f8fafc")
        self.ax_ld, self.ax_perfil = self.fig.subplots(1, 2, gridspec_kw=dict(width_ratios=(1, 1.5)))
        super().__init__(self.fig)
        self.limpiar()

    def limpiar(self):
        self.pintar([], None, None)

    def pintar(self, registros, base, elegido):
        ax = self.ax_ld
        ax.clear()
        ok = [(k, r) for k, r in enumerate(registros) if r.get("fitness") is not None]
        if ok:
            n = np.array([k + 1 for k, _ in ok])
            ld = np.array([r["fitness"] for _, r in ok])
            gen = np.array([r.get("gen") or 0 for _, r in ok])
            ax.scatter(n, ld, c=gen, cmap="viridis", s=18, zorder=3)
            ax.step(n, np.maximum.accumulate(ld), where="post", color="#c2410c", lw=1.4,
                    label="mejor")
            if registros[0].get("fitness") is not None:
                ax.axhline(registros[0]["fitness"], color="#64748b", ls="--", lw=0.9,
                           label="base")
            ax.legend(loc="best", fontsize=8)
        fallos = [k + 1 for k, r in enumerate(registros) if r.get("fitness") is None]
        if fallos and ok:
            ax.plot(fallos, [ax.get_ylim()[0]] * len(fallos), "x", color="#b91c1c", ms=5)
        ax.set_xlabel("evaluacion (color = generacion)")
        ax.set_ylabel("L/D")
        ax.grid(color="#d5dde7", alpha=0.7, linewidth=0.5)

        ax = self.ax_perfil
        ax.clear()
        if base is not None:
            ax.plot(*base, "k--", lw=0.8, label="base")
        mejor = max(ok, key=lambda e: e[1]["fitness"])[1] if ok else None
        if mejor is not None:
            p = np.asarray(mejor["perfil"])
            ax.plot(p[:, 0], p[:, 1], color="#c2410c", lw=1.3, label="mejor %.2f" % mejor["fitness"])
        if elegido is not None and elegido is not mejor:
            p = np.asarray(elegido["perfil"])
            f = elegido.get("fitness")
            ax.plot(p[:, 0], p[:, 1], color="#1d4ed8", lw=1.1,
                    label="elegido %s" % ("fallo" if f is None else "%.2f" % f))
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(color="#d5dde7", alpha=0.7, linewidth=0.5)
        if base is not None or mejor is not None:
            ax.legend(loc="upper center", ncol=3, fontsize=8)
        self.draw_idle()


class PanelCampana(QtWidgets.QWidget):
    simular_perfil = QtCore.pyqtSignal(str, dict)       # ruta .dat, config del GA

    COLUMNAS = ("#", "gen", "L/D", "Cl", "Cd", "t*", "parada", "s", "t/t_base", "c_max")

    def __init__(self, parent=None):
        super().__init__(parent)
        self.salida = None
        self._proceso = None
        self._registros = []
        self._estado = {}
        self._base = None
        self._t_base = None
        self._tails = {}
        self._mtime_estado = None
        self._cfg = {}
        self._auto = True
        self._crear_ui()
        self._formulario(dict(O.CONFIG))
        self._salida_auto()
        self._timer = QtCore.QTimer(self)
        self._timer.timeout.connect(self._refrescar)
        self._timer.start(2000)

    # ------------------------------------------------------------------ UI
    def _crear_ui(self):
        raiz = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        raiz.setChildrenCollapsible(False)
        fuera = QtWidgets.QHBoxLayout(self)
        fuera.setContentsMargins(0, 0, 0, 0)
        fuera.addWidget(raiz)

        izq = QtWidgets.QWidget()
        col = QtWidgets.QVBoxLayout(izq)
        col.setContentsMargins(10, 10, 8, 10)
        titulo = QtWidgets.QLabel("Campana de optimizacion")
        titulo.setStyleSheet("font-size: 18px; font-weight: 700;")
        col.addWidget(titulo)

        caja = QtWidgets.QGroupBox("Perfil base y salida")
        g = QtWidgets.QGridLayout(caja)
        self._base_combo = QtWidgets.QComboBox()
        for ruta in sorted((ROOT / "profiles").iterdir()):
            if ruta.is_file() and "cilindro" not in ruta.name:
                self._base_combo.addItem(ruta.name, "profiles/" + ruta.name)
        self._base_combo.currentIndexChanged.connect(self._salida_auto)
        self._salida_edit = QtWidgets.QLineEdit()
        self._salida_edit.setToolTip("Carpeta de la campana. Si ya tiene estado.json, se reanuda.")
        self._salida_edit.textChanged.connect(self._salida_cambiada)
        self._salida_edit.textEdited.connect(self._salida_a_mano)
        examinar = QtWidgets.QPushButton("...")
        examinar.setFixedWidth(34)
        examinar.clicked.connect(self._abrir)
        g.addWidget(QtWidgets.QLabel("Base"), 0, 0)
        g.addWidget(self._base_combo, 0, 1, 1, 2)
        g.addWidget(QtWidgets.QLabel("Salida"), 1, 0)
        g.addWidget(self._salida_edit, 1, 1)
        g.addWidget(examinar, 1, 2)
        g.setColumnStretch(1, 1)
        col.addWidget(caja)

        botones = QtWidgets.QGridLayout()
        self._b_lanzar = QtWidgets.QPushButton("Lanzar")
        self._b_lanzar.clicked.connect(self._lanzar)
        self._b_parar = QtWidgets.QPushButton("Parar tras la simulacion")
        self._b_parar.setToolTip("Centinela STOP: acaba la simulacion en curso, guarda y sale.")
        self._b_parar.clicked.connect(self._parar)
        self._b_parar_ya = QtWidgets.QPushButton("Parar ya")
        self._b_parar_ya.setToolTip("SIGINT: corta la simulacion en curso (se repite al reanudar) y guarda.")
        self._b_parar_ya.clicked.connect(self._parar_ya)
        self._b_mejor = QtWidgets.QPushButton("Simular el mejor")
        self._b_mejor.setToolTip("Lleva mejor.dat a la pestana de simulacion con la malla de alla.")
        self._b_mejor.clicked.connect(self._simular_mejor)
        botones.addWidget(self._b_lanzar, 0, 0)
        botones.addWidget(self._b_mejor, 0, 1)
        botones.addWidget(self._b_parar, 1, 0)
        botones.addWidget(self._b_parar_ya, 1, 1)
        col.addLayout(botones)

        caja = QtWidgets.QGroupBox("Estado")
        g = QtWidgets.QGridLayout(caja)
        g.setVerticalSpacing(3)
        self._labels = {}
        for k, (clave, texto) in enumerate((
                ("estado", "Proceso"), ("gen", "Generacion"), ("evals", "Evaluaciones"),
                ("mejor", "Mejor L/D"), ("base", "L/D base"), ("conv", "Convergidas"),
                ("s_sim", "s / individuo"), ("sin_mejora", "Sin mejora"),
                ("descartes", "Descartes"))):
            lab = QtWidgets.QLabel("-")
            lab.setWordWrap(True)
            lab.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
            self._labels[clave] = lab
            g.addWidget(QtWidgets.QLabel(texto), k, 0)
            g.addWidget(lab, k, 1)
        g.setColumnStretch(1, 1)
        col.addWidget(caja)
        self._editores = {}
        for nombre, entradas in CAMPOS:
            caja = QtWidgets.QGroupBox(nombre)
            form = QtWidgets.QFormLayout(caja)
            form.setSpacing(5)
            for clave, etiqueta, tipo, ayuda in entradas:
                editor = QtWidgets.QLineEdit()
                if clave == "alfas":
                    editor.textEdited.connect(self._salida_auto)
                titulo = QtWidgets.QLabel(etiqueta)
                for w in (titulo, editor):
                    w.setToolTip(ayuda)
                form.addRow(titulo, editor)
                self._editores[clave] = (editor, tipo)
            col.addWidget(caja)

        col.addStretch(1)

        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        scroll.setWidget(izq)
        raiz.addWidget(scroll)

        der = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        self.grafica = GraficaCampana()
        der.addWidget(self.grafica)
        self._tabla = QtWidgets.QTableWidget(0, len(self.COLUMNAS))
        self._tabla.setHorizontalHeaderLabels(self.COLUMNAS)
        self._tabla.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self._tabla.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self._tabla.verticalHeader().setVisible(False)
        self._tabla.horizontalHeader().setStretchLastSection(True)
        self._tabla.itemSelectionChanged.connect(self._repintar)
        self._tabla.setSortingEnabled(True)
        self._tabla.sortByColumn(0, QtCore.Qt.SortOrder.AscendingOrder)
        der.addWidget(self._tabla)
        self._log = QtWidgets.QPlainTextEdit(readOnly=True)
        self._log.setMaximumBlockCount(3000)
        der.addWidget(self._log)
        der.setSizes((420, 260, 160))
        raiz.addWidget(der)
        raiz.setSizes((400, 1080))

    def _formulario(self, cfg):
        for clave, (editor, tipo) in self._editores.items():
            v = cfg.get(clave)
            if tipo == "alfas":
                editor.setText(" ".join("%g" % a for a in v))
            elif v is None:
                editor.setText("")
            elif tipo == "horas":
                editor.setText("%g" % (v / 3600))
            else:
                editor.setText("%g" % v)
        i = self._base_combo.findData(cfg.get("base"))
        if i >= 0:
            self._base_combo.setCurrentIndex(i)

    def _leer(self):
        cfg = dict(base=self._base_combo.currentData())
        for clave, (editor, tipo) in self._editores.items():
            txt = editor.text().strip()
            if tipo == "alfas":
                cfg[clave] = [float(a) for a in txt.replace(",", " ").split()]
                if not cfg[clave]:
                    raise ValueError("hace falta al menos un alfa")
            elif tipo in ("fo", "horas"):
                cfg[clave] = None if not txt else float(txt) * (3600 if tipo == "horas" else 1)
            elif tipo == "i":
                cfg[clave] = int(txt)
            else:
                cfg[clave] = float(txt)
        if cfg["poblacion"] <= cfg["elites"]:
            raise ValueError("la poblacion tiene que ser mayor que los elites")
        cfg["salida"] = str(Path(self._salida_edit.text().strip()).resolve())
        return cfg

    def _salida_a_mano(self, *_):
        self._auto = False

    def _salida_auto(self, *_):
        """Carpeta por defecto del GA, mientras no se elija o abra otra."""
        if not self._auto:
            return
        nombre = Path(self._base_combo.currentData() or "base").name.replace(".dat", "")
        alfas = self._editores["alfas"][0].text().split()
        self._salida_edit.setText(str(ROOT / "runs" / ("ga_%s_a%s" % (nombre, "_".join(alfas)))))

    def _salida_cambiada(self, texto):
        ruta = Path(texto).resolve()
        if ruta == self.salida:
            return
        self._seguir(ruta)
        # una campana existente se reanuda con su configuracion, no con la de pantalla
        for nombre in ("config.json", "estado.json"):
            try:
                datos = json.loads((ruta / nombre).read_text())
            except (OSError, ValueError):
                continue
            self._auto = False
            self._formulario(datos.get("config", datos))
            break

    # ------------------------------------------------------------- acciones
    def _abrir(self):
        ruta = QtWidgets.QFileDialog.getExistingDirectory(self, "Carpeta de la campana", str(ROOT / "runs"))
        if not ruta:
            return
        self._auto = False
        self._salida_edit.setText(str(Path(ruta).resolve()))

    def _lanzar(self):
        if self.activo():
            return
        try:
            cfg = self._leer()
        except ValueError as e:
            self._escribir("[GUI] parametro invalido: %s" % e)
            return
        salida = Path(cfg["salida"])
        salida.mkdir(parents=True, exist_ok=True)
        (salida / "config.json").write_text(json.dumps(cfg, indent=1))
        log = open(salida / "ga.log", "a")
        # sesion propia: sobrevive a la GUI y el Ctrl+C de la terminal no le llega
        self._proceso = subprocess.Popen(
            [sys.executable, "-u", "-m", "ga.optimizador", "--config", str(salida / "config.json")],
            cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            env=dict(os.environ, PYTHONPATH=str(ROOT)))
        log.close()
        (salida / "ga.pid").write_text(str(self._proceso.pid))
        self._seguir(salida)
        self._escribir("[GUI] GA lanzado (pid %d) en %s" % (self._proceso.pid, salida))
        self._refrescar()

    def _parar(self):
        if self.activo():
            (self.salida / "STOP").touch()
            self._escribir("[GUI] STOP: se para al acabar la simulacion en curso")

    def _parar_ya(self):
        pid = self._pid()
        if pid and self.activo():
            os.kill(pid, signal.SIGINT)
            self._escribir("[GUI] SIGINT enviado")

    def _simular_mejor(self):
        if self.salida is None or not (self.salida / "mejor.dat").is_file():
            self._escribir("[GUI] esta campana aun no tiene mejor.dat")
            return
        cfg = dict(O.CONFIG, **self._cfg)
        self.simular_perfil.emit(str(self.salida / "mejor.dat"), cfg)

    # ----------------------------------------------------------- seguimiento
    def _pid(self):
        if self._proceso is not None:
            return self._proceso.pid
        try:
            return int((self.salida / "ga.pid").read_text())
        except (OSError, ValueError, TypeError):
            return None

    def activo(self):
        if self._proceso is not None:
            if self._proceso.poll() is None:
                return True
            self._escribir("[GUI] GA terminado (codigo %d)" % self._proceso.returncode)
            self._proceso = None
            return False
        pid = self._pid()
        return bool(pid) and _vivo(pid)

    def _seguir(self, salida):
        if self._proceso is not None and salida != self.salida:
            return                              # no se suelta el GA que corre desde aqui
        self.salida = salida
        self._registros, self._estado, self._mtime_estado, self._cfg = [], {}, None, {}
        self._tails = {n: _Tail(salida / n) for n in ("evaluaciones.jsonl", "ga.log")}
        self._log.clear()
        self._tabla.setRowCount(0)
        self._base = self._t_base = None
        self.grafica.limpiar()

    def _cargar_base(self, ruta):
        from curvo import malla as M
        from ga import geometria as G
        try:
            b = G.Base(*M.leer_dat(str(ROOT / ruta)))
        except (OSError, ValueError):
            return
        self._base = b.contorno(b.genes_cero())
        self._t_base = b.prop["t_max"]

    def _refrescar(self):
        if self.salida is None:
            return
        activo = self.activo()
        for linea in self._tails["ga.log"].nuevas():
            self._log.appendPlainText(linea)
        nuevos = []
        for linea in self._tails["evaluaciones.jsonl"].nuevas():
            try:
                nuevos.append(json.loads(linea))
            except ValueError:
                pass
        ruta = self.salida / "estado.json"
        mtime = ruta.stat().st_mtime if ruta.is_file() else None
        if mtime != self._mtime_estado:
            try:
                self._estado = json.loads(ruta.read_text())
                self._mtime_estado = mtime
            except (OSError, ValueError):
                pass                            # reemplazo atomico a medias: la proxima vez
        if not self._cfg:
            self._cfg = self._estado.get("config") or {}
            try:
                self._cfg = self._cfg or json.loads((self.salida / "config.json").read_text())
            except (OSError, ValueError):
                pass
        if self._base is None and self._cfg.get("base"):
            self._cargar_base(self._cfg["base"])
        if nuevos:
            n0 = len(self._registros)
            self._registros += nuevos
            self._anadir_filas(n0, nuevos)
            self._repintar()
        self._actualizar_estado(activo)

    def _anadir_filas(self, n0, nuevos):
        self._tabla.setSortingEnabled(False)
        for k, r in enumerate(nuevos, n0):
            filas = [f for f in r.get("resultados", {}).values()]
            medias = [f for f in filas if "ld" in f]
            prop = r.get("prop") or {}
            valores = [k + 1, r.get("gen", ""), r.get("fitness")]
            if medias:
                valores += [np.mean([f["cl"] for f in medias]), np.mean([f["cd"] for f in medias]),
                            max(f["t"] for f in medias),
                            next((f["parada"] for f in medias if not f["convergida"]), "convergida"),
                            sum(f["segundos"] for f in medias)]
            else:
                valores += [None, None, None, next((f.get("fallo") for f in filas), "fallo"), None]
            valores += [prop["t_max"] / self._t_base if prop.get("t_max") and self._t_base else None,
                        prop.get("c_max")]
            fila = self._tabla.rowCount()
            self._tabla.insertRow(fila)
            for c, v in enumerate(valores):
                item = QtWidgets.QTableWidgetItem()
                if isinstance(v, (int, float, np.floating)):
                    item.setData(QtCore.Qt.ItemDataRole.DisplayRole,
                                 int(v) if c < 2 else round(float(v), 5))
                else:
                    item.setText("-" if v is None else str(v))
                if c == 0:
                    item.setData(QtCore.Qt.ItemDataRole.UserRole, k)
                self._tabla.setItem(fila, c, item)
        self._tabla.setSortingEnabled(True)

    def _repintar(self):
        elegido = None
        filas = self._tabla.selectionModel().selectedRows()
        if filas:
            k = self._tabla.item(filas[0].row(), 0).data(QtCore.Qt.ItemDataRole.UserRole)
            elegido = self._registros[k]
        self.grafica.pintar(self._registros, self._base, elegido)

    def _actualizar_estado(self, activo):
        L = self._labels
        e, regs = self._estado, self._registros
        cfg = self._cfg
        parado = (self.salida / "STOP").is_file()
        L["estado"].setText(("corriendo" + (" (STOP pedido)" if parado else "")) if activo else
                            ("parado, se puede reanudar" if e and e.get("gen", 0) < cfg.get("generaciones", 0)
                             and not self._estancado() else "terminado" if e else "sin lanzar"))
        self._b_lanzar.setEnabled(not activo)
        self._b_lanzar.setText("Reanudar" if e else "Lanzar")
        self._b_parar.setEnabled(activo)
        self._b_parar_ya.setEnabled(activo)
        self._b_mejor.setEnabled((self.salida / "mejor.dat").is_file())
        L["gen"].setText("%s / %s" % (e.get("gen", 0) + (1 if activo else 0), cfg.get("generaciones", "-"))
                         if e or activo else "-")
        ok = [r for r in regs if r.get("fitness") is not None]
        L["evals"].setText("%d (%d fallos)" % (len(regs), len(regs) - len(ok)))
        L["mejor"].setText("%.3f" % max(r["fitness"] for r in ok) if ok else "-")
        L["base"].setText("%.3f" % regs[0]["fitness"] if regs and regs[0].get("fitness") is not None else "-")
        filas = [f for r in regs for f in r.get("resultados", {}).values() if "ld" in f]
        L["conv"].setText("%d / %d" % (sum(f["convergida"] for f in filas), len(filas)) if filas else "-")
        s = [sum(f.get("segundos", 0) for f in r.get("resultados", {}).values()) for r in ok]
        L["s_sim"].setText("%.0f (mediana)" % np.median(s) if s else "-")
        L["sin_mejora"].setText("%s / %s" % (e.get("sin_mejora", "-"), cfg.get("paciencia", "-")) if e else "-")
        hist = e.get("historial") or []
        L["descartes"].setText(", ".join("%s %d" % kv for kv in hist[-1]["descartes"].items())
                               if hist and hist[-1].get("descartes") else "-")

    def _estancado(self):
        e = self._estado
        return e.get("sin_mejora", 0) >= (e.get("config") or {}).get("paciencia", 1 << 30)

    def _escribir(self, texto):
        self._log.appendPlainText(texto)

    def al_cerrar(self):
        """El GA sigue corriendo: se avisa de donde retomarlo."""
        if self.activo():
            return "La campana sigue corriendo en segundo plano (%s). Abre su carpeta para seguirla." % self.salida
        return None
