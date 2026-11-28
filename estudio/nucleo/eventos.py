"""Lo que el trabajador cuenta mientras corre. Todo va a ficheros de la carpeta del run:

    estado.json    estado actual (lo leen GUI, CLI y MCP)
    eventos.jsonl  una linea por evento (metricas, avisos, log)
    vivo.npz       ultimo campo submuestreado para la vista en vivo (escritura atomica)

Ficheros y no memoria compartida: un run lanzado por un agente se ve en la GUI sin
que ninguno de los dos sepa del otro, y el coste (un npz de ~200 KB por segundo) no
se nota frente al paso del solver.
"""
import json
import math
import os
import time
from pathlib import Path

import numpy as np

PARAR = "PARAR"
PAUSAR = "PAUSAR"
PUNTO = "reanudar.npz"


class Pausa(Exception):
    """El bucle ha guardado su punto de reanudacion y sale (pausa pedida o SIGTERM al apagar)."""


def a_json(v):
    if isinstance(v, dict):
        return {str(k): a_json(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [a_json(x) for x in v]
    if isinstance(v, np.ndarray):
        return a_json(v.tolist())
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


def escribir_json(ruta, datos):
    tmp = Path(str(ruta) + ".tmp")
    tmp.write_text(json.dumps(a_json(datos), indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, ruta)


def leer_json(ruta, defecto=None):
    try:
        return json.loads(Path(ruta).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return defecto


def _elegir(w, n):
    """~n indices (con el primero y el ultimo): el siguiente cuando el paso relativo acumulado desde el
    ultimo elegido supera eps. `w[k]`: paso relativo entre los vertices k y k+1."""
    def con(eps):
        out, acum = [0], 0.0
        for k, x in enumerate(w, 1):
            acum += x
            if acum >= eps:
                out.append(k)
                acum = 0.0
        if out[-1] != len(w):
            out.append(len(w))
        return out
    lo, hi = 1e-9, float(np.sum(w)) + 1.0
    for _ in range(50):         # biseccion en escala log hasta n indices
        eps = math.sqrt(lo * hi)
        lo, hi = (eps, hi) if len(con(eps)) > n else (lo, eps)
    return np.array(con(hi))


def _indices(X, Y, perfil, max_celdas):
    """Filas y columnas de vertices que se quedan (toda la malla si cabe). Resolucion relativa a la
    distancia al cuerpo, la peor de cada fila/columna: fina cerca, gruesa lejos."""
    ny, nx = X.shape
    if ny * nx <= max_celdas:
        return np.arange(ny), np.arange(nx)
    i0, i1 = perfil if perfil is not None else (0, nx)
    bx, by = X[0, i0:i1], Y[0, i0:i1]
    cx, cy = 0.5 * (bx.min() + bx.max()), 0.5 * (by.min() + by.max())
    L = max(np.ptp(bx), np.ptp(by), 1e-12)
    r = np.hypot(X - cx, Y - cy) + 0.05 * L
    r = r * np.sqrt(np.maximum(1.0, r / (3 * L)))      # mas alla de 3 cuerdas, todavia mas grueso
    wj = (np.hypot(np.diff(X, axis=0), np.diff(Y, axis=0)) / r[1:]).max(axis=1)
    wi = (np.hypot(np.diff(X, axis=1), np.diff(Y, axis=1)) / r[:, 1:]).max(axis=0)
    filas = _elegir(wj, max(2, int(round(math.sqrt(max_celdas * ny / nx)))))
    return filas, _elegir(wi, max(2, max_celdas // len(filas)))


def mapa_detalle(X, Y, perfil, ancho=900):
    """Para mallas que no caben: (ventana, indices) de una imagen de la zona del cuerpo a resolucion
    completa. Cada pixel toma la celda de centro mas cercano (-1 dentro del cuerpo). Se calcula una vez."""
    from matplotlib.path import Path as Camino
    from scipy.spatial import cKDTree
    i0, i1 = perfil
    bx, by = X[0, i0:i1], Y[0, i0:i1]
    cx, cy = 0.5 * (bx.min() + bx.max()), 0.5 * (by.min() + by.max())
    L = max(np.ptp(bx), np.ptp(by), 1e-12)
    ven = np.array([cx - 1.6 * L, cx + 2.9 * L, cy - 1.35 * L, cy + 1.35 * L])
    alto = int(ancho * (ven[3] - ven[2]) / (ven[1] - ven[0]))
    xc = 0.25 * (X[:-1, :-1] + X[1:, :-1] + X[:-1, 1:] + X[1:, 1:]).ravel()
    yc = 0.25 * (Y[:-1, :-1] + Y[1:, :-1] + Y[:-1, 1:] + Y[1:, 1:]).ravel()
    m = (xc > ven[0] - L) & (xc < ven[1] + L) & (yc > ven[2] - L) & (yc < ven[3] + L)
    cand = np.flatnonzero(m)
    px, py = np.meshgrid(ven[0] + (np.arange(ancho) + 0.5) * (ven[1] - ven[0]) / ancho,
                         ven[2] + (np.arange(alto) + 0.5) * (ven[3] - ven[2]) / alto)
    pts = np.column_stack([px.ravel(), py.ravel()])
    idx = cand[cKDTree(np.column_stack([xc[cand], yc[cand]])).query(pts)[1]]
    idx[Camino(np.column_stack([bx, by])).contains_points(pts)] = -1
    return ven, idx.reshape(alto, ancho)


def submuestrear(X, Y, campos, t=None, max_celdas=60_000, piezas=(), perfil=None):
    """Formato de vivo.npz: X, Y, f_<campo>; y por pieza g >= 1 X<g>, Y<g>, f<g>_<campo>, pared<g>.
    Campos en centros (forma de X menos 1) o en vertices (la de X). `perfil`: (i0, i1) del cuerpo en la fila 0."""
    datos = {"t": np.float64(np.nan if t is None else t)}
    for g, (Xg, Yg, cg, pared) in enumerate([(X, Y, campos, None), *piezas]):
        Xg, Yg = np.asarray(Xg), np.asarray(Yg)
        fj, fi = _indices(Xg, Yg, perfil if g == 0 else None, max_celdas)
        cj, ci = (fj[:-1] + fj[1:] - 1) // 2, (fi[:-1] + fi[1:] - 1) // 2     # la celda central de cada bloque
        s = str(g) if g else ""
        datos[f"X{s}"], datos[f"Y{s}"] = Xg[np.ix_(fj, fi)], Yg[np.ix_(fj, fi)]
        for k, v in cg.items():
            v = np.asarray(v, dtype=np.float32)
            datos[f"f{s}_{k}"] = v[np.ix_(fj, fi)] if v.shape == Xg.shape else v[np.ix_(cj, ci)]
        if pared is not None:
            datos[f"pared{s}"] = np.asarray(pared, dtype=np.float32)
    return datos


class Emisor:
    def __init__(self, carpeta, cada_s=0.5, campo_cada_s=1.0):
        self.carpeta = Path(carpeta)
        self.cada_s, self.campo_cada_s = cada_s, campo_cada_s
        self._t_estado = self._t_campo = self._t_pared = 0.0
        self._k_pps, self._t_pps = None, 0.0
        self._perfil = None                     # (i0, i1) del cuerpo, de malla.npz
        self._detalle = None                    # (forma de X, ventana, indices) de la imagen de detalle
        self.historia = []
        self.senal = False                      # SIGTERM (apagado): lo pone el trabajador
        self.salida_inmediata = False           # el punto guardado basta: SIGTERM sale sin esperar al bucle
        self.punto = None                       # (meta, grupos) del ultimo punto, hasta que una fase lo toma
        self.guardar_s, self._t_guardado = 600.0, time.time()
        self.guardar_todo = True                # False: sin campos intermedios ni puntos periodicos
        self.estado = leer_json(self.carpeta / "estado.json", {})
        self._f = open(self.carpeta / "eventos.jsonl", "a", encoding="utf-8")

    def evento(self, tipo, **datos):
        self._f.write(json.dumps(a_json({"t": time.time(), "tipo": tipo, **datos}), ensure_ascii=False) + "\n")
        self._f.flush()

    def actualizar(self, forzar=False, **campos):
        self.estado.update(campos)
        ahora = time.time()
        if forzar or ahora - self._t_estado >= self.cada_s:
            self._t_estado = ahora
            escribir_json(self.carpeta / "estado.json", self.estado)

    def progreso(self, frac, texto=""):
        self.actualizar(progreso=float(min(max(frac, 0.0), 1.0)), texto=texto)

    def metricas(self, **m):
        # it/s para todos los modulos: del contador de pasos ("paso" o "iter") entre dos llamadas
        k, ahora = m.get("paso", m.get("iter")), time.time()
        if "pps" not in m and k is not None:
            if self._k_pps is not None and k > self._k_pps:
                m["pps"] = (k - self._k_pps) / max(ahora - self._t_pps, 1e-9)
            self._k_pps, self._t_pps = k, ahora
        self.historia.append(m)
        self.evento("metricas", **m)
        self.actualizar(ultimas=m)

    def pared(self, forzar=False, **curvas):
        """Distribuciones sobre la pared (Cp(x/c) de intrados/extrados...) en pared.npz, al ritmo
        de los campos. Atomico; se sobrescribe (solo la ultima)."""
        ahora = time.time()
        if not forzar and ahora - self._t_pared < self.campo_cada_s:
            return
        self._t_pared = ahora
        tmp = self.carpeta / "pared.tmp.npz"
        np.savez(tmp, **curvas)
        os.replace(tmp, self.carpeta / "pared.npz")

    def toca_campo(self):
        return time.time() - self._t_campo >= self.campo_cada_s

    def campo(self, X, Y, campos, t=None, forzar=False, max_celdas=60_000, piezas=(), final=False):
        """Campos en vertices o centros (X/Y de la malla); se submuestrean hasta `max_celdas`.
        `piezas`: otras mallas encima (quimera), cada una (X, Y, campos, pared) con pared = (x, y).
        `final`: ademas campo_final.npz y figuras/campo_*.png a resolucion completa."""
        ahora = time.time()
        if not (forzar or final) and ahora - self._t_campo < self.campo_cada_s:
            return
        self._t_campo = ahora
        if self._perfil is None:
            try:
                with np.load(self.carpeta / "malla.npz") as m:
                    self._perfil = tuple(int(i) for i in m["perfil"])
            except (OSError, KeyError, ValueError):
                self._perfil = (0, np.shape(X)[1])
        datos = submuestrear(X, Y, campos, t, max_celdas, piezas, self._perfil)
        mallas = {id(m[0]): np.size(m[0]) for m in [(X,), *piezas]}     # las capas de una malla, una vez
        datos["celdas_malla"] = np.int64(sum(mallas.values()))
        datos["reducida"] = np.bool_(max(mallas.values()) > max_celdas)
        if np.size(X) > max_celdas:          # malla grande: imagen a resolucion completa cerca del cuerpo
            if self._detalle is None or self._detalle[0] != np.shape(X):
                self._detalle = (np.shape(X), *mapa_detalle(np.asarray(X), np.asarray(Y), self._perfil))
            _, ven, idx = self._detalle
            datos["img_ventana"] = ven
            for k, v in campos.items():
                v = np.asarray(v, dtype=np.float32)
                if v.shape == tuple(n - 1 for n in np.shape(X)):
                    datos["img_" + k] = np.where(idx >= 0, v.ravel()[np.maximum(idx, 0)], np.nan).astype(np.float16)
        tmp = self.carpeta / "vivo.tmp.npz"
        np.savez(tmp, **datos)
        os.replace(tmp, self.carpeta / "vivo.npz")
        if final:
            completo = submuestrear(X, Y, campos, t, 10 ** 12, piezas)
            np.savez_compressed(self.carpeta / "campo_final.npz", **completo)
            i0, i1 = self._perfil
            try:        # una figura que falla no debe tumbar el cierre del run (resultados aun sin escribir)
                from estudio.nucleo.figuras import campos_finales
                campos_finales(self.carpeta, completo, (np.asarray(X)[0, i0:i1], np.asarray(Y)[0, i0:i1]),
                               int(datos["celdas_malla"]))
            except Exception as e:
                self.aviso(f"figuras del campo final: {e}")

    def log(self, texto):
        print(texto, flush=True)
        self.evento("log", texto=texto)

    def aviso(self, texto, nivel="aviso"):
        print(f"[{nivel}] {texto}", flush=True)
        self.evento("aviso", nivel=nivel, texto=texto)
        self.estado.setdefault("avisos", []).append({"nivel": nivel, "texto": texto})
        self.actualizar(forzar=True)

    def parada_pedida(self):
        return (self.carpeta / PARAR).exists()

    def pausa_pedida(self):
        return self.senal or (self.carpeta / PAUSAR).exists()

    def toca_guardar(self):
        return self.pausa_pedida() or (self.guardar_todo and time.time() - self._t_guardado >= self.guardar_s)

    def guardar(self, meta=None, **grupos):
        """Punto de reanudacion: `grupos` = {nombre: {clave: array}} (p. ej. s0=solver.estado()), `meta`
        JSON (indice del bucle...). Con la historia y el punto de eventos.jsonl. Atomico. Si hay pausa
        pedida, lanza `Pausa` despues de guardar."""
        datos = {f"{g}/{k}": v for g, d in grupos.items() for k, v in d.items()}
        datos["_meta"] = np.asarray(json.dumps(a_json({"meta": meta or {}, "historia": self.historia,
                                                       "eventos": self._f.tell()})))
        tmp = self.carpeta / "reanudar.tmp.npz"
        np.savez(tmp, **datos)
        os.replace(tmp, self.carpeta / PUNTO)
        self._t_guardado = time.time()
        if self.pausa_pedida():
            t = (self.historia[-1].get("t") if self.historia else None)
            self.actualizar(forzar=True, texto=f"pausado en t* {t:.2f}" if t is not None else "pausado")
            raise Pausa()

    def reanudacion(self):
        """None, o (meta, {grupo: {clave: array}}) del ultimo punto. Deja la historia y eventos.jsonl como
        estaban al guardarlo (lo de despues se perdio con el corte y se va a repetir)."""
        ruta = self.carpeta / PUNTO
        if not ruta.exists():
            return None
        with np.load(ruta) as z:
            todo = {k: z[k] for k in z.files}
        m = json.loads(str(todo.pop("_meta")))
        grupos = {}
        for k, v in todo.items():
            g, c = k.split("/", 1)
            grupos.setdefault(g, {})[c] = v
        self.historia = [{k: (np.nan if v is None else v) for k, v in r.items()} for r in m["historia"]]
        self._f.close()
        with open(self.carpeta / "eventos.jsonl", "rb+") as f:
            f.truncate(m["eventos"])
        self._f = open(self.carpeta / "eventos.jsonl", "a", encoding="utf-8")
        h = self.historia[-1] if self.historia else {}
        self.log("reanudado" + "".join(f" · {k} {h[k]:.4g}" for k in ("t", "iter", "M") if k in h))
        return m["meta"], grupos

    def fase_guardada(self):
        return self.punto[0].get("fase") if self.punto else None

    def tomar(self, fase):
        """El punto guardado si es de esta fase (y ya no cuenta para otras), o None."""
        if self.fase_guardada() != fase:
            return None
        pt, self.punto = self.punto, None
        return pt

    def sin_metricas(self):
        """Quita las metricas de eventos.jsonl (un proceso que las vuelve a emitir todas al reanudar)."""
        self._f.close()
        ruta = self.carpeta / "eventos.jsonl"
        lineas = [x for x in ruta.read_text(encoding="utf-8").splitlines(True) if '"tipo": "metricas"' not in x]
        ruta.write_text("".join(lineas), encoding="utf-8")
        self._f = open(ruta, "a", encoding="utf-8")
        self.historia = []

    def cerrar(self):
        self._f.close()
