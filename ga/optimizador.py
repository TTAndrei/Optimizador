r"""GA de perfiles sobre el solver curvilineo.

    PYTHONPATH=. .venv/bin/python -m ga.optimizador --base profiles/AG24 --alfa 4

Lo que se conserva del GA del cartesiano (`archivo/Sim_Cartesiano/scripts/RunGA.py`):
torneo, cruce BLX, elitismo, parada por estancamiento, tope de generaciones y
de tiempo, centinela `STOP` y Ctrl+C con checkpoint atomico y reanudacion, y el
registro JSONL de cada evaluacion. Lo que cambia:

- **evaluador**: `curvo` con gamma-Re_theta (Re_Gamma), Ncrit 9. Con SA puro el
  L/D maximo de la polar del NACA 0012 cae en alfa = 8 y con transicion (y
  XFOIL) en alfa = 4: con SA el GA optimizaba en el angulo equivocado.
- **parada de cada simulacion por convergencia de fuerzas** (`ParadaFuerzas`):
  se para cuando Cl y Cd se mueven menos de 1e-3 (tercer decimal), y `t_final`
  es solo el tope por si no llegan. Se publica la media de ventana, no el ultimo
  instante, y la fila dice `convergida`. Sobre un Cd de 0.017 el 1e-3 es un 6 %
  de L/D: aceptado para la optimizacion estandar; para rankear finos, bajar
  `tol_cd`.
- **genotipo**: ver `geometria`. El perfil se construye, no se repara, y cada
  hijo pasa las restricciones estructurales **y** la malla (`calidad`) antes de
  entrar en la poblacion: ningun hijo invalido llega a la GPU ni ocupa un hueco.
- **cruce BLX-0.25** en vez de la mezcla contractiva [0.15, 0.85], que encoge
  la varianza de la poblacion en cada generacion.
- **paralelo**: cada (individuo, alfa) es una tarea y va a la GPU con menos
  simulaciones en vuelo; `por_gpu` procesos fijos por GPU durante toda la
  campana. Medido (2026-11-17, malla de produccion): con MPS 4 por GPU dan
  80 pasos/s entre las dos, sin MPS el optimo es 3 (65). Con menos tareas que
  huecos cada una corre mas deprisa; con mas, la cola se vacia segun acaban.
  Lo que no se recupera es la ultima tanda incompleta de cada generacion:
  conviene `(poblacion - elites) * len(alfas)` multiplo de los huecos.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import multiprocessing as mp
import os
import signal
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import datetime

import numpy as np

from curvo import convergencia as cvg
from curvo import malla as M
from curvo import transicion as tr
from . import geometria as G

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CONFIG = dict(
    base="profiles/AG24",
    salida=None,                 # None -> runs/ga_<base>_a<alfa>
    alfas=[4.0],                 # fitness = L/D medio en estos angulos
    poblacion=12,
    generaciones=20,
    elites=2,
    torneo=3,
    prob_mutacion=0.85,
    # sobre coeficientes de Bernstein: la perturbacion efectiva es ~0.4x
    sigma_dt=0.24,               # espesor, relativo (log)
    sigma_dc=0.05,               # camber, en cuerdas
    sigma_gap=6e-4,
    sigma_inicial=2.0,           # factor de sigma en la poblacion inicial
    blx=0.25,
    max_intentos=400,            # por hijo, antes de rellenar con un elite
    paciencia=6,                 # generaciones sin mejorar mas de tol_mejora
    tol_mejora=0.2,              # en L/D
    tiempo_limite_s=None,        # tope del GA entero
    semilla=0,
    # caso
    re=1.0e5, u_inf=1.0, dt=2.5e-3, transicion="gamma_retheta", ncrit=9.0,
    # parada de cada simulacion
    t_final=40.0,                # tope en tiempos convectivos
    max_segundos=None,           # tope de reloj por simulacion (pruebas)
    tol_cl=1e-3, tol_cd=1e-3, cada=20,
    malla={},                    # kwargs de malla.generar_c
    # morro relajado: r/t2 0.15 y t(0.05) 0.33 (ver runs/mutaciones_r015_t05_033)
    limites=dict(r_t2_min=0.15, t05_min=0.33),  # sobrescribe geometria.LIMITES
    # reparto: indices por PCI_BUS_ID; por_gpu None -> 10 con MPS activo, 3 sin (v38)
    gpus=[0, 1],
    por_gpu=None,
)

MPS = "/run/user/%d/mps" % os.getuid()
PARAR = False
_PARAR_HUECO = None                  # mp.Event en los procesos de simulacion


def _parar(*_):
    global PARAR
    PARAR = True
    print("\n[ga] parada pedida: se termina la simulacion en curso y se guarda", flush=True)


def parada_pedida(cfg):
    return PARAR or os.path.exists(os.path.join(cfg["salida"], "STOP"))


class Individuo:
    def __init__(self, genes, malla=None):
        self.genes = np.asarray(genes, dtype=float)
        self.fitness = None          # None = fallo o sin evaluar
        self.evaluado = False
        self.resultados = {}
        self.prop = {}
        self.malla = malla           # (X, Y, info) cacheada desde la generacion

    def clave(self):
        return -np.inf if self.fitness is None else self.fitness

    def a_dict(self):
        return dict(genes=self.genes.tolist(), fitness=self.fitness,
                    evaluado=self.evaluado, resultados=self.resultados, prop=self.prop)

    @classmethod
    def de_dict(cls, d):
        ind = cls(d["genes"])
        ind.fitness, ind.evaluado = d["fitness"], d["evaluado"]
        ind.resultados, ind.prop = d["resultados"], d.get("prop", {})
        return ind


# ----------------------------------------------------------------------------
# Generacion de hijos
# ----------------------------------------------------------------------------
def mutar(genes, rng, cfg, factor=1.0):
    g = np.array(genes, dtype=float)
    n = G.N_CTRL
    g[:n] += rng.normal(0.0, factor * cfg["sigma_dt"], n)
    g[n:-1] += rng.normal(0.0, factor * cfg["sigma_dc"], n - 2)
    g[-1] += rng.normal(0.0, factor * cfg["sigma_gap"])
    return g


def cruzar(g1, g2, rng, cfg):
    a = cfg["blx"]
    u = rng.uniform(-a, 1.0 + a, len(g1))
    return g1 + u * (g2 - g1)


def admitir(base, genes, cfg):
    """`(Individuo | None, motivo)`: restricciones y malla, en ese orden (la malla cuesta 0.25 s)."""
    genes = base.acotar(genes)
    ok, motivos, prop = base.validar(genes, cfg["limites"] or None)
    if not ok:
        return None, motivos[0]
    ok, X, Y, info, q = G.mallable(*base.contorno(genes), **cfg["malla"])
    if not ok:
        return None, "malla: " + q["fallos"][0]
    ind = Individuo(genes, (X, Y, info))
    ind.prop = prop
    return ind, None


def poblacion_inicial(base, rng, cfg, descartes):
    ind, motivo = admitir(base, base.genes_cero(), cfg)
    if ind is None:
        raise SystemExit("el perfil base no pasa sus propias restricciones: %s" % motivo)
    pob = [ind]
    for _ in range(cfg["max_intentos"] * cfg["poblacion"]):
        if len(pob) == cfg["poblacion"]:
            break
        ind, motivo = admitir(base, mutar(base.genes_cero(), rng, cfg, cfg["sigma_inicial"]), cfg)
        if ind is None:
            descartes[motivo.split(" ")[0]] = descartes.get(motivo.split(" ")[0], 0) + 1
        else:
            pob.append(ind)
    if len(pob) < cfg["poblacion"]:
        raise SystemExit("no salen hijos validos del base; descartes: %s" % descartes)
    return pob


def torneo(pob, rng, k):
    elegidos = rng.choice(len(pob), size=min(k, len(pob)), replace=False)
    return max((pob[i] for i in elegidos), key=Individuo.clave)


def nueva_generacion(base, pob, rng, cfg, descartes):
    """Elites intactos + hijos validos y mallables hasta llenar la poblacion."""
    pob = sorted(pob, key=Individuo.clave, reverse=True)
    nueva = [copy.copy(e) for e in pob[:cfg["elites"]]]
    candidatos = [i for i in pob if i.fitness is not None] or pob
    while len(nueva) < cfg["poblacion"]:
        for _ in range(cfg["max_intentos"]):
            p1, p2 = torneo(candidatos, rng, cfg["torneo"]), torneo(candidatos, rng, cfg["torneo"])
            g = cruzar(p1.genes, p2.genes, rng, cfg)
            if rng.random() < cfg["prob_mutacion"]:
                g = mutar(g, rng, cfg)
            hijo, motivo = admitir(base, g, cfg)
            if hijo is not None:
                break
            clave = motivo.split(" ")[0]
            descartes[clave] = descartes.get(clave, 0) + 1
        else:
            # espacio factible agotado alrededor de los padres: no se paga una
            # simulacion repetida, el elite entra con su fitness ya medido
            hijo = copy.copy(pob[len(nueva) % max(1, cfg["elites"])])
        nueva.append(hijo)
    return nueva


# ----------------------------------------------------------------------------
# Evaluacion CFD
# ----------------------------------------------------------------------------
def simular(X, Y, info, alfa, cfg):
    """Una simulacion hasta convergencia de fuerzas o tope. Devuelve la fila de resultados."""
    import cupy as cp
    from curvo.solver import Solver

    nu = cfg["u_inf"] / cfg["re"]
    s = Solver(X, Y, info, nu=nu, u_inf=cfg["u_inf"], alfa=alfa, dt=cfg["dt"],
               xp=cp, dtype=np.float32, turbulento=True,
               transicion=cfg["transicion"], tu_inf=tr.tu_de_ncrit(cfg["ncrit"]))
    parada = cvg.ParadaFuerzas(tol=cfg["tol_cl"], tol_cd=cfg["tol_cd"])
    pasos = int(round(cfg["t_final"] / cfg["dt"]))
    t0 = time.time()
    motivo = "tope t_final"
    try:
        for k in range(0, pasos, cfg["cada"]):
            s.correr(cfg["cada"], cada=cfg["cada"])
            cl, cd = s.coeficientes()
            if not (np.isfinite(cl) and np.isfinite(cd)):
                return dict(fallo="no finito en t=%.2f" % (s.paso_n * cfg["dt"]))
            if parada.anotar(s.paso_n * cfg["dt"], cl, cd)["ok"]:
                motivo = "convergida"
                break
            if cfg["max_segundos"] and time.time() - t0 > cfg["max_segundos"]:
                motivo = "tope de reloj"
                break
            if PARAR or (_PARAR_HUECO is not None and _PARAR_HUECO.is_set()):
                return dict(fallo="interrumpida")
        r = parada.resumen()
        cl, cd = r.get("Cl", cl), r.get("Cd", cd)
        if not np.isfinite(cl) or not np.isfinite(cd):     # serie demasiado corta
            cl, cd = s.coeficientes()
        return dict(cl=float(cl), cd=float(cd), ld=float(cl / cd),
                    convergida=bool(r["convergida"]), parada=motivo,
                    t=float(s.paso_n * cfg["dt"]), segundos=round(time.time() - t0, 1),
                    banda=r.get("banda"), cola=r.get("cola"))
    finally:
        del s
        gc.collect()
        cp.get_default_memory_pool().free_all_blocks()


def _mallar(base, ind, cfg):
    """Rehace la malla de un individuo reanudado; False (y fitness None) si ya no malla."""
    if ind.malla is None:
        ok, X, Y, info, q = G.mallable(*base.contorno(ind.genes), **cfg["malla"])
        if not ok:
            ind.evaluado, ind.fitness = True, None
            return False
        ind.malla = (X, Y, info)
    return True


def _linea(alfa, fila):
    return "alfa %4.1f  %s" % (alfa, "FALLO " + fila["fallo"] if "fallo" in fila else
                               "Cl %.4f Cd %.5f L/D %.2f  t*=%.1f %s %.0fs" % (
                                   fila["cl"], fila["cd"], fila["ld"], fila["t"],
                                   fila["parada"], fila["segundos"]))


def evaluar(base, ind, cfg, registro, gen=None):
    if not _mallar(base, ind, cfg):
        return
    for alfa in cfg["alfas"]:
        fila = simular(*ind.malla, alfa, cfg)
        if fila.get("fallo") == "interrumpida":
            return                              # sin marcar: se rehace al reanudar
        ind.resultados["%.1f" % alfa] = fila
        print("   " + _linea(alfa, fila), flush=True)
    _cerrar(base, ind, cfg, registro, gen)


def _cerrar(base, ind, cfg, registro, gen):
    lds = [f["ld"] for f in ind.resultados.values() if "ld" in f]
    ind.fitness = float(np.mean(lds)) if len(lds) == len(cfg["alfas"]) else None
    ind.evaluado = True
    ind.malla = None                            # no se guarda la malla de los ya medidos
    with open(registro, "a", encoding="utf-8") as f:
        px, py = base.contorno(ind.genes)
        f.write(json.dumps(dict(ind.a_dict(), gen=gen,
                                perfil=np.column_stack([px, py]).round(7).tolist(),
                                fecha=datetime.now().isoformat())) + "\n")


def _iniciar_hueco(gpu, parar):
    """En cada proceso de simulacion, antes de que cupy toque CUDA."""
    global _PARAR_HUECO
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    signal.signal(signal.SIGINT, signal.SIG_IGN)   # la parada llega por `parar`
    _PARAR_HUECO = parar


def _simular_en_hueco(X, Y, info, alfa, cfg):
    return dict(simular(X, Y, info, alfa, cfg), gpu=int(os.environ["CUDA_VISIBLE_DEVICES"]))


class Huecos:
    """Un ProcessPoolExecutor por GPU; vive toda la campana (arrancar cupy cuesta segundos)."""

    def __init__(self, cfg):
        os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
        os.environ.setdefault("CUDA_MPS_PIPE_DIRECTORY", MPS)
        self.mps = os.path.exists(os.path.join(os.environ["CUDA_MPS_PIPE_DIRECTORY"], "control"))
        self.por_gpu = cfg["por_gpu"] or (10 if self.mps else 3)
        ctx = mp.get_context("spawn")
        self.parar = ctx.Event()
        self.pools = {g: ProcessPoolExecutor(self.por_gpu, mp_context=ctx,
                                             initializer=_iniciar_hueco,
                                             initargs=(g, self.parar))
                      for g in cfg["gpus"]}

    def total(self):
        return self.por_gpu * len(self.pools)

    def cerrar(self):
        for p in self.pools.values():
            p.shutdown(cancel_futures=True)


def evaluar_en_paralelo(base, pendientes, cfg, registro, gen, huecos):
    """Todas las (individuo, alfa) pendientes, cada una a la GPU con menos en vuelo."""
    pendientes = [i for i in pendientes if _mallar(base, i, cfg)]
    for ind in pendientes:
        ind.resultados = {}                     # restos de una parada: se rehacen todos
    tareas = deque((ind, alfa) for ind in pendientes for alfa in cfg["alfas"])
    numero = {id(ind): k + 1 for k, ind in enumerate(pendientes)}
    carga = {g: 0 for g in huecos.pools}
    en_vuelo = {}
    # STOP: no se lanza nada mas y se espera a las que corren; Ctrl+C (PARAR) las corta
    while (tareas and not parada_pedida(cfg)) or en_vuelo:
        while tareas and not parada_pedida(cfg) and min(carga.values()) < huecos.por_gpu:
            g = min(carga, key=carga.get)
            ind, alfa = tareas.popleft()
            en_vuelo[huecos.pools[g].submit(_simular_en_hueco, *ind.malla, alfa, cfg)] = (ind, alfa, g)
            carga[g] += 1
        hechos, _ = wait(en_vuelo, timeout=1.0, return_when=FIRST_COMPLETED)
        if PARAR:
            huecos.parar.set()
        for f in hechos:
            ind, alfa, g = en_vuelo.pop(f)
            carga[g] -= 1
            fila = f.result()
            if fila.get("fallo") == "interrumpida":
                continue                        # sin marcar: se rehace al reanudar
            ind.resultados["%.1f" % alfa] = fila
            print("  ind %d/%d gpu%d  %s" % (numero[id(ind)], len(pendientes), g,
                                             _linea(alfa, fila)), flush=True)
            if all("%.1f" % a in ind.resultados for a in cfg["alfas"]):
                _cerrar(base, ind, cfg, registro, gen)


# ----------------------------------------------------------------------------
# Persistencia
# ----------------------------------------------------------------------------
def guardar_estado(ruta, cfg, gen, pob, mejor, historial, sin_mejora):
    estado = dict(fecha=datetime.now().isoformat(), config=cfg, gen=gen,
                  poblacion=[i.a_dict() for i in pob],
                  mejor=mejor.a_dict() if mejor else None,
                  historial=historial, sin_mejora=sin_mejora)
    tmp = ruta + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(estado, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, ruta)                       # o el viejo o el nuevo, nunca a medias


def guardar_perfil(base, ind, ruta, cfg):
    px, py = base.contorno(ind.genes)
    G.guardar_dat(ruta, px, py, "%s GA curvo alfa=%s L/D=%.3f" % (
        base.nombre, cfg["alfas"], ind.fitness if ind.fitness is not None else float("nan")))


# ----------------------------------------------------------------------------
def main(cfg=None):
    global PARAR
    PARAR = False
    cfg = dict(CONFIG, **(cfg or {}))
    nombre = os.path.basename(cfg["base"]).replace(".dat", "")
    if cfg["salida"] is None:
        cfg["salida"] = os.path.join(RAIZ, "runs", "ga_%s_a%s" % (
            nombre, "_".join("%g" % a for a in cfg["alfas"])))
    os.makedirs(cfg["salida"], exist_ok=True)
    # un STOP de la parada anterior pararia la reanudacion nada mas empezar
    if os.path.exists(os.path.join(cfg["salida"], "STOP")):
        os.remove(os.path.join(cfg["salida"], "STOP"))
    try:
        signal.signal(signal.SIGINT, _parar)
    except ValueError:
        pass

    base = G.Base(*M.leer_dat(os.path.join(RAIZ, cfg["base"])), nombre=nombre)
    ruta_estado = os.path.join(cfg["salida"], "estado.json")
    registro = os.path.join(cfg["salida"], "evaluaciones.jsonl")
    descartes = {}
    historial, mejor, sin_mejora, gen0 = [], None, 0, 0

    if os.path.exists(ruta_estado):
        e = json.load(open(ruta_estado, encoding="utf-8"))
        pob = [Individuo.de_dict(d) for d in e["poblacion"]]
        mejor = Individuo.de_dict(e["mejor"]) if e["mejor"] else None
        historial, sin_mejora, gen0 = e["historial"], e["sin_mejora"], e["gen"]
        rng = np.random.default_rng(cfg["semilla"] + 1000 * gen0)
        print("[ga] reanudando en la generacion %d" % (gen0 + 1), flush=True)
    else:
        rng = np.random.default_rng(cfg["semilla"])
        pob = poblacion_inicial(base, rng, cfg, descartes)

    print("[ga] base %s: r_le %.4f  gap %.2e  I %.2e  A %.4f  -> %s" % (
        nombre, base.prop["r_le"], base.prop["gap"], base.prop["inercia"],
        base.prop["area"], cfg["salida"]), flush=True)
    huecos = None
    if len(cfg["gpus"]) * (cfg["por_gpu"] or 3) > 1:
        huecos = Huecos(cfg)
        por_gen = (cfg["poblacion"] - cfg["elites"]) * len(cfg["alfas"])
        resto = por_gen % huecos.total()
        print("[ga] paralelo: %d huecos (gpus %s x %d, MPS %s); %d sims por generacion%s" % (
            huecos.total(), cfg["gpus"], huecos.por_gpu, "si" if huecos.mps else "no", por_gen,
            " (ultima tanda con %d de %d huecos)" % (resto, huecos.total()) if resto else ""),
            flush=True)
    try:
        return _bucle(cfg, base, pob, rng, mejor, historial, sin_mejora, gen0,
                      ruta_estado, registro, descartes, huecos)
    finally:
        if huecos:
            huecos.cerrar()


def _bucle(cfg, base, pob, rng, mejor, historial, sin_mejora, gen0, ruta_estado,
           registro, descartes, huecos):
    t_ini = time.time()
    for gen in range(gen0, cfg["generaciones"]):
        if cfg["tiempo_limite_s"] and time.time() - t_ini > cfg["tiempo_limite_s"]:
            print("[ga] tope de tiempo del GA", flush=True)
            break
        print("\n[ga] generacion %d/%d" % (gen + 1, cfg["generaciones"]), flush=True)
        t_gen = time.time()
        if huecos:
            evaluar_en_paralelo(base, [i for i in pob if not i.evaluado], cfg, registro,
                                gen, huecos)
        else:
            for k, ind in enumerate(pob):
                if parada_pedida(cfg):
                    break
                if not ind.evaluado:
                    print("  ind %d/%d" % (k + 1, len(pob)), flush=True)
                    evaluar(base, ind, cfg, registro, gen)
        if parada_pedida(cfg):
            guardar_estado(ruta_estado, cfg, gen, pob, mejor, historial, sin_mejora)
            print("[ga] guardado; relanzar el mismo comando para seguir", flush=True)
            return dict(salida=cfg["salida"], mejor=mejor, parado=True)

        pob.sort(key=Individuo.clave, reverse=True)
        validos = [i.fitness for i in pob if i.fitness is not None]
        if mejor is None or pob[0].clave() > mejor.clave() + cfg["tol_mejora"]:
            sin_mejora = 0
        else:
            sin_mejora += 1
        if mejor is None or pob[0].clave() > mejor.clave():
            mejor = copy.copy(pob[0])
            guardar_perfil(base, mejor, os.path.join(cfg["salida"], "mejor.dat"), cfg)
        historial.append(dict(
            gen=gen, mejor=pob[0].fitness, media=float(np.mean(validos)) if validos else None,
            fallos=len(pob) - len(validos), descartes=dict(descartes),
            segundos=round(time.time() - t_gen, 1)))
        print("[ga] gen %d: mejor L/D %s  global %s  sin mejora %d/%d  descartes %s" % (
            gen + 1, pob[0].fitness, mejor.fitness, sin_mejora, cfg["paciencia"],
            descartes), flush=True)
        descartes = {}
        if sin_mejora >= cfg["paciencia"] or gen == cfg["generaciones"] - 1:
            guardar_estado(ruta_estado, cfg, gen + 1, pob, mejor, historial, sin_mejora)
            break
        pob = nueva_generacion(base, pob, rng, cfg, descartes)
        guardar_estado(ruta_estado, cfg, gen + 1, pob, mejor, historial, sin_mejora)

    print("\n[ga] fin: mejor L/D %s (base en gen 1: %s)" % (
        mejor.fitness if mejor else None,
        historial[0]["mejor"] if historial else None), flush=True)
    return dict(salida=cfg["salida"], mejor=mejor, historial=historial)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", default=CONFIG["base"])
    p.add_argument("--alfa", type=float, nargs="+", default=CONFIG["alfas"])
    p.add_argument("--poblacion", type=int, default=CONFIG["poblacion"])
    p.add_argument("--generaciones", type=int, default=CONFIG["generaciones"])
    p.add_argument("--t-final", type=float, default=CONFIG["t_final"])
    p.add_argument("--max-segundos", type=float, default=None)
    p.add_argument("--salida", default=None)
    p.add_argument("--semilla", type=int, default=0)
    p.add_argument("--gpus", type=int, nargs="+", default=CONFIG["gpus"])
    p.add_argument("--por-gpu", type=int, default=None, help="None: 4 con MPS, 3 sin")
    p.add_argument("--config", help="JSON con claves de CONFIG; sustituye a las demas opciones")
    a = p.parse_args()
    if a.config:
        main(json.load(open(a.config, encoding="utf-8")))
        raise SystemExit
    main(dict(base=a.base, alfas=a.alfa, poblacion=a.poblacion, generaciones=a.generaciones,
              t_final=a.t_final, max_segundos=a.max_segundos, salida=a.salida,
              semilla=a.semilla, gpus=a.gpus, por_gpu=a.por_gpu))
