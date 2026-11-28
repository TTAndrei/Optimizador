"""Optimizacion de perfil con el algoritmo genetico (`ga.optimizador`) sobre el solver curvo.

El GA se lanza como esta (su propio reparto en las dos GPUs, checkpoint y reanudacion) en la
subcarpeta `ga/` del run; aqui solo se traduce el esquema a su CONFIG y se sigue su
`evaluaciones.jsonl` y `estado.json`. Parar = su centinela STOP (acaba las simulaciones en curso).
"""
import json
import subprocess
import time

import numpy as np

from estudio import comun as K
from estudio.nucleo.esquema import Aviso, Bloque, Param

ID, NOMBRE, ICONO, ORDEN = "optimizacion", "Optimización GA", "ga", 60
ICONO_NAV = "✦"
DESCRIPCION = ("Algoritmo genético sobre la forma del perfil (Bernstein + espesor multiplicativo) que maximiza el "
               "L/D medio en los ángulos pedidos, con cada individuo simulado en el incompresible con Re_Gamma.")


BLOQUES = [
    Bloque("Perfil base", (
        Param("perfil", "Perfil base", "perfil", "profiles/AG24",
              "De donde parte la población. El GA reajusta su forma con coeficientes de Bernstein; la malla de "
              "cada individuo sigue los límites v8 (inercia 0.40, morro r/t² >= 0.38)."),
    ), "La geometría de partida."),
    Bloque("Objetivo", (
        Param("alfas", "Ángulos", "s", "4",
              "Fitness = L/D medio en estos ángulos, separados por espacios. Cada ángulo es una simulación por "
              "individuo.", unidad="°"),
        Param("re", "Reynolds", "f", 1.0e5, "Reynolds con la cuerda de cada simulación.", rango=(1e3, 1e8)),
        Param("ncrit", "Ncrit", "f", 9.0, "Transición Re_Gamma (9 = túnel limpio, protocolo).", rango=(0.5, 14.0)),
    ), "Qué se maximiza."),
    Bloque("Campaña", (
        Param("poblacion", "Población", "i", 12, "Individuos por generación. Con 2 GPUs x 4 huecos, multiplos de 8 "
              "aprovechan mejor.", rango=(2, 1000)),
        Param("generaciones", "Generaciones", "i", 20, "Tope de generaciones.", rango=(1, 10000)),
        Param("paciencia", "Paciencia", "i", 6, "Generaciones seguidas sin mejorar más de 'tol. mejora' antes de parar.",
              rango=(1, 1000)),
        Param("tol_mejora", "Tolerancia de mejora", "f", 0.2, "Mejora mínima de L/D que reinicia la paciencia.",
              rango=(0.0, 100.0)),
        Param("elites", "Élites", "i", 2, "Mejores que pasan intactos a la siguiente generación.", rango=(0, 100)),
        Param("semilla", "Semilla", "i", 0, "Del generador aleatorio: misma semilla, misma campaña.", rango=(0, 2**31)),
        Param("tiempo_limite_h", "Tope total", "f", None, "No empieza otra generación pasado este tiempo. Vacío = sin tope.",
              unidad="h", rango=(0.01, 1e4), opcional=True),
    ), "Tamaño y parada de la campaña."),
    Bloque("Cada simulación", (
        Param("t_final", "Tope t*", "f", 40.0, "Tope si Cl y Cd no convergen antes. ~48 s de GPU por t* = 1.",
              unidad="c/U", rango=(1.0, 1e4)),
        Param("tol_cl", "Tolerancia Cl", "f", 1e-3, "Parada por fuerzas de cada simulación (protocolo 1e-3).",
              rango=(1e-6, 1.0)),
        Param("tol_cd", "Tolerancia Cd", "f", 1e-3, "", rango=(1e-6, 1.0)),
        Param("max_segundos", "Tope de reloj", "f", None, "Por simulación. Vacío = sin tope (solo para pruebas).",
              unidad="s", rango=(1.0, 1e6), opcional=True),
    ), "Parada de cada individuo."),
    Bloque("Operadores (avanzado)", (
        Param("torneo", "Torneo", "i", 3, "Individuos por torneo de selección.", rango=(2, 50), nivel="avanzado"),
        Param("prob_mutacion", "Prob. de mutación", "f", 0.85, "", rango=(0.0, 1.0), nivel="avanzado"),
        Param("sigma_dt", "Sigma espesor", "f", 0.24, "Perturbación del espesor (log); efectiva ~0.4x en los "
              "coeficientes de Bernstein.", rango=(0.0, 5.0), nivel="avanzado"),
        Param("sigma_dc", "Sigma curvatura", "f", 0.05, "Perturbación de la línea media, en cuerdas.",
              rango=(0.0, 1.0), nivel="avanzado"),
        Param("blx", "Cruce BLX-α", "f", 0.25, "", rango=(0.0, 2.0), nivel="avanzado"),
        Param("gpus", "GPUs", "s", "0 1", "Índices PCI separados por espacios.", nivel="avanzado"),
        Param("por_gpu", "Huecos por GPU", "i", None, "Vacío = 10 con MPS, 3 sin.", rango=(1, 16),
              nivel="avanzado", opcional=True),
    ), "Selección, cruce y mutación."),
]
PRESETS = {
    "AG24 · α 4 · Re 1e5": {"perfil": "profiles/AG24", "alfas": "4", "re": 1e5},
    "AG24 · α 2 4 6 (multipunto)": {"perfil": "profiles/AG24", "alfas": "2 4 6", "poblacion": 16},
    "Prueba rápida (2 gen, t* 2)": {"poblacion": 4, "generaciones": 2, "t_final": 2.0, "max_segundos": 120.0},
}
VISTAS = ()
GRAFICAS = (("eval", "LD"), ("gen", "mejor"))


def previsualizar(p):
    """Sin malla propia: solo el contorno del perfil base (como una 'malla' de una fila)."""
    from curvo import malla as M
    x, y = M.leer_dat(K.ruta_geometria(p["perfil"]))
    X, Y = np.vstack([x, x]), np.vstack([y, y])
    return X, Y, {"perfil": (0, len(x))}, {"valida": True, "n_celdas": 0}


def _lista(texto, tipo=float):
    return [tipo(x) for x in str(texto).replace(",", " ").split()]


def validar(p):
    a = []
    try:
        al = _lista(p["alfas"])
        if not al:
            a.append(Aviso("error", "al menos un ángulo", "alfas"))
    except ValueError:
        a.append(Aviso("error", "ángulos: numeros separados por espacios", "alfas"))
    try:
        _lista(p["gpus"], int)
    except ValueError:
        a.append(Aviso("error", "GPUs: índices separados por espacios", "gpus"))
    if p["elites"] >= p["poblacion"]:
        a.append(Aviso("error", "élites < población", "elites"))
    if "cilindro" in p["perfil"] or "coches" in p["perfil"]:
        a.append(Aviso("error", "el GA optimiza perfiles (borde de salida)", "perfil"))
    n = p["poblacion"] * len(_lista(p["alfas"])) if not a else 0
    if n:
        a.append(Aviso("info", f"{n} simulaciones por generación · ~{n * p['t_final'] * 48 / 3600 / 8:.1f} h por "
                               "generación con 8 huecos (tope t*)", "poblacion"))
    return a


def config(p, salida):
    claves = ("poblacion", "generaciones", "paciencia", "tol_mejora", "elites", "semilla", "re", "ncrit", "t_final",
              "tol_cl", "tol_cd", "max_segundos", "torneo", "prob_mutacion", "sigma_dt", "sigma_dc", "blx", "por_gpu")
    cfg = {k: p[k] for k in claves}
    cfg.update(base=p["perfil"], alfas=_lista(p["alfas"]), gpus=_lista(p["gpus"], int), salida=str(salida),
               tiempo_limite_s=p["tiempo_limite_h"] * 3600 if p.get("tiempo_limite_h") else None)
    return cfg


def correr(p, carpeta, ev):
    from estudio.nucleo import runs
    from estudio.nucleo.eventos import Pausa
    salida = carpeta / "ga"
    if (salida / "estado.json").exists():   # reanudando: el GA sigue de su checkpoint y re-emite todo
        ev.sin_metricas()
    salida.mkdir(exist_ok=True)
    cfg = config(p, salida)
    (carpeta / "ga_config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    env = runs.entorno()
    env.pop("CUDA_VISIBLE_DEVICES", None)      # el GA reparte el mismo sus huecos
    log = open(carpeta / "ga.log", "ab")
    proc = subprocess.Popen([runs.PY, "-u", "-m", "ga.optimizador", "--config", str(carpeta / "ga_config.json")],
                            cwd=runs.RAIZ, env=env, stdout=log, stderr=subprocess.STDOUT)
    ev.log(f"GA lanzado (pid {proc.pid}), salida {salida}")
    off, n_eval, gens_vistas, mejor = 0, 0, 0, None
    t0 = time.time()
    while True:
        fin = proc.poll() is not None
        reg = salida / "evaluaciones.jsonl"
        if reg.exists():
            with open(reg, encoding="utf-8") as f:
                f.seek(off)
                for linea in f.read().splitlines():
                    try:
                        d = json.loads(linea)
                    except json.JSONDecodeError:
                        continue
                    n_eval += 1
                    rs = list((d.get("resultados") or {}).values())
                    ev.metricas(eval=n_eval, gen=d.get("gen", 0) + 1, LD=d.get("fitness"),
                                Cl=float(np.mean([r["cl"] for r in rs if "cl" in r])) if rs else None,
                                Cd=float(np.mean([r["cd"] for r in rs if "cd" in r])) if rs else None)
                off = f.tell()
        est = _leer(salida / "estado.json")
        if est:
            hist = est.get("historial", [])
            for h in hist[gens_vistas:]:
                ev.metricas(gen=h["gen"] + 1, mejor=h.get("mejor"), media=h.get("media"), fallos=h.get("fallos"))
            gens_vistas = len(hist)
            mejor = (est.get("mejor") or {}).get("fitness", mejor)
            ev.progreso(est.get("gen", 0) / p["generaciones"],
                        f"gen {est.get('gen', 0)}/{p['generaciones']} · {n_eval} evaluados · mejor L/D {mejor}")
        if (ev.parada_pedida() or ev.pausa_pedida()) and not (salida / "STOP").exists():
            (salida / "STOP").touch()
            ev.log("STOP: el GA acaba las simulaciones en curso, guarda y sale")
        if fin:
            break
        time.sleep(3)
    if ev.pausa_pedida() and not ev.parada_pedida():
        raise Pausa()                       # el GA guardo su checkpoint; reanudar lo relanza
    if proc.returncode:
        raise RuntimeError(f"el GA salio con código {proc.returncode} (ver ga.log)")
    est = _leer(salida / "estado.json") or {}
    res = {"mejor_LD": (est.get("mejor") or {}).get("fitness"), "evaluaciones": n_eval,
           "generaciones": est.get("gen"), "segundos": time.time() - t0,
           "mejor_dat": str(salida / "mejor.dat") if (salida / "mejor.dat").exists() else None}
    hist = est.get("historial") or []
    if hist:
        res["LD_base"] = hist[0].get("mejor")
    if res["mejor_dat"]:
        figura(carpeta, p["perfil"], res["mejor_dat"], res)
        ev.log(f"mejor perfil: {res['mejor_dat']} (cargalo en Incompresible para verificarlo con malla precisa)")
    return res


def _leer(ruta):
    try:
        return json.loads(ruta.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def figura(carpeta, base, mejor, res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from curvo import malla as M
    (carpeta / "figuras").mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 3.2))
    for ruta, et in ((K.ruta_geometria(base), "base"), (mejor, f"mejor (L/D {res['mejor_LD'] or float('nan'):.2f})")):
        x, y = M.leer_dat(ruta)
        ax.plot(x, y, lw=1.4, label=et)
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(carpeta / "figuras" / "perfiles.png", dpi=130)
    plt.close(fig)
