"""GA de perfiles con el evaluador rapido de paneles (sin malla ni CFD).

    PYTHONPATH=. .venv/bin/python scripts/ga_paneles.py --poblacion 50 --generaciones 30

Reusa operadores y restricciones de ga/ (mutar, cruzar, torneo, validar).
Fitness = L/D del panel+BL a alfa y Re dados. Sin malla: no se llama a `calidad`.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
sys.path.insert(0, os.path.join(RAIZ, "scripts"))
from curvo import malla as M  # noqa: E402
from ga import geometria as G, optimizador as O  # noqa: E402
import panel_rapido as PR  # noqa: E402


def valorar(base, genes, alfa, re):
    r = PR.evaluar(*base.contorno(genes), alfa, re)
    return r["ld"] if np.isfinite(r["ld"]) and r["cd"] > 0 else None


def admitir(base, genes, cfg):
    genes = base.acotar(genes)
    ok, _, _ = base.validar(genes, cfg["limites"] or None)
    return genes if ok else None


def poblacion_inicial(base, rng, cfg):
    pob = [O.Individuo(base.genes_cero())]
    while len(pob) < cfg["poblacion"]:
        g = admitir(base, O.mutar(base.genes_cero(), rng, cfg, cfg["sigma_inicial"]), cfg)
        if g is not None:
            pob.append(O.Individuo(g))
    return pob


def nueva_generacion(base, pob, rng, cfg):
    pob = sorted(pob, key=O.Individuo.clave, reverse=True)
    nueva = [O.Individuo(e.genes) for e in pob[:cfg["elites"]]]
    for e, n in zip(pob[:cfg["elites"]], nueva):
        n.fitness, n.evaluado = e.fitness, True
    candidatos = [i for i in pob if i.fitness is not None] or pob
    while len(nueva) < cfg["poblacion"]:
        hijo = None
        for _ in range(cfg["max_intentos"]):
            p1, p2 = O.torneo(candidatos, rng, cfg["torneo"]), O.torneo(candidatos, rng, cfg["torneo"])
            g = O.cruzar(p1.genes, p2.genes, rng, cfg)
            if rng.random() < cfg["prob_mutacion"]:
                g = O.mutar(g, rng, cfg)
            hijo = admitir(base, g, cfg)
            if hijo is not None:
                break
        nueva.append(O.Individuo(hijo) if hijo is not None else O.Individuo(pob[0].genes))
    return nueva


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="profiles/NACA_0012")
    p.add_argument("--alfa", type=float, default=4.0)
    p.add_argument("--poblacion", type=int, default=50)
    p.add_argument("--generaciones", type=int, default=30)
    p.add_argument("--salida", default="runs/ga_paneles_naca0012_a4")
    p.add_argument("--semilla", type=int, default=0)
    a = p.parse_args()
    cfg = dict(O.CONFIG, poblacion=a.poblacion, elites=2)
    salida = os.path.join(RAIZ, a.salida)
    os.makedirs(salida, exist_ok=True)
    nombre = os.path.basename(a.base)
    base = G.Base(*M.leer_dat(os.path.join(RAIZ, a.base)), nombre=nombre)
    rng = np.random.default_rng(a.semilla)
    registro = os.path.join(salida, "evaluaciones.jsonl")
    open(registro, "w").close()
    pob = poblacion_inicial(base, rng, cfg)
    mejor, historial = None, []
    t0 = time.time()
    for gen in range(a.generaciones):
        t_gen = time.time()
        for ind in pob:
            if not ind.evaluado:
                ind.fitness = valorar(base, ind.genes, a.alfa, 1e5)
                ind.evaluado = True
                with open(registro, "a", encoding="utf-8") as f:
                    f.write(json.dumps(dict(gen=gen, genes=ind.genes.tolist(), fitness=ind.fitness)) + "\n")
        pob.sort(key=O.Individuo.clave, reverse=True)
        validos = [i.fitness for i in pob if i.fitness is not None]
        if mejor is None or pob[0].clave() > mejor.clave():
            mejor = O.Individuo(pob[0].genes)
            mejor.fitness = pob[0].fitness
            px, py = base.contorno(mejor.genes)
            G.guardar_dat(os.path.join(salida, "mejor.dat"), px, py,
                          "%s GA paneles alfa=%s L/D=%.3f" % (nombre, a.alfa, mejor.fitness))
        historial.append(dict(gen=gen + 1, mejor=pob[0].fitness, media=float(np.mean(validos)),
                              fallos=len(pob) - len(validos), segundos=round(time.time() - t_gen, 1)))
        print("gen %2d  mejor L/D %.2f  media %.2f  fallos %d  %.1f s" % (
            gen + 1, pob[0].fitness, np.mean(validos), len(pob) - len(validos), time.time() - t_gen), flush=True)
        if gen < a.generaciones - 1:
            pob = nueva_generacion(base, pob, rng, cfg)
    json.dump(dict(historial=historial, mejor_LD=mejor.fitness, mejor_genes=mejor.genes.tolist()),
              open(os.path.join(salida, "resumen.json"), "w"), indent=1)
    print("fin: mejor L/D %.3f  total %.1f s" % (mejor.fitness, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
