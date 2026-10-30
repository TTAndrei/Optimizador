r"""Cuanto deja explorar cada juego de limites del GA, y si lo que sale es un perfil.

    PYTHONPATH=. .venv/bin/python validacion/v8_limites_ga/explorar.py

Paseo aleatorio neutro desde cada perfil de `profiles/`: en cada paso se muta con
las sigmas del GA y se acepta si el hijo pasa `Base.validar(lim)`. Sin fitness:
mide el espacio que los limites dejan abierto, no a donde iria el GA. Del estado
final de cada cadena se mide cuanto se ha alejado del base, si cae dentro de la
envolvente de los 1642 perfiles UIUC (p1-p99, `uiuc_propiedades.json`) y una
muestra se malla.
"""

import glob
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import curvo.malla as M
from ga import geometria as G
from ga import optimizador as O

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(os.path.dirname(AQUI))
CADENAS, PASOS, MALLAR = 16, 40, 4

JUEGOS = {
    "A_actual":   dict(f_inercia=0.80, f_area=0.85, f_cajon=0.85),
    "B":          dict(f_inercia=0.60, f_area=0.70, f_cajon=0.70),
    "C":          dict(f_inercia=0.50, f_area=0.00, f_cajon=0.60),
    "D":          dict(f_inercia=0.40, f_area=0.00, f_cajon=0.50),
    "E_libre":    dict(f_inercia=0.00, f_area=0.00, f_cajon=0.00),
    "E_sin_morro": dict(f_inercia=0.00, f_area=0.00, f_cajon=0.00,
                        r_le_min=0.0, r_t2_min=0.0, t05_min=0.0),
}

# envolvente UIUC: (clave de propiedades, percentil 1, percentil 99)
U = json.load(open(os.path.join(AQUI, "uiuc_propiedades.json")))


def _pct(k, q):
    return float(np.percentile([u[k] for u in U], q))


ENVOLVENTE = {k: (_pct(k, 1), _pct(k, 99)) for k in ("t", "xt", "At", "It3", "t05", "t80", "c")}


def envolvente(p):
    v = dict(t=p["t_max"], xt=p["x_t_max"], At=p["area"] / p["t_max"],
             It3=p["inercia"] / p["t_max"] ** 3, t05=p["t05"], t80=p["t80"], c=p["c_max"])
    return [k for k, (a, b) in ENVOLVENTE.items() if not a <= v[k] <= b]


def correr(tarea):
    ruta, juego, presion = tarea
    lim = JUEGOS[juego]
    b = G.Base(*M.leer_dat(ruta))
    rng = np.random.default_rng(abs(hash((os.path.basename(ruta), juego))) % 2**32)
    acept = total = 0
    motivos, finales = {}, []
    for _ in range(CADENAS):
        g = b.genes_cero()
        for _ in range(PASOS):
            h = b.acotar(O.mutar(g, rng, O.CONFIG))
            ok, m, p = b.validar(h, lim)
            total += 1
            if ok and presion and p["inercia"] >= b.validar(g, lim)[2]["inercia"]:
                continue
            if ok:
                g, acept = h, acept + 1
            else:
                k = m[0].split(" ")[0]
                motivos[k] = motivos.get(k, 0) + 1
        finales.append(g)
    filas = []
    for k, g in enumerate(finales):
        _, _, p = b.validar(g, lim)
        fila = dict(t_rel=p["t_max"] / b.prop["t_max"], I_rel=p["inercia"] / b.prop["inercia"],
                    r_t2=p["r_le"] / p["t_max"] ** 2, t05=p["t05"],
                    dc=p["c_max"] - b.prop["c_max"], fuera=envolvente(p),
                    genes=g.tolist())
        if k < MALLAR:
            fila["malla"] = bool(G.mallable(*b.contorno(g))[0])
        filas.append(fila)
    return dict(base=os.path.basename(ruta), juego=juego, presion=presion, aceptacion=acept / total,
                motivos=motivos, finales=filas)


def main(presion=False):
    rutas = [r for r in sorted(glob.glob(os.path.join(RAIZ, "profiles", "*"))) if "cilindro" not in r]
    with ProcessPoolExecutor(12) as ex:
        res = list(ex.map(correr, [(r, j, presion) for j in JUEGOS for r in rutas]))
    json.dump(dict(envolvente=ENVOLVENTE, resultados=res),
              open(os.path.join(AQUI, "exploracion%s.json" % ("_fino" if presion else "")), "w"),
              indent=1)

    print("| juego | aceptacion | t/t_base p5-p50-p95 | I/I_base p5 | dc p5..p95 | fuera UIUC | malla | rechazos |")
    print("|---|---|---|---|---|---|---|---|")
    for j in JUEGOS:
        rr = [r for r in res if r["juego"] == j]
        f = [x for r in rr for x in r["finales"]]
        t = np.percentile([x["t_rel"] for x in f], (5, 50, 95))
        dc = np.percentile([x["dc"] for x in f], (5, 95))
        fuera = {}
        for x in f:
            for k in x["fuera"]:
                fuera[k] = fuera.get(k, 0) + 1
        mm = [x["malla"] for x in f if "malla" in x]
        mot = {}
        for r in rr:
            for k, v in r["motivos"].items():
                mot[k] = mot.get(k, 0) + v
        tot = sum(mot.values()) or 1
        print("| %s | %.0f %% | %.2f-%.2f-%.2f | %.2f | %+.3f..%+.3f | %.0f %% %s | %d/%d | %s |" % (
            j, 100 * np.mean([r["aceptacion"] for r in rr]), *t,
            np.percentile([x["I_rel"] for x in f], 5), *dc,
            100 * np.mean([bool(x["fuera"]) for x in f]),
            {k: v for k, v in sorted(fuera.items(), key=lambda kv: -kv[1])},
            sum(mm), len(mm),
            {k: "%.0f%%" % (100 * v / tot) for k, v in sorted(mot.items(), key=lambda kv: -kv[1])}))


def figura(juego, presion=False):
    """Los extremos que el juego deja pasar, sobre su base: morro y perfil entero."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sufijo = "_fino" if presion else ""
    res = json.load(open(os.path.join(AQUI, "exploracion%s.json" % sufijo)))["resultados"]
    f = [(r["base"], x) for r in res if r["juego"] == juego for x in r["finales"]]
    casos = [("r/t^2 minimo", min(f, key=lambda e: e[1]["r_t2"])),
             ("t05 minimo", min(f, key=lambda e: e[1]["t05"])),
             ("mas fino", min(f, key=lambda e: e[1]["t_rel"])),
             ("mas grueso", max(f, key=lambda e: e[1]["t_rel"])),
             ("camber -", min(f, key=lambda e: e[1]["dc"])),
             ("camber +", max(f, key=lambda e: e[1]["dc"]))]
    fig, ax = plt.subplots(len(casos), 2, figsize=(13, 2.3 * len(casos)),
                           gridspec_kw=dict(width_ratios=(3, 1)))
    for k, (titulo, (nombre, x)) in enumerate(casos):
        b = G.Base(*M.leer_dat(os.path.join(RAIZ, "profiles", nombre)))
        for a in ax[k]:
            a.plot(*b.contorno(b.genes_cero()), "k--", lw=0.8)
            a.plot(*b.contorno(x["genes"]), "C3", lw=1.3)
            a.set_aspect("equal")
            a.grid(alpha=0.3)
        ax[k, 1].set_xlim(-0.01, 0.06)
        ax[k, 1].set_ylim(-0.035, 0.035)
        ax[k, 0].set_title("%s | %s: t/t_b %.2f  r/t2 %.2f  t05 %.2f  dc %+.3f" % (
            juego, titulo, x["t_rel"], x["r_t2"], x["t05"], x["dc"]), fontsize=9)
        ax[k, 0].set_ylabel(nombre, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(AQUI, "extremos_%s%s.png" % (juego, sufijo)), dpi=110)


if __name__ == "__main__":
    import sys
    fino = "--fino" in sys.argv
    args = [a for a in sys.argv[1:] if a != "--fino"]
    if args:
        figura(args[0], fino)
    else:
        main(fino)
