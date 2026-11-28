r"""Bateria de mallado: UIUC + historial del GA + NACA generados, TE en punta y recto.

Cada perfil se malla con la base real (`base_recta=True`, que por encima de
GAP_RECTA_MAX vuelve a la cola) y con la cola de cierre (`base_recta=False`) y se apunta DONDE falla: borde de salida,
morro o resto, por la posicion de las celdas con J<=0 y del minimo de
ortogonalidad de pared. Es la vara de medir de los cambios del generador.

    PYTHONPATH=. .venv/bin/python scripts/bateria_mallas.py [--limite-ga N] [--salida DIR]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import curvo.malla as M

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V7 = os.path.join(RAIZ, "validacion", "v7_mallado_te_recto")
VENTANA_TE = 16          # columnas desde el extremo del perfil que cuentan como TE
VENTANA_LE = 0.08        # fraccion de columnas del perfil a cada lado del LE


def normalizar(px, py):
    """Selig, LE en el origen, TE (punto medio) en (1, 0). None si no es un perfil."""
    p = np.column_stack([px, py]).astype(float)
    if not np.isfinite(p).all() or len(p) < 20:
        return None
    salto = np.hypot(*np.diff(p, axis=0).T)
    if salto.max() > 0.2 * (p[:, 0].max() - p[:, 0].min()):
        return None                              # multielemento o fichero roto
    area = 0.5 * np.sum(p[:-1, 0] * p[1:, 1] - p[1:, 0] * p[:-1, 1])
    if area < 0:                                 # Selig: extrados primero, antihorario
        p = p[::-1]
    le = p[np.argmin(p[:, 0])]
    te = 0.5 * (p[0] + p[-1])
    d = te - le
    c = np.hypot(*d)
    if c < 1e-9:
        return None
    rot = np.array([[d[0], d[1]], [-d[1], d[0]]]) / c
    q = (p - le) @ rot.T / c
    return q[:, 0], q[:, 1]


def naca(codigo, gap, n=161):
    """NACA 4 o 5 digitos (serie 230) con TE cerrado (0.1036) abierto a `gap` lineal en x."""
    b = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n)))
    t = int(codigo[-2:]) / 100.0
    yt = 5 * t * (0.2969 * np.sqrt(b) - 0.1260 * b - 0.3516 * b**2 + 0.2843 * b**3
                  - 0.1036 * b**4) + 0.5 * gap * b
    if len(codigo) == 4:
        m, pp = int(codigo[0]) / 100.0, int(codigo[1]) / 10.0
        yc = np.where(b < pp, m / max(pp, 1e-9)**2 * (2 * pp * b - b**2),
                      m / (1 - pp)**2 * (1 - 2 * pp + 2 * pp * b - b**2)) if m else 0 * b
        dy = np.where(b < pp, 2 * m / max(pp, 1e-9)**2 * (pp - b),
                      2 * m / (1 - pp)**2 * (pp - b)) if m else 0 * b
    else:                                        # 230xx: r = 0.2025, k1 = 15.957
        r, k1 = 0.2025, 15.957
        yc = np.where(b < r, k1 / 6 * (b**3 - 3 * r * b**2 + r**2 * (3 - r) * b),
                      k1 * r**3 / 6 * (1 - b))
        dy = np.where(b < r, k1 / 6 * (3 * b**2 - 6 * r * b + r**2 * (3 - r)),
                      -k1 * r**3 / 6)
    th = np.arctan(dy)
    xu, yu = b - yt * np.sin(th), yc + yt * np.cos(th)
    xl, yl = b + yt * np.sin(th), yc - yt * np.cos(th)
    return np.concatenate([xu[::-1], xl[1:]]), np.concatenate([yu[::-1], yl[1:]])


def cargar_casos(limite_ga):
    casos = []
    for ruta in sorted(glob.glob(os.path.join(RAIZ, "profiles", "*"))):
        if "cilindro" not in ruta:
            casos.append(("repo", os.path.basename(ruta), *M.leer_dat(ruta)))
    for ruta in sorted(glob.glob(os.path.join(V7, "uiuc", "*.dat"))):
        try:
            casos.append(("uiuc", os.path.basename(ruta), *M.leer_dat(ruta)))
        except (ValueError, UnicodeDecodeError) as exc:
            casos.append(("uiuc", os.path.basename(ruta), None, str(exc)))
    with open(os.path.join(RAIZ, "archivo", "Sim_Cartesiano", "aprendizaje_ML.jsonl"), encoding="utf-8") as f:
        for n, linea in enumerate(f):
            if limite_ga and n >= limite_ga:
                break
            p = np.asarray(json.loads(linea)["perfil"], float)
            casos.append(("ga", f"ga_{n}", p[:, 0], p[:, 1]))
    codigos = [f"{m}4{t:02d}" for m in (0, 2, 4, 6) for t in (6, 9, 12, 15, 18, 21)]
    codigos += [f"230{t:02d}" for t in (12, 15, 18)]
    for cod in codigos:
        for gap in (0.0, 5e-4, 1e-3, 2.5e-3, 5e-3, 1e-2):
            casos.append(("naca", f"naca{cod}_g{gap:g}", *naca(cod, gap)))
    return casos


def zona(i, info):
    i0, i1 = info["perfil"]
    if i < i0 + VENTANA_TE or i > i1 - 1 - VENTANA_TE:
        return "te"
    if abs(i - info["i_le"]) < VENTANA_LE * (i1 - i0):
        return "morro"
    return "resto"


def mallar(caso):
    familia, nombre, px, py = caso
    base = dict(familia=familia, nombre=nombre)
    if px is None:
        return [dict(base, variante=v, estado="lectura", motivo=py) for v in ("recto", "cola")]
    norm = normalizar(px, py)
    if norm is None:
        return [dict(base, variante=v, estado="descartado") for v in ("recto", "cola")]
    filas = []
    for variante, recta in (("recto", True), ("cola", False)):
        fila = dict(base, variante=variante)
        try:
            X, Y, info = M.generar_c(*norm, base_recta=recta)
            q = M.calidad(X, Y, perfil=info)
        except Exception as exc:                 # malla imposible: se cuenta, no se oculta
            filas.append(dict(fila, estado="excepcion", motivo=f"{type(exc).__name__}: {exc}"))
            continue
        malas = np.argwhere(M.jacobiano_de_esquina(X, Y) <= 0.0)
        i0, i1 = info["perfil"]
        ort0 = _ort_pared(X, Y)
        i_ort = i0 + int(np.argmin(ort0[i0:i1 - 1]))
        zonas = sorted({zona(int(i), info) for _, i in malas})
        fila.update(estado="buena" if q["buena"] else ("valida" if q["valida"] else "no"),
                    gap=info["gap_te"], romo=info["n_base"] > 0, te_modelo=info["te_modelo"], n_base=info["n_base"],
                    j_neg=int(len(malas)), zonas_j=zonas, ort_pared=float(ort0[i0:i1 - 1].min()),
                    zona_ort=zona(i_ort, info), fallos=q["fallos"], avisos=q["avisos"],
                    oblic99=q["oblicuidad_p99"], cola_rel=q["cola_rel"])
        filas.append(fila)
    return filas


def _ort_pared(X, Y):
    """Angulo de pared por columna (grados), como en `calidad()`."""
    a = np.stack([X[0, 1:] - X[0, :-1], Y[0, 1:] - Y[0, :-1]], -1)
    b = np.stack([X[1, :-1] - X[0, :-1], Y[1, :-1] - Y[0, :-1]], -1)
    c = np.abs((a * b).sum(-1)) / np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-30)
    return np.degrees(np.arccos(np.clip(c, 0.0, 1.0)))


def resumir(filas):
    tabla = defaultdict(lambda: defaultdict(int))
    for f in filas:
        if f["estado"] in ("lectura", "descartado"):
            tabla[(f["familia"], "-", f["variante"])][f["estado"]] += 1
            continue
        te = "recto" if f.get("romo") else "punta"
        k = tabla[(f["familia"], te, f["variante"])]
        k["n"] += 1
        k[f["estado"]] += 1
        if f["estado"] in ("no", "excepcion"):
            for z in f.get("zonas_j") or [f.get("zona_ort", "?")]:
                k["fallo_" + z] += 1
    print(f"{'familia':<6} {'TE':<6} {'variante':<7} {'n':>5} {'valida%':>8} {'buena%':>7}"
          f"  fallos por zona (te/morro/resto/exc)")
    for (fam, te, var), k in sorted(tabla.items()):
        if te == "-":
            print(f"{fam:<6} {'-':<6} {var:<7} lectura={k['lectura']} descartado={k['descartado']}")
            continue
        n = k["n"]
        print(f"{fam:<6} {te:<6} {var:<7} {n:5d} {100*(k['valida']+k['buena'])/n:8.1f} "
              f"{100*k['buena']/n:7.1f}  {k['fallo_te']}/{k['fallo_morro']}/{k['fallo_resto']}"
              f"/{k['excepcion']}")
    return {"|".join(k): dict(v) for k, v in tabla.items()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--limite-ga", type=int, default=0)
    ap.add_argument("--salida", default=V7)
    ap.add_argument("--etiqueta", default="base", help="sufijo del json de resultados")
    a = ap.parse_args(argv)
    t0 = time.time()
    casos = cargar_casos(a.limite_ga)
    with ProcessPoolExecutor() as ex:
        filas = [f for fs in ex.map(mallar, casos, chunksize=8) for f in fs]
    print(f"{len(casos)} perfiles, {len(filas)} mallas en {time.time() - t0:.0f} s\n")
    resumen = resumir(filas)
    os.makedirs(a.salida, exist_ok=True)
    with open(os.path.join(a.salida, f"bateria_{a.etiqueta}.json"), "w", encoding="utf-8") as f:
        json.dump(dict(resumen=resumen, filas=filas), f)


if __name__ == "__main__":
    main()
