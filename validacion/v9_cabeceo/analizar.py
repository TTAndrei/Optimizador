r"""Numeros de los criterios del cabeceo a partir de lo volcado. No simula.

    PYTHONPATH=. .venv/bin/python validacion/v9_cabeceo/analizar.py

Escribe `analisis.json` y rehace las figuras de cada corrida.
"""

import glob
import json
import os
import sys

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(os.path.dirname(AQUI))
sys.path.insert(0, os.path.join(RAIZ, "scripts"))
import cabeceo_curvo as cc  # noqa: E402

POLAR = os.path.join(RAIZ, "archivo", "resultados_polares_curvo", "NACA_0012_sharp")


def hist(nombre):
    return dict(np.load(os.path.join(AQUI, nombre, "historia.npz")))


def resumen(nombre):
    return json.load(open(os.path.join(AQUI, nombre, "resumen.json")))


def en_alfa(h, a, t0, ancho=0.0):
    """Cl de la rampa al pasar por `a` (media en +-ancho grados si ancho > 0)."""
    m = h["t"] >= t0
    al, cl = h["alfa"][m], h["Cl"][m]
    if ancho > 0:
        return float(cl[np.abs(al - a) <= ancho].mean())
    return float(np.interp(a, al, cl))


def main():
    out = {}
    polar = {round(a): (cl, cd) for a, cl, cd in cc.leer_polar(POLAR)}

    # --- cuasiestatico laminar (config de la polar guardada) ---------------
    h = hist("rampa_k0002")
    lam = {}
    for a in (1, 2, 3, 4, 5, 6):
        fila = {"polar_t2": polar[a][0],
                "rampa_media_0.25": en_alfa(h, a, 5.0, 0.25)}
        e = os.path.join(AQUI, "estatico_a%d" % a)
        if os.path.isdir(e):
            he = hist("estatico_a%d" % a)
            m = he["t"] >= 8.0
            fila.update(estatico_media_8_20=float(he["Cl"][m].mean()),
                        estatico_std_8_20=float(he["Cl"][m].std()),
                        estatico_t2=float(np.interp(2.0, he["t"], he["Cl"])))
        lam[a] = fila
    out["cuasiestatico_laminar"] = lam

    # --- cuasiestatico SA -------------------------------------------------
    if os.path.isdir(os.path.join(AQUI, "sa_rampa_k0001")):
        h = hist("sa_rampa_k0001")
        k = resumen("sa_rampa_k0001")["args"]["k"]
        sa, est = {}, []
        for a in (2, 4, 6):
            he = hist("sa_estatico_a%d" % a)
            m = he["t"] >= he["t"][-1] - 2.0
            cl_e = float(he["Cl"][m].mean())
            deriva = float(abs(he["Cl"][-1] - he["Cl"][m][0]) / abs(cl_e))
            cl_r = en_alfa(h, a, 6.0)
            # Retraso de cuasiestatico: el cabeceo a c/4 suma k rad al angulo
            # efectivo (Theodorsen a frecuencia cero); se da tambien corregido.
            cl_r_corr = en_alfa(h, a - np.degrees(k), 6.0)
            sa[a] = {"estatico_2s_finales": cl_e, "deriva_2s": deriva,
                     "rampa": cl_r, "err_rampa": cl_r / cl_e - 1,
                     "rampa_en_alfa_menos_k": cl_r_corr,
                     "err_rampa_corr": cl_r_corr / cl_e - 1,
                     "polar_t2_laminar": polar[a][0]}
            est.append((a, cl_e))
        est = np.array(est)
        pend = np.polyfit(np.radians(est[:, 0]), est[:, 1], 1)
        out["cuasiestatico_sa"] = {"k": k, "puntos": sa,
                                   "pendiente_estatica_por_rad": pend[0],
                                   "cl0": pend[1]}

    # --- dinamico ---------------------------------------------------------
    r = resumen("seno_k01")
    h = hist("seno_k01")
    a = r["args"]
    f = a["k"] / (np.pi * r["cuerda"])
    w, T = 2 * np.pi * f, 1.0 / f
    ciclos = []
    for n in range(int((h["t"][-1] - a["t0"]) // T)):
        m = (h["t"] >= a["t0"] + n * T) & (h["t"] <= a["t0"] + (n + 1) * T)
        c0, cl1 = cc.armonico(h["t"][m], h["Cl"][m], a["t0"], w)
        H = cl1 / np.radians(a["A"])
        ciclos.append({"ciclo": n + 1, "Cl_medio": c0, "amplitud_por_rad": abs(H),
                       "fase_grados": float(np.degrees(np.angle(H)))})
    Ht, C = cc.theodorsen(a["k"])
    Ar = np.radians(a["A"])
    din = {"ciclos": ciclos, "teo_amplitud_por_rad": abs(Ht),
           "teo_fase_grados": float(np.degrees(np.angle(Ht))),
           "teo_area_lazo": float(-np.pi * abs(Ht) * Ar ** 2 * np.sin(np.angle(Ht))),
           "cfd_area_lazo": r["theodorsen"]["area_lazo"]}
    if "cuasiestatico_sa" in out:
        p = out["cuasiestatico_sa"]["pendiente_estatica_por_rad"]
        din["cfd_amplitud_sobre_pendiente_estatica"] = ciclos[-1]["amplitud_por_rad"] / p
        din["teo_amplitud_sobre_2pi"] = abs(Ht) / (2 * np.pi)
        # Theodorsen con la pendiente estatica viscosa en vez de 2 pi
        din["teo_con_pendiente_cfd"] = abs(Ht) * p / (2 * np.pi)
    out["dinamico"] = din

    # --- coste y tiempo de GPU --------------------------------------------
    cos = {n: resumen(n)["ms_por_paso_tras_200"] for n in
           ("coste_fijo_1", "coste_seno_1", "coste_fijo_2", "coste_seno_2")}
    out["coste_procesos_separados_ms"] = cos
    if os.path.exists(os.path.join(AQUI, "coste.json")):
        out["coste_intercalado"] = json.load(open(os.path.join(AQUI, "coste.json")))
    total = sum(json.load(open(f)).get("segundos_total", 0.0)
                for f in glob.glob(os.path.join(AQUI, "*", "resumen.json")))
    out["segundos_gpu_corridas"] = total

    json.dump(out, open(os.path.join(AQUI, "analisis.json"), "w"), indent=1,
              default=float)
    print(json.dumps(out, indent=1, default=float))

    # --- figuras ----------------------------------------------------------
    pol = cc.leer_polar(POLAR)
    for nombre, t0, est in (
            ("rampa_k0002", 5.0, ["estatico_a2", "estatico_a4", "estatico_a6"]),
            ("sa_rampa_k0001", 6.0, ["sa_estatico_a2", "sa_estatico_a4", "sa_estatico_a6"]),
            ("seno_k01", 8.0, [])):
        if not os.path.isdir(os.path.join(AQUI, nombre)):
            continue
        r = resumen(nombre)
        e = cc.leer_estaticos([os.path.join(AQUI, x) for x in est]) if est else None
        titulo = "%s  ley=%s  k=%g  Re=%.3g  %s" % (
            r["args"]["perfil"], r["args"]["ley"], r["args"]["k"], r["re"],
            "SA" if r["args"]["turbulento"] else "laminar")
        cc.figuras(os.path.join(AQUI, nombre), hist(nombre),
                   pol if nombre != "seno_k01" else None, e, titulo, t0)


if __name__ == "__main__":
    main()
