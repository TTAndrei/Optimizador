"""Incompresible con movimiento: cabeceo prescrito, pared activa (giro, soplado, ventilador con fuga
lateral sobre suelo movil). El flap movil (DRS) esta en `multielemento`."""
import time

import numpy as np

from estudio import comun as K
from estudio.modulos import incompresible as INC
from estudio.nucleo.esquema import Aviso, Bloque, Param

ID, NOMBRE, ICONO, ORDEN = "incompresible_movil", "Incompresible móvil", "movil", 30
ICONO_NAV = "↻"
DESCRIPCION = ("Incompresible con algo que se mueve: perfil que cabecea (rampa o seno, bucles Cl-α y "
               "Theodorsen), pared que gira, sopla o aspira, ventilador bajo un coche. "
               "El flap que abre y cierra (DRS) esta en Multielemento.")

MOVIMIENTOS = (("seno", "Cabeceo senoidal"), ("rampa", "Cabeceo en rampa"), ("giro", "Giro de la pared"),
               ("soplado", "Soplado / succión"), ("ventilador", "Ventilador + fuga (suelo)"))
CABECEO = ("seno", "rampa")


BLOQUE_MOVIMIENTO = Bloque("Movimiento", (
    Param("movimiento", "Qué se mueve", "c", "seno",
          "Cabeceo: el perfil gira alrededor del pivote con alfa(t) prescrito (malla C; el solver mete "
          "Coriolis y Euler). Giro/soplado: velocidad impuesta en la pared. Ventilador: aspira por el fondo "
          "y sopla por la trasera de un cuerpo sobre suelo.",
          opciones=MOVIMIENTOS),
    Param("k", "Frecuencia reducida k", "f", 0.1,
          "Seno: k = omega c / (2 U). Rampa: velocidad de cabeceo media reducida (a1 - a0) c / (2 U T). "
          "k < 0.05 casi estacionario; 0.1-0.2 histéresis clara; > 0.3 dominan masa añadida y estela.",
          rango=(1e-4, 5.0), visible_si={"movimiento": CABECEO}, barrible=True),
    Param("amplitud", "Amplitud de la oscilación (±)", "f", 2.0, "Seno: alfa = alfa0 + A sin(omega (t - t0)).", unidad="°",
          rango=(0.0, 45.0), visible_si={"movimiento": "seno"}, barrible=True),
    Param("alfa_final", "Ángulo al acabar la rampa", "f", 10.0, "Rampa: de alfa a este ángulo con perfil coseno "
          "(velocidad nula en los extremos: sin impulso de masa añadida).", unidad="°", rango=(-90.0, 90.0),
          visible_si={"movimiento": "rampa"}),
    Param("t0", "Tiempo quieto antes de moverse", "f", 8.0,
          "Tiempo quieto en alfa antes de moverse: asienta el caso estático (protocolo: >= 5).",
          unidad="c/U", rango=(0.0, 1e4), visible_si={"movimiento": CABECEO}),
    Param("pivote_x", "Eje de giro (x sobre la cuerda)", "f", 0.25, "Eje de giro sobre la cuerda (0.25 = c/4, donde se da el Cm).",
          unidad="c", rango=(-2.0, 3.0), nivel="avanzado", visible_si={"movimiento": CABECEO}),
    Param("omega", "Velocidad de giro", "f", 2.0,
          "Rad por unidad de tiempo convectivo, antihorario +. Cilindro de diametro 1: tasa de giro "
          "alfa_rot = omega R / U = omega / 2 (Magnus).", rango=(-100.0, 100.0),
          visible_si={"movimiento": "giro"}, barrible=True),
    Param("centro_x", "Centro de giro: x", "f", 0.5, "Punto alrededor del que gira la pared (cilindro de diametro 1 centrado en x 0.5).", unidad="c", rango=(-10.0, 10.0), nivel="avanzado",
          visible_si={"movimiento": "giro"}),
    Param("centro_y", "Centro de giro: y", "f", 0.0, "Ver el de x.", unidad="c", rango=(-10.0, 10.0), nivel="avanzado",
          visible_si={"movimiento": "giro"}),
    Param("vn", "Velocidad de soplado (+) o succión (−)", "f", 0.05,
          "Positiva sopla hacia el fluido, negativa aspira (succión de capa límite).", unidad="U∞",
          rango=(-2.0, 2.0), visible_si={"movimiento": "soplado"}, barrible=True),
    Param("x0", "Ranura: empieza en x", "f", 0.6, "Posición x donde empieza la ranura (0 = borde de ataque, 1 = borde de salida).", unidad="c", rango=(-10.0, 10.0),
          visible_si={"movimiento": ("soplado", "ventilador")}),
    Param("x1", "Ranura: acaba en x", "f", 0.7, "Posición x donde acaba la ranura (mayor que donde empieza).", unidad="c", rango=(-10.0, 10.0),
          visible_si={"movimiento": ("soplado", "ventilador")}),
    Param("lado", "Cara de la ranura", "c", "extrados", "Cara del perfil donde va la ranura.",
          opciones=(("extrados", "Extradós (arriba)"), ("intrados", "Intradós (abajo)"), ("ambas", "Ambas")),
          visible_si={"movimiento": "soplado"}),
    Param("dp0", "Ventilador: presión a caudal cero", "f", 0.5,
          "Curva del ventilador dp(Q) = dp0 (1 - (Q/Qmax)^2), en q∞. El punto de funcionamiento se ajusta "
          "cada 100 pasos con la dp que ve el ventilador.", rango=(0.0, 100.0),
          visible_si={"movimiento": "ventilador"}),
    Param("qmax", "Ventilador: caudal máximo", "f", 0.05, "Caudal a dp nula, area/tiempo por unidad de envergadura.",
          rango=(0.0, 10.0), visible_si={"movimiento": "ventilador"}),
    Param("fuga_ancho", "Fuga lateral: ancho", "f", None,
          "2.5D: el aire bajo el cuerpo se escapa por los lados (ancho del coche, en L). Vacío = sin fuga. "
          "Va implícita en la diagonal (la explícita revienta).", unidad="L", rango=(0.01, 100.0),
          visible_si={"movimiento": "ventilador"}, opcional=True),
    Param("fuga_cd", "Fuga lateral: Cd", "f", 0.6, "Coeficiente de descarga de la fuga.", rango=(0.0, 2.0),
          nivel="avanzado", visible_si={"movimiento": "ventilador"}),
), "Qué se mueve y cómo.")

BLOQUES = [
    BLOQUE_MOVIMIENTO,
    K.p_geometria(),
    INC.bloque_flujo(),
    INC.BLOQUE_TURBULENCIA,
    *K.BLOQUES_MALLA,
    INC.BLOQUE_INTEGRACION,
    K.bloque_ejecucion(t_final=60.0, tol=0.0),
]
PRESETS = {
    "NACA 0012 · seno α 4±2 · k 0.1": {"movimiento": "seno", "alfa": 4.0, "amplitud": 2.0, "k": 0.1, "t0": 8.0,
                                        "t_final": 50.0, "transicion": "none"},
    "NACA 0012 · rampa 0→10 · k 0.02 (v9)": {"movimiento": "rampa", "alfa": 0.0, "alfa_final": 10.0, "k": 0.02,
                                             "t0": 5.0, "t_final": 32.0, "transicion": "none"},
    "Cilindro que gira · Re 100": {"movimiento": "giro", "perfil": "profiles/cilindro_D1.dat", "topologia": "O",
                                   "re": 100.0, "alfa": 0.0, "turbulento": False, "omega": 2.0, "n_sup": 400,
                                   "distancia_lejos": 30.0, "dn_pared": 2e-3, "t_final": 100.0},
}
VISTAS = ("vel", "p", "nu_t")
GRAFICAS = (("t", "Cl"), ("t", "Cd"), ("mov", "Cl"))


def sugerir(p):
    out = INC.sugerir(p)
    mov = p.get("movimiento")
    if mov == "ventilador":
        out["topologia"] = "suelo"
    if mov in CABECEO:
        out["tol_fuerzas"] = 0.0
    if mov in CABECEO and p.get("k"):
        k = max(p["k"]) if isinstance(p["k"], list) else p["k"]
        if mov == "seno":   # 4 ciclos tras el reposo: el primero es transitorio
            out["t_final"] = round(p.get("t0", 8.0) + 4 * np.pi / k, 2)
        else:
            T = np.radians(abs(p["alfa_final"] - p["alfa"])) / (2 * k)
            out["t_final"] = round(p.get("t0", 5.0) + T + 5.0, 2)
    return out


def validar(p):
    mov = p["movimiento"]
    a = [x for x in INC.validar(p) if x.clave != "alfa" or mov != "ventilador"]
    topo = p["topologia"]
    if mov in CABECEO and topo != "C":
        a.append(Aviso("error", "cabeceo solo con malla C (O y suelo no giran)", "topologia"))
    if mov == "ventilador" and topo != "suelo":
        a.append(Aviso("error", "el ventilador va con topología suelo", "topologia"))
    if mov in ("soplado", "ventilador") and p["x1"] <= p["x0"]:
        a.append(Aviso("error", "la ranura necesita x1 > x0", "x1"))
    if mov in CABECEO and p.get("tol_fuerzas", 0) > 0:
        a.append(Aviso("aviso", "con cabeceo las fuerzas no se asientan: tol_fuerzas = 0", "tol_fuerzas"))
    if mov in CABECEO and p["dt"] > 2.5e-3 and p.get("k", 0.1) > 0.2:
        a.append(Aviso("aviso", "k alto con dt grande: < 200 pasos por ciclo", "dt"))
    return a


def ley_cabeceo(p):
    from curvo import cabeceo as cb
    if p["movimiento"] == "seno":
        return cb.seno(p["alfa"], p["amplitud"], p["k"] * p["u_inf"] / np.pi, p["t0"])
    T = np.radians(abs(p["alfa_final"] - p["alfa"])) / (2 * p["u_inf"] * p["k"])
    return cb.rampa(p["alfa"], p["alfa_final"], max(T, 1e-6), p["t0"])


def correr(p, carpeta, ev):
    from curvo import fuerzas as fz
    from curvo import pared_activa as pa
    from curvo.metrica import Metrica
    from curvo.solver import Solver
    X, Y, info = INC.preparar(p, carpeta, ev)
    kw = INC.kwargs_solver(p)
    mov = p["movimiento"]
    met0 = Metrica(X, Y, periodico=info.get("topologia") == "O")
    extra = al_paso = v = None
    if mov in CABECEO:
        ley = ley_cabeceo(p)
        kw.update(cabeceo=ley, pivote=(p["pivote_x"], 0.0))
        def extra(s):
            return {"mov": ley(s.paso_n * s.dt)[0]}
    elif mov == "giro":
        kw["pared"] = pa.giro(met0, info, p["omega"], (p["centro_x"], p["centro_y"]))
    elif mov == "soplado":
        g = fz.geometria_pared(met0, info)
        sel = (g["x"] >= p["x0"]) & (g["x"] <= p["x1"])
        if p["lado"] != "ambas":
            sel &= (g["ny"] > 0) if p["lado"] == "extrados" else (g["ny"] < 0)
        if not sel.any():
            raise ValueError("la ranura no cae sobre ninguna cara de pared")
        vn = np.where(sel, p["vn"], 0.0)
        kw["pared"] = pa.normal(met0, info, vn)
        ev.log(f"ranura: {int(sel.sum())} caras, {g['ds'][sel].sum():.4f} c")
    elif mov == "ventilador":
        g = fz.geometria_pared(met0, info)
        v = dict(sel_in=(g["ny"] < -0.7) & (g["x"] > p["x0"]) & (g["x"] < p["x1"]), sel_out=g["nx"] > 0.7,
                 Q=0.5 * p["qmax"], dp=0.0)
        if not v["sel_in"].any() or not v["sel_out"].any():
            raise ValueError("ventilador: sin caras de entrada (fondo entre x0 y x1) o de salida (trasera)")
        kw["pared"] = pa.ventilador(met0, info, v["sel_in"], v["sel_out"], v["Q"])
        if p.get("fuga_ancho"):
            kw["fuente_masa"] = pa.fuga_lateral(met0, info, p["fuga_ancho"], p["fuga_cd"])

        def al_paso(s, k):
            if (k + 1) % 100:
                return
            v["dp"] = (pa.presion_media(s.met, info, s.p, v["sel_out"]) - pa.presion_media(s.met, info, s.p, v["sel_in"]))
            q_c = p["qmax"] * np.sqrt(max(0.0, 1.0 - v["dp"] / p["dp0"])) if p["dp0"] > 0 else 0.0
            v["Q"] += 0.2 * (q_c - v["Q"])
            uw, vw = pa.ventilador(met0, info, v["sel_in"], v["sel_out"], v["Q"])
            s.pared[0][...] = s.xp.asarray(uw, dtype=s.dtype)
            s.pared[1][...] = s.xp.asarray(vw, dtype=s.dtype)

        def extra(s):
            return {"Q": v["Q"], "dp": v["dp"], "potencia": v["Q"] * v["dp"],
                    "Q_fuga": float(s.q.sum()) if s.q is not None else 0.0}
    ev.progreso(0.0, "preparando solver")
    s = Solver(X, Y, info, **kw)
    res = K.bucle_incompresible(s, p, carpeta, ev, X, Y, info, extra=extra, al_paso=al_paso, estado_extra=v)
    if mov == "seno":
        res.update(armonico(ev.historia, p))
    return res


def armonico(hist, p):
    """Ajuste del armonico fundamental del Cl en los ciclos completos tras el primero (vs Theodorsen)."""
    w = 2 * p["k"] * p["u_inf"]
    T = 2 * np.pi / w
    t = np.array([h["t"] for h in hist])
    cl = np.array([h["Cl"] for h in hist])
    n = int((t[-1] - p["t0"]) // T) if len(t) else 0
    if n < 2:
        return {}
    m = (t >= p["t0"] + T) & (t <= p["t0"] + n * T)
    x = w * (t[m] - p["t0"])
    A = np.stack([np.ones_like(x), np.cos(x), np.sin(x)], axis=1)
    c0, c1, c2 = np.linalg.lstsq(A, cl[m], rcond=None)[0]
    amp = complex(c2, c1)
    from scipy.special import hankel2
    k = p["k"]
    C = hankel2(1, k) / (hankel2(1, k) + 1j * hankel2(0, k))
    th = (np.pi * (1j * k - 0.5 * k * k) + 2 * np.pi * C * (1 + 1j * k)) * np.radians(p["amplitud"])
    return {"Cl_medio_ciclo": float(c0), "Cl_amplitud": abs(amp), "Cl_fase_grados": float(np.degrees(np.angle(amp))),
            "theodorsen_amplitud": float(abs(th)), "theodorsen_fase_grados": float(np.degrees(np.angle(th))),
            "ciclos_ajustados": n - 1}
