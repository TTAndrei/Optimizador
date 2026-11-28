"""Incompresible estacionario: `curvo.solver.Solver` con SA y Re_Gamma, parada por fuerzas."""
import numpy as np

from estudio import comun as K
from estudio.nucleo.esquema import Aviso, Bloque, Param

ID, NOMBRE, ICONO, ORDEN = "incompresible", "Incompresible", "flujo", 20
ICONO_NAV = "≈"
DESCRIPCION = ("Flujo incompresible (M < 0.2) sobre perfil o cuerpo: polares Cl, Cd, Cm y L/D con "
               "Spalart-Allmaras y transición Re_Gamma. Para cuando las fuerzas se asientan.")

TRANSICIONES = (("gamma_retheta", "Re_Gamma (γ-Reθ)"), ("none", "SA puro"))


def bloque_flujo(alfa=True):
    ps = [K.p_reynolds()]
    if alfa:
        ps.append(Param("alfa", "Ángulo de ataque", "f", 4.0,
                        "Se aplica inclinando la corriente, no la geometría: una malla sirve para la polar "
                        "entera. Lista de valores = polar repartida en las dos GPUs.\nCon suelo, 0 obligatorio.",
                        unidad="°", rango=(-90.0, 90.0), barrible=True))
    ps.append(Param("u_inf", "Velocidad de referencia", "f", 1.0,
                    "Módulo de la corriente libre en unidades adimensionales. nu = u_inf / Re.",
                    rango=(1e-6, 1e3), nivel="avanzado"))
    return Bloque("Flujo", tuple(ps), "Reynolds e incidencia.")


BLOQUE_TURBULENCIA = Bloque("Turbulencia y transición", (
    Param("turbulento", "Turbulencia (Spalart-Allmaras)", "b", True,
          "Modelo de turbulencia de una ecuacion. Sin el, laminar (solo Re bajos o validaciones)."),
    Param("transicion", "Modelo de transición", "c", "gamma_retheta",
          "SA puro es turbulento desde el borde de ataque: pone el L/D max del NACA 0012 a Re 1e5 en "
          "alfa=8 (XFOIL: 4). Re_Gamma (Langtry-Menter) lo pone en 4. Coste x1.64 y deja de ser "
          "estacionario: citar medias. Malla O y suelo: sin transición.",
          opciones=TRANSICIONES, visible_si={"turbulento": True}),
    Param("ncrit", "Ncrit (limpieza del flujo)", "f", 9.0,
          "El de XFOIL, pasado a Tu por Mack: Ncrit 9 = Tu 0.070 % (protocolo), Ncrit 5 = 0.371 %. "
          "Satura por encima de ~11.3.", rango=(0.5, 14.0),
          visible_si={"turbulento": True, "transicion": "gamma_retheta"}),
    Param("nu_tilde_inf", "ν̃ infinito", "f", 3.0,
          "Variable de SA en la corriente libre, en multiplos de nu.", rango=(0.0, 100.0),
          nivel="avanzado", visible_si={"turbulento": True}),
), "Protocolo: SA + Re_Gamma, Ncrit 9.")

BLOQUE_INTEGRACION = Bloque("Integración temporal", (
    Param("dt", "Paso de tiempo", "f", 2.5e-3,
          "2.5e-3 en todo el rango de Re (protocolo). El estacionario no depende del dt (0.01 % en Cl por "
          "mitad de dt).", unidad="c/U", rango=(1e-6, 0.1)),
    Param("bdf2", "Integración de 2.º orden (BDF2)", "b", False,
          "Segundo orden en el tiempo. Gana orden y pierde monotonia (pico 1.077). Para estacionarios no "
          "hace falta.", nivel="avanzado"),
    Param("correcciones", "Correcciones de velocidad por paso", "i", 1,
          "Pasadas de corrección diferida en momento. 1 basta marchando en el tiempo (medido: 1 y 2 dan el "
          "mismo error a seis decimales).", rango=(1, 20), nivel="avanzado"),
    Param("correcciones_p", "Correcciones de presión por paso", "i", 1,
          "Pasadas de corrección de términos cruzados en la proyeccion. 1 basta (oblicuidad p99 0.0065).",
          rango=(1, 20), nivel="avanzado"),
    Param("dt_rc", "dt de Rhie-Chow", "f", 2.5e-3,
          "dt de referencia fijo del término de Rhie-Chow: hace el estacionario independiente del dt.",
          rango=(1e-6, 0.1), nivel="avanzado"),
), "Paso temporal y correcciones.")

BLOQUE_AXISIM = Bloque("Axisimétrico", (
    Param("axisim", "Axisimétrico", "b", False,
          "Cuerpo de revolucion (esfera, fuselaje) sobre malla O con el eje en theta = 0. alfa = 0, sin "
          "cabeceo. Cd referido al area frontal.", nivel="avanzado"),
), "Solo malla O.")

BLOQUES = [
    K.p_geometria(),
    bloque_flujo(),
    BLOQUE_TURBULENCIA,
    *K.BLOQUES_MALLA,
    BLOQUE_INTEGRACION,
    BLOQUE_AXISIM,
    K.bloque_ejecucion(),
]
PRESETS = {
    "NACA 0012 · Re 1e5 · α 5 (v6)": {"perfil": "profiles/NACA_0012_sharp", "re": 1e5, "alfa": 5.0},
    "Polar NACA 0012 · α 0..12": {"perfil": "profiles/NACA_0012_sharp", "re": 1e5,
                                  "alfa": [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0]},
    "Cilindro (O) · Re 100 laminar": {"perfil": "profiles/cilindro_D1.dat", "topologia": "O", "re": 100.0,
                                      "alfa": 0.0, "turbulento": False, "n_sup": 400,
                                      "distancia_lejos": 30.0, "dn_pared": 2e-3, "tol_fuerzas": 0.0,
                                      "t_final": 100.0},
}
VISTAS = ("vel", "p", "nu_t", "gamma", "fuerzas")


def sugerir(p):
    from curvo import malla as M
    out = K.sugerir_malla(p)
    re = max(p["re"]) if isinstance(p.get("re"), list) else p.get("re")
    if re:
        out["dt"] = M.dt_para_re(float(re))
    if p.get("topologia") in ("O", "suelo"):
        out["transicion"] = "none"
    if p.get("topologia") == "suelo":
        out["alfa"] = 0.0
    if p.get("topologia") == "O" and p.get("axisim"):
        out.update(alfa=0.0)
    return out


def validar(p):
    a = K.avisos_malla(p) + K.avisos_ejecucion(p)
    topo = p.get("topologia")
    if topo in ("O", "suelo") and p.get("turbulento") and p.get("transicion") != "none":
        a.append(Aviso("error", "malla O o suelo: sin transición (usa SA puro)", "transicion"))
    if topo == "suelo" and p.get("alfa") not in (0, 0.0):
        a.append(Aviso("error", "con suelo alfa = 0: el suelo corre en x (gira la geometría)", "alfa"))
    if p.get("axisim") and topo != "O":
        a.append(Aviso("error", "axisimétrico solo sobre malla O", "axisim"))
    if p.get("axisim") and p.get("alfa") not in (0, 0.0):
        a.append(Aviso("error", "axisimétrico: alfa = 0", "alfa"))
    if p.get("backend") == "numpy":
        a.append(Aviso("info", "CPU: ~x16 más lento que la GPU; solo para mallas de prueba", "backend"))
    return a


def tu_inf(p):
    from curvo import transicion as tr
    return tr.tu_de_ncrit(p["ncrit"])


def kwargs_solver(p):
    return dict(nu=p["u_inf"] / p["re"], u_inf=p["u_inf"], alfa=p.get("alfa", 0.0), dt=p["dt"],
                xp=K.xp_de(p), dtype=np.dtype(p["dtype"]), bdf2=p["bdf2"], correcciones=p["correcciones"],
                correcciones_p=p["correcciones_p"], turbulento=p["turbulento"],
                nu_tilde_inf=p["nu_tilde_inf"],
                transicion=p["transicion"] if p["turbulento"] else "none", tu_inf=tu_inf(p),
                axisim=p.get("axisim", False), dt_rc=p["dt_rc"])


def preparar(p, carpeta, ev):
    ev.progreso(0.0, "generando malla")
    X, Y, info = K.generar_malla(p)
    q = K.calidad(X, Y, info)
    K.guardar_malla(carpeta, X, Y, info, q)
    if not q["valida"]:
        raise ValueError("malla no válida: " + "; ".join(q["fallos"]))
    for f in q.get("avisos", []):
        ev.aviso(f"malla: {f}", "info")
    ev.log(f"malla {X.shape}  {q.get('n_celdas')} celdas")
    return X, Y, info


def correr(p, carpeta, ev):
    from curvo.solver import Solver
    X, Y, info = preparar(p, carpeta, ev)
    ev.progreso(0.0, "preparando solver")
    s = Solver(X, Y, info, **kwargs_solver(p))
    return K.bucle_incompresible(s, p, carpeta, ev, X, Y, info)
