"""Multielemento con mallas solapadas (quimera): una lista de elementos que arma el usuario.

La primera fila es el principal (su malla C es el dominio entero); cada fila más es un elemento con su
propia malla C encima: perfil, posición, cuerda, calado y movimiento (fijo, por puntos t-ángulo o seno
alrededor de su bisagra). Mallado, quimera y fuerzas son los del caso validado `validacion/v22_drs/drs.py`
(v22 DRS, v24 NLR 7301), generalizados a N elementos.
"""
import importlib.util
import time

import numpy as np

from estudio import comun as K
from estudio.nucleo.eventos import submuestrear
from estudio.nucleo.esquema import Aviso, Bloque, Param

ID, NOMBRE, ICONO, ORDEN = "multielemento", "Multielemento", "multi", 35
ICONO_NAV = "⫽"
DESCRIPCION = ("Varios perfiles con mallas solapadas (quimera): alerones, flaps, slats, DRS. Tú armas la lista: "
               "cada elemento con su perfil, posición, malla y movimiento. RANS Spalart-Allmaras, incompresible.")
MOVS = (("fijo", "Fijo"), ("tabla", "Por puntos (t : ángulo)"), ("seno", "Oscila (seno)"))
MOVIL = {"mov": ("tabla", "seno")}
MARGEN = {True: (8.0, 18.0), False: (1.0, 1.5)}       # (alrededor, detrás) del principal / de un elemento

COLUMNAS = (
    Param("nombre", "Nombre", "s", "elemento", "Solo para reconocerlo en la lista y en los resultados."),
    Param("perfil", "Perfil", "perfil", "4412",
          "Cuatro cifras = NACA generado (p. ej. 4412). Si no, un fichero .dat Selig (lista o ruta)."),
    Param("invertir", "Invertir (boca abajo)", "b", False,
          "Refleja el perfil arriba-abajo antes de colocarlo: empuja hacia abajo, como un alerón de coche."),
    Param("x", "Posición x del borde de ataque", "f", 1.0,
          "Donde va el morro. En cuerdas del principal (morro del principal en 0, su borde de salida en 1).\n"
          "Un .dat ya colocado respecto al principal se usa tal cual con x = y = 0, cuerda 1, calado 0.",
          unidad="c", rango=(-10.0, 20.0)),
    Param("y", "Posición y del borde de ataque", "f", -0.05, "Positivo = hacia arriba.", unidad="c",
          rango=(-10.0, 10.0)),
    Param("cuerda", "Cuerda", "f", 0.3, "Relativa a la del principal (el principal tiene 1).", unidad="c",
          rango=(0.01, 5.0)),
    Param("angulo", "Ángulo de calado", "f", 15.0,
          "Giro alrededor de su morro. Positivo = el borde de salida BAJA (horario en pantalla), como un flap.",
          unidad="°", rango=(-90.0, 90.0)),
    Param("mov", "Movimiento", "c", "fijo",
          "Fijo: quieto donde está dibujado.\nPor puntos: giro respecto a lo dibujado en cada instante; entre dos "
          "puntos pasa con una rampa suave (velocidad cero en cada punto).\nSeno: oscila alrededor de lo "
          "dibujado.\nEl principal (fila 1) no se mueve.", opciones=MOVS),
    Param("bisagra", "Bisagra (sobre su cuerda)", "f", 0.95, "Eje de giro: 0 = morro, 1 = borde de salida.",
          rango=(-0.5, 1.5), visible_si=MOVIL),
    Param("puntos", "Puntos t : ángulo", "s", "0:0, 15:0, 25:25, 40:25, 50:0",
          "Pares tiempo [c/U] : giro [°], separados por comas. Positivo = el borde de salida baja. Antes del "
          "primero y después del último, quieto.\nEjemplo DRS: cerrado hasta 15, abre 25° hasta 25, abierto "
          "hasta 40, cierra hasta 50.", visible_si={"mov": "tabla"}),
    Param("amp", "Amplitud", "f", 5.0, "Giro máximo a cada lado.", unidad="°", rango=(0.0, 45.0),
          visible_si={"mov": "seno"}),
    Param("periodo", "Periodo", "f", 5.0, "Una oscilación completa.", unidad="c/U", rango=(0.05, 1e3),
          visible_si={"mov": "seno"}),
    Param("t0", "Empieza a oscilar en", "f", 15.0, "Hasta aquí quieto (deja asentar el flujo).", unidad="c/U",
          rango=(0.0, 1e3), visible_si={"mov": "seno"}),
    Param("margen", "Su malla: alrededor", "f", None,
          "Tamaño de su malla C hacia arriba, abajo y delante, en cuerdas DEL ELEMENTO. Vacío = automático "
          "(principal 8, resto 1). La del principal es el dominio entero; la de cada elemento tiene que caber "
          "dentro y no pisar la de otro elemento.", unidad="c elem.", rango=(0.1, 200.0), nivel="avanzado",
          opcional=True),
    Param("detras", "Su malla: detrás", "f", None,
          "Cuánto se alarga su malla tras el borde de salida, en cuerdas del elemento. Vacío = automático "
          "(principal 18, resto 1.5).", unidad="c elem.", rango=(0.1, 200.0), nivel="avanzado", opcional=True),
)


def fila(**kw):
    return {**{c.clave: c.defecto for c in COLUMNAS}, **kw}


SITIO_PRINCIPAL = dict(x=0.0, y=0.0, cuerda=1.0, angulo=0.0)     # también un .dat ya colocado


ELEMENTOS_DEFECTO = [fila(nombre="principal", perfil="6412", **SITIO_PRINCIPAL),
                     fila(nombre="flap", perfil="4412", x=0.99, y=-0.03, cuerda=0.4, angulo=20.0)]

BLOQUES = [
    Bloque("Elementos", (
        Param("elementos", "Elementos", "tabla", ELEMENTOS_DEFECTO,
              "Fila 1 = principal: su malla es el dominio, no se mueve y es la referencia (morro en 0, cuerda 1). "
              "Cada fila más = un elemento con su malla encima. Añade, duplica, quita o reordena con los botones.",
              columnas=COLUMNAS),
    ), "Arma el conjunto pieza a pieza. La vista previa enseña todas las mallas y los giros extremos."),
    Bloque("Flujo", (
        K.p_reynolds(1.5e6),
        Param("alfa", "Ángulo de ataque del conjunto", "f", 0.0,
              "Gira TODO el conjunto alrededor del morro del principal. Positivo = morro arriba (horario). Sin "
              "movimientos, una lista = polar en las dos GPUs.", unidad="°", rango=(-30.0, 30.0), barrible=True),
        Param("u_inf", "Velocidad de referencia", "f", 1.0, "Adimensional; dejar en 1.", rango=(1e-3, 1e3),
              nivel="avanzado"),
    ), "Re con la cuerda del principal; coeficientes con esa cuerda. SA siempre."),
    Bloque("Mallas", (
        Param("nivel", "Finura de todas las mallas", "f", 1.0,
              "1 = 256 puntos sobre cada perfil, 64 en la estela, crecimiento 1.12. La 1.ª celda sale del Re de "
              "cada elemento (y+ < 1). v24: 0.67 / 1 / 1.5 cambian Cl < 1 %.", rango=(0.3, 3.0)),
        Param("umbral", "Re-corte de mallas cada", "f", 0.05,
              "Grados de giro de un elemento entre dos recálculos del solape (agujeros e interpolación).",
              unidad="°", rango=(0.001, 5.0), nivel="avanzado"),
    ), "Todas con la misma escala de puntos."),
    Bloque("Ejecución", (
        Param("dt", "Paso de tiempo", "f", 2.5e-3, "Protocolo 2.5e-3 c/U.", unidad="c/U", rango=(1e-6, 0.1)),
        *K.bloque_ejecucion(t_final=40.0, tol=1e-3).params,
    ), "Duración, parada y recursos."),
]

# Ejemplos: solo rellenan la lista, todo se puede cambiar después. El DRS es la geometría v22 (hueco 0.015 y
# solape 0.01 dan y = 0.021864...) escrita ya invertida: por eso alfa -4 y calado -30.
PRESETS = {
    "DRS que abre y cierra (v22)": {
        "elementos": [fila(nombre="principal", perfil="6412", invertir=True, **SITIO_PRINCIPAL),
                      fila(nombre="flap DRS", perfil="4412", invertir=True, x=0.99, y=0.02186414795162989,
                           cuerda=0.45, angulo=-30.0, mov="tabla", bisagra=0.95,
                           puntos="0:0, 15:0, 25:25, 40:25, 50:0")],
        "re": 1.5e6, "alfa": -4.0, "t_final": 65.0, "tol_fuerzas": 0.0},
    "NLR 7301 + flap · α 6° (v24)": {
        "elementos": [fila(nombre="ala", perfil="cuerpos/multielemento/nlr7301_ala.dat", **SITIO_PRINCIPAL),
                      fila(nombre="flap", perfil="cuerpos/multielemento/nlr7301_flap.dat", **SITIO_PRINCIPAL)],
        "re": 2.51e6, "alfa": 6.0, "t_final": 40.0, "tol_fuerzas": 1e-3},
    "Flap que oscila ±5°": {
        "elementos": [fila(nombre="principal", perfil="6412", **SITIO_PRINCIPAL),
                      fila(nombre="flap", perfil="4412", x=0.99, y=-0.03, cuerda=0.4, angulo=20.0, mov="seno")],
        "re": 1e6, "alfa": 2.0, "t_final": 45.0, "tol_fuerzas": 0.0},
}
VISTAS = ("vel", "p", "nu_t")
GRAFICAS = (("t", "Cl"), ("t", "Cd"), ("mov", "Cl"), ("t", "Cl_e2"))
CLAVES_PREVIA = ["elementos", "alfa", "nivel", "re"]


def puntos(texto):
    """'0:0, 15:0, 25:25' -> [(0, 0), (15, 0), (25, 25)]; ValueError si no se entiende."""
    pts = [tuple(float(v) for v in par.split(":")) for par in str(texto).replace(";", ",").split(",") if par.strip()]
    if not pts or any(len(q) != 2 for q in pts):
        raise ValueError("formato t:ángulo, t:ángulo, ...")
    if any(b[0] <= a[0] for a, b in zip(pts, pts[1:])):
        raise ValueError("los tiempos tienen que ir creciendo")
    return pts


def ley(e):
    from curvo import cabeceo
    if e["mov"] == "tabla":
        return cabeceo.tabla(puntos(e["puntos"]))
    if e["mov"] == "seno":
        return cabeceo.seno(0.0, e["amp"], 1.0 / e["periodo"], t0=e["t0"])
    return None


def extremos(e):
    """Giros (respecto a lo dibujado) más extremos del movimiento."""
    if e["mov"] == "tabla":
        a = [q[1] for q in puntos(e["puntos"])]
        return min(a), max(a)
    if e["mov"] == "seno":
        return -e["amp"], e["amp"]
    return 0.0, 0.0


def fin_movimiento(p):
    t = 0.0
    for e in p["elementos"][1:]:
        if e["mov"] == "tabla":
            t = max(t, puntos(e["puntos"])[-1][0] + 15.0)
        elif e["mov"] == "seno":
            t = max(t, e["t0"] + 3 * e["periodo"])
    return t


def sugerir(p):
    from curvo import malla as M
    re = max(p["re"]) if isinstance(p.get("re"), list) else p.get("re", 1.5e6)
    out = {"dtype": M.precision_para_re(re), "dt": float(M.dt_para_re(re))}
    try:
        t = fin_movimiento(p)
    except (ValueError, KeyError, TypeError):
        return out
    out.update(dict(tol_fuerzas=0.0, t_final=t) if t else dict(tol_fuerzas=1e-3, t_final=40.0))
    return out


def es_naca(perfil):
    return str(perfil).isdigit() and len(str(perfil)) == 4


def validar(p):
    a = K.avisos_ejecucion(p)
    els = p["elementos"]
    if len(els) < 2:
        a.append(Aviso("error", "hacen falta al menos 2 elementos (principal + 1)", "elementos"))
    pr = els[0]
    if pr["mov"] != "fijo":
        a.append(Aviso("error", "fila 1 (principal): no se mueve; para mover el conjunto usa Incompresible móvil",
                       "elementos"))
    if pr["x"] or pr["y"] or pr["cuerda"] != 1:
        a.append(Aviso("error", "fila 1 (principal): es la referencia, morro en (0, 0) y cuerda 1", "elementos"))
    movil = False
    for n, e in enumerate(els, 1):
        quien = f"fila {n} ({e['nombre']})"
        if not es_naca(e["perfil"]):
            try:
                K.ruta_geometria(e["perfil"])
            except FileNotFoundError:
                a.append(Aviso("error", f"{quien}: perfil = 4 cifras NACA o un fichero que exista", "elementos"))
        if n == 1 or e["mov"] == "fijo":
            continue
        movil = True
        if e["mov"] == "tabla":
            try:
                pts = puntos(e["puntos"])
            except ValueError as err:
                a.append(Aviso("error", f"{quien}: {err}", "elementos"))
                continue
            vel = max([abs(b[1] - c[1]) / (b[0] - c[0]) for c, b in zip(pts, pts[1:])] or [0.0])
            fin = pts[-1][0]
        else:
            vel, fin = 2 * np.pi * e["amp"] / e["periodo"], e["t0"] + e["periodo"]
        if vel > 25.0:
            a.append(Aviso("aviso", f"{quien}: gira a {vel:.0f}°/(c/U) de media, >10 veces lo validado (v22: "
                                    "2.5°/(c/U)); muy rápido puede divergir", "elementos"))
        if p["t_final"] < fin - 1e-9:
            a.append(Aviso("aviso", "la duración no cubre el movimiento (pulsa sugerido)", "t_final"))
    if movil:
        if p.get("tol_fuerzas"):
            a.append(Aviso("aviso", "con elementos en movimiento las fuerzas no se asientan: parada = 0",
                           "tol_fuerzas"))
        if isinstance(p.get("alfa"), list) or isinstance(p.get("re"), list):
            a.append(Aviso("error", "con movimiento no hay barridos", "alfa"))
    return a


# ---------------------------------------------------------------- geometría y mallas
def _drs():
    ruta = K.RAIZ / "validacion" / "v22_drs" / "drs.py"
    spec = importlib.util.spec_from_file_location("_drs_v22", ruta)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _perfil(e, D):
    from curvo import malla as M
    x, y = D.naca(str(e["perfil"]), 0.0) if es_naca(e["perfil"]) else M.leer_dat(str(K.ruta_geometria(e["perfil"])))
    x, y = np.asarray(x, float), np.asarray(y, float)
    if e["invertir"]:
        x, y = x[::-1], -y[::-1]              # reflejo y vuelta al sentido antihorario
    return x, y


def _horario(x, y, P, grados):
    from curvo.chimera import girar
    return girar(x, y, P, -np.radians(grados))


def geometria(p, D):
    """[(x, y)] de cada elemento colocado y girado alfa, y la bisagra de cada uno."""
    cuerpos, bisagras = [], []
    for e in p["elementos"]:
        x, y = _perfil(e, D)
        x, y = _horario(e["cuerda"] * x, e["cuerda"] * y, (0.0, 0.0), e["angulo"])
        cuerpos.append(_horario(x + e["x"], y + e["y"], (0.0, 0.0), p["alfa"]))
    for (x, y), e in zip(cuerpos, p["elementos"]):
        le = D._morro(x, y)
        te = np.array([0.5 * (x[0] + x[-1]), 0.5 * (y[0] + y[-1])])
        b = (1 - e["bisagra"]) * np.array([x[le], y[le]]) + e["bisagra"] * te
        bisagras.append((float(b[0]), float(b[1])))
    return cuerpos, bisagras


def mallas(p, D):
    """Fondo (C del principal) y una C por elemento, mallada con su cuerda en x y luego girada (v22)."""
    from curvo import malla as M
    from curvo.chimera import girar
    cuerpos, bisagras = geometria(p, D)
    r = float(p["nivel"])
    base = dict(n_sup=int(256 * r), n_estela=int(64 * r), crecimiento=1.12 ** (1 / r))
    out = []
    for n, ((fx, fy), e) in enumerate(zip(cuerpos, p["elementos"])):
        lejos, detras = (e["margen"] or MARGEN[n == 0][0]), (e["detras"] or MARGEN[n == 0][1])
        if n == 0:
            out.append(M.generar_c(fx, fy, distancia_lejos=lejos, x_out=detras, **{**base, **M.malla_para_re(p["re"])}))
            continue
        le = D._morro(fx, fy)
        tx, ty = 0.5 * (fx[0] + fx[-1]), 0.5 * (fy[0] + fy[-1])
        cf, ang = np.hypot(tx - fx[le], ty - fy[le]), np.arctan2(ty - fy[le], tx - fx[le])
        x0, y0 = fx[le], fy[le]
        ux, uy = girar((fx - x0) / cf, (fy - y0) / cf, (0.0, 0.0), -ang)
        X, Y, i = M.generar_c(ux, uy, distancia_lejos=lejos, x_out=detras,
                              **{**base, **M.malla_para_re(p["re"] * cf)})
        X, Y = girar(cf * X, cf * Y, (0.0, 0.0), ang)
        out.append((x0 + X, y0 + Y, i))
    return out, cuerpos, bisagras


def solapes(ms):
    """Pares de filas (1 = principal) cuyas mallas de elemento se pisan: se reparten el hueco por distancia
    a la pared (cada celda la resuelve la malla con la pared más cerca)."""
    from matplotlib.path import Path
    bordes = [np.column_stack([np.r_[X[-1], X[::-1, -1], X[0, ::-1], X[:, 0]],
                               np.r_[Y[-1], Y[::-1, -1], Y[0, ::-1], Y[:, 0]]]) for X, Y, _ in ms[1:]]
    out = []
    for a in range(len(bordes)):
        for b in range(a + 1, len(bordes)):
            if Path(bordes[a]).contains_points(bordes[b]).any() or Path(bordes[b]).contains_points(bordes[a]).any():
                out.append((a + 2, b + 2))
    return out


def choques(cuerpos):
    """Pares de filas cuyos cuerpos se meten uno en otro (geometría imposible)."""
    from matplotlib.path import Path
    out = []
    for a in range(len(cuerpos)):
        for b in range(a + 1, len(cuerpos)):
            pa, pb = np.column_stack(cuerpos[a]), np.column_stack(cuerpos[b])
            if Path(pa).contains_points(pb).any() or Path(pb).contains_points(pa).any():
                out.append((a + 1, b + 1))
    return out


def previsualizar(p):
    """Malla de fondo, las de los elementos encima y, en discontinua, cada elemento en sus giros extremos."""
    from curvo import malla as M
    D = _drs()
    ms, cuerpos, bis = mallas(p, D)
    X0, Y0, i0 = ms[0]
    q = M.calidad(X0, Y0, perfil=i0)
    q = {**q, "fallos": list(q.get("fallos", [])), "avisos": list(q.get("avisos", []))}
    fantasmas = []
    for n, e in enumerate(p["elementos"][1:], 1):
        X, Y, i = ms[n]
        qk = M.calidad(X, Y, perfil=i)
        if not qk["valida"]:
            q["valida"] = False
            q["fallos"] += [f"fila {n + 1} ({e['nombre']}): {f}" for f in qk["fallos"]]
        q["n_celdas"] += qk["n_celdas"]
        lo, hi = extremos(e)
        fantasmas += [_horario(*cuerpos[n], bis[n], a) for a in (lo, hi) if a]
        if e["mov"] != "fijo":
            q["avisos"].append(f"{e['nombre']}: gira de {lo:+.1f}° a {hi:+.1f}° alrededor de "
                               f"({bis[n][0]:.3f}, {bis[n][1]:.3f})")
    for a, b in solapes(ms):
        q["avisos"].append(f"las mallas de las filas {a} y {b} se solapan: se reparten el hueco (manda la pared más cerca)")
    for a, b in choques(cuerpos):
        q["valida"] = False
        q["fallos"].append(f"los perfiles de las filas {a} y {b} se meten uno en otro: sepáralos")
    info = {**i0, "extra": cuerpos[1:], "mallas_extra": [(X, Y) for X, Y, _ in ms[1:]], "fantasmas": fantasmas}
    return X0, Y0, info, q


# ---------------------------------------------------------------- simulación
def vista(ch, t):
    """Campos para la vista en vivo: el fondo con NaN donde lo tapa otra malla y cada elemento encima,
    en ejes del fondo (girado y con la velocidad pasada a marco fijo si se mueve)."""
    from curvo.chimera import a_fondo
    out = []
    for g, x in enumerate(ch.s):
        c = K.campos_vivos(x)
        d, om = ch.giro(g, t)
        if d or om:
            u, v = (a.astype(float) for a in (x.campos()[k] for k in ("u", "v")))
            xf, yf = (a.reshape(u.shape) for a in ch.centros_en_fondo(g, t))
            c["vel"] = np.hypot(*a_fondo(u, v, xf, yf, x.pivote, d, om))
        X, Y = ch._al_fondo(g, *ch.XY[g], t)
        i0, i1 = x.info.get("perfil", (0, X.shape[1]))
        out.append((X, Y, c, ch.tipo[g], (X[0, i0:i1], Y[0, i0:i1])))
    # capas, de abajo arriba: fondo sin agujero, franjas (interpoladas, gruesas) de los elementos, el fondo
    # otra vez solo con sus activas y las activas de los elementos: una franja solo rellena huecos, nunca
    # tapa la zona fina de otra malla. El fondo va primero: X/Y/f_ de vivo.npz.
    def solo(c, m):
        return {k: np.where(m, a, np.nan) for k, a in c.items()}
    X, Y, c, tp, _ = out[0]
    return ([(X, Y, solo(c, tp < 2), None)] + [(X, Y, solo(c, tp == 1), None) for X, Y, c, tp, _ in out[1:]]
            + [(X, Y, solo(c, tp == 0), None)] + [(X, Y, solo(c, tp == 0), pared) for X, Y, c, tp, pared in out[1:]])


def fuerzas(ch, t, bis):
    """Como `drs.fuerzas` para N elementos: ejes del fondo, cuerda del principal (q = 1/2)."""
    from curvo import fuerzas as fz
    from curvo.chimera import girar
    from curvo.proyeccion import _host
    out, tot = {}, np.zeros(2)
    for g, x in enumerate(ch.s):
        f = fz.fuerzas(x.met, x.u, x.v, x.p, x.info, x.nu, x.u_inf, 0.0, bc=x.bc_u, bc_v=x.bc_v)
        F = f["F_presion"] + f["F_viscosa"]
        F = np.array(girar(F[0], F[1], (0.0, 0.0), -ch.giro(g, t)[0]))
        tot += F
        out[f"Cl_e{g + 1}"], out[f"Cd_e{g + 1}"] = F[1] / 0.5, F[0] / 0.5
        if g in ch.movil:                       # momento de bisagra (presión), + a encabritar
            piv = bis[g]
            c = fz._celdas_perfil(x.info)
            gw = fz.geometria_pared(x.met, x.info)
            pw = _host(x.p[0])[c]
            fx, fy = -pw * gw["nx"] * gw["ds"], -pw * gw["ny"] * gw["ds"]
            out[f"Cm_bisagra_e{g + 1}"] = float(((gw["y"] - piv[1]) * fx - (gw["x"] - piv[0]) * fy).sum() / 0.5)
    out["Cl"], out["Cd"] = tot[1] / 0.5, tot[0] / 0.5
    return out


def correr(p, carpeta, ev):
    from curvo import malla as M
    from curvo import fuerzas as fz
    from curvo.chimera import Chimera
    from curvo.convergencia import ParadaFuerzas
    from curvo.solver import Solver
    from estudio.nucleo.eventos import escribir_json
    D = _drs()
    els = p["elementos"]
    ev.progreso(0.0, "mallando")
    ms, cuerpos, bis = mallas(p, D)
    for (X, Y, i), e in zip(ms, els):
        q = M.calidad(X, Y, perfil=i)
        ev.log(f"{e['nombre']} {X.shape} válida {q['valida']}")
        if not q["valida"]:
            raise ValueError(f"malla de {e['nombre']} no válida: " + "; ".join(q["fallos"]))
    if choques(cuerpos):
        raise ValueError(f"perfiles que se meten uno en otro (filas): {choques(cuerpos)}")
    kw = dict(nu=p["u_inf"] / p["re"], dt=p["dt"], xp=K.xp_de(p), dtype=np.dtype(p["dtype"]), turbulento=True,
              presion_directa=True)
    solvers, leyes = [], {}
    for g, ((X, Y, i), e) in enumerate(zip(ms, els)):
        lg = ley(e) if g else None
        if lg is None:
            solvers.append(Solver(X, Y, i, **kw))
        else:
            leyes[g] = lg
            solvers.append(Solver(X, Y, i, cabeceo=lg, pivote=bis[g], **kw))
    guardar = {"X": ms[0][0], "Y": ms[0][1], "perfil": np.asarray(ms[0][2]["perfil"])}
    for g, (X, Y, i) in enumerate(ms[1:], 1):
        guardar.update({f"X{g}": X, f"Y{g}": Y, f"perfil{g}": np.asarray(i["perfil"])})
    np.savez_compressed(carpeta / "malla.npz", **guardar)
    ev.progreso(0.0, "montando la quimera")
    mover = bool(leyes)
    parada = None if mover or not p["tol_fuerzas"] else ParadaFuerzas(tol=p["tol_fuerzas"], min_t=p["min_t"])
    t_corte = (ev.punto[0].get("t_corte", 0.0) if ev.fase_guardada() == "multielemento" else 0.0)
    n0 = max(K.reanudar_solver(ev, "multielemento", solvers, parada), 0)   # antes de la quimera
    ch = Chimera(solvers, umbral=p["umbral"], t_corte=t_corte)
    fondo = solvers[0]
    g_mov = next(iter(leyes), None)
    pasos = int(round(p["t_final"] / p["dt"]))
    t0, motivo = time.time(), "tope"
    for n in range(n0, pasos):
        if ev.toca_guardar():
            ev.guardar(meta={"fase": "multielemento", "k": n, "t_corte": ch.t_corte},
                       **{f"s{g}": x.estado() for g, x in enumerate(solvers)})
        ch.paso()
        t = fondo.paso_n * p["dt"]
        if p["cada_campo"] and ev.guardar_todo and (n + 1) % p["cada_campo"] == 0:    # fotogramas: scripts/video_vivo.py
            (carpeta / "fotogramas").mkdir(exist_ok=True)
            v = vista(ch, t)
            np.savez_compressed(carpeta / "fotogramas" / f"f_{n + 1:07d}.npz",
                                mov=leyes[g_mov](t)[0] if mover else 0.0, **submuestrear(*v[0][:3], t, piezas=v[1:]))
        if (n + 1) % p["cada_historia"] == 0 or n == pasos - 1:
            f = fuerzas(ch, t, bis)
            d = leyes[g_mov](t)[0] if mover else 0.0
            m = {"paso": n + 1, "t": t, "mov": d, **f, "pps": (n + 1 - n0) / (time.time() - t0),
                 "div_max": max(ch.desequilibrio())}     # solo celdas activas (fuera de franja y agujero)
            ev.metricas(**m)
            ev.progreso((n + 1) / pasos, f"t* {t:.2f}  giro {d:+.1f}°  Cl {m['Cl']:+.4f}  Cd {m['Cd']:.4f}")
            if ev.toca_campo():
                X0, Y0, c0, _ = (v := vista(ch, t))[0]
                ev.campo(X0, Y0, c0, t=t, piezas=v[1:])
            if not np.isfinite(m["Cl"]):
                motivo = "divergido"
                ev.aviso(f"divergido en t*={t:.3f}", "error")
                break
            if parada is not None and parada.anotar(t, m["Cl"], m["Cd"])["ok"]:
                motivo = "convergido"
                break
        if ev.parada_pedida():
            motivo = "parado"
            break
    h = ev.historia
    cola = [r for r in h if r["t"] >= h[-1]["t"] - (5.0 if mover else 0.25 * h[-1]["t"])] or h[-1:]
    yp = [D.y_mas(x) for x in ch.s]
    res = {"motivo": motivo, "t": h[-1]["t"] if h else 0.0, "segundos": time.time() - t0,
           **{c: float(np.mean([r[c] for r in cola])) for c in h[-1] if c not in ("paso", "t", "mov", "pps")},
           "y_mas_max": float(max(y.max() for y in yp)),
           **{f"y_mas_e{g + 1}": float(y.max()) for g, y in enumerate(yp)}, "desequilibrio": ch.desequilibrio(),
           "nombres": {f"e{g + 1}": e["nombre"] for g, e in enumerate(els)}}
    res["L_D"] = res["Cl"] / res["Cd"] if res["Cd"] else None
    if parada is not None:
        escribir_json(carpeta / "convergencia.json", parada.resumen())
    np.savez_compressed(carpeta / "historia.npz", columnas=np.array(list(h[0])) if h else np.array([]),
                        datos=np.array([[r.get(c, np.nan) for c in h[0]] for r in h], float) if h else np.zeros(0))
    X0, Y0, c0, _ = (v := vista(ch, res["t"]))[0]
    ev.campo(X0, Y0, c0, t=res["t"], final=True, piezas=v[1:])
    cpw = {}                                # Cp y y+ de pared por elemento (q = 1/2), ejes del fondo
    for g, (x, y) in enumerate(zip(ch.s, yp), 1):
        gp = fz.geometria_pared(x.met, x.info)
        cpw.update({f"x_e{g}": gp["x"], f"y_e{g}": gp["y"], f"y_mas_e{g}": fz._host(y),
                    f"cp_e{g}": fz._host(fz.coeficiente_de_presion(x.met, x.p, x.info, x.u_inf))})
    np.savez_compressed(carpeta / "cp_pared.npz", **cpw)
    if res["y_mas_max"] >= 1:
        ev.aviso(f"y+ max {res['y_mas_max']:.2f} >= 1: el caso NO vale (protocolo)")
    return res
