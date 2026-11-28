r"""Geometria del GA: genotipo compacto sobre un perfil base, y sus restricciones.

El GA del cartesiano (`archivo/Sim_Cartesiano/scripts/RunGA.py`) mutaba las Y de los
puntos del .dat y luego reparaba: proyeccion a camber/espesor, mezcla de la
nariz con el padre (`le_puntos_preservar`), recorte y redondeo de la punta,
fallback "legacy". Dos fallos de fondo que esas reparaciones no tapaban:

- **cuspides**: el espesor se perturbaba de forma *aditiva*, asi que cerca del
  borde de ataque, donde `t ~ sqrt(x)` es pequeno, una perturbacion negativa lo
  aplasta en cuna. Y la mezcla con el padre devolvia la punta afilada a cada
  hijo. El historial acabo con radio de morro mediano 3e-4 c y el 100 % de las
  ultimas generaciones en pico.
- **rotacion**: el camber podia mover el TE (`te_camber_shift_std`), o sea
  girar el perfil y optimizar el angulo de ataque a escondidas.

Aqui el individuo es un vector corto de genes y el perfil se **construye**, no
se repara:

    t(x) = t_base(x) * exp(dt(x)) + (gap - gap_base * exp(dt(1))) * x
    c(x) = c_base(x) + dc(x),         dc(0) = dc(1) = 0

con `dt`, `dc` polinomios de Bernstein de grado `GRADO`. El factor multiplicativo
deja la ley `t ~ A sqrt(x)` del morro intacta salvo por la escala: una cuspide
no se puede escribir con estos genes. Bernstein y no splines por nodos: con 8
nodos libres los paseos de mutacion acababan con 4-5 inflexiones por cara
(jorobas, cinturas de avispa, morro en gancho), y Bernstein disminuye la
variacion y acota `|dt| <= max|coef|` sin rebote. La cuerda queda de (0, 0) a
(1, 0): el angulo de ataque es el que se pide.

Limites (`LIMITES`, validados en `validacion/v8_limites_ga/`): los
estructurales, relativos al base porque se optimiza una familia (un minimo
absoluto de espesor dio una banana gorda); los de forma, contra la envolvente
de 1642 perfiles UIUC, para que el morro no sea un pincho y la superficie no
ondule. Despues, la definitiva: `malla.calidad(...)["valida"]` en `mallable`.
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import splev, splprep
from scipy.special import comb

from curvo import malla as M

N_X = 201                      # rejilla coseno de camber y espesor
GRADO = 6                      # polinomios de Bernstein de dt y dc
N_CTRL = GRADO + 1

# genes: los N_CTRL coeficientes de dt, los interiores de dc (los extremos valen 0), gap
N_GENES = N_CTRL + (N_CTRL - 2) + 1
DT_MAX = 0.5                   # dt <= DT_MAX -> espesor hasta x1.65 del base
DT_MIN = -1.2                  # dt >= DT_MIN -> hasta x0.30 (NACA 0012 a 3.6 %); el suelo real es t_min
DC_MAX = 0.10                  # |dc| en cuerdas: camber hasta ~9.7 % c; 0.07 saturaba el GA; >~10 % no malla (J<=0)

X_LARGUERO_DEL = 0.15
X_LARGUERO_TRAS = 0.65

# Limites por defecto de `Base.validar`. Los relativos (f_*) van contra el base;
# los absolutos, contra la envolvente de 1642 perfiles UIUC (percentil en el
# comentario). Un 0 desactiva el limite.
LIMITES = dict(
    f_inercia=0.40,            # I >= f * I_base; I/t^3 casi constante -> t_max >~ 0.74 t_base
    f_area=0.0,                # redundante con la inercia: A/t_max = 0.66 +- 0.05 en UIUC
    f_cajon=0.50,              # t(x) >= f * t_base(x) entre largueros: sin cintura de avispa
    gap_min=2.5e-3,
    gap_max=0.9 * M.GAP_RECTA_MAX,
    r_le_min=2.0e-3,           # mallable (UIUC p1 = 1.7e-3)
    r_t2_min=0.38,             # r_le / t_max^2, morro romo (UIUC p5 = 0.385, p50 = 0.81)
    t05_min=0.39,              # t(0.05) / t_max: sin cuna detras de la punta (UIUC p1 = 0.39)
    infl_sup_max=2,            # inflexiones (o las del base si tiene mas): sin ondulaciones
    infl_inf_max=3,
    t_min=None,                # espesor maximo absoluto minimo en cuerdas; None = solo los relativos
    c_min=None,                # camber local minimo en cuerdas; None = libre, 0.0 = sin camber negativo
)


def _normalizar(px, py):
    """Selig antihorario, LE en el origen y TE (punto medio) en (1, 0)."""
    p = np.column_stack([px, py]).astype(float)
    area = 0.5 * np.sum(p[:-1, 0] * p[1:, 1] - p[1:, 0] * p[:-1, 1])
    if area < 0:
        p = p[::-1]
    le = p[np.argmin(p[:, 0])]
    d = 0.5 * (p[0] + p[-1]) - le
    c = np.hypot(*d)
    rot = np.array([[d[0], d[1]], [-d[1], d[0]]]) / c
    return (p - le) @ rot.T / c


def descomponer(px, py, n=N_X):
    """(x, camber, espesor) de un contorno Selig sobre la rejilla coseno.

    Pasa por un spline cubico del contorno entero antes de muestrear: con
    `np.interp` sobre los puntos del .dat un fichero grueso deja la punta
    linealizada en cuna (NACA_0012 de 33 puntos: radio 4.8e-3 frente a 1.4e-2).
    """
    p = _normalizar(px, py)
    tck, _ = splprep([p[:, 0], p[:, 1]], s=0.0, k=3)
    d = np.column_stack(splev(np.linspace(0.0, 1.0, 20001), tck))
    k = int(np.argmin(d[:, 0]))
    d = _normalizar(d[:, 0], d[:, 1])          # el LE del spline, no el del .dat
    sup, inf = d[:k + 1][::-1], d[k:]
    x = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n)))
    yu = np.interp(x, sup[:, 0], sup[:, 1])
    yl = np.interp(x, inf[:, 0], inf[:, 1])
    t = yu - yl
    t[0] = 0.0
    return x, 0.5 * (yu + yl), t


def propiedades(x, c, t):
    """Radio de morro, gap, area, inercia y espesor maximo de la seccion maciza."""
    s = (x > 0) & (x < 0.01)
    area = float(np.trapezoid(t, x))
    yn = float(np.trapezoid(t * c, x)) / area      # linea neutra
    inercia = float(np.trapezoid(t ** 3 / 12.0 + t * (c - yn) ** 2, x))
    return dict(r_le=float(np.sum(t[s] ** 2 * x[s]) / (8.0 * np.sum(x[s] ** 2))),
                gap=float(t[-1]), area=area, inercia=inercia,
                t_max=float(t.max()), x_t_max=float(x[np.argmax(t)]),
                c_max=float(c[np.argmax(np.abs(c))]),
                t05=float(np.interp(0.05, x, t) / t.max()),
                t80=float(np.interp(0.80, x, t) / t.max()))


def inflexiones(x, c, t, umbral=0.2):
    """Cambios de signo de y'' en extrados e intrados, en x de 0.02 a 0.95.

    `umbral` quita el ruido de los .dat: con 0.2 los UIUC reales tienen <= 1 en el
    extrados el 81 % y <= 2 el 91 %; en el intrados <= 2 el 73 % y <= 3 el 84 %.
    """
    m = (x > 0.02) & (x < 0.95)
    n = []
    for y in (c + 0.5 * t, c - 0.5 * t):
        d2 = np.gradient(np.gradient(y, x), x)[m]
        s = np.sign(d2[np.abs(d2) > umbral])
        n.append(int(np.sum(s[1:] != s[:-1])))
    return tuple(n)


class Base:
    """El perfil de partida y los limites que se derivan de el."""

    def __init__(self, px, py, nombre="base"):
        self.nombre = nombre
        self.x, self.c, self.t = descomponer(px, py)
        self.prop = propiedades(self.x, self.c, self.t)
        k = np.arange(N_CTRL)
        self.bernstein = comb(GRADO, k) * self.x[:, None] ** k * (1 - self.x[:, None]) ** (GRADO - k)
        self.infl = inflexiones(self.x, self.c, self.t)
        self.gap_ini = float(np.clip(self.prop["gap"], LIMITES["gap_min"], LIMITES["gap_max"]))

    def genes_cero(self):
        """El base, con el gap ya llevado al rango fabricable."""
        g = np.zeros(N_GENES)
        g[-1] = self.gap_ini
        return g

    def forma(self, genes):
        """genes -> (x, c, t)."""
        g = np.asarray(genes, dtype=float)
        dt = self.bernstein @ g[:N_CTRL]
        dc = self.bernstein[:, 1:-1] @ g[N_CTRL:2 * N_CTRL - 2]
        e = np.exp(dt)
        t = self.t * e + (g[-1] - self.prop["gap"] * e[-1]) * self.x   # t(1) = gap exacto
        return self.x, self.c + dc, t

    def contorno(self, genes):
        """genes -> (px, py) en orden Selig, listos para `malla.generar_c`."""
        x, c, t = self.forma(genes)
        px = np.concatenate([x[::-1], x[1:]])
        py = np.concatenate([(c + 0.5 * t)[::-1], (c - 0.5 * t)[1:]])
        return px, py

    def acotar(self, genes):
        """Lleva los genes a su caja. Las restricciones de verdad van en `validar`."""
        g = np.array(genes, dtype=float)
        g[:N_CTRL] = np.clip(g[:N_CTRL], DT_MIN, DT_MAX)
        g[N_CTRL:-1] = np.clip(g[N_CTRL:-1], -DC_MAX, DC_MAX)
        g[-1] = np.clip(g[-1], LIMITES["gap_min"], LIMITES["gap_max"])
        return g

    def validar(self, genes, lim=None):
        """`(ok, motivos, propiedades)` de las restricciones geometricas y estructurales."""
        L = LIMITES if lim is None else dict(LIMITES, **lim)
        x, c, t = self.forma(genes)
        p = propiedades(x, c, t)
        b = self.prop
        motivos = []
        if not np.all(np.isfinite(t)) or np.any(t[1:] <= 0.0):
            motivos.append("cruce de superficies")
            return False, motivos, p
        # los de forma, o los del base si ya es mas agudo: el base es aceptable por definicion
        p["r_t2"] = p["r_le"] / p["t_max"] ** 2
        if (p["r_le"] < min(L["r_le_min"], 0.98 * b["r_le"])
                or p["r_t2"] < min(L["r_t2_min"], 0.98 * b["r_le"] / b["t_max"] ** 2)):
            motivos.append("morro agudo r=%.2e r/t2=%.2f" % (p["r_le"], p["r_t2"]))
        if p["t05"] < min(L["t05_min"], 0.98 * b["t05"]):
            motivos.append("morro en cuna t05=%.2f" % p["t05"])
        if not L["gap_min"] - 1e-12 <= p["gap"] <= L["gap_max"] + 1e-12:
            motivos.append("gap %.2e fuera de [%.1e, %.1e]" % (p["gap"], L["gap_min"], L["gap_max"]))
        if p["inercia"] < L["f_inercia"] * b["inercia"]:
            motivos.append("inercia %.0f %% del base" % (100 * p["inercia"] / b["inercia"]))
        if L["t_min"] is not None and p["t_max"] < L["t_min"]:
            motivos.append("espesor %.3f bajo el minimo" % p["t_max"])
        if p["area"] < L["f_area"] * b["area"]:
            motivos.append("area %.0f %% del base" % (100 * p["area"] / b["area"]))
        p["infl"] = inflexiones(x, c, t)
        if (p["infl"][0] > max(L["infl_sup_max"], self.infl[0])
                or p["infl"][1] > max(L["infl_inf_max"], self.infl[1])):
            motivos.append("ondulado %d/%d inflexiones" % p["infl"])
        if L["c_min"] is not None and np.min(c) < L["c_min"] - 1e-12:
            motivos.append("camber %.3f bajo el minimo" % np.min(c))
        cajon = (x >= X_LARGUERO_DEL) & (x <= X_LARGUERO_TRAS)
        p["cajon_rel"] = float(np.min(t[cajon] / self.t[cajon]))
        if p["cajon_rel"] < L["f_cajon"]:
            motivos.append("cajon de largueros %.0f %% del base" % (100 * p["cajon_rel"]))
        return not motivos, motivos, p

def mallable(px, py, **kw_malla):
    """`(ok, X, Y, info, calidad)`: el filtro definitivo antes de gastar GPU."""
    try:
        X, Y, info = M.generar_c(px, py, **kw_malla)
    except Exception as exc:                    # el generador falla por geometria
        return False, None, None, None, {"fallos": [repr(exc)]}
    q = M.calidad(X, Y, perfil=info)
    ok = q["valida"] and info["te_modelo"] != "cola"
    if info["te_modelo"] == "cola":
        q["fallos"] = q["fallos"] + ["TE con cola de cierre"]
    return ok, X, Y, info, q


def guardar_dat(ruta, px, py, cabecera):
    with open(ruta, "w", encoding="utf-8") as f:
        f.write(cabecera.strip() + "\n")
        for a, b in zip(px, py):
            f.write("  %.7f  %.7f\n" % (a, b))
