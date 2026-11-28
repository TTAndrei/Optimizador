"""Paredes que se mueven o respiran: giro, soplado/succion y ventilador.

Todo devuelve `(u_w, v_w)` por cara de `j=0` (longitud `nx`), listo para
`Solver(..., pared=...)`. Las caras del corte de estela quedan a 0; el solver
no las mira. Las mascaras (`sel`) van sobre las caras de pared, en el orden de
`fuerzas.geometria_pared` (x, y, nx, ny, ds).

Ventilador = dos tramos con el mismo caudal: entra por `sel_in` y sale por
`sel_out`. La masa se conserva por construccion; la presion no hay que tocarla
(pared Neumann), asi que el `PoissonDirecto` no se refactoriza al cambiar Q.
"""
import numpy as np

from .fuerzas import _celdas_perfil, _host, geometria_pared


def _lleno(met, info, uc, vc):
    u, v = np.zeros(met.nx), np.zeros(met.nx)
    c = _celdas_perfil(info)
    u[c], v[c] = uc, vc
    return u, v


def giro(met, info, omega, centro):
    """Pared que gira a `omega` (rad/s, antihorario +) alrededor de `centro`."""
    g = geometria_pared(met, info)
    return _lleno(met, info, -omega * (g["y"] - centro[1]), omega * (g["x"] - centro[0]))


def normal(met, info, vn):
    """Velocidad normal por cara de pared; `vn > 0` sopla hacia el fluido."""
    g = geometria_pared(met, info)
    return _lleno(met, info, vn * g["nx"], vn * g["ny"])


def ventilador(met, info, sel_in, sel_out, Q):
    """Aspira `Q` (area/tiempo, por unidad de envergadura) por `sel_in` y lo sopla por `sel_out`."""
    g = geometria_pared(met, info)
    vn = np.zeros_like(g["ds"])
    vn[sel_in] = -Q / g["ds"][sel_in].sum()
    vn[sel_out] = Q / g["ds"][sel_out].sum()
    return normal(met, info, vn)


def caudal(met, info, pared, sel):
    """Caudal que sale de la pared hacia el fluido por las caras `sel`."""
    g = geometria_pared(met, info)
    c = _celdas_perfil(info)
    u, v = (_host(a)[c] for a in pared)
    return float(((u * g["nx"] + v * g["ny"]) * g["ds"])[sel].sum())


def presion_media(met, info, p, sel):
    """p media (ponderada por area) sobre las caras `sel`: el salto del ventilador."""
    g = geometria_pared(met, info)
    pw = _host(p[0])[_celdas_perfil(info)]
    return float((pw * g["ds"])[sel].sum() / g["ds"][sel].sum())


def bajo_el_cuerpo(met, info):
    """Mascara de celdas entre el suelo y el fondo del cuerpo (dentro de su largo en x)."""
    X0, Y0 = _host(met.X[0]), _host(met.Y[0])
    c = _celdas_perfil(info)
    xs, ys = X0[c.start:c.stop + 1], Y0[c.start:c.stop + 1]
    xc, yc = _host(met.xc), _host(met.yc)
    # fondo: el y mas bajo del contorno en cada x (rejilla fina, contorno cerrado)
    xr = np.linspace(xs.min(), xs.max(), 2000)
    yr = np.full_like(xr, np.inf)
    for a, b, ya, yb in zip(xs[:-1], xs[1:], ys[:-1], ys[1:]):
        lo, hi = min(a, b), max(a, b)
        k = (xr >= lo) & (xr <= hi)
        if hi > lo:
            yr[k] = np.minimum(yr[k], ya + (xr[k] - a) * (yb - ya) / (b - a))
    fondo = np.interp(xc, xr, yr, left=-np.inf, right=-np.inf)
    return (yc < fondo) & (xc > xs.min()) & (xc < xs.max())


def fuga_lateral(met, info, ancho, cd=0.6, p_lado=0.0, dp_min=0.005):
    """`fuente_masa` del Solver: el aire que entra (o sale) por los lados bajo el cuerpo.

    2D con ancho finito `ancho` (misma unidad que la malla): por cada lado entra
    cd*h*sqrt(2|dp|) por unidad de largo, con dp = p_lado - p; repartido en la
    seccion h*ancho da q = 2 cd sign(dp) sqrt(2|dp|) / ancho por unidad de volumen
    (no depende de h). `ancho = inf` es el 2D puro (q = 0). Modelo de orificio de
    los cascos tunel (Matveev, cuasi-2D con fuga lateral).
    La raiz se cambia por la recta que la corta en |dp| = dp_min (pendiente sqrt(2/dp_min),
    la maxima de la ley): fuera de ahi es la de orificio exacta. Una regularizacion suave
    en todo el rango (2dp/sqrt(2|dp|+2dp_min)) movia el Cl del F1 un 7 % entre dp_min 0.02
    y 0.1: bajo el fondo media fuga va con |dp| < 0.2. Rigida: `rigidez` es esa cota,
    constante; el Solver la mete implicita en el Poisson una sola vez. Con k por encima
    de la derivada real la linealizacion no puede pasarse (con la derivada de Newton
    recortada oscilaba en periodo 2 donde dp ~ 0) y en regimen q_ef -> q(p) exacto.
    shortcut: p_lado = p_inf fija y la misma para todo x; si la carga depende de la
    presion del costado, sacarla del campo 2D por encima del cuerpo.
    """
    m = bajo_el_cuerpo(met, info)
    c = 2.0 * cd / ancho
    estado = {"m": None}

    def _m(s):
        if estado["m"] is None:
            estado["m"] = s.xp.asarray(m)
        return estado["m"]

    def f(s):
        xp = s.xp
        dp = p_lado - s.p
        a = xp.abs(dp)
        ley = xp.where(a >= dp_min, xp.sign(dp) * xp.sqrt(2.0 * a), dp * np.sqrt(2.0 / dp_min))
        return xp.where(_m(s), c * ley, 0.0) * s.met.J

    def rigidez(s):
        return s.xp.where(_m(s), c * np.sqrt(2.0 / dp_min), 0.0) * s.met.J

    f.rigidez = rigidez
    f.mascara = m
    return f
