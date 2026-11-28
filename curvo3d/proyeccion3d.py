r"""Proyeccion de los flujos de cara en un bloque 3D (mismo esquema que `curvo/proyeccion.py`).

Lo que transporta son los flujos de cara `F = u.S`. La correccion de cara usa la diferencia
compacta `p_R - p_L` (parte `a`) mas el termino no ortogonal; la de celda, Green-Gauss. Con
Rhie-Chow con `dt_rc` fijo, como el 2D en quimera: el tablero de `p` no se acumula.
"""

from __future__ import annotations

from . import conveccion3d as c3
from . import multigrid3d as mg3
from . import operadores3d as o3
from .metrica3d import EJES, _sl


def flujos_de_velocidad(m, u, bcs):
    """`u` = [u, v, w]; `bcs` sus fronteras. Media a la cara y producto por S."""
    out = []
    for d in range(3):
        f = None
        for q in range(3):
            t = o3.valores_en_caras(m, u[q], d, bcs[q]) * m.Sc[d][q]
            f = t if f is None else f + t
        out.append(f)
    return out


def flujos_de_presion(m, p, bc):
    """`grad(p).S` por cara: `a (p_R - p_L)` + no ortogonal (cero en caras de gradiente nulo)."""
    xp = m.xp
    g = o3.gradiente(m, p, bc)
    out = []
    for d, eje in enumerate(EJES):
        dif = o3.diferencias_en_caras(m, p, d, bc)
        gf = [o3.a_caras(m, gq, d, bc) for gq in g]
        X = gf[0] * m.kvc[d][0] + gf[1] * m.kvc[d][1] + gf[2] * m.kvc[d][2]
        n = dif.shape[eje]
        lo, hi = o3.LADOS[d]
        for cual, lado in ((0, lo), (1, hi)):
            if bc.get(lado) is None:
                sf = _sl(3, eje, 0, 1) if cual == 0 else _sl(3, eje, n - 1, n)
                if d == 1 and cual == 0 and m.hay_corte:
                    X[:, :1] = xp.where(m.corte_d[:, None, :], X[:, :1], 0.0)
                else:
                    X[sf] = 0.0
        out.append(m.a[d] * dif + X)
    return out


def sistema_presion(m, bc, grupos=None):
    """Poisson = operador de difusion con nu = 1 y sin conveccion."""
    xp = m.xp
    F0 = [xp.zeros_like(a) for a in m.a]
    M = c3.sistema(m, F0, 1.0, bc, xi=True, lineas_k=True, grupos=grupos)
    return M


def rhie_chow(m, F, p, gp, dt_rc, bc_p, bcs_cero):
    """Cambia en las caras interiores el gradiente de p promediado (el que arrastra la
    velocidad de celda) por el compacto."""
    gS = flujos_de_velocidad(m, gp, bcs_cero)
    Fp = flujos_de_presion(m, p, bc_p)
    out = []
    for d, eje in enumerate(EJES):
        corr = dt_rc * (gS[d] - Fp[d])
        n = corr.shape[eje]
        lo, hi = o3.LADOS[d]
        for cual, lado in ((0, lo), (1, hi)):
            if not o3._es_per(bcs_cero[0].get(lado)):
                sf = _sl(3, eje, 0, 1) if cual == 0 else _sl(3, eje, n - 1, n)
                if d == 1 and cual == 0 and m.hay_corte:
                    corr[:, :1] = corr[:, :1] * m.corte_d[:, None, :]
                else:
                    corr[sf] = 0.0
        out.append(F[d] + corr)
    return out


def proyectar(m, F, dt, bc_p, sis, niveles, M, fuente=None, fijos=None, phi0=None,
              fijo=None, valores_fijos=None, correcciones=1):
    """Hace solenoidales los flujos. Devuelve (F, phi, vciclos).

    `fijo`/`valores_fijos`: filas Dirichlet de la quimera (sis ya es el `fijar`)."""
    xp = m.xp
    div = o3.divergencia(F)
    if fuente is not None:
        div = div - fuente
    b0 = c3.b_frontera(M, bc_p) - div / dt
    if fijo is not None:
        b0 = xp.where(fijo, 0.0, b0) + sis.b_fijo(valores_fijos)
    phi = xp.zeros_like(m.V) if phi0 is None else phi0.copy()
    gastados = []
    for q in range(correcciones + 1):
        b = b0 + c3.diferida(m, phi, None, 1.0, bc_p, conv=False) if q > 0 or phi0 is not None else b0
        if fijo is not None and (q > 0 or phi0 is not None):
            b = xp.where(fijo, b0, b)
        sis.b = b
        phi, info = mg3.resolver_pcg(sis, phi, niveles=niveles,
                                     fijos=None if fijos is None else fijos[q])
        gastados.append(info["vciclos"])
    Fp = flujos_de_presion(m, phi, bc_p)
    return [F[d] - dt * Fp[d] for d in range(3)], phi, gastados
