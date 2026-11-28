r"""Operadores de volumenes finitos sobre un bloque 3D (`Metrica3D.a_tipo`).

Fronteras: un diccionario por campo con las seis caras del bloque
`i0, i1, j0, j1, k0, k1` (direccion 0 = i, 1 = j, 2 = k):

- `None`: gradiente nulo
- numero o array con la forma de la cara (o difundible a ella): Dirichlet
- `PER`: periodica (la cara 0 y la ultima son la misma)

El corte de estela vive en `j0` y manda sobre lo que diga el diccionario en sus caras:
la celda vecina de `(k, 0, i)` es `(k, 0, nx-1-i)`.
"""

from __future__ import annotations

from .metrica3d import EJES, _sl

PER = "per"
LADOS = (("i0", "i1"), ("j0", "j1"), ("k0", "k1"))


def _es_per(v):
    return isinstance(v, str) and v == PER


def _borde(phi, eje, cual):
    n = phi.shape[eje]
    return phi[_sl(phi.ndim, eje, 0, 1)] if cual == 0 else phi[_sl(phi.ndim, eje, n - 1, n)]


def _dir(v, ref, xp):
    """Valor Dirichlet: escalar o array difundible a la losa de la cara (p. ej. (nk, 1, nx)
    para j0)."""
    return xp.asarray(v, dtype=ref.dtype)


def valores_en_caras(m, phi, d, bc):
    """Valor de `phi` en las caras de la direccion `d` (media en las interiores)."""
    xp = m.xp
    eje = EJES[d]
    lo, hi = LADOS[d]
    f = xp.empty(m.a[d].shape, dtype=phi.dtype)
    n = f.shape[eje]
    f[_sl(3, eje, 1, n - 1)] = 0.5 * (phi[_sl(3, eje, None, -1)] + phi[_sl(3, eje, 1)])
    for cual, lado in ((0, lo), (1, hi)):
        s = _sl(3, eje, 0, 1) if cual == 0 else _sl(3, eje, n - 1, n)
        v = bc.get(lado)
        if _es_per(v):
            f[s] = 0.5 * (_borde(phi, eje, 0) + _borde(phi, eje, 1))
        elif v is None:
            f[s] = _borde(phi, eje, cual)
        else:
            f[s] = _dir(v, f[s], xp)
    if d == 1 and m.hay_corte:
        f[:, 0] = xp.where(m.corte_d, 0.5 * (phi[:, 0] + phi[:, 0, ::-1]), f[:, 0])
    return f


def diferencias_en_caras(m, phi, d, bc):
    """`phi_R - phi_L` por cara (0 en las de gradiente nulo)."""
    xp = m.xp
    eje = EJES[d]
    lo, hi = LADOS[d]
    f = xp.empty(m.a[d].shape, dtype=phi.dtype)
    n = f.shape[eje]
    f[_sl(3, eje, 1, n - 1)] = phi[_sl(3, eje, 1)] - phi[_sl(3, eje, None, -1)]
    for cual, lado in ((0, lo), (1, hi)):
        s = _sl(3, eje, 0, 1) if cual == 0 else _sl(3, eje, n - 1, n)
        v = bc.get(lado)
        if _es_per(v):
            f[s] = _borde(phi, eje, 0) - _borde(phi, eje, 1)
        elif v is None:
            f[s] = 0.0
        elif cual == 0:
            f[s] = _borde(phi, eje, 0) - _dir(v, f[s], xp)
        else:
            f[s] = _dir(v, f[s], xp) - _borde(phi, eje, 1)
    if d == 1 and m.hay_corte:
        f[:, 0] = xp.where(m.corte_d, phi[:, 0] - phi[:, 0, ::-1], f[:, 0])
    return f


def divergencia(F):
    """sum de flujos salientes por celda; `F` = [F_i, F_j, F_k] por cara."""
    out = None
    for d, eje in enumerate(EJES):
        t = F[d][_sl(3, eje, 1)] - F[d][_sl(3, eje, None, -1)]
        out = t if out is None else out + t
    return out


def gradiente(m, phi, bc):
    """Green-Gauss con el valor de cara de `valores_en_caras`. Devuelve [gx, gy, gz]."""
    g = [None, None, None]
    for d, eje in enumerate(EJES):
        f = valores_en_caras(m, phi, d, bc)
        for q in range(3):
            fs = f * m.Sc[d][q]
            t = fs[_sl(3, eje, 1)] - fs[_sl(3, eje, None, -1)]
            g[q] = t if g[q] is None else g[q] + t
    return [x / m.V for x in g]


def a_caras(m, g, d, bc_vec=None):
    """Media de un campo de celda a las caras de `d` (gradiente nulo en el borde salvo
    periodicas y corte). Para los terminos cruzados: no necesita condicion fisica."""
    lo, hi = LADOS[d]
    per = {} if bc_vec is None else {k: bc_vec[k] for k in (lo, hi) if _es_per(bc_vec.get(k))}
    return valores_en_caras(m, g, d, per)
