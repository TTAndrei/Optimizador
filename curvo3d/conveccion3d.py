r"""Conveccion-difusion implicita de 7 puntos y su correccion diferida (bloque 3D).

Mismo esquema que `curvo/conveccion.py`: upwind de 1.er orden y la parte ortogonal de la
difusion (`a = |S|^2/(S.d)`) en la matriz -- M-matriz, diagonal dominante --; Van Leer y el
termino no ortogonal (`kv`, Jasak) en el lado derecho, evaluados sobre la iterada anterior.
`F` son los flujos de volumen de cara (`u.S`), positivos hacia el indice creciente.

shortcut: la correccion TVD se apaga en las dos caras junto a cada frontera y en el corte
(1.er orden ahi); el 2D si la lleva hasta la cara de salida. Subirlo si el orden importa.
"""

from __future__ import annotations

from . import operadores3d as o3
from .metrica3d import EJES, _sl
from .multigrid3d import Sistema3D

BARRIDOS = 3


def _tipos(bc):
    return {k: ("P" if o3._es_per(v) else "N" if v is None else "D") for k, v in bc.items()}


def _nu_caras(m, nu, d):
    xp = m.xp
    if not hasattr(nu, "shape"):
        return nu
    eje = EJES[d]
    f = xp.empty(m.a[d].shape, dtype=nu.dtype)
    n = f.shape[eje]
    f[_sl(3, eje, 1, n - 1)] = 0.5 * (nu[_sl(3, eje, None, -1)] + nu[_sl(3, eje, 1)])
    f[_sl(3, eje, 0, 1)] = nu[_sl(3, eje, 0, 1)]
    f[_sl(3, eje, n - 1, n)] = nu[_sl(3, eje, n - 2, n - 1)]
    if d == 1 and m.hay_corte:
        f[:, 0] = xp.where(m.corte_d, 0.5 * (nu[:, 0] + nu[:, 0, ::-1]), f[:, 0])
    return f


class Matriz:
    """Coeficientes del operador + lo necesario para el termino de frontera de cada campo."""


def sistema(m, F, nu, bc, xi=False, lineas_k=True, grupos=None):
    """Matriz de 7 puntos. `bc` da los **tipos** de cara (el diccionario de un campo); los
    valores Dirichlet de cada campo entran con `Matriz.b_frontera(bc_campo)`."""
    xp = m.xp
    tipos = _tipos(bc)
    cero = xp.zeros(m.V.shape, dtype=m.V.dtype)
    aP = cero.copy()
    a_lo, a_hi = [], []
    borde = []                                   # (lado, slab de celdas, coef Dirichlet)
    aC = None
    for d, eje in enumerate(EJES):
        D = _nu_caras(m, nu, d) * m.a[d]
        Fd = F[d]
        n = Fd.shape[eje]
        lo, hi = o3.LADOS[d]
        Dlo, Dhi = D[_sl(3, eje, None, -1)], D[_sl(3, eje, 1)]
        Flo, Fhi = Fd[_sl(3, eje, None, -1)], Fd[_sl(3, eje, 1)]
        alo = Dlo + xp.maximum(Flo, 0.0)
        ahi = Dhi + xp.maximum(-Fhi, 0.0)
        aP += Dlo + xp.maximum(-Flo, 0.0) + Dhi + xp.maximum(Fhi, 0.0)
        alo = alo.copy()
        ahi = ahi.copy()
        # caras de frontera: se deshace lo interior y se pone lo suyo
        for cual, lado in ((0, lo), (1, hi)):
            s = _sl(3, eje, 0, 1) if cual == 0 else _sl(3, eje, n - 2, n - 1)
            sf = _sl(3, eje, 0, 1) if cual == 0 else _sl(3, eje, n - 1, n)
            Db, Fb = D[sf], Fd[sf]
            sale = -Fb if cual == 0 else Fb               # flujo saliente de la celda
            t = tipos.get(lado, "N")
            if t == "P":
                continue                                  # vecino = la del otro extremo
            vecino = alo if cual == 0 else ahi
            if d == 1 and cual == 0 and m.hay_corte:
                # corte: interior hacia la celda espejo (aC); pared/frontera el resto
                cs = m.corte_d[:, None, :]
                aC = xp.where(m.corte_d, vecino[:, 0], 0.0)
                vecino[:, 0] = 0.0
                if t == "D":
                    borde.append((lado, s, xp.where(cs, 0.0, Db + xp.maximum(-sale, 0.0))))
                    continue
                aP[s] -= xp.where(cs, 0.0, Db)            # Neumann en lo que no es corte
                continue
            vecino[s] = 0.0
            if t == "D":
                borde.append((lado, s, Db + xp.maximum(-sale, 0.0)))
            else:
                # gradiente nulo: sin difusion; lo que entra por conveccion se lleva phi_P
                aP[s] -= Db + xp.maximum(-sale, 0.0) * 0.0
        a_lo.append(alo)
        a_hi.append(ahi)
    M = Matriz()
    M.coef = dict(aP=aP, aW=a_lo[0], aE=a_hi[0], aS=a_lo[1], aN=a_hi[1], aB=a_lo[2],
                  aT=a_hi[2], aC=aC)
    M.borde = borde
    M.xi, M.lineas_k, M.grupos = xi, lineas_k, grupos
    M.m = m
    return M


def b_frontera(M, bc):
    xp = M.m.xp
    b = xp.zeros(M.m.V.shape, dtype=M.m.V.dtype)
    for lado, s, coef in M.borde:
        v = bc.get(lado)
        if v is None or o3._es_per(v):
            continue
        b[s] += coef * xp.asarray(v, dtype=b.dtype)
    return b


def a_sistema(M, extra_diag=None, b=None):
    """`Sistema3D` con `aP + extra_diag` (tiempo, sumideros)."""
    c = dict(M.coef)
    aP = c.pop("aP")
    if extra_diag is not None:
        aP = aP + extra_diag
    aC = c.pop("aC")
    xp = M.m.xp
    b = xp.zeros_like(aP) if b is None else b
    return Sistema3D(aP, c["aW"], c["aE"], c["aS"], c["aN"], c["aB"], c["aT"], b, aC,
                     grupos=M.grupos, xi=M.xi, lineas_k=M.lineas_k)


def _vl(delta, Delta, xp):
    p = delta * Delta
    return xp.where(p > 0, p / xp.where(p > 0, delta + Delta, 1.0), 0.0)


def diferida(m, phi, F, nu, bc, conv=True):
    """Termino independiente de la correccion diferida: -div(TVD) + div(no ortogonal)."""
    xp = m.xp
    flujos = []
    g = o3.gradiente(m, phi, bc) if nu is not None else None
    for d, eje in enumerate(EJES):
        n = m.a[d].shape[eje]
        T = xp.zeros(m.a[d].shape, dtype=phi.dtype)
        if conv and n >= 5:
            L2 = phi[_sl(3, eje, 0, n - 4)]
            L = phi[_sl(3, eje, 1, n - 3)]
            R = phi[_sl(3, eje, 2, n - 2)]
            R2 = phi[_sl(3, eje, 3, n - 1)]
            Fi = F[d][_sl(3, eje, 2, n - 2)]
            c = xp.where(Fi > 0, _vl(L - L2, R - L, xp), _vl(R - R2, L - R, xp))
            T[_sl(3, eje, 2, n - 2)] = -Fi * c
        if g is not None:
            lo, hi = o3.LADOS[d]
            gf = [o3.a_caras(m, gq, d, bc) for gq in g]
            X = (gf[0] * m.kvc[d][0] + gf[1] * m.kvc[d][1] + gf[2] * m.kvc[d][2])
            X = X * _nu_caras(m, nu, d) if hasattr(nu, "shape") else X * nu
            for cual, lado in ((0, lo), (1, hi)):
                if bc.get(lado) is None:
                    sf = _sl(3, eje, 0, 1) if cual == 0 else _sl(3, eje, n - 1, n)
                    if d == 1 and cual == 0 and m.hay_corte:
                        X[:, :1] = xp.where(m.corte_d[:, None, :], X[:, :1], 0.0)
                    else:
                        X[sf] = 0.0
            T = T + X
        flujos.append(T)
    return o3.divergencia(flujos)


def avanzar(M, phi, F, nu, bc_campos, dt_V, fuente_V=None, sumidero_V=None,
            correcciones=1, fijos=None, niveles=None, sis=None):
    """Un paso implicito de uno o varios campos que comparten matriz.

    `phi` `(nc, nk, ny, nx)`; `bc_campos` uno por campo; `dt_V = V/dt` (diagonal de tiempo);
    `fuente_V` `(nc, ...)` ya multiplicada por V. Devuelve (phi_nuevo, info, sis, niveles)."""
    from . import multigrid3d as mg3
    xp = M.m.xp
    extra = dt_V if sumidero_V is None else dt_V + sumidero_V
    if sis is None:
        sis = a_sistema(M, extra, b=xp.zeros_like(phi))
    if niveles is None:
        niveles = mg3.jerarquia(sis)
    b0 = xp.stack([b_frontera(M, bc) for bc in bc_campos]) + dt_V * phi
    if fuente_V is not None:
        b0 = b0 + fuente_V
    x = phi.copy()
    gastados = []
    for q in range(correcciones + 1):
        sis.b = b0 + xp.stack([diferida(M.m, x[c], F, nu, bc_campos[c])
                               for c in range(phi.shape[0])])
        x, info = mg3.resolver(sis, x, niveles=niveles, pre=BARRIDOS, post=BARRIDOS,
                               fijos=None if fijos is None else fijos[q])
        gastados.append(info["vciclos"])
    return x, gastados, sis, niveles
