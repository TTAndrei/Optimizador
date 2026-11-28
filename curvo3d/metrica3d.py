r"""Geometria discreta de un bloque estructurado 3D, desde sus vertices.

Indices: celdas `(k, j, i)` de forma `(nk, ny, nx)`; vertices `(nk+1, ny+1, nx+1)`.
`i` = xi (a lo largo del perfil en una C, x en el fondo), `j` = eta (normal a la pared),
`k` = envergadura / theta / z. La terna (i, j, k) tiene que ser dextrogira en (x, y, z)
(volumenes > 0): una C 2D en x-y con J > 0 extruida hacia +z lo es.

Caras por direccion `d` (0 = i, 1 = j, 2 = k), con la forma de las celdas mas uno en el eje
de esa direccion:

- i: `(nk, ny, nx+1)`, separa `(k, j, i-1)` de `(k, j, i)`
- j: `(nk, ny+1, nx)`
- k: `(nk+1, ny, nx)`

El vector de area es **la mitad del producto de las diagonales** de la cara, `S = (c-a) x
(d-b) / 2`, orientado hacia el indice creciente. Es el area exacta del cuadrilatero bilineal,
asi que la suma de las seis caras de una celda es cero por construccion: la corriente libre
se conserva a redondeo (GCL), como las metricas por vertices del 2D (`curvo/metrica.py`).
Las caras degeneradas (el eje de un cuerpo de revolucion) salen con S = 0 solas.

Volumen por el teorema de la divergencia, `V = sum(S . x_cara) / 3`.

Difusion y Poisson (Jasak, sobre-relajado): `grad(f) . S = a (f_R - f_L) + grad(f)_cara . kv`
con `a = |S|^2 / (S . d)` y `kv = S - a d`, `d` el vector entre centros. La parte `a` va
implicita; `kv` es el termino no ortogonal, diferido. En las caras de frontera `d` va del
centro de la celda al de la cara; en el corte de estela, de la celda espejo a la propia.
"""

from __future__ import annotations

import numpy as np

EJES = (2, 1, 0)                       # eje del array de celdas de cada direccion i, j, k


def _sl(nd, eje, a, b=None):
    s = [slice(None)] * nd
    s[eje] = slice(a, b)
    return tuple(s)


class Metrica3D:
    """`X, Y, Z` vertices `(nk+1, ny+1, nx+1)` (numpy, float64). `corte` `(nk, nx)` bool:
    caras j=0 que son corte de estela (celda vecina = `(k, 0, nx-1-i)`). `periodico`: tupla
    de direcciones periodicas (0 = i, 2 = k): la ultima capa de vertices repite la primera."""

    def __init__(self, X, Y, Z, corte=None, periodico=()):
        xp = np
        self.X, self.Y, self.Z = X, Y, Z
        self.nk, self.ny, self.nx = (n - 1 for n in X.shape)
        self.periodico = tuple(periodico)
        P = np.stack([X, Y, Z], axis=-1)                       # (K, M, N, 3)
        self.corte = (np.zeros((self.nk, self.nx), bool) if corte is None
                      else np.asarray(corte, bool))

        # vertices de cada cara, en el orden que da S hacia el indice creciente
        a = P
        Si = 0.5 * np.cross(P[1:, 1:, :] - P[:-1, :-1, :], P[1:, :-1, :] - P[:-1, 1:, :])
        Sj = 0.5 * np.cross(P[1:, :, 1:] - P[:-1, :, :-1], P[:-1, :, 1:] - P[1:, :, :-1])
        Sk = 0.5 * np.cross(P[:, 1:, 1:] - P[:, :-1, :-1], P[:, 1:, :-1] - P[:, :-1, 1:])
        del a
        self.S = [Si, Sj, Sk]                                  # (..., 3)
        ci = 0.25 * (P[1:, 1:, :] + P[:-1, :-1, :] + P[1:, :-1, :] + P[:-1, 1:, :])
        cj = 0.25 * (P[1:, :, 1:] + P[:-1, :, :-1] + P[:-1, :, 1:] + P[1:, :, :-1])
        ck = 0.25 * (P[:, 1:, 1:] + P[:, :-1, :-1] + P[:, 1:, :-1] + P[:, :-1, 1:])
        self.cf = [ci, cj, ck]

        V = np.zeros((self.nk, self.ny, self.nx))
        for d, eje in enumerate(EJES):
            sx = (self.S[d] * self.cf[d]).sum(-1)
            V += sx[_sl(3, eje, 1)] - sx[_sl(3, eje, None, -1)]
        self.V = V / 3.0
        self.c = 0.125 * sum(P[a:a + self.nk, b:b + self.ny, e:e + self.nx]
                             for a in (0, 1) for b in (0, 1) for e in (0, 1))

        # d entre centros por cara y coeficientes a, kv
        self.a, self.kv = [], []
        for d, eje in enumerate(EJES):
            S, cf = self.S[d], self.cf[d]
            n = S.shape[eje]
            dv = np.empty_like(S)
            dv[_sl(4, eje, 1, n - 1)] = (self.c[_sl(4, eje, 1)] - self.c[_sl(4, eje, None, -1)])
            dv[_sl(4, eje, 0, 1)] = self.c[_sl(4, eje, 0, 1)] - cf[_sl(4, eje, 0, 1)]
            dv[_sl(4, eje, n - 1, n)] = cf[_sl(4, eje, n - 1, n)] - self.c[_sl(4, eje, n - 2, n - 1)]
            if d in self.periodico:
                # costura: la cara 0 y la n-1 son la misma, entre la ultima celda y la primera
                cosido = (self.c[_sl(4, eje, 0, 1)] - cf[_sl(4, eje, 0, 1)]
                          + cf[_sl(4, eje, n - 1, n)] - self.c[_sl(4, eje, n - 2, n - 1)])
                dv[_sl(4, eje, 0, 1)] = cosido
                dv[_sl(4, eje, n - 1, n)] = cosido
            if d == 1 and self.corte.any():
                espejo = self.c[:, 0, ::-1]                    # (nk, nx, 3)
                dc = self.c[:, 0] - espejo
                dv[:, 0] = np.where(self.corte[..., None], dc, dv[:, 0])
            SS = (S * S).sum(-1)
            Sd = (S * dv).sum(-1)
            a = np.where(SS > 0, SS / np.where(np.abs(Sd) > 1e-300, Sd, 1e-300), 0.0)
            self.a.append(a)
            self.kv.append(S - a[..., None] * dv)

        self.J = self.V                                        # alias del 2D

    def a_tipo(self, xp, dtype):
        """Copia en el dispositivo y tipo del solver de lo que usa el paso."""
        o = object.__new__(Metrica3D)
        o.__dict__.update(self.__dict__)
        o.xp = xp
        o.dtype = np.dtype(dtype)
        cv = lambda a: xp.asarray(a, dtype=dtype)              # noqa: E731
        o.S = [cv(s) for s in self.S]
        o.Sc = [[cv(s[..., q]) for q in range(3)] for s in self.S]   # componentes contiguas
        o.a = [cv(a) for a in self.a]
        o.kvc = [[cv(k[..., q]) for q in range(3)] for k in self.kv]
        o.V = o.J = cv(self.V)
        o.cc = [cv(self.c[..., q]) for q in range(3)]
        o.corte_d = xp.asarray(self.corte)
        o.hay_corte = bool(self.corte.any())
        o.kv = o.cf = None                                     # solo en CPU
        return o

    def jacobiano_min(self):
        return float(self.V.min())

    def gcl(self):
        """|sum_caras S| por celda / area tipica: debe ser redondeo."""
        r = np.zeros(self.V.shape + (3,))
        for d, eje in enumerate(EJES):
            r += self.S[d][_sl(4, eje, 1)] - self.S[d][_sl(4, eje, None, -1)]
        escala = np.cbrt(np.abs(self.V)) ** 2 + 1e-300
        return float((np.linalg.norm(r, axis=-1) / escala).max())
