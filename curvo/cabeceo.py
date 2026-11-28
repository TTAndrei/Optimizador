r"""Leyes de cabeceo prescrito para `Solver(cabeceo=...)`.

Cada ley es una funcion `ley(t) -> (alfa, alfa_punto, alfa_2punto)`: el angulo en
grados (el mismo convenio que `Solver.alfa`, positivo a encabritar) y sus dos
derivadas en rad/s y rad/s^2. El solver necesita las tres: el angulo orienta la
corriente libre en ejes del perfil, la velocidad angular da Coriolis y la
frontera lejana, y la aceleracion angular el termino de Euler.

`t0` retrasa el movimiento: hasta ahi el perfil esta quieto en `a0`, que es
como se asienta el caso estatico antes de mover.
"""

from __future__ import annotations

import numpy as np

__all__ = ["rampa", "seno", "tabla"]


def rampa(a0, a1, T, t0=0.0):
    """De `a0` a `a1` grados en un tiempo `T`, con perfil coseno.

    `alfa = a0 + (a1 - a0) (1 - cos(pi s)) / 2`, `s = (t - t0) / T`: velocidad
    nula en los dos extremos, asi que no hay salto de alfa_punto que meta un
    impulso de masa anadida al arrancar o al parar.
    """
    d = np.radians(a1 - a0)

    def ley(t):
        s = (t - t0) / T
        if s <= 0.0:
            return float(a0), 0.0, 0.0
        if s >= 1.0:
            return float(a1), 0.0, 0.0
        w = np.pi / T
        return (a0 + (a1 - a0) * 0.5 * (1.0 - np.cos(np.pi * s)),
                0.5 * d * w * np.sin(np.pi * s),
                0.5 * d * w * w * np.cos(np.pi * s))
    return ley


def seno(a0, A, f, t0=0.0):
    """`alfa = a0 + A sin(2 pi f (t - t0))` grados, quieto en `a0` antes de `t0`."""
    w = 2.0 * np.pi * f
    Ar = np.radians(A)

    def ley(t):
        if t <= t0:
            return float(a0), 0.0, 0.0
        x = w * (t - t0)
        return (a0 + A * np.sin(x), Ar * w * np.cos(x), -Ar * w * w * np.sin(x))
    return ley


def tabla(puntos):
    """Por puntos [(t, alfa), ...] con t creciente: rampa coseno entre cada par, quieto fuera.

    Velocidad nula en cada punto (como `rampa`), asi que no hay saltos de alfa_punto.
    """
    puntos = sorted((float(t), float(a)) for t, a in puntos)
    tramos = [(t1, rampa(a0, a1, t1 - t0, t0=t0)) for (t0, a0), (t1, a1) in zip(puntos, puntos[1:]) if t1 > t0]

    def ley(t):
        for t1, r in tramos:
            if t < t1:
                return r(t)
        return float(puntos[-1][1]), 0.0, 0.0
    return ley
