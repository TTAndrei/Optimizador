"""Cuerpo romo generico con difusor (tipo Ruhrmann-Zhang, cotas propias) -> difusor_tNN.dat.

Largo 1, alto H = 0.25, morro eliptico de 0.15, techo plano, trasera recta, fondo plano
y difusor de angulo THETA en el ultimo 30 %. y = 0 es el fondo (el hueco lo da caso_suelo).
Uso: python difusor.py 5 10 15 20
"""
import os, sys
import numpy as np
from fiat500 import contorno

H, A_MORRO, X_DIF = 0.25, 0.15, 0.70


def puntos(theta):
    t = np.linspace(0.0, np.pi / 2, 40)
    morro_ar = [(A_MORRO * (1 - np.cos(a)), H / 2 + H / 2 * np.sin(a)) for a in t][::-1]
    morro_ab = [(A_MORRO * (1 - np.cos(a)), H / 2 - H / 2 * np.sin(a)) for a in t]
    techo = [(x, H) for x in np.linspace(1.0, A_MORRO, 60, endpoint=False)]
    fondo = [(x, 0.0) for x in np.linspace(A_MORRO, X_DIF, 40)[1:]]
    tg = np.tan(np.radians(theta))
    dif = [(x, (x - X_DIF) * tg) for x in np.linspace(X_DIF, 1.0, 25)[1:]]
    return techo + morro_ar, morro_ab + fondo + dif


if __name__ == "__main__":
    for th in map(float, sys.argv[1:] or ["5", "10", "15", "20"]):
        ar, ab = puntos(th)
        p = contorno(arriba=ar, abajo=ab, L=1.0, r_esquina=0.01)
        ruta = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"difusor_t{int(th):02d}.dat")
        with open(ruta, "w") as f:
            f.write(f"Cuerpo romo con difusor de {th:g} grados, largo 1, alto {H}\n")
            f.writelines(f"{x:.6f} {y:.6f}\n" for x, y in p)
        print(ruta, len(p), "puntos, y min", p[:, 1].min().round(5))
