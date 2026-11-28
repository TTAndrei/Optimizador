"""Seccion longitudinal 2D APROXIMADA de un F1 de efecto suelo -> f1_seccion.dat (longitud = 1).

Sin alerones (van como casos aparte: un solo cuerpo por malla). Cotas a ojo sobre un coche
2022+: 5000 mm de morro a caja de cambios, alto ~950 mm, fondo plano a 40 mm del suelo con
difusor de ~13 grados en los ultimos 1100 mm. y = 0 es el suelo.
"""
import os
from fiat500 import contorno

L = 5000.0
ARRIBA = [(5000, 420), (4800, 520), (4300, 640), (3600, 820), (3000, 920), (2600, 950),
          (2200, 830), (1800, 640), (1000, 500), (300, 320), (60, 220), (0, 180)]
ABAJO = [(0, 180), (40, 130), (200, 100), (900, 60), (1300, 44), (1500, 40), (2000, 40), (2500, 40), (3000, 40), (3500, 40), (3800, 44),
         (4000, 60), (4300, 110),
         (4700, 210), (5000, 300)]

if __name__ == "__main__":
    p = contorno(arriba=ARRIBA, abajo=ABAJO, L=L)
    ruta = os.path.join(os.path.dirname(os.path.abspath(__file__)), "f1_seccion.dat")
    with open(ruta, "w") as f:
        f.write("F1 2022+ seccion longitudinal aproximada (sin alerones), longitud 5.0 m = 1\n")
        f.writelines(f"{x:.6f} {y:.6f}\n" for x, y in p)
    print(ruta, len(p), "puntos")
