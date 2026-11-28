"""Silueta lateral APROXIMADA del Fiat 500 (2007) -> fiat500.dat (Selig, longitud = 1).

Cotas oficiales: largo 3546, alto 1488, batalla 2300, altura libre 115 mm. Los
puntos de control intermedios son a ojo sobre la forma conocida, no un blueprint.
Las esquinas de la base trasera se redondean con radio ~R_ESQUINA (las de verdad
lo estan, y una esquina viva deja la normal de la marcha indefinida).
"""
import os
import numpy as np
from scipy.interpolate import splprep, splev

L = 3546.0
R_ESQUINA = 25.0   # mm
ARRIBA = [(3546, 1000), (3500, 1150), (3420, 1330), (3250, 1450), (2900, 1485), (2300, 1488),
          (1750, 1470), (1450, 1350), (1100, 1090), (850, 940), (450, 840), (150, 720),
          (30, 580), (0, 450)]
ABAJO = [(0, 450), (20, 330), (90, 230), (250, 170), (700, 130), (1500, 115), (2600, 118),
         (3200, 150), (3450, 230), (3546, 330)]


def _spline(p, n):
    t, _ = splprep(np.array(p, float).T, s=0, k=3)
    return np.array(splev(np.linspace(0, 1, n), t)).T


def contorno(n=1200, arriba=ARRIBA, abajo=ABAJO, L=L, r_esquina=R_ESQUINA):
    """Silueta Selig a longitud 1. Tambien la usa `f1_seccion.py` con sus puntos."""
    R_ESQUINA = r_esquina
    a, b = _spline(arriba, 4000), _spline(abajo, 3000)
    base = np.column_stack([np.full(300, L), np.linspace(b[-1, 1], a[0, 1], 300)])
    p = np.vstack([a, b[1:], base[1:-1]])        # Selig: base arriba -> techo -> morro -> suelo
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])
    u = np.linspace(0, s[-1], 8000, endpoint=False)
    q = np.column_stack([np.interp(u, s, p[:, k]) for k in (0, 1)])
    # redondeo periodico de esquinas: media gaussiana en arco de anchura R_ESQUINA
    h = u[1] - u[0]
    k = np.arange(-int(4 * R_ESQUINA / h), int(4 * R_ESQUINA / h) + 1)
    w = np.exp(-0.5 * (k * h / R_ESQUINA) ** 2); w /= w.sum()
    q = np.column_stack([np.convolve(np.concatenate([c[-len(k)//2:], c, c[:len(k)//2]]), w, "same")
                         [len(k)//2:len(k)//2 + len(c)] for c in q.T])
    i = np.linspace(0, len(q), n, endpoint=False).astype(int)
    return q[i] / L


if __name__ == "__main__":
    p = contorno()
    ruta = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fiat500.dat")
    with open(ruta, "w") as f:
        f.write("Fiat 500 (2007) silueta aproximada, longitud 3.546 m = 1\n")
        f.writelines(f"{x:.6f} {y:.6f}\n" for x, y in p)
    print(ruta, len(p), "puntos")
