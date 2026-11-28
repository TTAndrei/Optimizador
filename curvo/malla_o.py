r"""Malla O monobloque alrededor de un cuerpo cerrado romo (coche, cilindro...).

La malla C de `curvo.malla` asume perfil: borde de salida casi afilado del que
cuelga el corte de estela. Un cuerpo con base trasera gruesa (un coche: base del
~20 % de la longitud) obliga alli a una cola artificial que cambia la estela.
Aqui no hay corte: el indice i da la vuelta entera y la columna N-1 repite la 0.

Misma marcha hiperbolica que `_marchar` (ortogonalidad + volumen, implicita en
xi), con estenciles y sistema ciclicos. `curvo.solver.Solver` la reconoce
por `info["topologia"] == "O"`: costura periodica en xi y arco lejano partido
en entrada/salida por el signo de U_inf . n.

    .venv/bin/python -m curvo.malla_o cuerpos/coches/fiat500.dat --figura DIR
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

from curvo.malla import (CRECIMIENTO, DISIPACION, DISIPACION_CURVA, DISTANCIA_LEJOS,
                         DN_PARED, DN_MAX, MEZCLA_VOLUMEN, N_CAPAS_PARED,
                         CRECIMIENTO_PARED, ASPECTO_MAX, _distribucion, leer_dat,
                         pasos_por_columna, calidad)

N_SUPERFICIE_O = 400
RAZON_CURVATURA = 0.15
"""Espaciado minimo / maximo en los puntos de curvatura alta (esquinas, morro)."""


def _dxi(r):
    return 0.5 * (np.roll(r, -1, 0) - np.roll(r, 1, 0))


def superficie_cerrada(px, py, n=N_SUPERFICIE_O, razon=RAZON_CURVATURA):
    """Contorno cerrado -> n puntos (sin repetir el primero), agrupados por curvatura.

    El agrupamiento sale de la curvatura medida, no de focos a mano: vale para
    cualquier cuerpo. Entra en orden Selig (antihorario) y se recorre al reves,
    como la malla C, para que la normal (-y_xi, x_xi) apunte al fluido.
    """
    p = np.column_stack([px, py]).astype(float)[::-1]
    if np.hypot(*(p[0] - p[-1])) < 1e-12:
        p = p[:-1]
    seg = np.hypot(*np.diff(np.vstack([p, p[:1]]), axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    L = s[-1]
    # curvatura discreta en los vertices, suavizada en ~1 % del perimetro
    d1, d2 = _dxi(p), np.roll(p, -1, 0) - 2 * p + np.roll(p, 1, 0)
    k = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.maximum(
        np.hypot(*d1.T) ** 3, 1e-30)
    t = np.linspace(0.0, 1.0, 4001)
    kt = np.interp(t * L, s[:-1], k, period=L)
    w = max(int(0.01 * len(t)), 1)
    kt = np.convolve(np.concatenate([kt[-w:], kt, kt[:w]]), np.ones(2 * w + 1) / (2 * w + 1),
                     "same")[w:-w]
    h = razon + (1.0 - razon) / (1.0 + kt * L / (2 * np.pi) / 4.0)
    u = _distribucion(h, n + 1)[:-1] * L
    q = np.vstack([p, p[:1]])
    return np.column_stack([np.interp(u, s, q[:, 0]), np.interp(u, s, q[:, 1])])


def _marchar_o(curva, pasos, mezcla_volumen=MEZCLA_VOLUMEN, disipacion=DISIPACION,
               disipacion_curva=DISIPACION_CURVA):
    """`curvo.malla._marchar` con xi periodico. pasos: (n_capas-1, N)."""
    N = len(curva)
    n_capas = len(pasos) + 1
    niveles = np.empty((n_capas, N, 2))
    niveles[0] = r = curva.copy()
    r_eta = None
    idx = np.arange(N)
    for j in range(1, n_capas):
        dn = pasos[j - 1]
        r_xi = _dxi(r)
        xx, yy = r_xi[:, 0], r_xi[:, 1]
        s2 = np.maximum(xx * xx + yy * yy, 1e-30)
        s = np.sqrt(s2)
        if r_eta is None:
            r_eta = dn[:, None] * np.column_stack([-yy, xx]) / s[:, None]
        xe, ye = r_eta[:, 0], r_eta[:, 1]

        s_v = s.copy()
        for _ in range(2 + int(6.0 * j / n_capas)):
            s_v = 0.5 * s_v + 0.25 * (np.roll(s_v, 1) + np.roll(s_v, -1))
        V = dn * ((1.0 - mezcla_volumen) * s + mezcla_volumen * s_v)

        C = np.empty((N, 2, 2))
        C[:, 0, 0] = (xx * xe - yy * ye) / s2
        C[:, 0, 1] = (xx * ye + yy * xe) / s2
        C[:, 1, 0] = C[:, 0, 1]
        C[:, 1, 1] = -C[:, 0, 0]
        g1 = xx * xe + yy * ye
        g2 = xx * ye - xe * yy + V
        binv_g = np.column_stack([xx * g1 - yy * g2, yy * g1 + xx * g2]) / s2[:, None]
        rhs = binv_g - np.einsum("nab,nb->na", C, r_xi)

        r_xx = np.roll(r, -1, 0) - 2.0 * r + np.roll(r, 1, 0)
        kappa = (xx * r_xx[:, 1] - yy * r_xx[:, 0]) / np.maximum(s2 * s, 1e-30)
        eps = disipacion * (1.0 + disipacion_curva * np.maximum(kappa, 0.0) * dn)
        eps = np.maximum(eps, disipacion * dn / s)

        I2 = np.eye(2)
        bloques = ((idx, -0.5 * C - eps[:, None, None] * I2, -1),
                   (idx, (1.0 + 2.0 * eps)[:, None, None] * I2, 0),
                   (idx, 0.5 * C - eps[:, None, None] * I2, +1))
        filas, cols, vals = [], [], []
        for i, B, off in bloques:
            c = (i + off) % N
            for a in range(2):
                for b in range(2):
                    filas.append(2 * i + a); cols.append(2 * c + b); vals.append(B[:, a, b])
        A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(filas), np.concatenate(cols))),
                          shape=(2 * N, 2 * N))
        delta = spsolve(A, rhs.ravel()).reshape(N, 2)
        r_eta = delta
        r = r + delta
        niveles[j] = r
    return niveles[:, :, 0], niveles[:, :, 1]


def generar_o(px, py, dn_pared=DN_PARED, crecimiento=CRECIMIENTO,
              distancia_lejos=DISTANCIA_LEJOS, n_sup=N_SUPERFICIE_O, dn_max=DN_MAX,
              n_capas_pared=N_CAPAS_PARED, crecimiento_pared=CRECIMIENTO_PARED,
              aspecto_max=ASPECTO_MAX, razon=RAZON_CURVATURA, **kw):
    """Cuerpo cerrado -> (X, Y, info), X/Y de forma (M, N+1): la ultima columna cierra."""
    n_sup += n_sup % 2                          # nx par: la cebra alterna en la costura
    curva = superficie_cerrada(px, py, n_sup, razon)
    ds = np.hypot(*_dxi(curva).T)
    pasos = pasos_por_columna(ds, dn_pared, crecimiento, distancia_lejos, dn_max,
                              n_capas_pared, crecimiento_pared, aspecto_max)
    X, Y = _marchar_o(curva, pasos, **kw)
    X, Y = np.hstack([X, X[:, :1]]), np.hstack([Y, Y[:, :1]])
    # perfil = rango de vertices de pared, como en la C: todas las columnas
    info = dict(perfil=(0, X.shape[1]), n_capas=X.shape[0], dn_pared=dn_pared,
                crecimiento=crecimiento, forma=X.shape, topologia="O")
    return X, Y, info


def dibujar_o(X, Y, ruta, titulo=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x0, x1, y0, y1 = X[0].min(), X[0].max(), Y[0].min(), Y[0].max()
    L = x1 - x0
    vistas = [("dominio", None), ("cuerpo", (x0 - .3 * L, x1 + .3 * L, y0 - .3 * L, y1 + .3 * L)),
              ("morro", (x0 - .06 * L, x0 + .1 * L, y0 - .02 * L, y0 + .14 * L)),
              ("parabrisas", (.2 * L + x0, .55 * L + x0, y0 + .15 * L, y1 + .08 * L)),
              ("base trasera", (x1 - .1 * L, x1 + .08 * L, y0 - .02 * L, y1 - .1 * L)),
              ("esquina techo-base", (x1 - .06 * L, x1 + .03 * L, y1 - .25 * L, y1 - .1 * L))]
    fig, ax = plt.subplots(2, 3, figsize=(18, 11))
    for a, (nombre, lim) in zip(ax.ravel(), vistas):
        pj = 1 if lim else 2
        a.plot(X[::pj].T, Y[::pj].T, "0.55", lw=0.3)
        a.plot(X[:, ::pj], Y[:, ::pj], "0.55", lw=0.3)
        a.plot(X[0], Y[0], "crimson", lw=1.2)
        if lim:
            a.set_xlim(lim[0], lim[1]); a.set_ylim(lim[2], lim[3])
        a.set_aspect("equal"); a.set_title(nombre)
    fig.suptitle(titulo)
    fig.tight_layout()
    fig.savefig(ruta, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    import argparse, os
    ap = argparse.ArgumentParser(description="Malla O para cuerpos romos.")
    ap.add_argument("dat")
    ap.add_argument("--dn-pared", type=float, default=DN_PARED)
    ap.add_argument("--n-sup", type=int, default=N_SUPERFICIE_O)
    ap.add_argument("--distancia-lejos", type=float, default=DISTANCIA_LEJOS)
    ap.add_argument("--figura", metavar="DIR")
    a = ap.parse_args()
    X, Y, info = generar_o(*leer_dat(a.dat), dn_pared=a.dn_pared, n_sup=a.n_sup,
                           distancia_lejos=a.distancia_lejos)
    q = calidad(X, Y, perfil=info)
    estado = "BUENA" if q["buena"] else ("valida" if q["valida"] else "NO VALIDA")
    print(f"{estado}  {X.shape[0]}x{X.shape[1]-1} = {q['n_celdas']} celdas  "
          f"ort_pared {q['ortogonalidad_pared_min']:.1f}  ort_p5 {q['ortogonalidad_p5']:.1f}  "
          f"crec {q['crecimiento_max']:.3f}  oblic99 {q['oblicuidad_p99']:.3f}  "
          f"aspecto {q['aspecto_max']:.0f}  J<=0 {q['j_negativos']}  div {q['div_uinf_rel']:.1e}")
    for m in q["fallos"]:
        print("  BLOQUEA:", m)
    for m in q["avisos"]:
        print("  aviso:", m)
    if a.figura:
        ruta = os.path.join(a.figura, "malla_o_" + os.path.basename(a.dat).rsplit(".", 1)[0] + ".png")
        dibujar_o(X, Y, ruta, f"{os.path.basename(a.dat)} -- {estado}")
        print("  figura:", ruta)
