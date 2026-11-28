r"""Generadores parametricos de bloques 3D (vertices `(nk+1, ny+1, nx+1)` + caras).

Unidades: cuerda de referencia 1. Semimodelo: el plano z = 0 es simetria; la envergadura
crece hacia +z, x hacia la corriente, y hacia arriba.

- `ala`: C-H. La C 2D de cuerpo cercano (`curvo.malla.generar_c`) por seccion, escalada,
  girada (torsion respecto al 25 %), con flecha y diedro. La punta se cierra: el espesor
  cae a 0 (perfil eliptico) en el ultimo `redondeo` de la semienvergadura y siguen
  `n_mas` planos colapsados mas alla de la punta, en los que toda la fila j = 0 es corte
  (lamina de espesor nulo), para que el torbellino de punta viva en la malla fina.
  shortcut: `n_mas = 0` por defecto: en los planos de lamina las celdas del borde de ataque
  colapsan a V ~ 1e-13 (x1e-4 las de pared) y la correccion diferida revienta en 5 pasos.
  Sin ellos la punta cierra en espesor 0 y lo de fuera lo resuelve el fondo.
- `revolucion`: cuerpo de revolucion r(x) (fuselaje, gondola, esfera). Meridiano por
  extrusion normal y revolucion en theta en [0, pi] (semimodelo); i = meridiano (ejes en
  i0 e i1), j = normal, k = theta.
- `fondo`: cartesiano estirado: uniforme `h` en la caja util y crecimiento geometrico fuera.
- `disco_actuador`: fuerza por unidad de volumen de una helice (empuje uniforme).
"""

from __future__ import annotations

import numpy as np

from curvo import conveccion as cv
from curvo import malla as M

from .metrica3d import Metrica3D


# ---------------------------------------------------------------------------
def _distribucion(n, a, b, h_fin=None):
    """n+1 puntos en [a, b], agrupados (coseno) hacia b si h_fin."""
    s = np.linspace(0.0, 1.0, n + 1)
    if h_fin is not None:
        s = np.sin(0.5 * np.pi * s)
    return a + (b - a) * s


def _seccion_c(perfil, re, distancia_lejos, x_out, n_sup, n_estela, dn=None):
    px, py = M.leer_dat(perfil) if isinstance(perfil, str) else perfil
    kw = dict(M.malla_para_re(re), distancia_lejos=distancia_lejos, x_out=x_out,
              n_sup=n_sup, n_estela=n_estela)
    if dn is not None:
        kw["dn_pared"] = dn
    X, Y, info = M.generar_c(px, py, **kw)
    return X, Y, info


def _adelgazar(X, Y, info, s, largo=0.3):
    """Espesor del perfil x s (0 = lamina en la linea media) deformando la malla con una
    mezcla que cae con la distancia a pared. Las filas i y nx-i de j = 0 son simetricas."""
    i0, i1 = info["perfil"]
    nx = X.shape[1] - 1
    dX = np.zeros(X.shape[1])
    dY = np.zeros(X.shape[1])
    i = np.arange(i0, i1 + 1)
    esp = nx - i
    xc = 0.5 * (X[0, i] + X[0, esp])
    yc = 0.5 * (Y[0, i] + Y[0, esp])
    dX[i] = (s - 1.0) * (X[0, i] - xc)
    dY[i] = (s - 1.0) * (Y[0, i] - yc)
    d = np.hypot(X - X[0], Y - Y[0])
    f = np.exp(-(d / largo) ** 2)
    return X + f * dX[None], Y + f * dY[None]


def ala(perfil="profiles/NACA_0012_sharp", semienvergadura=3.0, cuerda_raiz=1.0,
        estrechamiento=1.0, flecha=0.0, diedro=0.0, torsion=0.0, origen=(0.0, 0.0, 0.0),
        n_secc=40, re=1e6, redondeo=0.03, n_mas=0, largo_mas=0.4, distancia_lejos=1.0,
        x_out=2.0, n_sup=192, n_estela=40, raiz="simetria", nombre="ala", alfa_calado=0.0,
        agrupar_punta=0.5):
    """Bloque C-H de un ala (o cola: misma funcion con su posicion y diedro).

    `flecha` del borde de ataque y `diedro` en grados; `torsion` en grados en la punta
    (lineal, negativa = lavado); `alfa_calado` angulo de calado de toda el ala.
    `agrupar_punta` w en [0, 1): z = (1-w) u + w sin(pi u/2); 0 uniforme, 0.5 da dz en la punta
    ~ la mitad que en la raiz.
    Devuelve dict(X, Y, Z, caras, corte, grupos, nombre, s_ref, c_ref)."""
    X2, Y2, info = _seccion_c(perfil, re * cuerda_raiz * min(1.0, estrechamiento),
                              distancia_lejos, x_out, n_sup, n_estela)
    nxv = X2.shape[1]
    nx = nxv - 1
    b = float(semienvergadura)
    # secciones: agrupadas hacia la punta; la ultima `redondeo` con espesor eliptico
    z_red = b * (1.0 - redondeo)
    n_red = max(4, n_secc // 6)
    # uniforme + seno hacia la punta; el redondeo uniforme. Mas fino en la punta empeora el
    # Poisson (aspecto de celda en k).
    u = np.linspace(0.0, 1.0, n_secc - n_red + 1)
    w = float(agrupar_punta)
    z = np.concatenate([z_red * ((1.0 - w) * u + w * np.sin(0.5 * np.pi * u)),
                        np.linspace(z_red, b, n_red + 1)[1:]])
    esp = np.ones_like(z)
    t = np.clip((z - z_red) / (b - z_red), 0.0, 1.0)
    esp[z > z_red] = np.sqrt(np.maximum(1.0 - t[z > z_red] ** 2, 0.0))
    # mas alla de la punta: planos de lamina, espaciado creciente
    dz0 = z[-1] - z[-2]
    r = 1.0
    if n_mas:
        lo, hi = 1.0, 3.0                      # razon geometrica que suma `largo_mas`
        for _ in range(60):
            r = 0.5 * (lo + hi)
            lo, hi = (r, hi) if dz0 * (r ** n_mas - 1) / (r - 1) < largo_mas else (lo, r)
    zm = b + np.cumsum(dz0 * r ** np.arange(1, n_mas + 1))
    z = np.concatenate([z, zm])
    esp = np.concatenate([esp, np.zeros(n_mas)])
    nk = len(z) - 1
    a_f = np.radians(flecha)
    a_d = np.radians(diedro)
    X = np.empty((nk + 1,) + X2.shape)
    Y = np.empty_like(X)
    Z = np.empty_like(X)
    for k, (zk, sk) in enumerate(zip(z, esp)):
        zz = min(zk, b)
        c = cuerda_raiz * (1.0 + (estrechamiento - 1.0) * zz / b)
        xs, ys = (X2, Y2) if sk == 1.0 else _adelgazar(X2, Y2, info, sk)
        tw = np.radians(alfa_calado + torsion * zz / b)
        xr, yr = (xs - 0.25), ys
        xg = 0.25 + xr * np.cos(tw) + yr * np.sin(tw)
        yg = -xr * np.sin(tw) + yr * np.cos(tw)
        X[k] = origen[0] + zz * np.tan(a_f) + c * xg
        Y[k] = origen[1] + zz * np.tan(a_d) + c * yg
        Z[k] = origen[2] + zk
    corte2 = np.asarray(cv.corte_de_estela(info, nx), bool)
    corte = np.broadcast_to(corte2, (nk, nx)).copy()
    k_lam = np.flatnonzero(esp[:-1] + esp[1:] == 0.0)          # celdas entre dos laminas
    corte[k_lam] = True
    k_tip = nk - n_mas
    grupos = None
    if n_mas:
        grupos = [(0, k_tip, corte2), (k_tip, nk, np.ones(nx, bool))]
    # el estrechamiento se aplica en la cuerda; s_ref del semimodelo
    s_ref = 0.5 * cuerda_raiz * (1.0 + estrechamiento) * b
    c_ref = cuerda_raiz * 2.0 / 3.0 * (1 + estrechamiento + estrechamiento ** 2) / (1 + estrechamiento)
    caras = dict(i0="neumann", i1="neumann", j0="pared", j1="neumann", k0=raiz, k1="neumann")
    return dict(X=X, Y=Y, Z=Z, caras=caras, corte=corte, grupos=grupos, nombre=nombre,
                s_ref=s_ref, c_ref=c_ref, info=info)


# ---------------------------------------------------------------------------
def revolucion(x_perfil, r_perfil, origen=(0.0, 0.0, 0.0), n_mer=120, n_theta=32, re=1e6,
               dn=None, crecimiento=1.12, distancia=1.0, nombre="fuselaje", dn_max=None):
    """Cuerpo de revolucion alrededor del eje x por `origen`. `x_perfil`, `r_perfil` el
    meridiano de morro (r = 0) a cola (r = 0). Devuelve el dict de bloque."""
    xm, rm = np.asarray(x_perfil, float), np.asarray(r_perfil, float)
    # remuestreo por longitud de arco, agrupado en morro y cola
    s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(xm), np.diff(rm)))])
    u = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0, 1, n_mer + 1)))
    su = u * s[-1]
    xw = np.interp(su, s, xm)
    rw = np.interp(su, s, rm)
    rw[0] = rw[-1] = 0.0
    # normales (hacia fuera) con suavizado
    tx, tr = np.gradient(xw), np.gradient(rw)
    nrm = np.hypot(tx, tr)
    nx_, nr_ = tr / nrm, -tx / nrm
    nx_, nr_ = -nx_, -nr_
    if nr_[len(nr_) // 2] < 0:
        nx_, nr_ = -nx_, -nr_
    nx_[0], nr_[0] = -1.0, 0.0
    nx_[-1], nr_[-1] = 1.0, 0.0
    if dn is None:
        dn = M.malla_para_re(re).get("dn_pared", M.DN_PARED)
    capas = [0.0]
    h = dn
    while capas[-1] < distancia:
        capas.append(capas[-1] + h)
        h = h * crecimiento if dn_max is None else min(h * crecimiento, dn_max)
    eta = np.array(capas)
    nj = len(eta)
    Xm = np.empty((nj, n_mer + 1))
    Rm = np.empty_like(Xm)
    nxs, nrs = nx_.copy(), nr_.copy()
    for j, e in enumerate(eta):
        Xm[j] = xw + e * nxs
        Rm[j] = np.maximum(rw + e * nrs, 0.0)
        # suavizado progresivo de normales lejos de la pared (evita cruces en concavidades)
        if j > 0 and j % 4 == 0:
            for _ in range(2):
                nxs[1:-1] = 0.5 * nxs[1:-1] + 0.25 * (nxs[:-2] + nxs[2:])
                nrs[1:-1] = 0.5 * nrs[1:-1] + 0.25 * (nrs[:-2] + nrs[2:])
            n = np.hypot(nxs, nrs)
            nxs, nrs = nxs / n, nrs / n
    Rm[:, 0] = 0.0
    Rm[:, -1] = 0.0
    th = np.linspace(0.0, np.pi, n_theta + 1)
    # terna (i = meridiano, j = normal, k = theta) dextrogira: z = r sin(theta) >= 0
    X = np.broadcast_to(Xm, (n_theta + 1,) + Xm.shape) + origen[0]
    Y = -Rm[None] * np.cos(th)[:, None, None] + origen[1]
    Z = Rm[None] * np.sin(th)[:, None, None] + origen[2]
    X = np.ascontiguousarray(X)
    m = Metrica3D(X, Y, Z)
    if m.V.min() <= 0:
        # orientacion contraria: invertir theta
        Y = Rm[None] * np.cos(th)[:, None, None] + origen[1]
    caras = dict(i0="eje", i1="eje", j0="pared", j1="neumann", k0="simetria", k1="simetria")
    return dict(X=X, Y=Y, Z=np.ascontiguousarray(Z), caras=caras, corte=None, grupos=None,
                nombre=nombre)


def esfera(radio=0.5, centro=(0.0, 0.0, 0.0), **kw):
    t = np.linspace(np.pi, 0.0, 201)
    return revolucion(radio * np.cos(t), radio * np.sin(t), origen=centro,
                      nombre=kw.pop("nombre", "esfera"), **kw)


def fuselaje_ojiva(largo=4.0, diametro=0.5, morro=0.25, cola=0.35, origen=(0.0, 0.0, 0.0), **kw):
    """Fuselaje: morro eliptico (`morro` del largo), tramo cilindrico y cola conica suave."""
    R = 0.5 * diametro
    x = np.linspace(0.0, largo, 400)
    r = np.full_like(x, R)
    xm, xc = morro * largo, (1.0 - cola) * largo
    a = x < xm
    r[a] = R * np.sqrt(np.maximum(1.0 - ((xm - x[a]) / xm) ** 2, 0.0))
    b = x > xc
    tt = (x[b] - xc) / (largo - xc)
    r[b] = R * (1.0 - tt ** 2) ** 1.2
    r[0] = r[-1] = 0.0
    return revolucion(x, r, origen=origen, nombre=kw.pop("nombre", "fuselaje"), **kw)


# ---------------------------------------------------------------------------
def _estirado(a, b, h, lo, hi, razon=1.12):
    """Puntos: uniforme h en [a, b] y geometrico hasta [lo, hi]."""
    n = max(1, int(round((b - a) / h)))
    mid = np.linspace(a, b, n + 1)
    izq = [a]
    d = h
    while izq[-1] > lo:
        d *= razon
        izq.append(izq[-1] - d)
    der = [b]
    d = h
    while der[-1] < hi:
        d *= razon
        der.append(der[-1] + d)
    return np.concatenate([np.array(izq[:0:-1]), mid, np.array(der[1:])])


def fondo(caja, h, lejos=(10.0, 20.0, 10.0, 10.0, 12.0), razon=1.12, nombre="fondo"):
    """`caja` = (x0, x1, y0, y1, z1) zona uniforme (z0 = 0 simetria); `lejos` = distancias
    (x hacia delante, x hacia atras, y abajo, y arriba, z) del borde exterior."""
    x0, x1, y0, y1, z1 = caja
    xs = _estirado(x0, x1, h, x0 - lejos[0], x1 + lejos[1], razon)
    ys = _estirado(y0, y1, h, y0 - lejos[2], y1 + lejos[3], razon)
    zs = _estirado(0.0, z1, h, 0.0, z1 + lejos[4], razon)
    zs = zs[zs >= 0.0]
    Z, Y, X = np.meshgrid(zs, ys, xs, indexing="ij")
    caras = dict(i0="lejano", i1="salida", j0="lejano", j1="lejano", k0="simetria", k1="lejano")
    return dict(X=X, Y=Y, Z=Z, caras=caras, corte=None, grupos=None, nombre=nombre)


def caja_refino(caja, h, nombre="refino"):
    """Caja cartesiana uniforme `caja` = (x0, x1, y0, y1, z0, z1) de paso ~h, para anidar en el
    fondo (quimera: cubre al fondo por ser mas fina). Bordes de quimera salvo z0 = 0 (simetria)."""
    x0, x1, y0, y1, z0, z1 = caja
    ejes = [np.linspace(lo, hi, max(2, int(round((hi - lo) / h))) + 1)
            for lo, hi in ((z0, z1), (y0, y1), (x0, x1))]
    Z, Y, X = np.meshgrid(*ejes, indexing="ij")
    caras = {l: "neumann" for l in ("i0", "i1", "j0", "j1", "k0", "k1")}
    if z0 <= 0.0:
        caras["k0"] = "simetria"
    return dict(X=X, Y=Y, Z=Z, caras=caras, corte=None, grupos=None, nombre=nombre)


# ---------------------------------------------------------------------------
def disco_actuador(m64, centro, eje, radio, espesor, empuje):
    """Fuerza por unidad de volumen `(3, nk, ny, nx)` de un disco de empuje uniforme
    (semimodelo: `empuje` es el de la helice entera, el semidisco lleva la mitad en la
    mitad del volumen, misma densidad). Celdas por su centro."""
    e = np.asarray(eje, float)
    e = e / np.linalg.norm(e)
    d = m64.c - np.asarray(centro, float)
    ax = d @ e
    rad = np.linalg.norm(d - ax[..., None] * e, axis=-1)
    dentro = (np.abs(ax) <= 0.5 * espesor) & (rad <= radio)
    vol = np.pi * radio ** 2 * espesor
    f = np.zeros((3,) + m64.V.shape)
    for q in range(3):
        f[q][dentro] = empuje / vol * e[q]
    return f, dentro
