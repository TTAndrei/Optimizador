r"""Malla de dos bloques para un cuerpo sobre suelo movil (coche), en un solo array tipo C.

Por que no una O cerrada sobre un rectangulo: en la O todas las filas pasan por el hueco
cuerpo-suelo y luego tienen que subir rodeando el cuerpo; delante y detras del hueco las filas
quedan casi paralelas a las columnas (oblicuidad 0.9-1 junto al suelo, medido en cilindro y
Fiat). El Poisson converge entonces a 0.8 por correccion cruzada y la divergencia se queda
en 5e-3. Ver docs/SUELO_MOVIL.md.

Dos bloques, separados por dos cortes horizontales: del plano de entrada al morro y de la
cola al plano de salida.

    U (arriba): sur = corte delantero + techo del cuerpo + corte trasero
                norte = entrada (parte alta) + techo del dominio + salida (parte alta)
    L (abajo):  sur = corte delantero + bajos del cuerpo + corte trasero
                norte = entrada (parte baja) + SUELO + salida (parte baja)

Los dos bloques van seguidos en xi, L con el indice invertido, en un array `(M, N+1)`:

    i:  P_in --corteF--> morro --techo--> cola --corteR--> P_out --corteR'--> cola
        --bajos--> morro --corteF'--> P_in

Asi los dos cortes quedan emparejados i <-> N-1-i, que es exactamente el corte de estela
de la malla C (`conveccion.corte_de_estela`, `a[0, ::-1]`): el solver no cambia. Los extremos
de los cortes (P_in en la entrada, P_out en la salida) son columnas colapsadas en un punto:
caras de longitud cero, flujo nulo, asi que la union U|L en P_out no acopla nada y los
extremos del array (oeste/este) no tienen area. `info["pared"]` marca las caras de pared
de `j=0` (dos tramos) e `info["norte"]` el tipo de cada cara exterior.
"""

from __future__ import annotations

import numpy as np

from curvo.malla import CRECIMIENTO, DN_PARED, ASPECTO_MAX, _distribucion, _winslow
from curvo.malla_o import RAZON_CURVATURA

ENTRADA, SALIDA, SUELO, TECHO = 0, 1, 2, 3
N_LADO = 200
"""Puntos por lado del cuerpo (techo y bajos llevan los mismos: lo exige el espejo del corte)."""
CRECIMIENTO_CORTE_F, CRECIMIENTO_CORTE_R = 1.12, 1.06
"""Crecimiento a lo largo de los cortes: la estela (trasero) mas fina."""
TANGENTE = 0.3
"""Tangente de Hermite / largo de la columna (solo la forma inicial, antes del Laplace)."""
ITER_LAPLACE = 4000
FRAC_RECTA = 0.15
RECTA_MAX = 0.05
"""Tope (en longitudes del cuerpo) de la anchura de la mezcla con la recta normal."""
LAMBDA_CORTE = 0.3
ABANICO = 0
LAMBDA_SUELO = 0.5
"""Fraccion del arco (desde P_in) en la que la ultima celda pasa geometricamente de dn_suelo
al tope FRAC_EXTERIOR del largo de columna."""
VENTANA_MORRO = 0.8
"""Fraccion del lado de arriba cuyas columnas barren el borde exterior delante del morro.
Con 0.65, un techo alto frente a la entrada (5,15,12 o 15,20,20) cruzaba el abanico del morro con
las columnas traseras de arriba (7000 celdas crudas invertidas); 0.8 lo arregla y no empeora nada."""
DESENREDO = 500
"""Pasadas maximas de `_desenredar`."""
SUAVIZADO = 20
"""Pasadas de media 1-2-1 sobre log(d0) y log(d1) a lo largo de las columnas."""
FRAC_EXTERIOR = 0.02
"""Tope de la ultima celda de cada columna, en fraccion de su largo."""
"""Columnas del abanico de cada esquina corte-cuerpo (90 grados / ABANICO cada una)."""


def _cuenta(a, d0, d1):
    """Celdas de un tramo de largo 1 con espaciado h(s) = min(d0 + a s, d1 + a (1-s))."""
    if a <= 0.0:
        return 1.0 / min(d0, d1)
    s = np.clip((d1 - d0 + a) / (2 * a), 0.0, 1.0)
    return np.log1p(a * s / d0) / a + (np.log1p(a * (1 - s) / d1) / a if s < 1 else 0.0)


def repartir(n, d0, d1=np.inf, a_max=1e6):
    """n puntos en [0, 1] creciendo geometricamente desde d0 (y desde d1 al final).

    El espaciado crece a ritmo constante por celda desde cada extremo; el ritmo se ajusta
    por biseccion para que salgan justo n-1 celdas. Si sobran puntos incluso a espaciado
    uniforme min(d0, d1), se reparte uniforme (mas fino de lo pedido).
    """
    m = n - 1
    if _cuenta(0.0, d0, d1) <= m:
        return np.linspace(0.0, 1.0, n)
    lo, hi = 0.0, a_max
    for _ in range(200):
        a = 0.5 * (lo + hi)
        lo, hi = (a, hi) if _cuenta(a, d0, d1) > m else (lo, a)
    a = 0.5 * (lo + hi)
    s_c = np.clip((d1 - d0 + a) / (2 * a), 0.0, 1.0)
    k1 = np.log1p(a * s_c / d0) / a                 # celdas del tramo que crece desde 0
    k = np.linspace(0.0, 1.0, n) * _cuenta(a, d0, d1)
    with np.errstate(invalid="ignore"):
        s = np.where(k <= k1, d0 * np.expm1(a * k) / a,
                     1.0 - d1 * np.expm1(a * np.maximum(k[-1] - k, 0.0)) / a)
    s[0], s[-1] = 0.0, 1.0
    return np.maximum.accumulate(s)


def _hermite_arco(P, Q, T0, T1, s_obj, fino=4001):
    """Puntos de la cubica de Hermite P->Q (tangentes T0, T1) en las fracciones de arco s_obj."""
    t = np.linspace(0.0, 1.0, fino)[:, None]
    r = ((2 * t**3 - 3 * t**2 + 1) * P + (t**3 - 2 * t**2 + t) * T0
         + (-2 * t**3 + 3 * t**2) * Q + (t**3 - t**2) * T1)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(r, axis=0).T))])
    s /= s[-1]
    return np.interp(s_obj, s, r[:, 0]), np.interp(s_obj, s, r[:, 1])


def _lado(c, n, razon):
    """Polilinea abierta -> n+1 puntos agrupados por curvatura (como `superficie_cerrada`)."""
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(c, axis=0).T))])
    L = s[-1]
    d1 = np.gradient(c, axis=0)
    d2 = np.gradient(d1, axis=0)
    k = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / np.maximum(np.hypot(*d1.T) ** 3, 1e-30)
    t = np.linspace(0.0, 1.0, 4001)
    kt = np.interp(t * L, s, k)
    w = max(int(0.01 * len(t)), 1)
    kt = np.convolve(np.pad(kt, w, mode="edge"), np.ones(2 * w + 1) / (2 * w + 1), "same")[w:-w]
    h = razon + (1.0 - razon) / (1.0 + kt * L / (2 * np.pi) / 4.0)
    u = _distribucion(h, n + 1) * L
    return np.column_stack([np.interp(u, s, c[:, 0]), np.interp(u, s, c[:, 1])])


def _corte(x_cuerpo, x_lejos, y, d0, crec):
    """Nodos del corte del cuerpo al plano lejano: d0 junto al cuerpo, creciendo a `crec`."""
    largo = abs(x_lejos - x_cuerpo)
    n = int(np.ceil(_cuenta(crec - 1.0, d0 / largo, np.inf)))
    s = repartir(n + 1, d0 / largo)
    return np.column_stack([x_cuerpo + (x_lejos - x_cuerpo) * s, np.full(n + 1, y)])


def _borde_exterior(sS, esquinas, A, B):
    """Nodos del borde exterior de un bloque, uno por nodo de S, casando la coordenada x.

    El borde es la poligonal `esquinas` (P_in, esquina de entrada, esquina de salida, P_out).
    Sus tramos de entrada y salida ocupan [x_in, x_in + A] y [x_out - B, x_out] de la
    coordenada sS de S; el tramo horizontal, el resto, de forma afin: asi las columnas sobre
    el cuerpo salen casi verticales y solo las del extremo lejano de cada corte acaban en
    los planos de entrada y salida.
    """
    x_in, x_out = sS[0], sS[-1]
    e = np.asarray(esquinas, float)
    q = np.empty((len(sS), 2))
    for k, s in enumerate(sS):
        if s <= x_in + A:
            q[k] = e[0] + (s - x_in) / A * (e[1] - e[0])
        elif s >= x_out - B:
            q[k] = e[3] + (x_out - s) / B * (e[2] - e[3])
        else:
            q[k] = e[1] + (s - x_in - A) / (x_out - B - x_in - A) * (e[2] - e[1])
    for c in e[1:3]:                    # un nodo en cada esquina: si no, el borde se achaflana
        q[np.argmin(np.hypot(*(q - c).T))] = c
    return q


def _normales(c, lado):
    """Normal unitaria en los nodos de una polilinea; en las esquinas, la bisectriz.

    lado=+1: a la izquierda del sentido de avance; -1: a la derecha.
    """
    t = np.diff(c, axis=0)
    t /= np.hypot(*t.T)[:, None]
    n_seg = lado * np.column_stack([-t[:, 1], t[:, 0]])
    n = np.empty_like(c)
    n[0], n[-1] = n_seg[0], n_seg[-1]
    n[1:-1] = n_seg[:-1] + n_seg[1:]
    return n / np.hypot(*n.T)[:, None]


def _a_esquina(c, esquinas):
    """Distancia por arco de cada nodo de la polilinea c a la esquina mas cercana."""
    a = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(c, axis=0).T))])
    return np.min(np.abs(a[:, None] - a[None, esquinas]), axis=1)


def _bloque(S, Q, nS, nQ, d0, d1, m, eS, eQ, recta_max, recta_q, abanico, ds_abanico):
    """Bloque (m+1, len(S)) entre S (sur) y Q (norte).

    1. Columnas de Hermite S[i] -> Q[i] (salen por la normal de S, llegan por la de Q).
    2. Laplace (Winslow sin control) con S, Q y los extremos fijos: solo da la FORMA de
       cada columna; las de Hermite se cruzan donde la normal del cuerpo apunta lejos de
       su destino (morro, base trasera).
    3. Cerca de cada extremo la columna se lleva a la recta normal (peso gaussiano de anchura
       <= FRAC_RECTA del largo y <= media distancia a la esquina mas cercana, para no cruzarse
       en el morro y la cola): el Laplace las inclina y con celdas de aspecto 1e3 eso es
       oblicuidad 0.9 en pared, cortes y suelo.
    4. Reparto 1D exacto sobre cada columna: d0 en S, d1 en Q. Las columnas de un bloque
       miden parecido, asi que las filas no se tuercen (en la O si: ver arriba).
    eS, eQ: indices de las esquinas de S y de Q; recta_q: donde se lleva tambien el extremo
    exterior a la normal (solo el suelo: en el campo lejano no hace falta y pliega esquinas).
    """
    X = np.empty((m + 1, len(S)))
    Y = np.empty_like(X)
    u = np.linspace(0.0, 1.0, m + 1)
    for i in range(len(S)):
        largo = float(np.hypot(*(Q[i] - S[i])))
        if largo == 0.0:                        # columna colapsada en P_in / P_out
            X[:, i], Y[:, i] = S[i]
            continue
        X[:, i], Y[:, i] = _hermite_arco(S[i], Q[i], nS[i] * largo * TANGENTE,
                                         nQ[i] * largo * TANGENTE, u)
    fijo = np.zeros(X.shape, bool)
    fijo[0] = fijo[-1] = True
    fijo[:, :2] = fijo[:, -2:] = True          # la 1 y la N-1 (cuna con la colapsada) tambien
    cero = np.zeros_like(X)
    X, Y = _winslow(X, Y, cero, cero, fijo, it=ITER_LAPLACE)
    dS, dQ = _a_esquina(S, eS), _a_esquina(Q, eQ)
    dS[abanico] = ds_abanico                    # columnas del abanico: rectas media celda
    # la 0 es el borde de salida (recta, sin mezcla): sin reparto su celda de suelo media
    # 9e-4 en vez de dn_suelo y el y+ del suelo subia a 6 en la esquina (Fiat, t = 19).
    for i in range(0, len(S) - 1):
        r = np.column_stack([X[:, i], Y[:, i]])
        sc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(r, axis=0).T))])
        lg = sc[-1]
        if lg == 0.0:                           # columna colapsada
            continue
        if i > 0:
            lS = max(min(FRAC_RECTA * lg, 0.5 * dS[i], recta_max), 1e-300)
            lQ = max(min(FRAC_RECTA * lg, 0.5 * dQ[i], recta_max), 1e-300)
            # La columna de Laplace trae ~m vertices (0.05 L entre ellos en el suelo con h/c 2):
            # la mezcla de anchura lQ caia en un solo segmento y la columna llegaba al suelo
            # a 40-80 grados de la normal (h/c 2 y 4 reventaban). Se remuestrea fina antes.
            paso = max(min(lS, lQ) / 10.0, lg / 20000.0)
            if sc[1] > paso or sc[-1] - sc[-2] > paso:
                sf = np.linspace(0.0, lg, int(np.ceil(lg / paso)) + 1)
                r = np.column_stack([np.interp(sf, sc, r[:, 0]), np.interp(sf, sc, r[:, 1])])
                sc = sf
            # Peso lorentziano, no gaussiano: |d w'(d)| <= 0.5 frente a 0.74, y con la columna
            # llegando tumbada (h/c >= 2) la gaussiana la plegaba (celdas de 3e-5 entre dos de 3e-3).
            dS_, dQ_ = sc[:, None], (lg - sc)[:, None]
            # La cola lorentziana no se anula en el otro extremo: sin el factor (1 - s/lg)^2
            # movia el suelo 2e-3 y la pared del cuerpo. Asi los dos extremos quedan clavados.
            wS = (1.0 - sc[:, None] / lg) ** 2 / (1.0 + np.minimum(dS_ / lS, 1e6) ** 2)
            wQ = recta_q[i] * (sc[:, None] / lg) ** 2 / (1.0 + np.minimum(dQ_ / lQ, 1e6) ** 2)
            r = r + wS * (S[i] + nS[i] * dS_ - r) + wQ * (Q[i] - nQ[i] * dQ_ - r)
            sc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(r, axis=0).T))])
        s = repartir(m + 1, d0[i] / sc[-1], d1[i] / sc[-1]) * sc[-1]
        X[:, i], Y[:, i] = np.interp(s, sc, r[:, 0]), np.interp(s, sc, r[:, 1])
    return X, Y


def _jacobiano(X, Y):
    """Area con signo de cada celda (producto cruzado de las diagonales)."""
    ax, ay = X[1:, 1:] - X[:-1, :-1], Y[1:, 1:] - Y[:-1, :-1]
    bx, by = X[1:, :-1] - X[:-1, 1:], Y[1:, :-1] - Y[:-1, 1:]
    return 0.5 * (ax * by - ay * bx)


def _desenredar(X, Y, it=DESENREDO):
    """Quita celdas invertidas sueltas lejos de las paredes.

    El Laplace del bloque C deja pliegues lejos del cuerpo (Fiat: ~200 celdas sobre la cola y
    en el suelo delante del morro). Los nodos de esas celdas y de su entorno pasan a la media
    de sus 4 vecinos, hasta que no queda ninguna. Pared, borde exterior y columnas extremas,
    fijos.
    """
    for _ in range(it):
        malo = _jacobiano(X, Y) <= 0
        if not malo.any():
            break
        n = np.zeros(X.shape, bool)
        for dj in (0, 1):
            for di in (0, 1):
                n[dj:dj + malo.shape[0], di:di + malo.shape[1]] |= malo
        n[1:-1] |= n[:-2] | n[2:]
        n[:, 1:-1] |= n[:, :-2] | n[:, 2:]
        n[0] = n[-1] = False
        n[:, :2] = n[:, -2:] = False
        for A in (X, Y):
            media = 0.25 * (A[:-2, 1:-1] + A[2:, 1:-1] + A[1:-1, :-2] + A[1:-1, 2:])
            A[1:-1, 1:-1] = np.where(n[1:-1, 1:-1], media, A[1:-1, 1:-1])
    return X, Y


def _con_abanicos(cf, car, cr, s_cf, s_car, s_cr, lado, k):
    """S de un bloque con un abanico de k+1 nodos repetidos en cada esquina corte-cuerpo.

    En el morro y en la cola S gira 90 grados. Con un solo nodo, la columna de la esquina sale
    en bisectriz y las celdas de pared (aspecto ~1e3) quedan a 45 grados: el termino cruzado
    del Poisson supera al diagonal pequeno y la correccion diferida diverge (medido: |div| a
    1e10 en 16 correcciones). Con el abanico, k columnas salen del mismo punto girando 90/k
    grados cada una: caras de pared de longitud cero (ni fuerza ni flujo) y celdas en sector.
    Devuelve (S, normales, coordenada para el borde exterior, nodos de abanico).
    """
    n_corte = lado * np.array([0.0, 1.0])
    n_car = _normales(car, lado)

    def giro(a, b):
        a0, a1 = np.arctan2(a[1], a[0]), np.arctan2(b[1], b[0])
        d = (a1 - a0 + np.pi) % (2 * np.pi) - np.pi
        t = a0 + d * np.linspace(0.0, 1.0, k + 1)
        return np.column_stack([np.cos(t), np.sin(t)])

    def sk(lo, hi):
        return lo + (np.arange(k + 1) + 1) / (k + 2) * (hi - lo)
    S = np.vstack([cf[:-1], np.repeat(car[:1], k + 1, 0), car[1:-1],
                   np.repeat(car[-1:], k + 1, 0), cr[1:]])
    nS = np.vstack([np.repeat(n_corte[None], len(cf) - 1, 0), giro(n_corte, n_car[0]),
                    n_car[1:-1], giro(n_car[-1], n_corte), np.repeat(n_corte[None], len(cr) - 1, 0)])
    sS = np.concatenate([s_cf[:-1], sk(s_cf[-2], s_car[1]), s_car[1:-1],
                         sk(s_car[-2], s_cr[1]), s_cr[1:]])
    nf = len(cf) - 1
    abanico = np.concatenate([nf + np.arange(k + 1), nf + k + len(car) - 1 + np.arange(k + 1)])
    return S, nS, sS, abanico


def generar_suelo(px, py, y_suelo, dn_pared=DN_PARED, dn_suelo=None, crecimiento=CRECIMIENTO,
                  entrada=5.0, salida=15.0, techo=8.0, n_lado=N_LADO, razon=RAZON_CURVATURA,
                  aspecto_max=ASPECTO_MAX, crec_corte_f=CRECIMIENTO_CORTE_F,
                  crec_corte_r=CRECIMIENTO_CORTE_R, abanico=ABANICO, **kw):
    """Cuerpo cerrado (Selig, antihorario) sobre el suelo y = y_suelo -> (X, Y, info).

    Distancias en longitudes del cuerpo. entrada/salida: del morro/cola al plano de
    entrada/salida; techo: del punto mas alto al techo. `dn_suelo` por defecto = dn_pared.
    """
    kw.pop("base_recta", None)
    dn_suelo = dn_pared if dn_suelo is None else dn_suelo
    p = np.column_stack([px, py]).astype(float)
    if np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]) > 0:
        p = p[::-1]                                         # horario: el techo va de morro a cola
    if np.hypot(*(p[0] - p[-1])) < 1e-12:
        p = p[:-1]
    L = np.ptp(p[:, 0])
    hueco = p[:, 1].min() - y_suelo
    if hueco <= 0:
        raise ValueError("el cuerpo toca o atraviesa el suelo")
    i_m = int(np.argmin(p[:, 0]))
    base = np.flatnonzero(p[:, 0] >= p[:, 0].max() - 1e-4 * L)
    # cola: el punto de x maxima mas cerca de la altura media de los que la comparten
    i_c = int(base[np.argmin(np.abs(p[base, 1] - p[base, 1].mean()))])
    p = np.roll(p, -i_m, axis=0)
    i_c = (i_c - i_m) % len(p)
    sup = _lado(p[:i_c + 1], n_lado, razon)                         # morro -> cola por arriba
    inf = _lado(np.vstack([p[i_c:], p[:1]])[::-1], n_lado, razon)   # morro -> cola por abajo
    morro, cola = sup[0], sup[-1]

    x_in, x_out = morro[0] - entrada * L, cola[0] + salida * L
    y_top = p[:, 1].max() + techo * L
    ds_m = 0.5 * (np.hypot(*(sup[1] - sup[0])) + np.hypot(*(inf[1] - inf[0])))
    ds_c = 0.5 * (np.hypot(*(sup[-1] - sup[-2])) + np.hypot(*(inf[-1] - inf[-2])))
    cf = _corte(morro[0], x_in, morro[1], ds_m, crec_corte_f)[::-1]   # P_in -> morro
    cr = _corte(cola[0], x_out, cola[1], ds_c, crec_corte_r)          # cola -> P_out
    nf = len(cf) - 1

    def coord(c):
        """Coordenada de S casada con la x del borde exterior.

        Sobre el cuerpo crece max(dx, 0.7 dl): las partes verticales (morro, base) tambien
        ocupan borde; si no, sus columnas doblan 90 grados para caer bajo la cola y se
        pliegan. El exceso sobre la x real se reabsorbe en los cortes en LAMBDA_CORTE.
        """
        d = np.diff(c, axis=0)
        ds = np.maximum(d[:, 0], 0.7 * np.hypot(*d.T))
        exceso = np.cumsum(ds - d[:, 0])
        mitad = c[1:, 0] <= 0.5 * (morro[0] + cola[0])
        e_f = exceso[mitad][-1] if mitad.any() else 0.0
        e_r = exceso[-1] - e_f
        sc = morro[0] - e_f + np.concatenate([[0.0], np.cumsum(ds)])
        sf = cf[:, 0] - e_f * np.exp(-(morro[0] - cf[:, 0]) / (LAMBDA_CORTE * L))
        sr = cr[:, 0] + e_r * np.exp(-(cr[:, 0] - cola[0]) / (LAMBDA_CORTE * L))
        return sf, sc, sr
    SU, nSU, sU, ab = _con_abanicos(cf, sup, cr, *coord(sup), +1, abanico)
    SL, nSL, sL, _ = _con_abanicos(cf, inf, cr, *coord(inf), -1, abanico)
    # Arriba, semielipse de P_in a P_out (campo lejano como el de la malla O): con un
    # rectangulo las esquinas entrada-techo y techo-salida dejan celdas torcidas que hacen
    # explotar el momento en ~10 pasos (medido en el Fiat).
    xm_, a_ = 0.5 * (x_in + x_out), 0.5 * (x_out - x_in)
    th = np.arccos(np.clip((xm_ - sU) / a_, -1.0, 1.0))
    y_base = morro[1] + (sU - x_in) / (x_out - x_in) * (cola[1] - morro[1])
    QU = np.column_stack([xm_ - a_ * np.cos(th), y_base + (y_top - y_base) * np.sin(th)])
    QL = _borde_exterior(sL, [(x_in, morro[1]), (x_in, y_suelo), (x_out, y_suelo),
                              (x_out, cola[1])], morro[1] - y_suelo, cola[1] - y_suelo)

    # Un solo bloque C: sin corte delante. Con dos bloques la fila de pared giraba 90 grados
    # en el punto de remanso y el Cp del morro oscilaba 0.35-1.54 donde la malla O da 0.60
    # (cilindro Re 40, Cd +20 %). El corte queda solo detras, en la estela, como en un perfil.
    # S: P_out -> cola por abajo -> morro -> cola por arriba -> P_out (horario).
    # Q: P_out -> salida baja -> suelo -> entrada -> P_in -> arco -> P_out.
    S = np.vstack([SL[nf:][::-1], SU[nf + 1:]])
    Qf = np.vstack([QL[::-1], QU[1:]])
    c = len(SL) - nf - 1                        # morro en S; en Qf, P_in = c + nf
    # Ventana del morro: las columnas del morro y de la parte delantera de arriba barren el
    # suelo aguas arriba, la entrada y el arco delantero, con crecimiento geometrico desde los
    # dos extremos. Por abajo no hay ventana: bajo el coche las columnas caen en vertical.
    # Medido (sin desenredo): KU = n_lado/3 deja ~7000 celdas plegadas en Fiat y F1; desde
    # 0.65 n_lado, ninguna (y tampoco en el cilindro a G/D 0.5 y 10); 0.8 por el techo alto.
    KL, KU = 0, int(VENTANA_MORRO * n_lado)
    i0, i1 = c - KL, c + KU
    j0, j1 = i0, i1 + 2 * nf
    sq = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(Qf[j0:j1 + 1], axis=0).T))])
    h0 = np.hypot(*(Qf[j0] - Qf[j0 - 1])) / sq[-1]
    h1 = np.hypot(*(Qf[j1 + 1] - Qf[j1])) / sq[-1]
    w = repartir(i1 - i0 + 1, h0, h1) * sq[-1]
    Q = np.vstack([Qf[:i0],
                   np.column_stack([np.interp(w, sq, Qf[j0:j1 + 1, k]) for k in (0, 1)]),
                   Qf[j1 + 1:]])
    esquinas = [(x_out, y_suelo), (x_in, y_suelo)]
    eQ = [0, len(Q) - 1]
    for e in esquinas:                          # un nodo en cada esquina del borde
        k = int(np.argmin(np.hypot(*(Q - e).T)))
        Q[k] = e
        eQ.append(k)
    eQ = sorted(eQ)
    nS, nQ = _normales(S, +1), _normales(Q, +1)
    nr = len(cr) - 1
    nS[nr + 1:len(S) - nr - 1] = _normales(S[nr:len(S) - nr], +1)[1:-1]   # la del cuerpo
    # Junto a P_out el arco/salida y el corte: la columna llega recta (cuerda); si no, la
    # celda en cuna con la columna colapsada se da la vuelta.
    for k in (1, 2, len(Q) - 3, len(Q) - 2):
        c_ = Q[k] - S[k]
        nQ[k] = c_ / np.hypot(*c_)

    en_suelo = np.isclose(Q[:, 1], y_suelo)
    d0 = np.maximum(dn_pared, np.hypot(*np.gradient(S, axis=0).T) / aspecto_max)
    # Suelo: dn_suelo (y+ < 1, sin tope de aspecto) bajo el cuerpo y su estela cercana; fuera
    # crece geometrico -- aguas arriba el suelo corre a u_inf y no hay cortadura -- y si no,
    # las filas finas, al acabarse el suelo en las esquinas, vuelven al cuerpo en un haz.
    lg = np.hypot(*(Q - S).T)
    # Las filas finas del suelo tienen que acabar en algun sitio: siguen pegadas a la salida
    # baja, al suelo y a la entrada, y engordan a lo largo del arco desde P_in. Cortarlas en
    # la huella del cuerpo o en las esquinas las devuelve al cuerpo en un bucle con pliegues.
    sQ = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(Q, axis=0).T))])
    s_in = sQ[int(np.argmin(np.hypot(Q[:, 0] - x_in, Q[:, 1] - morro[1])))]
    f = np.clip((sQ - s_in) / (LAMBDA_SUELO * (sQ[-1] - s_in)), 0.0, 1.0)
    d1 = np.minimum(dn_suelo * (FRAC_EXTERIOR * lg.max() / dn_suelo) ** f, FRAC_EXTERIOR * lg)
    # Sin saltos de una columna a la vecina: el reparto 1D de cada columna con extremos
    # distintos cruza filas (pliegues detras de la cola y en el hueco delante del morro).
    def suave(d, n=SUAVIZADO):
        ld = np.log(d)
        for _ in range(n):
            ld[1:-1] = 0.25 * ld[:-2] + 0.5 * ld[1:-1] + 0.25 * ld[2:]
        return np.exp(ld)
    d0, d1 = suave(d0), suave(np.maximum(d1, dn_suelo))   # columnas colapsadas: lg = 0
    m = int(np.ceil(max(_cuenta(crecimiento - 1.0, d0[k] / lg[k], d1[k] / lg[k])
                        for k in np.flatnonzero(lg > 0)))) + 1
    eS = [0, nr, len(S) - 1 - nr, len(S) - 1]
    X, Y = _bloque(S, Q, nS, nQ, d0, d1, m, eS, eQ, RECTA_MAX * L, en_suelo.astype(float),
                   np.array([], int), min(ds_m, ds_c))

    X, Y = _desenredar(X, Y)
    N = X.shape[1] - 1
    pared = np.zeros(N, bool)
    pared[nr:N - nr] = True
    xm = 0.5 * (X[-1, :-1] + X[-1, 1:])
    ym = 0.5 * (Y[-1, :-1] + Y[-1, 1:])
    # Entrada o salida por el signo de U.n (normal exterior = -S_eta); el suelo aparte.
    norte = np.where(-(Y[-1, 1:] - Y[-1, :-1]) > 0, SALIDA, ENTRADA)
    norte[np.isclose(xm, x_out)] = SALIDA
    norte[np.isclose(ym, y_suelo)] = SUELO
    info = dict(perfil=(nr, N - nr + 1), pared=pared, norte=norte, topologia="C_suelo",
                n_capas=X.shape[0], dn_pared=dn_pared, crecimiento=crecimiento, forma=X.shape,
                y_suelo=float(y_suelo), hueco=float(hueco), n_corte=(nr, nr))
    return X, Y, info


def dibujar_suelo(X, Y, info, ruta, titulo=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    i = np.flatnonzero(info["pared"])
    xs, ys = X[0, np.concatenate([i, i + 1])], Y[0, np.concatenate([i, i + 1])]
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    L, yg, h = x1 - x0, info["y_suelo"], info["hueco"]
    vistas = [("dominio", None), ("cuerpo", (x0 - .3 * L, x1 + .3 * L, yg - .05 * L, y1 + .3 * L)),
              ("morro", (x0 - 4 * h, x0 + 6 * h, yg - h, y0 + 6 * h)),
              ("hueco centro", (x0 + .5 * L - 3 * h, x0 + .5 * L + 3 * h, yg - .5 * h, y0 + 2 * h)),
              ("cola", (x1 - 6 * h, x1 + 4 * h, yg - h, y0 + 8 * h)),
              ("entrada", (X[0, 0] - .5, X[0, 0] + 3, yg - .2, Y[0, 0] + 1.5))]
    fig, ax = plt.subplots(2, 3, figsize=(18, 11))
    for a, (nombre, lim) in zip(ax.ravel(), vistas):
        a.plot(X.T, Y.T, "0.55", lw=0.3)
        a.plot(X, Y, "0.55", lw=0.3)
        for k in i:
            a.plot(X[0, k:k + 2], Y[0, k:k + 2], "crimson", lw=1.2)
        a.axhline(yg, color="k", lw=1)
        if lim:
            a.set_xlim(lim[0], lim[1]); a.set_ylim(lim[2], lim[3])
        a.set_aspect("equal"); a.set_title(nombre)
    fig.suptitle(titulo)
    fig.tight_layout()
    fig.savefig(ruta, dpi=110)
    plt.close(fig)
