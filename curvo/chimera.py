"""Multicuerpo por mallas solapadas (chimera); los componentes pueden girar.

Una malla de fondo (C, O o con suelo: la del cuerpo principal) y N componentes en
malla O alrededor de cuerpos secundarios (aleron, ruedas). Cada malla es un `Solver`
normal; el acople:

- **Corte implicito por distancia a pared**: cada celda la resuelve la malla cuya pared
  esta mas cerca (el suelo cuenta como pared del fondo), dentro del anillo del componente
  que esta a `frac_agujero` de su espesor. Las celdas del componente fuera del dominio del
  fondo (bajo el suelo, dentro del cuerpo principal) son agujero. Asi un aleron cerca del
  suelo reparte solo el hueco: la capa del suelo en el fondo, la del aleron en el componente.
- **Franja**: las celdas cubiertas a <= `capas` (2) de una activa, mas las `capas` ultimas
  filas del componente; el resto de cubiertas es **agujero** (u = 0, phi = 0). La franja
  toma u, v, nu_tilde y p de la otra malla por interpolacion lineal baricentrica (Delaunay
  sobre los centros de celda activos del donante). Matriz dispersa W por pareja.
- **Momento**: penalizacion (Brinkman) en franja y agujero con la diagonal implicita
  que ya usa el Solver (`sumidero` + `fuente`): no se toca el multigrid de linea.
  Objetivo con un paso de retraso.
- **Poisson**: uno global. Bloque diagonal con la A sondeada de cada `PoissonDirecto`;
  las filas de franja pasan a p_f - sum(W p_donante) = 0, las de agujero a phi = 0.
  Una LU. La continuidad no se impone en la franja: el error de masa ahi se mide
  (`desequilibrio`), no se corrige.

El borde exterior del componente va en Neumann de p y Dirichlet de velocidad con lo
interpolado del fondo; quien fija su p son las filas de franja.

**Componente que gira** (un flap, un DRS): su `Solver` lleva `cabeceo=ley` y `pivote`, con
`ley(t)[0] = alfa_fondo + delta(t)`. Resuelve en sus propios ejes, que giran (Coriolis, Euler y
centrifuga ya estan en el Solver); sus coordenadas son las de delta = 0 en ejes del fondo. La
chimera pasa de un marco a otro lo que intercambia:
x_f = P + R(-delta)(x_c - P), u_f = R(-delta) w_c + Omega x (x_f - P), Omega_z = -delta_punto.
p y nu_tilde no cambian (la centrifuga va como fuente: p es la estatica). Con algun componente
movil el corte, la franja y la LU global se rehacen cuando el giro avanza `umbral` grados desde
el ultimo corte (entre medias, el acople usa la posicion de ese corte).
"""
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
from matplotlib.path import Path
from scipy.spatial import Delaunay

from . import operadores as op
from . import proyeccion as pr
from . import turbulencia as tu
from .proyeccion import _host


def pesos(xd, yd, activos, xq, yq, estricto=True, tri=None):
    """W (n_q x n_d) dispersa: interpolacion lineal baricentrica desde los centros
    `activos` del donante. Los puntos fuera de la triangulacion (casos sueltos en la raya
    entre lo que cubre cada malla) toman el donante activo mas cercano; si son mas del
    5 %, falta solape y es error. `pesos.sueltos` guarda cuantos hubo en la ultima llamada."""
    idx = np.flatnonzero(activos)
    tri = Delaunay(np.column_stack([xd[idx], yd[idx]])) if tri is None else tri
    q = np.column_stack([xq, yq])
    s = tri.find_simplex(q)
    malos = s < 0
    if estricto and malos.sum() > max(0.05 * len(q), 2):
        raise ValueError(f"chimera: {int(malos.sum())} puntos de franja sin donante "
                         "(falta solape: agrandar el componente o bajar j_agujero)")
    T = tri.transform[np.where(malos, 0, s)]
    b = np.einsum("nij,nj->ni", T[:, :2], q - T[:, 2])
    w = np.column_stack([b, 1.0 - b.sum(1)])
    col = idx[tri.simplices[np.where(malos, 0, s)]]
    if malos.any():
        from scipy.spatial import cKDTree
        cerca = idx[cKDTree(tri.points).query(q[malos])[1]]
        w[malos] = [1.0, 0.0, 0.0]
        col[malos] = cerca[:, None]
    pesos.sueltos = int(malos.sum())
    fil = np.repeat(np.arange(len(q)), 3)
    return sp.csr_matrix((w.ravel(), (fil, col.ravel())), shape=(len(q), len(xd)))


def _interp(cd, activos, q, f, tri=None):
    """f (por celda del donante) en los puntos q, lineal; fuera de la triangulacion, el
    valor de la celda mas cercana (solo para decidir quien cubre)."""
    idx = np.flatnonzero(activos)
    tri = Delaunay(np.column_stack([cd[0][idx], cd[1][idx]])) if tri is None else tri
    s = tri.find_simplex(q)
    out = np.empty(len(q))
    ok = s >= 0
    T = tri.transform[s[ok]]
    b = np.einsum("nij,nj->ni", T[:, :2], q[ok] - T[:, 2])
    w = np.column_stack([b, 1.0 - b.sum(1)])
    out[ok] = (w * f[idx][tri.simplices[s[ok]]]).sum(1)
    if (~ok).any():
        from scipy.spatial import cKDTree
        out[~ok] = f[idx][cKDTree(tri.points).query(q[~ok])[1]]
    return out


def _vecinas(m, capas, periodico):
    """Celdas a <= `capas` saltos (4-vecindad) de la mascara `m`, sin `m`."""
    f = m.copy()
    for _ in range(capas):
        g = f.copy()
        g[1:] |= f[:-1]
        g[:-1] |= f[1:]
        if periodico:
            g |= np.roll(f, 1, 1) | np.roll(f, -1, 1)
        else:
            g[:, 1:] |= f[:, :-1]
            g[:, :-1] |= f[:, 1:]
        f = g
    return f & ~m


def girar(x, y, P, d):
    """(x, y) girados un angulo `d` (rad, antihorario) alrededor de P. Con d = 0, los mismos."""
    if d == 0.0:
        return x, y
    c, s = np.cos(d), np.sin(d)
    dx, dy = x - P[0], y - P[1]
    return P[0] + c * dx - s * dy, P[1] + s * dx + c * dy


def a_fondo(u, v, xf, yf, P, d, om):
    """Velocidad del marco del componente (girado -d, Omega_z = om) al del fondo, en x_f."""
    u, v = girar(u, v, (0.0, 0.0), -d)
    return u - om * (yf - P[1]), v + om * (xf - P[0])


def a_componente(u, v, xf, yf, P, d, om):
    """La inversa de `a_fondo`."""
    return girar(u + om * (yf - P[1]), v - om * (xf - P[0]), (0.0, 0.0), d)


def _poner(dst, a):
    """Copia `a` (numpy) en el array `dst` sin cambiarle la direccion."""
    if hasattr(dst, "set"):
        dst.set(np.ascontiguousarray(a, dtype=dst.dtype))
    else:
        dst[...] = a


class Chimera:
    """`solvers[0]` es el fondo; el resto, componentes en malla O o C. Todos con el mismo
    dt y `presion_directa=True`. `j_agujero`: fila del componente que bordea el agujero
    (por defecto la que esta a `frac_agujero` de su distancia de pared maxima). Un componente
    con `cabeceo` gira (ver el docstring del modulo); entonces el corte se rehace cada vez que su
    giro avanza `umbral` grados. `tiempos` reparte el coste del acople por etapas."""

    def __init__(self, solvers, capas=2, j_agujero=None, frac_agujero=0.8, k=1e6, umbral=0.05, t_corte=0.0):
        self.s = solvers
        fondo, comps = solvers[0], solvers[1:]
        if any(x.directo is None for x in solvers):
            raise ValueError("chimera: todas las mallas con presion_directa=True")
        if len({x.dt for x in solvers}) != 1:
            raise ValueError("chimera: el mismo dt en todas las mallas")
        if any(x.dt_local is not None for x in solvers):
            raise ValueError("chimera: sin dt_local (la penalizacion k/dt es de dt escalar)")
        if fondo.cabeceo is not None:
            raise ValueError("chimera: el fondo no gira")
        self.dt = fondo.dt
        self.k = k / self.dt
        self.capas, self.umbral = capas, np.radians(float(umbral))
        self._tri_act = {}
        self.movil = {g for g, x in enumerate(solvers) if g and x.cabeceo is not None}
        self.tiempos = dict(recorte=0.0, lu=0.0, objetivos=0.0, mallas=0.0)
        self.n_cortes, self.sueltos_max = 0, 0.0
        # todo lo que no depende de la posicion: centros y distancia a pared en el marco propio
        self.c = [(_host(x.met.xc).astype(float).ravel(), _host(x.met.yc).astype(float).ravel())
                  for x in solvers]
        self.formas = [x.met.J.shape for x in solvers]
        self.d = [_host(tu.distancia_a_pared(x.directo.met, x.info)).astype(float).ravel()
                  for x in solvers]
        self.tri = [Delaunay(np.column_stack(c)) for c in self.c]
        i0, i1 = fondo.info["perfil"]
        self.cuerpo0 = Path(np.column_stack([_host(fondo.met.X[0, i0:i1]), _host(fondo.met.Y[0, i0:i1])]))
        self.XY = [(_host(x.met.X).astype(float), _host(x.met.Y).astype(float)) for x in solvers]
        self.j_a = {}
        for g, x in enumerate(comps, 1):
            X, Y = self.XY[g]
            if j_agujero is None:
                # Anillo maximo del agujero. Con el agujero = el cuerpo (fila ny/3, pegada a la
                # pared), el fondo grueso resolvia la estela del componente y se la devolvia
                # por su borde (V1, cilindro B: Cd +23 %).
                dm = np.hypot(X - X[:1], Y - Y[:1]).mean(axis=1)
                j_a = int(np.searchsorted(dm, frac_agujero * dm[-1]))
            else:
                j_a = j_agujero
            # nunca mas alla de la ultima fila activa: la franja del fondo cae dentro del
            # anillo y tiene que tener triangulos de donantes activos alrededor
            self.j_a[g] = min(j_a, x.met.ny - capas - 1)
            # borde exterior del componente: velocidad Dirichlet interpolada, p Neumann
            for lado in self._lados(g):
                n = len(self._lados(g)[lado][0])
                nan = x.dtype.type(np.nan)
                x.bc_p[lado] = x.xp.full(n, nan, dtype=x.dtype) if lado == "norte" else None
                if x.turbulento:
                    x.bc_sa[lado] = x.xp.full(n, nan, dtype=x.dtype) if lado == "norte" else None
            x.directo = pr.PoissonDirecto(x.directo.met, x.bc_p, x.corte, x.dtype)
            x.sis_p = pr.sistema_presion(x.met, x.bc_p, x.corte)
            if g in self.movil:
                x.lejano_propio = False
        self.tipo = None
        # al reanudar, el corte vigente es el de `t_corte` (los solvers ya llevan su estado)
        self._cortar(t_corte)
        self._objetivos(t_corte)

    # ------------------------------------------------------------------
    def _lados(self, g):
        """Puntos medios de las caras del borde exterior del componente, en su marco."""
        X, Y = self.XY[g]
        lados = {"norte": (0.5 * (X[-1, :-1] + X[-1, 1:]), 0.5 * (Y[-1, :-1] + Y[-1, 1:]))}
        if not self.s[g].met.periodico:
            lados["oeste"] = (0.5 * (X[:-1, 0] + X[1:, 0]), 0.5 * (Y[:-1, 0] + Y[1:, 0]))
            lados["este"] = (0.5 * (X[:-1, -1] + X[1:, -1]), 0.5 * (Y[:-1, -1] + Y[1:, -1]))
        return lados

    def giro(self, g, t):
        """(delta en rad, Omega_z) del componente g en t; (0, 0) si es fijo."""
        if g not in self.movil:
            return 0.0, 0.0
        a, a_p, _ = self.s[g].cabeceo(t)
        return float(np.radians(a - self.s[0].alfa)), -float(a_p)

    def _al_fondo(self, g, x, y, t):
        d, _ = self.giro(g, t)
        return girar(x, y, self.s[g].pivote, -d) if d else (x, y)

    def _al_propio(self, g, x, y, t):
        d, _ = self.giro(g, t)
        return girar(x, y, self.s[g].pivote, d) if d else (x, y)

    def _activos(self, g, activos):
        """Delaunay de los centros activos de la malla g (marco propio); se reutiliza mientras
        el conjunto de activos no cambie."""
        clave = hash(activos.tobytes())
        if self._tri_act.get(g, (None,))[0] != clave:
            idx = np.flatnonzero(activos)
            self._tri_act[g] = (clave, Delaunay(np.column_stack([self.c[g][0][idx], self.c[g][1][idx]])))
        return self._tri_act[g][1]

    def _pesos(self, h, xq, yq, estricto=True):
        act = self.tipo[h].ravel() == 0
        return pesos(self.c[h][0], self.c[h][1], act, xq, yq, estricto, self._activos(h, act))

    def _cortar(self, t):
        """Corte implicito, franja, agujero, enlaces y LU global con los componentes en t."""
        t_0 = time.perf_counter()
        self.t_corte = t
        self.delta_corte = {g: self.giro(g, t)[0] for g in self.movil}
        solvers, capas = self.s, self.capas
        comps = solvers[1:]
        c, d = self.c, self.d
        cf = [self._al_fondo(g, *c[g], t) for g in range(len(solvers))]   # centros en el fondo
        cub = [np.zeros(c[g][0].size, bool) for g in range(len(solvers))]
        fuera = [np.zeros(c[g][0].size, bool) for g in range(len(solvers))]
        dueno = np.zeros(c[0][0].size, int)        # componente que cubre cada celda del fondo
        d_cub = np.full(c[0][0].size, np.inf)
        pts0 = np.column_stack(c[0])
        anillos, cuerpos = {}, {}
        for g, x in enumerate(comps, 1):
            X, Y = self.XY[g]
            j_a = self.j_a[g]
            # en una C el anillo no puede llegar a las columnas de salida (son franja)
            cols = slice(None) if x.met.periodico else slice(capas + 1, X.shape[1] - capas - 1)
            anillos[g] = Path(np.column_stack(self._al_fondo(g, X[j_a, cols], Y[j_a, cols], t)))
            i0, i1 = x.info["perfil"] if "perfil" in x.info else (0, X.shape[1])
            cuerpos[g] = Path(np.column_stack(self._al_fondo(g, X[0, i0:i1], Y[0, i0:i1], t)))
        # dueno_c[g]: por celda del componente g, la otra malla con la pared mas cerca que la
        # contiene (0 = fondo; otro componente si cae en su anillo); -1 si ninguna (agujero)
        self._dueno_c_viejo, self.dueno_c = getattr(self, "dueno_c", {}), {}
        for g, x in enumerate(comps, 1):
            en = np.flatnonzero(anillos[g].contains_points(pts0))
            q = np.column_stack(self._al_propio(g, pts0[en, 0], pts0[en, 1], t))
            dg = _interp(c[g], np.ones(c[g][0].size, bool), q, d[g], self.tri[g])
            gana = (dg < d[0][en]) & (dg < d_cub[en])
            cub[0][en[gana]], dueno[en[gana]], d_cub[en[gana]] = True, g, dg[gana]
            # el componente: fuera del dominio del fondo (bajo el suelo, dentro del cuerpo
            # principal o de otro componente) es agujero; donde la pared de otra malla esta mas
            # cerca, cubierto (y esa malla es su donante)
            ptsg = np.column_stack(cf[g])
            fuera[g] = (self.tri[0].find_simplex(ptsg) < 0) | self.cuerpo0.contains_points(ptsg)
            for h in cuerpos:
                if h != g:
                    fuera[g] |= cuerpos[h].contains_points(ptsg)
            den = np.flatnonzero(~fuera[g])
            d_o = np.full(c[g][0].size, np.inf)
            de = np.full(c[g][0].size, -1)
            d_o[den] = _interp(c[0], np.ones(c[0][0].size, bool), ptsg[den], d[0], self.tri[0])
            de[den] = 0
            for h in anillos:
                if h == g:
                    continue
                eh = den[anillos[h].contains_points(ptsg[den])]
                if not len(eh):
                    continue
                qh = np.column_stack(self._al_propio(h, ptsg[eh, 0], ptsg[eh, 1], t))
                dh = _interp(c[h], np.ones(c[h][0].size, bool), qh, d[h], self.tri[h])
                mejor = dh < d_o[eh]
                d_o[eh[mejor]], de[eh[mejor]] = dh[mejor], h
            self.dueno_c[g] = de
            cub[g][den[d_o[den] < d[g][den]]] = True
        tipo = []
        for g, x in enumerate(solvers):
            m = (cub[g] | fuera[g]).reshape(self.formas[g])
            tp = np.where(m, 2, 0).astype(np.int8)
            borde = _vecinas(~m, capas, x.met.periodico) & m & ~fuera[g].reshape(self.formas[g])
            tp[borde] = 1
            if g > 0:
                # borde exterior del componente: norte y, en una C, las salidas oeste/este
                f = fuera[g].reshape(self.formas[g])
                tp[-capas:] = np.where(f[-capas:], 2, 1)
                if not x.met.periodico:
                    tp[:, :capas] = np.where(f[:, :capas], 2, 1)
                    tp[:, -capas:] = np.where(f[:, -capas:], 2, 1)
            tipo.append(tp)
        viejo, dueno_viejo = self.tipo, getattr(self, "dueno", None)
        self.tipo, self.dueno = tipo, dueno
        # donantes: franja del fondo <- el componente que la cubre; franja del componente
        # <- el fondo. W en el marco del donante (los pesos baricentricos no cambian al girar);
        # `qf` son los puntos en el fondo, para pasar velocidades de marco.
        self.enlaces = []                       # (g, filas planas, h, W, qf)
        sueltos = []
        fr0 = np.flatnonzero(tipo[0].ravel() == 1)
        for g, x in enumerate(comps, 1):
            fr = fr0[dueno[fr0] == g]
            if len(fr):
                q = self._al_propio(g, c[0][0][fr], c[0][1][fr], t)
                self.enlaces.append((0, fr, g, self._pesos(g, *q), (c[0][0][fr], c[0][1][fr])))
                sueltos.append(pesos.sueltos / len(fr))
            fg_todas = np.flatnonzero(tipo[g].ravel() == 1)
            donante = np.maximum(self.dueno_c[g][fg_todas], 0)   # sin candidata: el fondo
            for h in np.unique(donante).tolist() or [0]:
                fg = fg_todas[donante == h]
                qf = (cf[g][0][fg], cf[g][1][fg])
                q = self._al_propio(h, *qf, t) if h else qf
                self.enlaces.append((g, fg, h, self._pesos(h, *q), qf))
                sueltos.append(pesos.sueltos / max(len(fg), 1))
        self.sueltos_max = max([self.sueltos_max] + sueltos)
        sin = len(fr0) - sum(len(e[1]) for e in self.enlaces if e[0] == 0)
        if sin:
            raise ValueError(f"chimera: {sin} celdas de franja del fondo sin componente")
        self.borde = []                         # (g, lado, [(donante, caras, W, puntos en el fondo)])
        for g in range(1, len(solvers)):
            otros = [h for h in anillos if h != g]
            for lado, (xm, ym) in self._lados(g).items():
                qf = self._al_fondo(g, xm, ym, t)
                # donante de cada cara: la malla con la pared mas cerca que la contiene (fondo por
                # defecto). Caras fuera del fondo (bajo el suelo) dan a celdas agujero: da igual
                don = np.zeros(len(qf[0]), int)
                pts = np.column_stack(qf)
                d_o = _interp(c[0], np.ones(c[0][0].size, bool), pts, d[0], self.tri[0]) if otros else None
                for h in otros:
                    eh = np.flatnonzero(anillos[h].contains_points(pts))
                    if len(eh):
                        qh = np.column_stack(self._al_propio(h, pts[eh, 0], pts[eh, 1], t))
                        dh = _interp(c[h], np.ones(c[h][0].size, bool), qh, d[h], self.tri[h])
                        mejor = dh < d_o[eh]
                        d_o[eh[mejor]], don[eh[mejor]] = dh[mejor], h
                if not don.any():               # lo de siempre: todo del fondo
                    self.borde.append((g, lado, [(0, None, self._pesos(0, *qf, estricto=False), qf)]))
                    continue
                partes = []
                for h in np.unique(don).tolist():
                    idx = np.flatnonzero(don == h)
                    qh = (qf[0][idx], qf[1][idx])
                    q = self._al_propio(h, *qh, t) if h else qh
                    partes.append((h, idx, self._pesos(h, *q, estricto=False), qh))
                self.borde.append((g, lado, partes))
        if viejo is not None:
            self._estrenar(viejo, dueno_viejo, cf, t)
        t_1 = time.perf_counter()
        self._global()
        self.tiempos["recorte"] += t_1 - t_0
        self.tiempos["lu"] += time.perf_counter() - t_1
        self.n_cortes += 1

    def _estrenar(self, viejo, dueno_viejo, cf, t):
        """Celdas que eran agujero y ya no: u, v, nu_tilde y p interpolados de la otra malla
        (la que las cubria), y lo mismo en el nivel anterior del BDF2."""
        for g, x in enumerate(self.s):
            nuevas = np.flatnonzero((viejo[g].ravel() == 2) & (self.tipo[g].ravel() != 2))
            if not len(nuevas):
                continue
            if g:   # componente: de la malla que la cubria (sin ninguna: el fondo)
                viejo_g = self._dueno_c_viejo.get(g)
                quien = np.zeros(len(nuevas), int) if viejo_g is None else np.maximum(viejo_g[nuevas], 0)
                hs = sorted(set(quien.tolist()))
            else:
                quien = dueno_viejo[nuevas]
                hs = sorted(set(quien) - {0})
            for h in hs:
                filas = nuevas[quien == h]
                if not len(filas):
                    continue
                qf = (cf[g][0][filas], cf[g][1][filas])
                q = self._al_propio(h, *qf, t) if h else qf
                W = self._pesos(h, *q, estricto=False)
                self._copiar(g, h, filas, W, qf, t)

    def _copiar(self, g, h, filas, W, qf, t):
        x, dn = self.s[g], self.s[h]
        pares = [("u", "v")] + ([("u_ant", "v_ant")] if x.u_ant is not None and dn.u_ant is not None else [])
        for a, b in pares:
            u, v = self._velocidad(g, h, W @ self._plano(h, getattr(dn, a)),
                                   W @ self._plano(h, getattr(dn, b)), qf, t)
            for nombre, val in ((a, u), (b, v)):
                f = self._plano(g, getattr(x, nombre)).copy()
                f[filas] = val
                setattr(x, nombre, x.xp.asarray(f.reshape(self.formas[g]), dtype=x.dtype))
        nombres = ["p"] + (["nu_tilde"] if x.turbulento and dn.turbulento else [])
        for nombre in nombres:
            f = self._plano(g, getattr(x, nombre)).copy()
            f[filas] = W @ self._plano(h, getattr(dn, nombre))
            setattr(x, nombre, x.xp.asarray(f.reshape(self.formas[g]), dtype=x.dtype))

    def _velocidad(self, g, h, u, v, qf, t):
        """Velocidad interpolada del donante h (en su marco) al marco del receptor g."""
        if h in self.movil:
            d, om = self.giro(h, t)
            u, v = a_fondo(u, v, qf[0], qf[1], self.s[h].pivote, d, om)
        if g in self.movil:
            d, om = self.giro(g, t)
            u, v = a_componente(u, v, qf[0], qf[1], self.s[g].pivote, d, om)
        return u, v

    def _global(self):
        n = [x.met.J.size for x in self.s]
        self.off = np.concatenate([[0], np.cumsum(n)])
        A = sp.block_diag([x.directo.A for x in self.s], format="lil")
        esc = np.abs(A.diagonal()).max()
        for g, t in enumerate(self.tipo):
            for r in np.flatnonzero((t == 2).ravel()) + self.off[g]:
                A.rows[r], A.data[r] = [int(r)], [esc]
        for g, fil, h, W, _ in self.enlaces:
            Wc = W.tocsr()
            for k, r in enumerate(fil):
                a, b = Wc.indptr[k], Wc.indptr[k + 1]
                cols = [int(r + self.off[g])] + list((Wc.indices[a:b] + self.off[h]).astype(int))
                vals = [esc] + list(-esc * Wc.data[a:b])
                orden = np.argsort(cols)
                A.rows[r + self.off[g]] = [cols[i] for i in orden]
                A.data[r + self.off[g]] = [vals[i] for i in orden]
        self.esc = esc
        self.A = A.tocsc()
        self.lu = spl.splu(self.A, permc_spec="MMD_AT_PLUS_A")

    def _plano(self, g, a):
        return _host(a).astype(float).ravel()

    def _objetivos(self, t):
        """Velocidad, nu_tilde y p objetivo de franja/agujero, con lo de ahora."""
        t_0 = time.perf_counter()
        for g, x in enumerate(self.s):
            tp = self.tipo[g]
            u = np.zeros(tp.size); v = np.zeros(tp.size)
            nut = np.full(tp.size, getattr(x, "nu_tilde_inf", 0.0))
            for g2, fil, h, W, qf in self.enlaces:
                if g2 != g:
                    continue
                d = self.s[h]
                u[fil], v[fil] = self._velocidad(g, h, W @ self._plano(h, d.u),
                                                 W @ self._plano(h, d.v), qf, t)
                if x.turbulento and d.turbulento:
                    nut[fil] = W @ self._plano(h, d.nu_tilde)
            xp, dt = x.xp, x.dtype
            forma = tp.shape
            nuevo = dict(k=np.where(tp > 0, self.k, 0.0), u=u, v=v, nut=nut)
            # en su sitio: el CUDA Graph del paso lee estas direcciones
            if x.penal is None or x.penal["k"].shape != forma:
                x.penal = {k: xp.asarray(a.reshape(forma), dtype=dt) for k, a in nuevo.items()}
            else:
                for k, a in nuevo.items():
                    _poner(x.penal[k], a.reshape(forma))
        for g, lado, partes in self.borde:
            x = self.s[g]
            if partes[0][1] is None:            # un solo donante, el fondo (lo normal)
                _, _, W, qf = partes[0]
                d = self.s[0]
                ub, vb = self._velocidad(g, 0, W @ self._plano(0, d.u), W @ self._plano(0, d.v), qf, t)
            else:
                n = sum(len(idx) for _, idx, _, _ in partes)
                ub, vb = np.empty(n), np.empty(n)
                for h, idx, W, qf in partes:
                    d = self.s[h]
                    ub[idx], vb[idx] = self._velocidad(g, h, W @ self._plano(h, d.u), W @ self._plano(h, d.v), qf, t)
            viejo = x.bc_vel.get(lado)
            if isinstance(viejo, tuple) and getattr(viejo[0], "shape", None) == ub.shape:
                _poner(viejo[0], ub)            # en su sitio, como `penal`
                _poner(viejo[1], vb)
                continue
            ub, vb = (x.xp.asarray(a, dtype=x.dtype) for a in (ub, vb))
            x.bc_u[lado], x.bc_v[lado] = ub, vb
            x.bc_vel[lado] = (ub, vb)
        self.tiempos["objetivos"] += time.perf_counter() - t_0

    # ------------------------------------------------------------------
    def paso(self):
        t = (self.s[0].paso_n + 1) * self.dt          # el nivel nuevo, como `Solver._mover`
        if any(abs(self.giro(g, t)[0] - self.delta_corte[g]) > self.umbral for g in self.movil):
            self._cortar(t)
            for x in self.s:                    # franja y agujero nuevos: se vuelven a grabar
                if x._grafos:
                    x._grafos.clear()
        self._objetivos(t)          # W de la posicion del corte; el giro de los vectores, el de ahora
        t_0 = time.perf_counter()
        est = [x._predictor_g() for x in self.s]
        b = np.zeros(self.off[-1])
        for g, (x, e) in enumerate(zip(self.s, est)):
            d = op.divergencia(e["mx"].astype(np.float64), e["me"].astype(np.float64))
            b[self.off[g]:self.off[g + 1]] = _host(d / self.dt - x.directo.c).ravel()
        for g, tp in enumerate(self.tipo):
            b[np.flatnonzero((tp == 2).ravel()) + self.off[g]] = 0.0
        for g, fil, h, W, _ in self.enlaces:
            # p de franja = interpolada: phi corrige la deriva que haya
            pf, pd = self._plano(g, self.s[g].p)[fil], W @ self._plano(h, self.s[h].p)
            b[fil + self.off[g]] = -self.esc * (pf - pd)
        phi_g = self.lu.solve(b)
        infos = []
        for g, (x, e) in enumerate(zip(self.s, est)):
            phi = x.xp.asarray(phi_g[self.off[g]:self.off[g + 1]].reshape(x.met.J.shape))
            F_xi, F_eta = pr.flujos_de_presion(x.directo.met, phi, x.bc_p, x.corte)
            tipo = e["mx"].dtype
            x.m_xi = (e["mx"].astype(np.float64) - self.dt * F_xi).astype(tipo)
            x.m_eta = (e["me"].astype(np.float64) - self.dt * F_eta).astype(tipo)
            infos.append(x._corrector_g(e, phi.astype(tipo), {"vciclos": [0]}))
            m = x.penal["k"] > 0
            x.u = x.xp.where(m, x.penal["u"], x.u)
            x.v = x.xp.where(m, x.penal["v"], x.v)
        self.tiempos["mallas"] += time.perf_counter() - t_0
        return infos

    def centros_en_fondo(self, g, t=None):
        """Centros de celda de la malla g en ejes del fondo (para dibujar)."""
        t = self.s[0].paso_n * self.dt if t is None else t
        return self._al_fondo(g, *self.c[g], t)

    def desequilibrio(self):
        """max |div m| / flujo de cara en las celdas activas de cada malla."""
        out = []
        for x, t in zip(self.s, self.tipo):
            d = _host(op.divergencia(x.m_xi, x.m_eta))
            esc = _host(abs(x.m_xi[:, 1:]) + abs(x.m_xi[:, :-1]) + abs(x.m_eta[1:]) + abs(x.m_eta[:-1]))
            r = np.abs(d) / np.maximum(esc, 1e-30)
            out.append(float(r[t == 0].max()))
        return out
