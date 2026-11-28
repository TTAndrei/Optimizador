r"""Multigrid de 7 puntos para bloques 3D, construido sobre el de 5 puntos en lote.

    aP p - aW p_W - aE p_E - aS p_S - aN p_N - aC p_corte - aB p_(k-1) - aT p_(k+1) = b

Forma `(nk, ny, nx)` y `aC` `(nk, nx)` (cero donde j=0 no es corte). Las vueltas en i y en k
(costuras periodicas) van en `aW[..., 0]`, `aE[..., -1]`, `aB[0]`, `aT[-1]`: cero si no las
hay, como en el 2D.

**Suavizador**: (1) barrido de lineas eta y xi de todos los planos a la vez -- el
`curvo.multigrid.Sistema` en lote, con los vecinos en k retrasados en el termino
independiente -- y (2) lineas en k, una tridiagonal por columna `(j, i)` en cebra por la
paridad de `i + j` (un hilo por columna, Thomas). Las lineas k hacen falta donde k acopla tanto
como el plano (el fondo cartesiano, el campo lejano); junto a una pared C-H el acoplamiento
fuerte es eta y lo cubren los planos.

**Grupos de topologia**: planos con las mismas columnas de corte van en el mismo `Sistema` en
lote (las lineas eta que cruzan el corte dependen de eso). Un ala con planos colapsados mas
alla de la punta tiene dos grupos.

**Engrosado**: el aglomerado 2x2 del 2D en cada plano (`_engrosar_gpu`) y luego parejas de
planos dentro de cada grupo. La ecuacion gruesa es la suma de las finas (ACM), asi que la
matriz gruesa de Poisson sigue simetrica y el ciclo V con `w` fijo sirve de precondicionador.
"""

from __future__ import annotations

import numpy as np

from curvo import multigrid as mg

_FUENTE = r"""
#define IW(o, i) ((i) > 0 ? (o) - 1 : (o) + nx - 1)
#define IE(o, i) ((i) < nx - 1 ? (o) + 1 : (o) - nx + 1)
extern "C" __global__
void aplicar7({T}* r, const {T}* phi, const {T}* aP, const {T}* aW, const {T}* aE,
              const {T}* aS, const {T}* aN, const {T}* aB, const {T}* aT,
              const {T}* aC, const {T}* b, const int nk, const int ny, const int nx,
              const int residuo)
{
    long long o = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long P = (long long)ny * nx;
    if (o >= P * nk) return;
    int i = o % nx;
    int j = (o / nx) % ny;
    int k = o / P;
    {T} v = aP[o] * phi[o];
    v -= aW[o] * phi[IW(o, i)];
    v -= aE[o] * phi[IE(o, i)];
    if (j > 0)      v -= aS[o] * phi[o - nx];
    if (j < ny - 1) v -= aN[o] * phi[o + nx];
    if (j == 0)     v -= aC[(long long)k * nx + i] * phi[o + nx - 1 - 2 * i];
    v -= aB[o] * phi[k > 0 ? o - P : o + (nk - 1) * P];
    v -= aT[o] * phi[k < nk - 1 ? o + P : o - (nk - 1) * P];
    r[o] = residuo ? (b[o] - v) : v;
}

extern "C" __global__
void retrasado_k({T}* bp, const {T}* phi, const {T}* aB, const {T}* aT, const {T}* b,
                 const int nk, const int ny, const int nx)
{
    long long o = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long P = (long long)ny * nx;
    if (o >= P * nk) return;
    int k = o / P;
    bp[o] = b[o] + aB[o] * phi[k > 0 ? o - P : o + (nk - 1) * P]
                 + aT[o] * phi[k < nk - 1 ? o + P : o - (nk - 1) * P];
}

// Una linea k por hilo: columnas (j, i) con (i + j) % 2 == paridad. Vecinos del plano y del
// corte retrasados; la vuelta en k (periodica) tambien.
extern "C" __global__
void lineas_k({T}* phi, const {T}* aP, const {T}* aW, const {T}* aE,
              const {T}* aS, const {T}* aN, const {T}* aB, const {T}* aT,
              const {T}* aC, const {T}* b, {T}* cp, {T}* dp,
              const int nk, const int ny, const int nx, const int paridad)
{
    long long P = (long long)ny * nx;
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= P) return;
    int j = t / nx;
    int i = t % nx;
    if (((i + j) & 1) != paridad) return;
    long long o0 = t;
    {T} c = 0, d = 0;
    for (int k = 0; k < nk; ++k) {
        long long o = o0 + k * P;
        {T} r = b[o];
        r += aW[o] * phi[IW(o, i)];
        r += aE[o] * phi[IE(o, i)];
        if (j > 0)      r += aS[o] * phi[o - nx];
        if (j < ny - 1) r += aN[o] * phi[o + nx];
        if (j == 0)     r += aC[(long long)k * nx + i] * phi[o + nx - 1 - 2 * i];
        if (k == 0)      r += aB[o] * phi[o + (nk - 1) * P];
        if (k == nk - 1) r += aT[o] * phi[o - (nk - 1) * P];
        {T} sub = (k > 0) ? aB[o] : ({T})0;
        {T} den = aP[o] - sub * c;
        c = ((k < nk - 1) ? aT[o] : ({T})0) / den;
        d = (r + sub * d) / den;
        cp[k * P + t] = c;
        dp[k * P + t] = d;
    }
    phi[o0 + (nk - 1) * P] = d;
    for (int k = nk - 2; k >= 0; --k) {
        d = dp[k * P + t] + cp[k * P + t] * d;
        phi[o0 + k * P] = d;
    }
}
"""

_MODS = {}
_HILOS = 128


def _mod(dtype):
    if dtype not in _MODS:
        import cupy as cp
        tipo = {np.dtype("float32"): "float", np.dtype("float64"): "double"}[np.dtype(dtype)]
        _MODS[dtype] = cp.RawModule(code=_FUENTE.replace("{T}", tipo),
                                    options=("--use_fast_math",))
    return _MODS[dtype]


def _rej(n):
    return ((int(n) + _HILOS - 1) // _HILOS,), (_HILOS,)


class Sistema3D:
    """Coeficientes `(nk, ny, nx)`. `grupos` = lista de `(k0, k1, activo)` con `activo` la
    mascara `(nx,)` de columnas de corte del grupo (por defecto, uno solo deducido de `aC`).
    Campos: `phi` `(nk, ny, nx)` o `(nc, nk, ny, nx)`."""

    def __init__(self, aP, aW, aE, aS, aN, aB, aT, b, aC=None, grupos=None, xi=True,
                 lineas_k=True):
        import cupy as cp
        self.xp = cp
        self.aP, self.aW, self.aE, self.aS, self.aN = aP, aW, aE, aS, aN
        self.aB, self.aT, self.b = aB, aT, b
        self.nk, self.ny, self.nx = aP.shape
        self.aC = cp.zeros((self.nk, self.nx), aP.dtype) if aC is None else aC
        self.xi = xi
        self.con_k = lineas_k
        if grupos is None:
            act = np.asarray(cp.asnumpy(self.aC != 0).any(axis=0))
            grupos = [(0, self.nk, act)]
        self.grupos = grupos
        # planos rojo-negro por grupo: pares y luego impares, cada color con los vecinos k ya
        # actualizados (Gauss-Seidel en k). Con Jacobi en k el modo alterno no se amortigua
        # donde k domina y el PCG se queda en 0.99 (C extruida con dz = 0.0125).
        self.planos = []
        for k0, k1, act in grupos:
            colores = []
            for c in (0, 1):
                ks = slice(k0 + c, k1, 2)
                if k0 + c >= k1:
                    continue
                cc = lambda a: cp.ascontiguousarray(a[ks])            # noqa: E731
                colores.append((ks, mg.Sistema(cc(aP), cc(aW), cc(aE), cc(aS), cc(aN),
                                               cp.zeros_like(cc(aP)), cc(self.aC),
                                               activo=act, xi=xi)))
            self.planos.append(colores)
        m = _mod(aP.dtype)
        self._k_apl = m.get_function("aplicar7")
        self._k_ret = m.get_function("retrasado_k")
        self._k_lin = m.get_function("lineas_k")
        self._i = tuple(np.int32(v) for v in (self.nk, self.ny, self.nx))
        self._rasca = (cp.empty_like(aP), cp.empty_like(aP))

    # -- operador ------------------------------------------------------------
    def aplicar(self, phi, b=None, residuo=False):
        xp = self.xp
        if phi.ndim == 4:
            bb = [None] * phi.shape[0] if b is None else b
            return xp.stack([self.aplicar(phi[q], bb[q], residuo) for q in range(phi.shape[0])])
        r = xp.empty_like(phi)
        self._k_apl(*_rej(phi.size), (r, phi, self.aP, self.aW, self.aE, self.aS, self.aN,
                                     self.aB, self.aT, self.aC, phi if b is None else b,
                                     *self._i, np.int32(residuo)))
        return r

    def residuo(self, phi):
        return self.aplicar(phi, self.b, residuo=True)

    # -- suavizado -------------------------------------------------------------
    def _planos(self, phi, invertido):
        xp = self.xp
        campos = [phi] if phi.ndim == 3 else list(phi)
        bs = [self.b] if phi.ndim == 3 else list(self.b)
        orden = (0, 1) if not invertido else (1, 0)
        for color in orden:
            bp = []
            for x, b in zip(campos, bs):
                t = xp.empty_like(x)
                self._k_ret(*_rej(x.size), (t, x, self.aB, self.aT, b, *self._i))
                bp.append(t)
            for colores in self.planos:
                if color >= len(colores):
                    continue
                ks, s = colores[color]
                if len(campos) == 2:
                    xs = xp.stack([campos[0][ks], campos[1][ks]])
                    s.b = xp.stack([bp[0][ks], bp[1][ks]])
                    s.suavizar(xs, 1, invertido)
                    campos[0][ks], campos[1][ks] = xs[0], xs[1]
                else:
                    for x, t in zip(campos, bp):
                        xs = xp.ascontiguousarray(x[ks])
                        s.b = xp.ascontiguousarray(t[ks])
                        s.suavizar(xs, 1, invertido)
                        x[ks] = xs

    def _lineas_k(self, phi, paridad):
        campos = [phi] if phi.ndim == 3 else list(phi)
        bs = [self.b] if phi.ndim == 3 else list(self.b)
        for x, b in zip(campos, bs):
            self._k_lin(*_rej(self.ny * self.nx), (x, self.aP, self.aW, self.aE, self.aS, self.aN,
                                      self.aB, self.aT, self.aC, b, *self._rasca,
                                      *self._i, np.int32(paridad)))

    def suavizar(self, phi, veces=1, invertido=False):
        orden = [("p", 0)] + ([("k", 0), ("k", 1)] if self.con_k else [])
        if invertido:
            orden.reverse()
        for _ in range(veces):
            for tipo, par in orden:
                if tipo == "p":
                    self._planos(phi, invertido)
                else:
                    self._lineas_k(phi, par)

    # -- Dirichlet (franja y agujero de la quimera) ----------------------------
    def fijar(self, fijo):
        """Filas `fijo` (bool `(nk, ny, nx)`) pasan a identidad y su acoplamiento con las
        libres se lleva al termino independiente (`b_fijo`): la matriz sigue simetrica.
        Devuelve un Sistema3D nuevo; `.b_fijo(valores)` da la contribucion."""
        xp = self.xp
        lib = ~fijo
        z = lambda a: xp.where(lib, a, 0.0).astype(a.dtype)            # noqa: E731
        vec = {}

        def vecino(a, desp, eje):
            n = xp.roll(fijo, desp, axis=eje)       # fijo del vecino (con vuelta, como el kernel)
            q = xp.where(lib & n, a, 0.0).astype(a.dtype)
            return xp.where(n, 0.0, a).astype(a.dtype), q
        aW, vec["W"] = vecino(z(self.aW), 1, 2)
        aE, vec["E"] = vecino(z(self.aE), -1, 2)
        aS, vec["S"] = vecino(z(self.aS), 1, 1)
        aN, vec["N"] = vecino(z(self.aN), -1, 1)
        aB, vec["B"] = vecino(z(self.aB), 1, 0)
        aT, vec["T"] = vecino(z(self.aT), -1, 0)
        aS = xp.where(xp.arange(self.ny)[None, :, None] == 0, 0.0, aS).astype(aS.dtype)
        aN = xp.where(xp.arange(self.ny)[None, :, None] == self.ny - 1, 0.0, aN).astype(aN.dtype)
        aS[:, 0] = 0.0
        # corte: vecino espejo en j=0
        esp = fijo[:, 0, ::-1]
        aC = xp.where(lib[:, 0], self.aC, 0.0).astype(self.aC.dtype)
        vec["C"] = xp.where(esp, aC, 0.0).astype(aC.dtype)
        aC = xp.where(esp, 0.0, aC).astype(aC.dtype)
        aP = xp.where(fijo, 1.0, self.aP).astype(self.aP.dtype)
        nuevo = Sistema3D(aP, aW, aE, aS, aN, aB, aT, xp.zeros_like(aP), aC,
                          grupos=self.grupos, xi=self.xi, lineas_k=self.con_k)
        nuevo._vec = vec
        nuevo._fijo = fijo
        return nuevo

    def b_fijo(self, val):
        """Termino independiente de las filas fijas (`val` en ellas) mas lo que las libres
        reciben de sus vecinas fijas."""
        xp, v = self.xp, self._vec
        b = xp.where(self._fijo, val, 0.0).astype(val.dtype)
        b += v["W"] * xp.roll(val, 1, axis=2) + v["E"] * xp.roll(val, -1, axis=2)
        b += v["S"] * xp.roll(val, 1, axis=1) + v["N"] * xp.roll(val, -1, axis=1)
        b += v["B"] * xp.roll(val, 1, axis=0) + v["T"] * xp.roll(val, -1, axis=0)
        b[:, 0] += v["C"] * val[:, 0, ::-1]
        return b


# ---------------------------------------------------------------------------
# Jerarquia
# ---------------------------------------------------------------------------
def _restringir_plano(a, bloq, ncy, ncx, ny, nx):
    """Suma por bloques 2x2 de cada plano (kernel `restringir` del 2D en lote)."""
    xp = mg.xp_de(a)
    nb = a.shape[0]
    out = xp.empty((nb, ncy, ncx), a.dtype)
    mg._modulo(a.dtype).get_function("restringir")(*mg._rejilla(ncy * ncx, nb), (
        out, a, *bloq, np.int32(ncy), np.int32(ncx), np.int32(nx), np.int32(ny)))
    return out


class Nivel:
    """Mapas de un nivel grueso: en plano (`kj`, `ki`, `bloq`) y en k (`kk`, `pri`, `ult`)."""


def _parejas_k(grupos):
    """Mapa fino->grueso en k, primer y ultimo fino de cada grueso, y grupos gruesos."""
    kk, pri, ult, gr = [], [], [], []
    K = 0
    for k0, k1, act in grupos:
        g0 = K
        for k in range(k0, k1, 2):
            pri.append(k)
            ult.append(min(k + 1, k1 - 1))
            kk += [K] * (min(k + 2, k1) - k)
            K += 1
        gr.append((g0, K, act))
    return np.array(kk), np.array(pri), np.array(ult), gr


def engrosar(s, en_plano=True, en_k=True):
    """Sistema3D grueso y su `Nivel`."""
    xp = s.xp
    nv = Nivel()
    nv.plano = en_plano
    if en_plano:
        kj, ncy = mg._mapa(s.ny)
        ki, ncx = mg._mapa(s.nx, simetrico=True)
        bloq = tuple(xp.asarray(a) for a in (*mg._bloques(kj, ncy), *mg._bloques(ki, ncx)))
        trozos, grupos = [], []
        for (k0, k1, act) in s.grupos:
            sl = slice(k0, k1)
            p = mg.Sistema(s.aP[sl], s.aW[sl], s.aE[sl], s.aS[sl], s.aN[sl],
                           xp.zeros_like(s.aP[sl]), s.aC[sl], activo=act, xi=s.xi)
            h = mg._engrosar_gpu(p, ncy, ncx, bloq)
            trozos.append(h)
            ac = np.zeros(ncx, bool)
            if act.any():
                ac[ki[act & (np.arange(s.nx) != s.nx - 1 - np.arange(s.nx))]] = True
            grupos.append((k0, k1, ac))
        cat = lambda n: xp.concatenate([getattr(h, n) for h in trozos])   # noqa: E731
        aP, aW, aE, aS, aN = (cat(n) for n in ("aP", "aW", "aE", "aS", "aN"))
        aC = cat("aC") if all(h.aC is not None for h in trozos) else xp.zeros((s.nk, ncx), s.aP.dtype)
        aB = _restringir_plano(s.aB, bloq, ncy, ncx, s.ny, s.nx)
        aT = _restringir_plano(s.aT, bloq, ncy, ncx, s.ny, s.nx)
        nv.kj, nv.ki, nv.bloq = xp.asarray(kj.astype(np.int32)), xp.asarray(ki.astype(np.int32)), bloq
        nv.ny, nv.nx = s.ny, s.nx
    else:
        aP, aW, aE, aS, aN, aB, aT, aC = s.aP, s.aW, s.aE, s.aS, s.aN, s.aB, s.aT, s.aC
        grupos = list(s.grupos)
        ncy, ncx = s.ny, s.nx
    nv.k = en_k
    if en_k:
        kk, pri, ult, grupos = _parejas_k(grupos)
        par = xp.asarray(pri != ult)[:, None, None]
        P, U = xp.asarray(pri), xp.asarray(ult)
        sum2 = lambda a: a[P] + xp.where(par, a[U], 0.0)                  # noqa: E731
        aPc = sum2(aP) - xp.where(par, aT[P] + aB[U], 0.0)
        aW, aE, aS, aN = sum2(aW), sum2(aE), sum2(aS), sum2(aN)
        aC = aC[P] + xp.where(par[:, :, 0], aC[U], 0.0)
        aB, aT = aB[P], aT[U]
        aP = aPc
        nv.kk, nv.pri, nv.ult, nv.par = xp.asarray(kk), P, U, par
    # Escala uniforme: la aglomeracion deja x2 las caras de las direcciones engrosadas y x1 las
    # demas; el ciclo con w = 2 fijo sobrecorregiria esas. Se doblan las de la direccion no
    # engrosada (y su parte de la diagonal): el grueso queda x2 en todas y sigue simetrico.
    if ESCALA and en_plano and not en_k:
        aP = aP + aB + aT
        aB, aT = 2.0 * aB, 2.0 * aT
    elif ESCALA and en_k and not en_plano:
        aP = aP + aW + aE + aS + aN
        aP[:, 0, :] += aC
        aW, aE, aS, aN, aC = 2.0 * aW, 2.0 * aE, 2.0 * aS, 2.0 * aN, 2.0 * aC
    tipo = s.aP.dtype
    c = [a.astype(tipo) for a in (aP, aW, aE, aS, aN, aB, aT)]
    g = Sistema3D(*c, xp.zeros_like(c[0]), aC.astype(tipo), grupos=grupos, xi=s.xi,
                  lineas_k=s.con_k)
    return g, nv


RAZON = 512
RAZON_K = 0.5
ESCALA = True


def _razon_k(s):
    xp = s.xp
    plano = s.aW + s.aE + s.aS + s.aN
    r = (s.aB + s.aT) / xp.maximum(plano, 1e-30)
    return float(xp.median(r[:, ::max(1, s.ny // 16), ::max(1, s.nx // 32)]))


def jerarquia(s, minimo=None):
    """[(Sistema3D, Nivel)] de fino a grueso."""
    total = s.nk * s.ny * s.nx
    minimo = max(64, total // RAZON) if minimo is None else minimo
    niveles = [(s, None)]
    while s.nk * s.ny * s.nx > minimo:
        _, ncy = mg._mapa(s.ny)
        _, ncx = mg._mapa(s.nx, simetrico=True)
        en_plano = ncy * ncx < s.ny * s.nx and s.ny > 2 and s.nx > 2
        # semi-engrosado: parejas en k solo donde k acopla como el plano; si no, aglomerar en k
        # mezcla planos casi independientes y la correccion gruesa no sirve (PCG 0.80 frente
        # a 0.15 en la C extruida). El engrosado en plano dobla la razon en cada nivel.
        en_k = any(k1 - k0 > 1 for k0, k1, _ in s.grupos) and _razon_k(s) > RAZON_K
        if not (en_plano or en_k):
            break
        s, nv = engrosar(s, en_plano, en_k)
        niveles.append((s, nv))
    return niveles


def _restringir(r, nv, s_fino):
    if nv.plano:
        if r.ndim == 4:
            r = mg.xp_de(r).stack([_restringir_plano(x, nv.bloq, len(nv.bloq[0]),
                                                     len(nv.bloq[2]), nv.ny, nv.nx) for x in r])
        else:
            r = _restringir_plano(r, nv.bloq, len(nv.bloq[0]), len(nv.bloq[2]), nv.ny, nv.nx)
    if nv.k:
        xp = mg.xp_de(r)
        ej = r.ndim - 3
        P, U, par = nv.pri, nv.ult, nv.par
        if ej:
            r = xp.take(r, P, axis=1) + xp.where(par, xp.take(r, U, axis=1), 0.0)
        else:
            r = r[P] + xp.where(par, r[U], 0.0)
    return r


def _prolongar(e, nv):
    xp = mg.xp_de(e)
    ej = e.ndim - 3
    if nv.k:
        e = xp.take(e, nv.kk, axis=ej)
    if nv.plano:
        e = e[..., nv.kj[:, None], nv.ki[None, :]]
    return e


def ciclo_v(niveles, phi, nivel=0, pre=2, post=2, grueso=4, w=None):
    """Ciclo V con peso de Rayleigh (`w=None`, transporte) o fijo (`w`, PCG). Ver el 2D."""
    s = niveles[nivel][0]
    xp = s.xp
    if nivel == len(niveles) - 1:
        s.suavizar(phi, grueso)
        return phi
    s.suavizar(phi, pre)
    sc, nv = niveles[nivel + 1]
    r = s.residuo(phi)
    sc.b = _restringir(r, nv, s).astype(phi.dtype)
    e = xp.zeros_like(sc.b)
    ciclo_v(niveles, e, nivel + 1, pre, post, grueso, w)
    ef = _prolongar(e, nv)
    if w is None:
        ejes = (-3, -2, -1)
        den = (ef * s.aplicar(ef)).sum(axis=ejes)
        num = (r * ef).sum(axis=ejes)
        peso = xp.clip(num / xp.where(xp.abs(den) > 1e-30, den, 1e-30), 0.5, 4.0)
        if peso.ndim:
            peso = peso[:, None, None, None]
    else:
        peso = w
    phi += (peso * ef).astype(phi.dtype)
    s.suavizar(phi, post, invertido=w is not None)
    return phi


def resolver(s, phi=None, tol=None, ciclos=40, pre=2, post=2, niveles=None, fijos=None):
    xp = s.xp
    phi = xp.zeros_like(s.b) if phi is None else phi
    niveles = jerarquia(s) if niveles is None else niveles
    tol = mg.tolerancia(s.aP.dtype, tol)
    if fijos is not None:
        for _ in range(fijos):
            ciclo_v(niveles, phi, pre=pre, post=post)
        return phi, {"vciclos": fijos, "residuos": []}
    ejes = (-3, -2, -1)
    escala = xp.maximum(xp.abs(s.b).max(axis=ejes), 1e-30)

    def resid():
        return float((xp.abs(s.residuo(phi)).max(axis=ejes) / escala).max())
    hist = [resid()]
    k = -1
    for k in range(ciclos):
        ciclo_v(niveles, phi, pre=pre, post=post)
        if k % 2 == 1 or k == ciclos - 1:
            hist.append(resid())
            if hist[-1] <= tol or (len(hist) > 2 and hist[-1] > 0.9 * hist[-2]
                                   and hist[-1] < max(1e-8, 1e3 * tol)):
                break
    return phi, {"vciclos": k + 1, "residuos": hist}


def resolver_pcg(s, phi=None, tol=None, ciclos=60, pre=2, post=2, niveles=None, w=2.0,
                 fijos=None):
    """PCG con el ciclo V simetrico de precondicionador (ver `curvo.multigrid`)."""
    xp = s.xp
    niveles = jerarquia(s) if niveles is None else niveles
    phi = xp.zeros_like(s.aP) if phi is None else phi
    tol = mg.tolerancia(s.aP.dtype, tol)
    if fijos == 0:
        return phi, {"vciclos": 0, "residuos": []}
    comprobar = fijos is None
    tope = ciclos if comprobar else fijos
    hist = []
    escala = max(float(xp.abs(s.b).max()), 1e-300) if comprobar else 1.0
    r = s.residuo(phi)
    if comprobar:
        hist.append(float(xp.abs(r).max()) / escala)
        if hist[0] <= tol:
            return phi, {"vciclos": 0, "residuos": hist}

    def prec(r):
        prev = s.b
        s.b = r
        z = ciclo_v(niveles, xp.zeros_like(r), pre=pre, post=post, w=w)
        s.b = prev
        return z
    z = prec(r)
    d = z.copy()
    rz = (r * z).sum()
    v = 1
    for k in range(tope):
        Ad = s.aplicar(d)
        den = (d * Ad).sum()
        alfa = rz / xp.where(xp.abs(den) > 1e-30, den, 1e-30)
        phi += alfa * d
        r -= alfa * Ad
        if comprobar and (k % 2 == 1 or k == tope - 1):
            hist.append(float(xp.abs(r).max()) / escala)
            if hist[-1] <= tol:
                break
        if not comprobar and k == tope - 1:
            break
        z = prec(r)
        rz2 = (r * z).sum()
        d = z + (rz2 / xp.where(xp.abs(rz) > 1e-30, rz, 1e-30)) * d
        rz = rz2
        v += 1
    utiles = [b / a for a, b in zip(hist[:-1], hist[1:]) if a > 0]
    return phi, {"vciclos": v, "residuos": hist,
                 "factor": float(np.median(utiles)) if utiles else 0.0}
