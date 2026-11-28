r"""Quimera 3D: bloques estructurados solapados (cuerpo + fondo), un `Bloque` por malla.

- **Corte implicito por distancia a pared**: una celda del bloque g queda cubierta si cae
  dentro de otro bloque h cuya pared esta mas cerca que la de g (el fondo no tiene pared:
  distancia infinita). Dentro de un solido (test por la cara de pared mas cercana y el signo
  de su normal) es agujero.
- **Franja**: las cubiertas a <= `capas` celdas de una activa, mas las `capas` ultimas
  capas de las caras `neumann` de cada bloque de cuerpo. El resto de cubiertas es agujero.
- **Interpolacion**: minimos cuadrados lineales con los 8 centros activos mas cercanos del
  donante; exacta para campos lineales. En GPU: recogida + pesos.
- **Momento y SA**: Brinkman en franja y agujero (`Bloque.penal`), objetivo interpolado con
  un paso de retraso; tras el corrector se clavan al objetivo, como el 2D.
- **Presion**: PCG por bloque con las filas de franja Dirichlet (p interpolada del donante)
  y agujero phi = 0; `SCHWARZ` pasadas Gauss-Seidel entre bloques por paso. La continuidad
  no se impone en la franja (`desequilibrio` lo mide).

Bloques en una o varias GPUs (`Bloque.dev`). Con varias, cada fase del paso corre con un hilo
por GPU (CuPy suelta el GIL al sincronizar) y el Schwarz de presion pasa de Gauss-Seidel a
Jacobi entre bloques (todos leen el phi de la pasada anterior): mismo punto fijo, resultado
determinista. La franja se interpola en la GPU del donante y solo viaja el vector de franja.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree

from curvo import turbulencia as tu

from . import operadores3d as o3
from .bloque import distancia_a_paredes

SCHWARZ = 3
FINO = 0.8      # un bloque sin pared cubre a otro si su celda es < FINO veces la de este
VECINOS = 8


def _radio(m64):
    """Distancia maxima del centro de cada celda a sus 8 vertices (tamano para contener)."""
    P = np.stack([m64.X, m64.Y, m64.Z], -1)
    nk, ny, nx = m64.V.shape
    r = np.zeros(m64.V.shape)
    for a in (0, 1):
        for b in (0, 1):
            for e in (0, 1):
                v = P[a:a + nk, b:b + ny, e:e + nx]
                r = np.maximum(r, np.linalg.norm(v - m64.c, axis=-1))
    return r


def _dilatar(m, veces, caras, corte):
    """Dilatacion por vecinos de 7 puntos, con costuras periodicas y el corte (espejo j=0)."""
    m = m.copy()
    for _ in range(veces):
        n = m.copy()
        for eje, (lo, hi) in zip((2, 1, 0), o3.LADOS):
            per = caras.get(lo) == "per"
            if per:
                n |= np.roll(m, 1, eje) | np.roll(m, -1, eje)
            else:
                s = [slice(None)] * 3
                t = [slice(None)] * 3
                s[eje], t[eje] = slice(1, None), slice(None, -1)
                n[tuple(s)] |= m[tuple(t)]
                n[tuple(t)] |= m[tuple(s)]
        if corte is not None:
            n[:, 0] |= np.where(corte, m[:, 0, ::-1], False)
        m = n
    return m


def _ls(P, q, w0):
    """Fila 0 de la pseudoinversa LS lineal ponderada (`w0` 0/1 = punto usable)."""
    d = P - q[:, None, :]
    esc = np.maximum(np.sqrt((w0[..., None] * d * d).sum((1, 2)) / np.maximum(w0.sum(1), 1)),
                     1e-300)[:, None, None]
    A = np.concatenate([np.ones(d.shape[:2] + (1,)), d / esc], -1) * w0[..., None]
    AtA = np.einsum("nki,nkj->nij", A, A)
    AtA[:, 1:, 1:] += np.diag([1e-12, 1e-12, 1e-9])   # sin z: dz = 0 (plano de simetria)
    e0 = np.zeros((len(q), 4, 1))
    e0[:, 0] = 1.0
    c = np.linalg.solve(AtA, e0)[..., 0]
    return np.einsum("nki,ni->nk", A, c) * w0


def pesos_ls(c, activo, q, arbol=None):
    """Interpolacion lineal LS de los puntos `q` `(n, 3)` sobre los centros `c`
    `(nk, ny, nx, 3)` de un bloque, solo con celdas `activo`. Plantilla por indices: el
    cubo 2x2x2 de centros que rodea al punto (los vecinos mas cercanos a secas salen
    alineados en una linea j de capa limite y el ajuste degenera); si alguno no es activo,
    las activas del 3x3x3. Devuelve indices planos `(n, 27)`, pesos y la distancia al
    centro mas cercano."""
    nk, ny, nx = c.shape[:3]
    cf = c.reshape(-1, 3)
    arbol = cKDTree(cf[activo.ravel()]) if arbol is None else arbol
    act = np.flatnonzero(activo.ravel())
    dist, i0 = arbol.query(q, workers=-1)
    i0 = act[i0]
    k, j, i = np.unravel_index(i0, (nk, ny, nx))
    sg = []
    for ax, (kk, jj, ii) in enumerate(((1, 0, 0), (0, 1, 0), (0, 0, 1))):
        hi = np.ravel_multi_index((np.minimum(k + kk, nk - 1), np.minimum(j + jj, ny - 1),
                                   np.minimum(i + ii, nx - 1)), (nk, ny, nx))
        lo = np.ravel_multi_index((np.maximum(k - kk, 0), np.maximum(j - jj, 0),
                                   np.maximum(i - ii, 0)), (nk, ny, nx))
        sg.append(np.where(((q - cf[i0]) * (cf[hi] - cf[lo])).sum(-1) >= 0, 1, -1))
    off = np.array([(a, b, e) for a in (-1, 0, 1) for b in (-1, 0, 1) for e in (-1, 0, 1)])
    K = np.clip(k[:, None] + off[None, :, 0], 0, nk - 1)
    J = np.clip(j[:, None] + off[None, :, 1], 0, ny - 1)
    I = np.clip(i[:, None] + off[None, :, 2], 0, nx - 1)
    idx = np.ravel_multi_index((K, J, I), (nk, ny, nx))
    ok = activo.ravel()[idx].astype(float)
    # recortadas en los bordes del bloque: repiten otra entrada, fuera
    ok *= ((K == k[:, None] + off[None, :, 0]) & (J == j[:, None] + off[None, :, 1])
           & (I == i[:, None] + off[None, :, 2]))
    cubo = np.ones((len(q), 27))
    for ax, s in zip(range(3), sg):
        o = off[None, :, ax]
        cubo *= ((o == 0) | (o == s[:, None])).astype(float)
    w0 = cubo * ok
    lleno = (cubo * (1.0 - activo.ravel()[idx])).sum(1) == 0
    w0 = np.where(lleno[:, None], w0, ok)
    w = _ls(cf[idx], q, w0)
    return idx, w, dist


class Quimera3D:
    def __init__(self, bloques, capas=2, k=1e6, solape=4):
        self.b = bloques
        self.capas, self.k, self.solape = capas, float(k), solape
        self.dt = bloques[0].dt
        if any(abs(x.dt - self.dt) > 0 for x in bloques):
            raise ValueError("quimera: el mismo dt en todos los bloques")
        self.tiempos = {"corte": 0.0, "objetivos": 0.0, "pasos": 0.0}
        t0 = time.perf_counter()
        self._cortar()
        self.tiempos["corte"] = time.perf_counter() - t0
        c_all = np.concatenate([x.m64.c.reshape(-1, 3) for x in bloques])
        d = distancia_a_paredes(bloques, c_all)
        o = 0
        for x in bloques:
            n = x.m64.V.size
            with x.dev:
                x.poner_distancia(d[o:o + n].reshape(x.m64.V.shape))
            o += n
        self._aplicar_tipos()
        devs = sorted({x.dev.id for x in bloques})
        self.grupos = [[(g, x) for g, x in enumerate(bloques) if x.dev.id == d] for d in devs]
        self._pool = ThreadPoolExecutor(len(devs)) if len(devs) > 1 else None

    def _fase(self, f):
        """f(g, x) para cada bloque, dentro de su dispositivo; un hilo por GPU si hay varias."""
        def grupo(gr):
            for g, x in gr:
                with x.dev:
                    f(g, x)
        if self._pool is None:
            grupo(self.grupos[0])
        else:
            for r in [self._pool.submit(grupo, gr) for gr in self.grupos]:
                r.result()

    # ------------------------------------------------------------------
    def _cortar(self):
        B = self.b
        G = len(B)
        c = [x.m64.c.reshape(-1, 3) for x in B]
        rad = [_radio(x.m64).ravel() for x in B]
        rad27 = [maximum_filter(_radio(x.m64), size=3, mode="nearest").ravel() for x in B]
        arb = [cKDTree(ci) for ci in c]
        pared = [x.caras_de_pared() for x in B]
        arb_p = [None if w is None else cKDTree(w[0][w[2]]) for w in pared]
        npar = [None if w is None else w[1][w[2]] for w in pared]
        # capas exteriores de las caras neumann (borde de quimera) de cada bloque
        def capas_borde(x, n):
            bm = np.zeros(x.m64.V.shape, bool)
            for eje, (lo, hi) in zip((2, 1, 0), o3.LADOS):
                for cual, lado in ((0, lo), (1, hi)):
                    if x.caras.get(lado) == "neumann":
                        s = [slice(None)] * 3
                        s[eje] = slice(0, n) if cual == 0 else slice(-n, None)
                        bm[tuple(s)] = True
            return bm.ravel()
        borde = [capas_borde(x, self.capas) for x in B]
        # lo que cubre un bloque de cuerpo empieza `solape` capas dentro de su franja: sin
        # ese solape las dos franjas interpolan una encima de otra y el Schwarz de presion
        # oscila y diverge (esfera Re 100: |p| x10 cada 20 pasos)
        interior = [~capas_borde(x, self.capas + self.solape) for x in B]
        d_propia = [np.full(len(c[g]), np.inf) if arb_p[g] is None else arb_p[g].query(c[g], workers=-1)[0]
                    for g in range(G)]

        def dentro(h, q):
            """(puntos de q en el dominio util de h (no en su borde de quimera), los mismos sin
            las `solape` capas siguientes, tamano de celda de h en el punto)."""
            # radio maximo de los 27 vecinos: en celdas estiradas (fondo x4 frente a una caja de
            # refino) el centro mas cercano no es el de la celda que contiene al punto
            dist, i = arb[h].query(q, workers=-1)
            en = dist < rad27[h][i]
            return en & ~borde[h][i], en & interior[h][i], rad[h][i]

        def solido(h, q):
            if arb_p[h] is None:
                return np.zeros(len(q), bool)
            dist, i = arb_p[h].query(q, workers=-1)
            cf = arb_p[h].data[i]
            return ((q - cf) * npar[h][i]).sum(-1) < 0.0

        tipo, dueno = [], []
        for g in range(G):
            n = len(c[g])
            mejor = np.full(n, np.inf)
            d_cub = np.full(n, np.inf)
            don = np.full(n, -1)
            r_don = np.full(n, np.inf)
            fuera = np.zeros(n, bool)
            fino = np.zeros(n, bool)
            for h in range(G):
                if h == g:
                    continue
                en, en_m, r_h = dentro(h, c[g])
                if arb_p[h] is not None:
                    # dentro del solido de h: agujero (si el punto esta cerca de su pared)
                    cerca = np.flatnonzero(arb_p[h].query(c[g], workers=-1, distance_upper_bound=0.5)[0] < 0.5)
                    fuera[cerca[solido(h, c[g][cerca])]] = True
                dh = np.full(n, np.inf) if arb_p[h] is None else arb_p[h].query(c[g], workers=-1)[0]
                # donante: el de pared mas cercana; sin ninguno, el bloque sin pared (fondo o caja
                # de refino) de celda mas fina. Entre bloques sin pared cubre el mas fino.
                if arb_p[h] is None:
                    cand = en & ~np.isfinite(mejor) & (r_h < r_don)
                    r_don = np.where(cand, r_h, r_don)
                    if arb_p[g] is None:
                        fino |= en_m & (r_h < FINO * rad[g])
                else:
                    cand = en & (dh <= mejor)
                    mejor = np.where(cand, dh, mejor)
                don = np.where(cand, h, don)
                # cubre solo con margen; donar puede desde toda la zona util
                cubre = np.where(en_m & (dh < d_cub), dh, d_cub) if arb_p[h] is not None else d_cub
                d_cub = cubre
            cub = (d_cub < d_propia[g]) | fuera | fino
            forma = B[g].m64.V.shape
            corte = B[g].m64.corte if B[g].m64.corte.any() else None
            m = cub.reshape(forma)
            fr = _dilatar(~m, self.capas, B[g].caras, corte) & m & ~fuera.reshape(forma)
            fr |= borde[g].reshape(forma) & ~fuera.reshape(forma)
            tp = np.where(m, 2, 0).astype(np.int8)
            tp[borde[g].reshape(forma)] = 2
            tp[fr] = 1
            tipo.append(tp)
            dueno.append(don)
        self.tipo, self.dueno = tipo, dueno

        # enlaces de franja: (g, filas planas, h, idx en h (n, 8), pesos (n, 8))
        self.enlaces, self.huerfanas = [], 0
        for g in range(G):
            fr = np.flatnonzero(tipo[g].ravel() == 1)
            don = dueno[g][fr]
            if (don < 0).any():
                self.huerfanas += int((don < 0).sum())
                raise ValueError(f"quimera: {int((don < 0).sum())} celdas de franja del bloque "
                                 f"{B[g].nombre} sin donante")
            for h in np.unique(don):
                filas = fr[don == h]
                ia, w, d0 = pesos_ls(B[h].m64.c, tipo[h] == 0, c[g][filas])
                lejos = d0 > 2.0 * rad[h][ia[:, 13]]
                if lejos.any():
                    self.huerfanas += int(lejos.sum())
                self.enlaces.append((g, filas, int(h), ia, w))
        self.n_celdas = [x.m64.V.size for x in B]

    def _aplicar_tipos(self):
        for g, x in enumerate(self.b):
            with x.dev:
                tp = x.xp.asarray(self.tipo[g])
                self.b[g]._tp = tp
                x.activo = tp == 0
                x.fijar_presion(tp > 0)
        # filas en el dispositivo del receptor; indices y pesos en el del donante
        self._gpu = []
        for g, f, h, i, w in self.enlaces:
            x, y = self.b[g], self.b[h]
            with x.dev:
                f = x.xp.asarray(f)
            with y.dev:
                self._gpu.append((g, f, h, y.xp.asarray(i), y.xp.asarray(w, dtype=y.dtype)))

    # ------------------------------------------------------------------
    def _interp(self, g, campo):
        """Valores de `campo(h)` (array del bloque h) en las celdas de franja de g."""
        x = self.b[g]
        xp = x.xp
        out = xp.zeros(x.m.V.size, dtype=x.dtype)
        for g2, filas, h, idx, w in self._gpu:
            if g2 == g:
                y = self.b[h]
                if y.dev.id == x.dev.id:
                    out[filas] = (campo(h).ravel()[idx] * w).sum(1)
                else:
                    with y.dev:
                        v = (campo(h).ravel()[idx] * w).sum(1)
                    out[filas] = xp.asarray(v)
        return out.reshape(x.m.V.shape)

    def _objetivos(self):
        t0 = time.perf_counter()
        self._fase(self._objetivo)
        self.tiempos["objetivos"] += time.perf_counter() - t0

    def _objetivo(self, g, x):
        xp = x.xp
        fr = ~x.activo
        u = [self._interp(g, lambda h, q=q: self.b[h].u[q]) for q in range(3)]
        u = [xp.where(self.tipo_gpu(g) == 1, u[q], 0.0).astype(x.dtype) for q in range(3)]
        nt = None
        if x.turbulento:
            nt = self._interp(g, lambda h: self.b[h].nt if self.b[h].nt is not None
                              else xp.zeros_like(self.b[h].p))
            nt = xp.where(self.tipo_gpu(g) == 1, nt, 0.0).astype(x.dtype)
        x.penal = dict(k=xp.where(fr, self.k, 0.0).astype(x.dtype), u=u, nt=nt)
        if x.transicion != "none":
            for clave, atr in (("gamma", "gamma"), ("ret", "rethetat")):
                v = self._interp(g, lambda h, a=atr: getattr(self.b[h], a))
                x.penal[clave] = xp.where(self.tipo_gpu(g) == 1, v, getattr(x, atr)).astype(x.dtype)

    def tipo_gpu(self, g):
        return self.b[g]._tp

    def paso(self):
        t0 = time.perf_counter()
        self._objetivos()
        self._fase(lambda g, x: x.predictor())
        phi = [None] * len(self.b)
        for it in range(SCHWARZ):
            # una GPU: Gauss-Seidel (cada bloque ve el phi recien calculado de los anteriores);
            # varias: Jacobi sobre la copia de la pasada anterior
            leer = phi if self._pool is None else list(phi)

            def proyectar(g, x, leer=leer):
                ptot = lambda h: self.b[h].p + (leer[h] if leer[h] is not None else 0.0)  # noqa: E731
                val = self._interp(g, ptot) - x.p
                val = x.xp.where(self.tipo_gpu(g) == 1, val, 0.0).astype(x.dtype)
                phi[g] = x.proyectar(valores_fijos=val, phi0=phi[g])
            self._fase(proyectar)

        def corregir(g, x):
            x.corrector(phi[g])
            m = ~x.activo
            x.u = [x.xp.where(m, x.penal["u"][q], x.u[q]) for q in range(3)]
            if x.turbulento:
                x.nt = x.xp.where(m, x.penal["nt"], x.nt)
                x.nu_t = tu.viscosidad_turbulenta(x.nt, x.nu, x.xp)
            if x.transicion != "none":
                x.gamma = x.xp.where(m, x.penal["gamma"], x.gamma)
                x.rethetat = x.xp.where(m, x.penal["ret"], x.rethetat)
        self._fase(corregir)
        self.tiempos["pasos"] += time.perf_counter() - t0

    @property
    def t(self):
        return self.b[0].t

    # ------------------------------------------------------------------
    def fuerzas(self):
        """[(nombre, Fp, Fv)] por bloque con pared, solo caras de celdas activas."""
        out = []
        for x in self.b:
            if x.hay_pared:
                with x.dev:
                    Fp, Fv = x.fuerzas(activo=x.activo)
                out.append((x.nombre, Fp, Fv))
        return out

    def coeficientes(self, s_ref, alfa=None, c_ref=1.0):
        """CL, CD (ejes viento) y por bloque. `s_ref` el area de referencia del semimodelo."""
        a = np.radians(self.b[0].alfa if alfa is None else alfa)
        q = 0.5 * self.b[0].u_inf ** 2 * s_ref
        lift = np.array([-np.sin(a), np.cos(a), 0.0])
        drag = np.array([np.cos(a), np.sin(a), 0.0])
        tot = np.zeros(3)
        por = {}
        for nombre, Fp, Fv in self.fuerzas():
            F = Fp + Fv
            tot += F
            por[nombre] = dict(CL=float(F @ lift / q), CD=float(F @ drag / q),
                               CDp=float(Fp @ drag / q), CDv=float(Fv @ drag / q))
        return dict(CL=float(tot @ lift / q), CD=float(tot @ drag / q), CY=float(tot[2] / q),
                    por_bloque=por)

    def y_mas(self):
        out = {}
        for x in self.b:
            if x.hay_pared:
                with x.dev:
                    out[x.nombre] = x.y_mas(activo=x.activo)
        return out

    def desequilibrio(self):
        """|div F| en celdas activas / flujo tipico, por bloque."""
        out = {}
        for x in self.b:
            with x.dev:
                dv = x.xp.abs(o3.divergencia(x.F))
                out[x.nombre] = float(x.xp.where(x.activo, dv, 0.0).sum()
                                      / max(float(x.xp.abs(x.F[0]).sum()), 1e-30))
        return out

    def resumen(self):
        return {x.nombre: dict(celdas=int(n), activas=int((t == 0).sum()), franja=int((t == 1).sum()),
                               agujero=int((t == 2).sum()))
                for x, n, t in zip(self.b, self.n_celdas, self.tipo)} | {"huerfanas": self.huerfanas}


class _Geometria:
    """Lo que `Quimera3D._cortar` lee de un bloque, sin solver ni GPU."""

    def __init__(self, a):
        from curvo3d import operadores3d as o3
        from curvo3d.metrica3d import Metrica3D
        per = tuple(d for d, (lo, _) in enumerate(o3.LADOS) if a["caras"].get(lo) == "per")
        self.m64 = Metrica3D(np.asarray(a["X"], float), np.asarray(a["Y"], float), np.asarray(a["Z"], float),
                             corte=a["corte"], periodico=per)
        self.caras, self.nombre = dict(a["caras"]), a["nombre"]
        if self.m64.V.min() <= 0:
            raise ValueError(f"{self.nombre}: {int((self.m64.V <= 0).sum())} celdas con volumen <= 0")
        self.hay_pared = self.caras.get("j0") == "pared"

    def caras_de_pared(self):
        from curvo3d.bloque import Bloque
        return Bloque.caras_de_pared(self)


def tipos_sin_solver(piezas, capas=2, solape=4):
    """Corte de la quimera de `piezas` (las de `aeronave.piezas_de`) en CPU, para la vista previa:
    (tipo por bloque [k, j, i] con 0 activa / 1 franja / 2 agujero, huerfanas). ~3 s con 1.4M celdas."""
    q = Quimera3D.__new__(Quimera3D)
    q.b = [_Geometria(a) for a in piezas]
    q.capas, q.solape = capas, solape
    q._cortar()
    return q.tipo, q.huerfanas
