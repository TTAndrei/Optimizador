r"""Navier-Stokes incompresible (URANS SA) en un bloque estructurado 3D.

El paso es el de `curvo/solver.py`: momento implicito con la presion vieja de fuente,
transportado por los flujos de cara del paso anterior (solenoidales); flujos provisionales
con Rhie-Chow (`dt_rc` fijo); proyeccion por PCG; correccion de cara compacta y de celda por
Green-Gauss; SA con la diagonal de Newton de `curvo.turbulencia` y Euler atras. Conteos de
ciclos fijos entre pasos comprobados (cada `RECALIBRAR`), como en el 2D.

Caras del bloque (`caras`): `i0 i1 j0 j1 k0 k1` ->
`pared` (no deslizamiento; en j0 se combina con `corte`), `lejano` (corriente libre),
`salida` (p = 0), `simetria` (plano z = cte: w = 0, resto gradiente nulo), `neumann` (borde de
bloque de quimera: lo fija la franja), `eje` (caras degeneradas), `per`.

shortcut: en `simetria` la matriz del momento es la de gradiente nulo para las tres
componentes; w = 0 entra por el flujo nulo de la cara y en los gradientes. Subirlo a Dirichlet
propio de w si el plano de simetria corta capas limite gruesas.

Para la quimera (`quimera3d.py`) el paso se parte en `predictor`, `proyectar` y `corrector`;
la franja entra como penalizacion (`penal`) en el momento y SA, y como filas fijas en el
Poisson (`fijar_presion`).
"""

from __future__ import annotations

import time

import numpy as np

from curvo import transicion as tr
from curvo import turbulencia as tu
from curvo.conveccion import AIRE

from . import conveccion3d as c3
from . import multigrid3d as mg3
from . import operadores3d as o3
from . import proyeccion3d as p3
from . import transicion3d as tr3
from .metrica3d import Metrica3D

RECALIBRAR = 50
ARRANQUE = 120


class Bloque:
    def __init__(self, X, Y, Z, caras, nu=None, u_inf=1.0, alfa=0.0, dt=2.5e-3, xp=None,
                 dtype=np.float32, turbulento=True, corte=None, grupos=None, nombre="bloque",
                 nu_tilde_inf=3.0, dt_rc=2.5e-3, rhie_chow=True, cronometro=False, dispositivo=None,
                 transicion="none", tu_inf=None):
        import cupy as cp
        self.xp = xp = cp if xp is None else xp
        # todo lo del bloque vive en `dev`: quien llame a sus metodos lo hace dentro de `with b.dev`
        self.dev = cp.cuda.Device(cp.cuda.runtime.getDevice() if dispositivo is None else dispositivo)
        with self.dev:
            self._iniciar(X, Y, Z, caras, nu, u_inf, alfa, dt, dtype, turbulento, corte, grupos, nombre,
                          nu_tilde_inf, dt_rc, rhie_chow, cronometro, transicion, tu_inf)

    def _iniciar(self, X, Y, Z, caras, nu, u_inf, alfa, dt, dtype, turbulento, corte, grupos, nombre,
                 nu_tilde_inf, dt_rc, rhie_chow, cronometro, transicion, tu_inf):
        xp = self.xp
        if transicion not in ("none", "gamma_retheta") or (transicion != "none" and not turbulento):
            raise ValueError(f"transicion {transicion!r}: 'none' o 'gamma_retheta' (con turbulento)")
        self.transicion = transicion
        self.tu = tr.tu_de_ncrit(9.0) if tu_inf is None else float(tu_inf)
        self.nombre = nombre
        self.dtype = np.dtype(dtype)
        per = tuple(d for d, (lo, hi) in enumerate(o3.LADOS) if caras.get(lo) == "per")
        self.m64 = Metrica3D(np.asarray(X, float), np.asarray(Y, float), np.asarray(Z, float),
                             corte=corte, periodico=per)
        if self.m64.V.min() <= 0:
            raise ValueError(f"{nombre}: {int((self.m64.V <= 0).sum())} celdas con volumen <= 0")
        self.m = self.m64.a_tipo(xp, self.dtype)
        self.caras = dict(caras)
        self.grupos = grupos
        self.nu = AIRE["nu"] if nu is None else float(nu)
        self.u_inf, self.alfa = float(u_inf), float(alfa)
        a = np.radians(alfa)
        self.Uinf = (self.u_inf * np.cos(a), self.u_inf * np.sin(a), 0.0)
        self.dt, self.dt_rc = float(dt), float(dt_rc)
        self.rc = rhie_chow
        self.turbulento = turbulento
        self.nt_inf = nu_tilde_inf * self.nu
        self._bcs()
        self._sin_rc = self._caras_eje(xp)
        if self.transicion != "none":
            self.bc_gamma, self.bc_ret, self.ret_inf = tr3.contornos(self, self.tu)
        self.paso_n = 0
        self.t = 0.0
        self.fijos = {"momento": None, "w": None, "presion": None, "sa": None}
        self.penal = None
        self.fuente_extra = None          # (3, nk, ny, nx) fuerza por unidad de volumen
        self.cronometro = cronometro
        self.tiempos = {}
        M = p3.sistema_presion(self.m, self.bc_p, grupos)
        self.Mp = M
        self.sis_p = c3.a_sistema(M)
        self.niv_p = mg3.jerarquia(self.sis_p)
        self.fijo = None
        self.d_pared = None
        self.arrancar()

    # ------------------------------------------------------------------
    def _bcs(self):
        c = self.caras
        U = self.Uinf

        def vel(q):
            out = {}
            for lado, t in c.items():
                out[lado] = {"pared": 0.0, "lejano": U[q], "per": o3.PER,
                             "simetria": 0.0 if q == 2 else None}.get(t)
            return out
        self.bc_u = [vel(q) for q in range(3)]
        self.bc_p = {l: {"salida": 0.0, "per": o3.PER}.get(t) for l, t in c.items()}
        self.bc_nt = {l: {"pared": 0.0, "lejano": self.nt_inf, "per": o3.PER}.get(t)
                      for l, t in c.items()}
        self.bc_0 = {l: (o3.PER if t == "per" else None) for l, t in c.items()}
        self.bcs_0 = [self.bc_0] * 3
        # pared en j0 (fuera del corte): caras de pared para fuerzas y distancia
        self.hay_pared = c.get("j0") == "pared"

    def arrancar(self):
        """Corriente libre proyectada con la pared impermeable (flujo potencial)."""
        xp, m = self.xp, self.m
        sh = m.V.shape
        self.u = [xp.full(sh, self.Uinf[q], self.dtype) for q in range(3)]
        F = p3.flujos_de_velocidad(m, self.u, self.bc_u)
        if any(v is not None and not o3._es_per(v) for v in self.bc_p.values()):
            self.F, phi, _ = p3.proyectar(m, F, 1.0, self.bc_p, self.sis_p, self.niv_p, self.Mp,
                                          correcciones=2)
            g = o3.gradiente(m, phi, self.bc_p)
            self.u = [self.u[q] - g[q] for q in range(3)]
        else:
            # sin p Dirichlet (bloque de quimera) el Poisson es singular: arranque impulsivo
            self.F = F
        self.p = xp.zeros(sh, self.dtype)
        if self.turbulento:
            self.nt = xp.full(sh, self.nt_inf, self.dtype)
            self.nu_t = tu.viscosidad_turbulenta(self.nt, self.nu, xp)
        else:
            self.nt = self.nu_t = None
        self.gamma = self.rethetat = self.gamma_eff = None
        if self.transicion != "none":
            # gamma = 1 de arranque: la produccion va como sqrt(gamma) (ver curvo/solver.py)
            self.gamma = xp.ones(sh, self.dtype)
            self.rethetat = xp.full(sh, self.ret_inf, self.dtype)
            self.gamma_eff = self.gamma

    def poner_distancia(self, d):
        self.d_pared = self.xp.asarray(d, dtype=self.dtype)

    def caras_de_pared(self):
        """(centros, normales unitarias hacia el fluido, mascara (nk, nx)) de j0 fuera del corte."""
        if not self.hay_pared:
            return None
        cf = self.m64.cf[1][:, 0]
        S = self.m64.S[1][:, 0]
        n = S / np.maximum(np.linalg.norm(S, axis=-1, keepdims=True), 1e-300)
        return cf, n, ~self.m64.corte

    # ------------------------------------------------------------------
    def _marca(self, nombre, t0):
        if not self.cronometro:
            return t0
        self.xp.cuda.Stream.null.synchronize()
        t = time.perf_counter()
        self.tiempos[nombre] = self.tiempos.get(nombre, 0.0) + t - t0
        return t

    def _comprobar(self):
        return self.paso_n < ARRANQUE or self.paso_n % RECALIBRAR == 0

    def predictor(self):
        xp, m = self.xp, self.m
        t0 = time.perf_counter()
        comprobar = self._comprobar()
        fj = {k: (None if comprobar else v) for k, v in self.fijos.items()}
        self._comprobando = comprobar
        gp = o3.gradiente(m, self.p, self.bc_p)
        nu_ef = self.nu if self.nu_t is None else self.nu + self.nu_t
        V = m.V
        dtV = V / self.dt
        fuente = [-gp[q] * V for q in range(3)]
        sum_V = None
        if self.fuente_extra is not None:
            fuente = [fuente[q] + self.fuente_extra[q] * V for q in range(3)]
        if self.penal is not None:
            k = self.penal["k"]
            sum_V = k * V
            fuente = [fuente[q] + k * self.penal["u"][q] * V for q in range(3)]
        M = c3.sistema(m, self.F, nu_ef, self.bc_u[0], xi=False, grupos=self.grupos)
        uv = xp.stack(self.u[:2])
        uv, g1, sis, niv = c3.avanzar(M, uv, self.F, nu_ef, self.bc_u[:2], dtV,
                                      fuente_V=xp.stack(fuente[:2]), sumidero_V=sum_V,
                                      fijos=fj["momento"])
        w, g2, _, _ = c3.avanzar(M, self.u[2][None], self.F, nu_ef, self.bc_u[2:], dtV,
                                 fuente_V=fuente[2][None], sumidero_V=sum_V,
                                 fijos=fj["w"], sis=sis, niveles=niv)
        if comprobar:
            self.fijos["momento"], self.fijos["w"] = g1, g2
        self.ue = [uv[0], uv[1], w[0]]
        t0 = self._marca("momento", t0)
        F = p3.flujos_de_velocidad(m, self.ue, self.bc_u)
        self.Fe = p3.rhie_chow(m, F, self.p, gp, self.dt_rc, self.bc_p, self.bcs_0) if self.rc else F
        if self.rc and self._sin_rc is not None:
            self.Fe = [xp.where(self._sin_rc[d], F[d], self.Fe[d]) for d in range(3)]
        self._t0 = t0

    def fijar_presion(self, fijo):
        """Filas Dirichlet de la quimera en el Poisson (franja y agujero)."""
        self.fijo = fijo
        self.sis_p = c3.a_sistema(self.Mp).fijar(fijo)
        self.niv_p = mg3.jerarquia(self.sis_p)

    def proyectar(self, valores_fijos=None, fuente=None, phi0=None, fijos=None):
        """Devuelve phi (sin tocar el estado): la quimera itera esto."""
        comprobar = self._comprobando
        fj = None if comprobar else (self.fijos["presion"] if fijos is None else fijos)
        F, phi, g = p3.proyectar(self.m, self.Fe, self.dt, self.bc_p, self.sis_p, self.niv_p,
                                 self.Mp, fuente=fuente, fijos=fj, phi0=phi0, fijo=self.fijo,
                                 valores_fijos=valores_fijos, correcciones=1)
        self._Fn = F
        if comprobar:
            self.fijos["presion"] = g
        return phi

    def corrector(self, phi):
        xp, m = self.xp, self.m
        t0 = self._marca("presion", self._t0)
        self.F = self._Fn
        g = o3.gradiente(m, phi, self.bc_p)
        self.u = [self.ue[q] - self.dt * g[q] for q in range(3)]
        self.p = self.p + phi
        if self.turbulento:
            G = self.gradientes()
            fac = tr3.avanzar(self, G) if self.transicion != "none" else None
            self._sa(G, fac)
        t0 = self._marca("turbulencia", t0)
        self.paso_n += 1
        self.t += self.dt

    def _caras_eje(self, xp, anillos=1):
        """Caras de las celdas cuna junto a un eje: ahi Green-Gauss no es consistente (cara de area
        nula) y el termino de Rhie-Chow realimenta un modo que crece mas cuanto menor es dt (esfera
        Re 100: x10 cada 100 pasos con dt 0.005); en esas caras va sin Rhie-Chow."""
        nk, ny, nx = self.m64.V.shape
        caras = [np.zeros((nk, ny, nx + 1), bool), np.zeros((nk, ny + 1, nx), bool),
                 np.zeros((nk + 1, ny, nx), bool)]
        hay = False
        for lado, sl, si in (("i0", slice(0, anillos), slice(0, anillos + 1)),
                             ("i1", slice(nx - anillos, nx), slice(nx - anillos, nx + 1))):
            if self.caras.get(lado) == "eje":
                hay = True
                caras[0][:, :, si] = True
                caras[1][:, :, sl] = True
                caras[2][:, :, sl] = True
        return [xp.asarray(c) for c in caras] if hay else None

    def paso(self):
        self.predictor()
        phi = self.proyectar()
        self.corrector(phi)

    # ------------------------------------------------------------------
    def gradientes(self):
        """G[i][j] = du_i/dx_j (Green-Gauss)."""
        return [o3.gradiente(self.m, self.u[q], self.bc_u[q]) for q in range(3)]

    def q_criterio(self, G=None):
        """Q = (|Omega|^2 - |S|^2)/2: > 0 donde la rotacion domina (nucleos de torbellino)."""
        G = self.gradientes() if G is None else G
        q = 0.0
        for i in range(3):
            for j in range(3):
                q = q - 0.5 * G[i][j] * G[j][i]     # = (|O|^2 - |S|^2)/2
        return q

    def vorticidad(self, G=None):
        G = self.gradientes() if G is None else G
        wx = G[2][1] - G[1][2]
        wy = G[0][2] - G[2][0]
        wz = G[1][0] - G[0][1]
        return self.xp.sqrt(wx * wx + wy * wy + wz * wz)

    def _sa(self, G=None, factores=None):
        xp, m = self.xp, self.m
        c = tu.CONSTANTES
        nt = xp.maximum(self.nt, 0.0)
        om = self.vorticidad(G)
        d = self.d_pared
        gp, gd = factores if factores is not None else (None, None)
        prod, dest, _ = tu.terminos(nt, om, d, self.nu, xp, gp, gd)
        fuente = prod - dest
        dnt = 1e-3 * (nt + self.nu)
        prod2, dest2, _ = tu.terminos(nt + dnt, om, d, self.nu, xp, gp, gd)
        K = xp.maximum(dest / xp.maximum(nt, 1e-30), (fuente - (prod2 - dest2)) / dnt)
        fuente = fuente + K * nt
        kb = c["cb2"] / c["sigma"]
        mw = []
        for dd in range(3):
            dif = o3.diferencias_en_caras(m, nt, dd, self.bc_0)
            mw.append(-kb * m.a[dd] * dif)
        Ft = [self.F[q] + mw[q] for q in range(3)]
        div_w = o3.divergencia(Ft)
        V = m.V
        sum_V = -div_w + K * V
        fuente_V = fuente * V
        if self.penal is not None:
            k = self.penal["k"]
            sum_V = sum_V + k * V
            fuente_V = fuente_V + k * self.penal["nt"] * V
        nu_d = (self.nu + nt) / c["sigma"]
        M = c3.sistema(m, Ft, nu_d, self.bc_nt, xi=False, grupos=self.grupos)
        comprobar = self._comprobando
        x, g, _, _ = c3.avanzar(M, nt[None], Ft, nu_d, [self.bc_nt], V / self.dt,
                                fuente_V=fuente_V[None], sumidero_V=sum_V, correcciones=0,
                                fijos=None if comprobar else self.fijos["sa"])
        if comprobar:
            self.fijos["sa"] = g
        self.nt = xp.clip(x[0], 0.0, c["chi_max"] * self.nu)
        self.nu_t = tu.viscosidad_turbulenta(self.nt, self.nu, xp)

    # ------------------------------------------------------------------
    def fuerzas(self, activo=None):
        """Fuerza (presion, viscosa) sobre la pared j0 de este bloque, en ejes del cuerpo.
        `activo` `(nk, ny, nx)`: solo cuentan las caras de celdas activas (quimera)."""
        if not self.hay_pared:
            return np.zeros(3), np.zeros(3)
        xp, m = self.xp, self.m
        pared = ~m.corte_d
        if activo is not None:
            pared = pared & activo[:, 0]
        w = pared.astype(self.dtype)
        S = [m.Sc[1][q][:, 0] for q in range(3)]
        a = m.a[1][:, 0]
        p0 = self.p[:, 0]
        Fp = np.array([-float((w * p0 * S[q]).sum()) for q in range(3)])
        Fv = np.array([float((w * self.nu * a * self.u[q][:, 0]).sum()) for q in range(3)])
        return Fp, Fv

    def y_mas(self, activo=None):
        if not self.hay_pared:
            return 0.0
        xp, m = self.xp, self.m
        a = m.a[1][:, 0]
        S = xp.sqrt(sum(m.Sc[1][q][:, 0] ** 2 for q in range(3)))
        dist = S / xp.maximum(a, 1e-30)
        um = xp.sqrt(sum(self.u[q][:, 0] ** 2 for q in range(3)))
        # convenio del proyecto (estudio/comun.py, scripts/polar_curvo.py): primer centro
        yp = xp.sqrt(um * dist / self.nu)
        msk = ~m.corte_d if activo is None else (~m.corte_d & activo[:, 0])
        return float(xp.where(msk, yp, 0.0).max())

    def divergencia(self):
        return float(self.xp.abs(o3.divergencia(self.F) / self.m.V).max())

    ESTADO = ("p", "nt", "nu_t", "gamma", "rethetat", "gamma_eff")

    def estado(self):
        d = {k: self.xp.asnumpy(getattr(self, k)) for k in self.ESTADO if getattr(self, k) is not None}
        for q in range(3):
            d[f"u{q}"] = self.xp.asnumpy(self.u[q])
            d[f"F{q}"] = self.xp.asnumpy(self.F[q])
        d["paso_n"] = self.paso_n
        d["t"] = self.t
        return d

    def poner_estado(self, d):
        xp = self.xp
        for k in self.ESTADO:
            if k in d:
                setattr(self, k, xp.asarray(d[k]))
        self.u = [xp.asarray(d[f"u{q}"]) for q in range(3)]
        self.F = [xp.asarray(d[f"F{q}"]) for q in range(3)]
        self.paso_n, self.t = int(d["paso_n"]), float(d["t"])


def distancia_a_paredes(bloques, puntos):
    """Distancia euclidea de `puntos` (n, 3) a los centros de cara de pared de los bloques."""
    from scipy.spatial import cKDTree
    cs = []
    for b in bloques:
        w = b.caras_de_pared()
        if w is not None:
            cf, _, msk = w
            cs.append(cf[msk])
    if not cs:
        return np.full(len(puntos), 1e6)
    arbol = cKDTree(np.concatenate(cs))
    return arbol.query(puntos, workers=-1)[0]
