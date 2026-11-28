r"""Re_Gamma (gamma-Re_theta de Langtry-Menter acoplado a SA, Medida & Baeder) en un `Bloque` 3D.

Los terminos puntuales son los de `curvo/transicion.py` tal cual; lo unico propio del 3D son
la deformacion S = sqrt(2 S_ij S_ij), |omega| y dU/ds = u_i u_j du_i/dx_j / U^2 a partir de los
9 gradientes (compartidos con SA), y el transporte con la matriz 3D (`conveccion3d`), en forma
advectiva como `Bloque._sa` (se resta phi div F con los flujos reales: M-matriz tambien en la
franja de la quimera, donde la continuidad no se cumple).

Fronteras: corriente libre gamma = 1, Re~theta_t = Re_theta_t(Tu); pared, salida, simetria y
borde de quimera con gradiente nulo (el modelo no tiene valor de pared).
"""

from __future__ import annotations

from curvo import transicion as tr

from . import conveccion3d as c3
from . import operadores3d as o3


def contornos(b, tu):
    """bc de gamma y Re~theta_t a partir de los tipos de cara del bloque."""
    ret_inf = float(tr.re_theta_t(tu, 0.0))
    bc_g = {l: {"lejano": 1.0, "per": o3.PER}.get(t) for l, t in b.caras.items()}
    bc_r = {l: {"lejano": ret_inf, "per": o3.PER}.get(t) for l, t in b.caras.items()}
    return bc_g, bc_r, ret_inf


def deformacion(G, xp):
    """(S, |omega|) de los gradientes G[i][j] = du_i/dx_j."""
    s2 = 0.0
    for i in range(3):
        for j in range(3):
            sij = 0.5 * (G[i][j] + G[j][i])
            s2 = s2 + sij * sij
    wx = G[2][1] - G[1][2]
    wy = G[0][2] - G[2][0]
    wz = G[1][0] - G[0][1]
    return xp.sqrt(2.0 * s2), xp.sqrt(wx * wx + wy * wy + wz * wz)


def lambda_theta(u, G, vel2, rethetat, nu, xp):
    c = tr.CONSTANTES
    duds = 0.0
    for i in range(3):
        for j in range(3):
            duds = duds + u[i] * u[j] * G[i][j]
    duds = duds / xp.maximum(vel2, 1e-30)
    theta = xp.maximum(rethetat, c["rethetat_min"]) * nu / xp.sqrt(xp.maximum(vel2, 1e-30))
    return xp.clip(theta * theta * duds / nu, -c["lambda_max"], c["lambda_max"])


def _transporte(b, phi, nu_d, bc, fuente, sumidero, clave, penal):
    m, xp = b.m, b.xp
    V = m.V
    div = o3.divergencia(b.F)
    sum_V = -div + sumidero * V
    fuente_V = fuente * V
    if b.penal is not None:
        k = b.penal["k"]
        sum_V = sum_V + k * V
        fuente_V = fuente_V + k * b.penal[penal] * V
    M = c3.sistema(m, b.F, nu_d, bc, xi=False, grupos=b.grupos)
    comprobar = b._comprobando
    x, g, _, _ = c3.avanzar(M, phi[None], b.F, nu_d, [bc], V / b.dt, fuente_V=fuente_V[None],
                            sumidero_V=sum_V, correcciones=0,
                            fijos=None if comprobar else b.fijos.get(clave))
    if comprobar:
        b.fijos[clave] = g
    return x[0]


def avanzar(b, G):
    """Un paso de gamma y Re~theta_t del bloque `b` (Euler atras). Devuelve (g_prod, g_dest)
    para SA y deja `b.gamma`, `b.rethetat`, `b.gamma_eff`."""
    xp = b.xp
    c = tr.CONSTANTES
    nu, d = b.nu, b.d_pared
    nu_t = xp.maximum(b.nu_t, 0.0)
    s, om = deformacion(G, xp)
    reom = tr.re_omega(om, d, nu, xp)
    vel2 = b.u[0] ** 2 + b.u[1] ** 2 + b.u[2] ** 2
    lam = lambda_theta(b.u, G, vel2, b.rethetat, nu, xp)
    nu_ef = nu + nu_t

    sp, sc, _, _ = tr.fuentes_gamma(b.gamma, b.rethetat, s, om, d, nu, nu_t, reom, xp)
    g = _transporte(b, xp.clip(b.gamma, 0.0, 1.0), nu_ef / c["sigma_f"], b.bc_gamma, sp, sc,
                    "gamma", "gamma")
    g = xp.clip(g, 0.0, 1.0)

    vel = xp.sqrt(xp.maximum(vel2, 1e-30))
    sp, sc, f_thetat = tr.fuentes_rethetat(vel, 0.0, g, b.rethetat, om, d, nu, reom, lam, b.tu, xp)
    r = _transporte(b, b.rethetat, c["sigma_theta"] * nu_ef, b.bc_ret, sp, sc, "ret", "ret")
    r = xp.maximum(r, c["rethetat_min"])

    b.gamma, b.rethetat = g, r
    b.gamma_eff = tr.gamma_efectiva(g, r, s, d, nu, nu_t, f_thetat, xp)
    return tr.factores_gamma_retheta(b.gamma_eff, xp)
