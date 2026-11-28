r"""Transicion laminar-turbulenta sobre la malla curvilinea.

**gamma-Re_theta de Langtry-Menter** (`"gamma_retheta"`), acoplado al
Spalart-Allmaras de `turbulencia.py` por una intermitencia `gamma_eff` que
modula produccion y destruccion:

    produccion   ->  gamma_eff * c_b1 S~ nu_tilde
    destruccion  ->  min(max(gamma_eff, 0.1), 1) * c_w1 f_w (nu_tilde/d)^2

Variante gamma-SA de Medida & Baeder (AIAA 2011-1257). Dos ecuaciones de
transporte mas, **puramente locales**: ni integrales de capa limite ni busqueda
del borde. Cubre transicion natural, bypass y por separacion, y no supone que el
cuerpo sea un perfil aislado.

SA-BC (Bas-Cakmakcioglu, algebraico) se porto como comparacion barata y se
quito el 2026-09-23: su polar del NACA 0012 a Re=1e5 entra en perdida falsa a
alfa=10 (Cl -49 % contra XFOIL) por no tener rama de separacion. Sigue en el
cartesiano (`archivo/Sim_Cartesiano/Simulador2D.py`).

Tres cosas de este acoplo que no son gusto y conviene entender antes de tocarlas.

**1. `Re_omega` cuando no hay `omega`.** `F_wake` y `F_sublayer` piden
`Re_omega = omega d^2 / nu`, y SA no transporta `omega`. Se reproduce el de SST
en sus **dos limites analiticos**:

    omega_SA = max( 6 nu / (beta1 d^2),  |omega_z| / sqrt(beta*) )

- Subcapa viscosa: SST tiene `omega = 6 nu/(beta1 y^2)`, o sea
  `Re_omega = 6/0.075 = 80`, constante.
- Capa logaritmica: SST tiene `omega = u_tau/(sqrt(beta*) kappa y)`, y ahi
  `|omega_z| = u_tau/(kappa y)`, o sea `omega = |omega_z|/sqrt(beta*)` y
  `Re_omega = y+/(sqrt(0.09)*0.41) = 8.13 y+`.
- Las dos ramas se cruzan en **y+ ~ 4.9**, o sea el borde de la subcapa, sin
  ajustar nada.

Usar `|omega_z|/sqrt(beta*)` a secas -- que es lo que sale de hacerlo rapido --
sobreestima `Re_omega` un factor 4 en la zona tampon y apaga `F_sublayer` antes
de tiempo, con lo que el `F_length = 40` de subcapa no llega a actuar. Lo fija
`test_curvo_transicion.py::test_re_omega_reproduce_sst`.

**2. `Tu` es constante, no un campo.** SA no tiene `k`, asi que la intensidad de
turbulencia que entra en la correlacion es el valor de corriente libre y **no
decae**. Es lo que hacen Medida & Baeder. Aceptable en perfil aislado con el
borde de ataque cerca de la entrada; deja de serlo en una cascada larga o si la
entrada esta muy lejos. Limitacion declarada, no resuelta.

**3. Las fuentes van como produccion mas sumidero lineal, no explicitas.** Cerca
de la pared a Re = 1e5, `F_length c_a1 S ~ 2e4`, o sea ~50 en unidades del `dt`
de trabajo: explicito revienta igual que reventaba la produccion de SA. Se
escriben

    d(gamma)/dt = S_p - S_c gamma,   S_p = A sqrt(g) + B g,
                                     S_c = A sqrt(g) + B c_e2 g

con `A = F_length c_a1 S sqrt(F_onset)` y `B = c_a2 |omega| F_turb`, y se pasan a
`conveccion.avanzar` por `fuente=` y `sumidero=`. El sumidero es implicito por
puntos (divide, no resta), asi que `gamma^{n+1} = (g + dt S_p)/(1 + dt S_c)` esta
**acotado en [0,1] para cualquier `dt`**: en `g = 1` el cociente vale
`(1 + dt(A+B))/(1 + dt(A+50B)) <= 1`, en `g = 0` da 0, y el numerador nunca es
negativo. Misma idea que la logistica de SA, distinta ecuacion.

**Aviso de fisica, no de codigo.** A Re = 1e5 la correlacion de `Re_theta_t` da
~1000 con `Tu` de tunel limpio, y una capa laminar sobre un perfil de cuerda 1 a
ese Reynolds no pasa de `Re_theta ~ 120`: la transicion **natural** no dispara, y
no deberia. Lo que transiciona a ese Reynolds es la **burbuja de separacion
laminar**, o sea la rama `gamma_sep`. Que el modelo acierte el punto de
transicion a Re = 1e5 depende de que el solver resuelva la burbuja, no de las
correlaciones.

Medido sobre NACA 0012, alfa = 5, Re = 1e5, Tu = 0.371 % a t\* = 6 (extrados):

    x/c    Re_v^max   Re_theta_c   F_onset   Re_v/(3.235 Re_theta_c)
    0.20      588        429        0.00            0.42
    0.30     1037        433        0.38            0.74
    0.40     1782        439        1.00            1.26
    0.50     1659        437        2.00            1.18
    0.61      940        435        1.00            0.67

O sea **las dos ramas disparan**, la de arranque a partir de x/c ~ 0.30 y la de
separacion a partir de ~0.40, y ahi el flujo ya esta desprendido (`u < 0` en la
primera celda desde x/c = 0.23).

**Dos cosas que hay que entender de esa tabla antes de leer un campo de gamma.**

1. **En la pared `gamma` vale 0.0200 y eso NO es que el modelo este apagado.**
   Es `1/c_e2` exacto, el cero del termino de destruccion: con `F_onset = 0` la
   fuente se reduce a `-B gamma (c_e2 gamma - 1)`, que es negativa por encima de
   1/50 y **positiva por debajo**. El suelo laminar del modelo es 1/c_e2, no 0.

   **Y sigue valiendo ~0.02 con la capa completamente turbulenta.** Medido con
   `Tu = 10 %` y `Tu = 30 %` (`Re_theta_t` 73.5 y 34.3, o sea la correlacion al
   minimo): gamma de pared 0.021-0.046 en los dos, y las fuerzas a menos del
   0.5 % de SA en Cl y Cd. El motivo es que con `y+ < 1` la primera celda tiene
   `R_T = nu_t/nu ~ 0`, asi que `F_turb = 1` y la destruccion esta **entera**,
   mientras que `F_onset` no se enciende hasta y+ ~ 60. Entre medias gamma cae a
   su suelo y la pared se acopla a eso por difusion. Es comportamiento publicado
   del modelo: la gamma de Langtry-Menter es una intermitencia **efectiva**, no la
   fisica, y tiene un valle pegado a la pared.
2. **`gamma` no puede producirse en la pared**: `Re_v = d^2 S/nu` tiende a cero
   con `d`, asi que `F_onset` es cero en la primera celda por construccion. El
   campo se produce **dentro** de la capa, donde `Re_v` pica, y baja a la pared
   por difusion. Y ahi esta el problema de tiempo: en la region todavia laminar
   `nu_t = 0`, asi que difunde con `nu` sola y el tiempo caracteristico es
   `delta^2/nu ~ 10` tiempos convectivos. **Un transitorio de t\* = 6 no dice
   nada todavia**; hay que llegar a t\* = 20 y comprobar que la cola de Cl y Cd
   se ha asentado (`curvo/convergencia.py`).
"""

from __future__ import annotations

import numpy as np

from . import conveccion as cv
from . import operadores as op

__all__ = ["CONSTANTES", "MODELOS", "re_theta_t", "re_theta_c", "f_length",
           "re_omega", "deformacion", "lambda_theta", "fuentes_gamma",
           "fuentes_rethetat", "gamma_efectiva", "factores_gamma_retheta",
           "avanzar",
           "punto_de_transicion", "tu_de_ncrit"]

MODELOS = ("none", "gamma_retheta")


def tu_de_ncrit(ncrit):
    """`Tu` en % del `Ncrit` de XFOIL, por Mack: `Ncrit = -8.43 - 2.4 ln(Tu)`."""
    return 100.0 * float(np.exp(-(ncrit + 8.43) / 2.4))

CONSTANTES = {
    # gamma
    "ca1": 2.0,
    "ce1": 1.0,
    "ca2": 0.06,
    "ce2": 50.0,
    "sigma_f": 1.0,
    # Re_theta_t
    "ctheta": 0.03,
    "sigma_theta": 2.0,
    # separacion
    "s1": 2.0,
    # el omega de SST que no tenemos (ver docstring)
    "beta1": 0.075,
    "beta_est": 0.09,
    # recortes del modelo
    "lambda_max": 0.1,
    "tu_min": 0.027,           # en %, evita el 0.2196/Tu^2 de la correlacion
    "rethetat_min": 20.0,
    "f_length_subcapa": 40.0,
}


# ---------------------------------------------------------------------------
# Correlaciones empiricas (Langtry & Menter, AIAA J. 47(12), 2009)
# ---------------------------------------------------------------------------
def re_theta_t(tu, lam, xp=np):
    """`Re_theta_t` de la correlacion. `tu` en %, escalar; `lam` campo o escalar.

    `lam` es el parametro de gradiente de presion `lambda_theta`, recortado a
    +-0.1 por el propio modelo. El signo manda: `lam < 0` es gradiente adverso y
    baja `Re_theta_t` (transiciona antes), `lam > 0` favorable y lo sube.

    El termino `0.2196/Tu^2` diverge en `Tu -> 0`; de ahi el suelo `tu_min`.
    """
    c = CONSTANTES
    tu = max(float(tu), c["tu_min"])
    lam = xp.clip(lam, -c["lambda_max"], c["lambda_max"])

    if tu <= 1.3:
        base = 1173.51 - 589.428 * tu + 0.2196 / (tu * tu)
    else:
        base = 331.50 * (tu - 0.5658) ** (-0.671)

    f_adv = 1.0 + (12.986 * lam + 123.66 * lam ** 2 + 405.689 * lam ** 3) \
        * float(np.exp(-((tu / 1.5) ** 1.5)))
    f_fav = 1.0 + 0.275 * (1.0 - xp.exp(-35.0 * lam)) * float(np.exp(-tu / 0.5))
    f = xp.where(lam <= 0.0, f_adv, f_fav)

    return xp.maximum(base * f, c["rethetat_min"])


def re_theta_c(rethetat, xp=np):
    """`Re_theta_c`: donde la intermitencia empieza a crecer, del `Re_theta_t`.

    Polinomio a trozos con el corte en 1870. **Las dos ramas no empalman
    exactas**: en 1870 valen 591.8 y 593.11, un 0.2 % de salto. Es de la
    correlacion publicada, no de esta implementacion; el test lo comprueba con
    esa tolerancia y no con cero.
    """
    r = xp.maximum(rethetat, CONSTANTES["rethetat_min"])
    bajo = (396.035e-2 - 120.656e-4 * r + 868.230e-6 * r ** 2
            - 696.506e-9 * r ** 3 + 174.105e-12 * r ** 4)
    alto = 593.11 + 0.482 * (r - 1870.0)
    return xp.maximum(r - xp.where(r <= 1870.0, bajo, alto), 1.0)


def f_length(rethetat, reom, xp=np):
    """Longitud de la zona de transicion, con la mezcla de subcapa.

    Cuatro tramos (cortes en 400, 596 y 1200) y encima
    `F_length = F_corr (1 - F_sub) + 40 F_sub`, `F_sub = exp(-(Re_omega/200)^2)`.
    El 40 de la subcapa es lo que impide que la intermitencia se quede pegada a
    cero dentro de la capa viscosa; por eso `Re_omega` tiene que estar bien en
    ese limite (ver el docstring del modulo).
    """
    c = CONSTANTES
    r = xp.maximum(rethetat, c["rethetat_min"])
    t1 = 398.189e-1 - 119.270e-4 * r - 132.567e-6 * r ** 2
    t2 = (263.404 - 123.939e-2 * r + 194.548e-5 * r ** 2
          - 101.695e-8 * r ** 3)
    t3 = 0.5 - (r - 596.0) * 3.0e-4
    corr = xp.where(r < 400.0, t1,
                    xp.where(r < 596.0, t2,
                             xp.where(r < 1200.0, t3, 0.3188)))
    f_sub = xp.exp(-((reom / 200.0) ** 2))
    return corr * (1.0 - f_sub) + c["f_length_subcapa"] * f_sub


# ---------------------------------------------------------------------------
# El `omega` que SA no tiene
# ---------------------------------------------------------------------------
def re_omega(om, d, nu, xp=np):
    """`Re_omega = omega d^2 / nu` con el `omega` de SST reconstruido.

    `omega_SA = max(6 nu/(beta1 d^2), |omega_z|/sqrt(beta*))`: la primera rama es
    el valor de subcapa de SST, la segunda el de capa logaritmica. Da
    `Re_omega = 80` constante dentro de la subcapa y `8.13 y+` en la log, que es
    exactamente el comportamiento que `F_sublayer` y `F_wake` esperan. La
    derivacion esta en el docstring del modulo.

    **Donde la rama de subcapa no vale**: es una asintota de pared, y lejos del
    cuerpo con el fluido en reposo (`|omega_z| d^2 < 2.4e-4` a Re = 1e5) gana
    ella y clava `Re_omega` en 80, o sea `F_sublayer = 0.85` y `F_length ~ 34`
    en vez de ~0.3. **No hace dano y conviene saber por que**: ahi `gamma = 1`,
    y la produccion lleva el factor `(1 - gamma)`, asi que un `F_length` grande
    no mueve nada; solo hace que el campo vuelva a 1 mas rapido si algo lo baja.
    En la capa limite y en la estela `|omega_z|` es de sobra grande para que gane
    la rama logaritmica, que es donde el modelo de verdad lee `Re_omega`.
    """
    c = CONSTANTES
    d2 = xp.maximum(d * d, 1e-30)
    pared = 6.0 * nu / (c["beta1"] * d2)
    log = om / float(np.sqrt(c["beta_est"]))
    return xp.maximum(pared, log) * d2 / nu


# ---------------------------------------------------------------------------
# Gradientes del campo de velocidad
# ---------------------------------------------------------------------------
def deformacion(met, u, v, bc_u, bc_v, corte=None):
    """`(S, |omega_z|, (ux, uy, vx, vy))` de una sola tanda de gradientes.

    `S = sqrt(2 S_ij S_ij) = sqrt(2 ux^2 + 2 vy^2 + (uy + vx)^2)`. El modelo usa
    `S` en la produccion de `gamma` y en `Re_v`, y `|omega_z|` en la destruccion
    y en `Re_omega`: en capa limite delgada son casi iguales, pero cerca del
    morro y en la estela no, y el modelo distingue.
    """
    xp = met.xp
    ux, uy = op.gradiente(met, u, corte=corte, **bc_u)
    vx, vy = op.gradiente(met, v, corte=corte, **bc_v)
    cizalla = uy + vx
    s = xp.sqrt(2.0 * ux * ux + 2.0 * vy * vy + cizalla * cizalla)
    return s, xp.abs(vx - uy), (ux, uy, vx, vy)


def lambda_theta(u, v, grads, rethetat, nu, xp=np):
    """`lambda_theta = (theta^2/nu) dU/ds`, recortado a +-0.1.

    `theta = Re~_theta_t nu / U` sale del campo **transportado**, no de una
    iteracion: la forma iterativa del paper resuelve `theta` y `Re_theta_t` a la
    vez, y aqui uno de los dos ya lo trae la ecuacion de transporte. Es lo que
    hace que el modelo sea local.

    `dU/ds = (u^2 ux + u v (uy + vx) + v^2 vy)/U^2` es la derivada de `|U|` a lo
    largo de la linea de corriente.
    """
    c = CONSTANTES
    ux, uy, vx, vy = grads
    u2 = u * u + v * v
    vel = xp.sqrt(xp.maximum(u2, 1e-30))
    duds = (u * u * ux + u * v * (uy + vx) + v * v * vy) / xp.maximum(u2, 1e-30)
    theta = xp.maximum(rethetat, c["rethetat_min"]) * nu / vel
    return xp.clip(theta * theta * duds / nu, -c["lambda_max"], c["lambda_max"])


# ---------------------------------------------------------------------------
# Terminos fuente
# ---------------------------------------------------------------------------
def _r_t(nu_t, nu, xp=np):
    """`R_T = nu_t/nu`. En SST es `rho k/(mu omega)`; SA no tiene `k`."""
    return xp.maximum(nu_t, 0.0) / nu


def fuentes_gamma(gamma, rethetat, s, om, d, nu, nu_t, reom, xp=np):
    """`(S_p, S_c, F_onset, F_turb)` de la ecuacion de `gamma`.

    Produccion y destruccion reescritas como `S_p - S_c gamma`, que es la forma
    que `conveccion.avanzar` acepta por `fuente=` y `sumidero=` y la que acota
    `gamma` en [0,1] sin condicion sobre `dt` (ver docstring del modulo).
    """
    c = CONSTANTES
    g = xp.clip(gamma, 0.0, 1.0)
    rt = _r_t(nu_t, nu, xp)
    rev = d * d * s / nu
    rec = re_theta_c(rethetat, xp)

    f1 = rev / (2.193 * rec)
    f2 = xp.minimum(xp.maximum(f1, f1 ** 4), 2.0)
    f3 = xp.maximum(1.0 - (rt / 2.5) ** 3, 0.0)
    f_onset = xp.maximum(f2 - f3, 0.0)
    f_turb = xp.exp(-((rt / 4.0) ** 4))

    a = f_length(rethetat, reom, xp) * c["ca1"] * s * xp.sqrt(f_onset)
    b = c["ca2"] * om * f_turb
    raiz = xp.sqrt(xp.maximum(g, 0.0))
    return a * raiz + b * g, a * raiz + b * c["ce2"] * g, f_onset, f_turb


def fuentes_rethetat(u, v, gamma, rethetat, om, d, nu, reom, lam, tu, xp=np):
    """`(S_p, S_c, F_thetat)` de la ecuacion de `Re~_theta_t`.

    `P = (c_theta/t)(Re_theta_t,corr - Re~) (1 - F_thetat)` es lineal en `Re~`,
    asi que sale directo en forma produccion/sumidero. `F_thetat` vale 1 dentro
    de la capa limite (donde el campo transportado manda) y 0 fuera (donde la
    correlacion lo reengancha al valor de corriente libre).
    """
    c = CONSTANTES
    vel = xp.sqrt(xp.maximum(u * u + v * v, 1e-30))
    ret = xp.maximum(rethetat, c["rethetat_min"])

    theta_bl = ret * nu / vel
    delta = 50.0 * om * d / vel * 7.5 * theta_bl
    f_wake = xp.exp(-((reom / 1.0e5) ** 2))
    g = xp.clip(gamma, 0.0, 1.0)
    f_bl = f_wake * xp.exp(-((d / xp.maximum(delta, 1e-30)) ** 4))
    f_gam = 1.0 - ((c["ce2"] * g - 1.0) / (c["ce2"] - 1.0)) ** 2
    f_thetat = xp.minimum(xp.maximum(f_bl, f_gam), 1.0)

    k = c["ctheta"] * (1.0 - f_thetat) * vel * vel / (500.0 * nu)
    return k * re_theta_t(tu, lam, xp), k, f_thetat


def gamma_efectiva(gamma, rethetat, s, d, nu, nu_t, f_thetat, xp=np):
    """`gamma_eff = max(gamma, gamma_sep)`: la rama de separacion del modelo.

    Es la que importa a Reynolds bajo. La transicion natural no dispara con
    `Re_theta ~ 120` frente a un `Re_theta_t ~ 1000`; lo que transiciona es la
    burbuja, y eso lo ve `Re_v/(3.235 Re_theta_c) > 1`, o sea que la cizalla
    local ya es mayor de la que aguanta una capa laminar adherida.
    """
    c = CONSTANTES
    rt = _r_t(nu_t, nu, xp)
    rev = d * d * s / nu
    rec = re_theta_c(rethetat, xp)
    reattach = xp.exp(-((rt / 20.0) ** 4))
    sep = xp.minimum(c["s1"] * xp.maximum(rev / (3.235 * rec) - 1.0, 0.0)
                     * reattach, 2.0) * f_thetat
    return xp.minimum(xp.maximum(xp.clip(gamma, 0.0, 1.0), sep), 1.0)


def factores_gamma_retheta(gamma_eff, xp=np):
    """`(g_prod, g_dest)` del acoplo de Medida & Baeder a SA.

    Produccion por `gamma_eff` y destruccion por `min(max(gamma_eff, 0.1), 1)`.
    El suelo de 0.1 es del paper y no es cosmetico: sin el, la destruccion se
    apaga con la produccion en la region laminar y `nu_tilde` se queda congelada
    en lo que trajo de la corriente libre en vez de decaer.
    """
    return gamma_eff, xp.clip(gamma_eff, 0.1, 1.0)


# ---------------------------------------------------------------------------
# Avance
# ---------------------------------------------------------------------------
def avanzar(met, gamma, rethetat, u, v, m_xi, m_eta, d, nu, nu_t, dt,
            bc_u, bc_v, bc_gamma, bc_ret, tu, corte=None, correcciones=0,
            fijos=None, activo=None, reuso=None):
    """Un paso de `gamma` y `Re~_theta_t`. `reuso`: pareja de dicts (gamma, Re_theta), ver `cv.avanzar`.

    Devuelve `(gamma, rethetat, factores, info)`, con `factores` la pareja
    `(g_prod, g_dest)` que `turbulencia.avanzar_sa` aplica a produccion y
    destruccion.

    Los gradientes de `u` y `v` se calculan **una vez** y de ahi salen `S`,
    `|omega_z|` y `dU/ds`; el que los quiera fuera (SA quiere `|omega_z|`) los
    recibe por argumento en vez de recalcularlos.

    Las dos ecuaciones van **por separado**, no fundidas como `u`/`v`: la
    estructura de frontera coincide, pero las difusividades son `(nu + nu_t)` y
    `2(nu + nu_t)`, asi que la matriz no se comparte y los kernels gemelos --
    que ganan porque el hilo lee los coeficientes una sola vez -- no ganarian
    nada.

    `info["vciclos"]` es una lista de dos listas, una por ecuacion, para que
    `Solver` recalibre las dos con el mismo mecanismo que las otras etapas.
    """
    xp = met.xp
    c = CONSTANTES
    s, om, grads = deformacion(met, u, v, bc_u, bc_v, corte)
    reom = re_omega(om, d, nu, xp)
    lam = lambda_theta(u, v, grads, rethetat, nu, xp)
    nu_ef = nu + xp.maximum(nu_t, 0.0)

    sp_g, sc_g, _, _ = fuentes_gamma(gamma, rethetat, s, om, d, nu, nu_t,
                                     reom, xp)
    g_nuevo, info_g = cv.avanzar(met, xp.clip(gamma, 0.0, 1.0), m_xi, m_eta,
                                 dt=dt, nu=nu_ef / c["sigma_f"], bc=bc_gamma,
                                 corte=corte, fuente=sp_g, sumidero=sc_g,
                                 correcciones=correcciones,
                                 fijos=None if fijos is None else fijos[0],
                                 activo=activo, reuso=None if reuso is None else reuso[0])
    g_nuevo = xp.clip(g_nuevo, 0.0, 1.0)

    sp_r, sc_r, f_thetat = fuentes_rethetat(u, v, g_nuevo, rethetat, om, d, nu,
                                            reom, lam, tu, xp)
    r_nuevo, info_r = cv.avanzar(met, rethetat, m_xi, m_eta, dt=dt,
                                 nu=c["sigma_theta"] * nu_ef, bc=bc_ret,
                                 corte=corte, fuente=sp_r, sumidero=sc_r,
                                 correcciones=correcciones,
                                 fijos=None if fijos is None else fijos[1],
                                 activo=activo, reuso=None if reuso is None else reuso[1])
    r_nuevo = xp.maximum(r_nuevo, c["rethetat_min"])

    g_ef = gamma_efectiva(g_nuevo, r_nuevo, s, d, nu, nu_t, f_thetat, xp)
    return (g_nuevo, r_nuevo, factores_gamma_retheta(g_ef, xp),
            {"vciclos": [info_g["vciclos"], info_r["vciclos"]],
             "om": om, "gamma_eff": g_ef})


# ---------------------------------------------------------------------------
# Diagnostico
# ---------------------------------------------------------------------------
def punto_de_transicion(met, info, campo, umbral=0.5, d=None, hasta=0.05):
    """`x/c` del primer cruce de `umbral` desde el morro, por cada cara.

    **No se lee en la primera celda, se lee el maximo en la normal** dentro de
    `hasta` (en unidades de cuerda) de la pared, con `d` = la distancia a pared de
    `distancia_a_pared`. Leerlo en `j=0` no sirve y cuesta un rato descubrirlo:
    con `y+ < 1` la primera celda tiene `nu_t/nu ~ 0` **aunque la capa este
    completamente turbulenta** -- es justo lo que significa resolver la subcapa --
    y `gamma` no puede producirse ahi porque `Re_v = d^2 S/nu` tiende a cero.
    Sin `d` se cae al comportamiento viejo (fila `j=0`), que solo vale para
    magnitudes que si viven en la pared, como el `Cf`.

    Con `gamma` y `umbral=0.5` da el punto de transicion del modelo; con
    `nu_t/nu` y `umbral=1` da donde se enciende la viscosidad turbulenta, que no
    es lo mismo y por eso se vuelcan los dos.

    Devuelve `{"sup": x/c, "inf": x/c}`, con `nan` en la cara que no cruza --
    que es informacion, no un fallo: significa laminar hasta el borde de salida.
    """
    from . import fuerzas as fz

    def host(a):
        return np.asarray(a.get() if hasattr(a, "get") else a)

    g = fz.geometria_pared(met, info)
    col = slice(int(info["perfil"][0]), int(info["perfil"][1]) - 1)
    if d is None:
        v = host(campo[0])[col]
    else:
        dentro = host(d)[:, col] <= hasta
        w = np.where(dentro, host(campo)[:, col], -np.inf)
        v = w.max(axis=0)
    le, x, y = g["i_le"], g["x"], g["y"]
    x0, cuerda = x[le], g["cuerda"]

    salida = {}
    for lado, idx in (("a", np.arange(le, v.size)), ("b", np.arange(le, -1, -1))):
        cruza = np.flatnonzero(v[idx] >= umbral)
        salida[lado] = ((x[idx[cruza[0]]] - x0) / cuerda if cruza.size
                        else float("nan"))
        salida[lado + "_y"] = float(np.mean(y[idx[1:]]))
    sup = "a" if salida["a_y"] >= salida["b_y"] else "b"
    inf = "b" if sup == "a" else "a"
    return {"sup": float(salida[sup]), "inf": float(salida[inf])}
