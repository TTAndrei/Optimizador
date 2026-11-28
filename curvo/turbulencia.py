r"""Spalart-Allmaras sobre la malla curvilinea.

Una ecuacion de transporte para `nu_tilde`, de la que sale la viscosidad
turbulenta `nu_t = nu_tilde * f_v1`:

    D(nu_tilde)/Dt = c_b1 S~ nu_tilde
                   + (1/sigma) [ div((nu + nu_tilde) grad nu_tilde)
                                 + c_b2 |grad nu_tilde|^2 ]
                   - c_w1 f_w (nu_tilde / d)^2

Tres diferencias con la version del solver cartesiano (`Simulador2D.py:3218`),
y las tres son consecuencia de la malla, no gusto:

1. **La distancia a pared es exacta.** Se calcula como la distancia minima del
   centroide de cada celda a los segmentos del perfil -- los segmentos de verdad,
   que son los de la linea `j=0`. El cartesiano la saca de una distancia con
   signo en celdas por el minimo local `min(dx, dy)`, y en malla estirada eso se
   equivoca un 35 % (medido en conductos). Aqui no hay aproximacion: es geometria
   y se calcula una vez.

   **No vale el arco acumulado a lo largo de la linea eta**, que seria lo barato:
   en la estela la linea `j=0` es el corte, no una pared, y la distancia a la
   pared es la distancia al perfil, que esta aguas arriba.

2. **El transporte es el mismo que el del momento**: conveccion-difusion
   implicita y conservativa de `conveccion`, con `nu + nu_tilde` como coeficiente
   de cara. El termino difusivo va en su forma conservativa, no expandido en
   laplaciano mas gradiente al cuadrado; el `c_b2 |grad|^2` queda aparte, que es
   como esta escrito el modelo.

3. **Sin sub-pasos, pero por el termino fuente, no por la difusion.** El
   cartesiano subdivide el paso por estabilidad difusiva
   (`dt_visc = 0.25 dx^2 / nu_eff`). Aqui la difusion es implicita y ese limite
   no existe -- pero **no es el que manda**. El que manda es la produccion, que
   es lineal en `nu_tilde` y con signo positivo: `c_b1 S~ dt` vale 0.45 con el
   `dt` de trabajo a Re = 1e5, o sea `nu_tilde` crece un 57 % por paso y el
   modelo revienta en 25 pasos (medido: `nu_t/nu` = 4685 al paso 20, momento a
   NaN al 25).

   La salida no es sub-dividir sino **acotar el par produccion-destruccion por el
   equilibrio local**. Hoy va con una diagonal de Newton por puntos (ver
   `avanzar_sa`): positiva y con el punto fijo del modelo exacto para cualquier dt.
   Antes iba integrado en forma cerrada (abajo), que movia el estacionario con el dt. Con `S~`, `f_w` y `d` congelados en el paso, la parte fuente
   de la ecuacion es la logistica

       d(nt)/dt = a nt - b nt^2,   a = c_b1 S~,   b = c_w1 f_w / d^2

   cuya solucion exacta `nt / (e^{-a dt} + b nt (1 - e^{-a dt})/a)` es positiva,
   monotona y **acotada por el equilibrio local `a/b`** para cualquier `dt`. La
   produccion deja de poder disparar el campo y la destruccion deja de necesitar
   el tratamiento implicito por puntos. Ver `fuente_logistica` (ya no la usa el solver).

**Euler atras, no BDF2.** `nu_tilde` tiene que ser positiva y BDF2 no es monotono
(barrera de Bolley-Crouzeix, medido en F3: pico 1.077 con el mismo `dt`). El
momento puede ir con BDF2; esto no.
"""

from __future__ import annotations

import numpy as np

from . import conveccion as cv
from . import operadores as op

__all__ = ["CONSTANTES", "distancia_a_pared", "viscosidad_turbulenta",
           "vorticidad", "terminos", "fuente_logistica", "avanzar_sa"]

CONSTANTES = {
    "cb1": 0.1355,
    "cb2": 0.622,
    "sigma": 2.0 / 3.0,
    "kappa": 0.41,
    "cw2": 0.3,
    "cw3": 2.0,
    "cv1": 7.1,
    "chi_max": 1.0e7,          # tope de seguridad de chi = nu_tilde/nu. 5e3 recortaba la
                               # turbulencia a Re >= 1e8 (medido chi ~3e5-9e5 a Re 1e8-1e9)
    "stilde_suelo": 0.3,       # S~ >= 0.3 |omega|, el recorte estandar
    "r_max": 10.0,
}
CONSTANTES["cw1"] = (CONSTANTES["cb1"] / CONSTANTES["kappa"] ** 2
                     + (1.0 + CONSTANTES["cb2"]) / CONSTANTES["sigma"])


def distancia_a_pared(met, info, trozo=4096):
    """Distancia de cada centroide al perfil. Geometria pura, se calcula una vez.

    Minimo sobre los segmentos de la linea `j=0` que son pared, y sobre las caras de
    suelo del borde exterior si las hay (`info["norte"]`, `malla_suelo.py`). Se trocea por
    columnas de celdas para no construir la matriz entera celda x segmento.
    """
    xp = met.xp
    i0, i1 = int(info["perfil"][0]), int(info["perfil"][1])
    ax, ay = met.X[0, i0:i1 - 1], met.Y[0, i0:i1 - 1]
    bx, by = met.X[0, i0 + 1:i1], met.Y[0, i0 + 1:i1]
    if "norte" in info:
        from .malla_suelo import SUELO
        s = xp.asarray(info["norte"] == SUELO)
        ax, ay = xp.concatenate([ax, met.X[-1, :-1][s]]), xp.concatenate([ay, met.Y[-1, :-1][s]])
        bx, by = xp.concatenate([bx, met.X[-1, 1:][s]]), xp.concatenate([by, met.Y[-1, 1:][s]])
    ex, ey = bx - ax, by - ay
    largo2 = xp.maximum(ex * ex + ey * ey, 1e-300)

    xc = met.xc.ravel()
    yc = met.yc.ravel()
    fuera = xp.empty_like(xc)
    for k in range(0, xc.size, trozo):
        px = xc[k:k + trozo, None] - ax[None, :]
        py = yc[k:k + trozo, None] - ay[None, :]
        t = xp.clip((px * ex[None, :] + py * ey[None, :]) / largo2[None, :], 0.0, 1.0)
        dx = px - t * ex[None, :]
        dy = py - t * ey[None, :]
        fuera[k:k + trozo] = xp.sqrt((dx * dx + dy * dy).min(axis=1))
    return fuera.reshape(met.J.shape)


def viscosidad_turbulenta(nu_tilde, nu, xp=np):
    """`nu_t = nu_tilde * f_v1`, con el tope de chi."""
    c = CONSTANTES
    chi = xp.clip(nu_tilde / nu, 0.0, c["chi_max"])
    chi3 = chi ** 3
    return nu_tilde * chi3 / (chi3 + c["cv1"] ** 3)


def terminos(nt, om, d, nu, xp=np, g_prod=None, g_dest=None):
    """Terminos algebraicos del modelo: `(produccion, destruccion, fv1)`.

    Separados del transporte para poder comprobarlos solos. La prueba que los
    fija es el **equilibrio de la capa logaritmica**: con `nu_tilde = kappa u_t d`
    y `omega = u_t / (kappa d)`, produccion, destruccion y difusion se cancelan
    exactamente, y esa cancelacion es justo la definicion de `c_w1`. Si `S~`, `r`
    o `f_w` estan mal, no cierra.

    `g_prod` y `g_dest` son los factores de intermitencia del modelo de
    transicion (`curvo/transicion.py`), que multiplican produccion y destruccion
    por separado. Con los dos a `None` -- el caso totalmente turbulento -- no se
    toca nada y el resultado es **bit a bit** el de siempre.
    """
    c = CONSTANTES
    chi = xp.clip(nt / nu, 0.0, c["chi_max"])
    chi3 = chi ** 3
    fv1 = chi3 / (chi3 + c["cv1"] ** 3)
    fv2 = 1.0 - chi / (1.0 + chi * fv1)

    d2_inv = 1.0 / xp.maximum(d * d, 1e-30)
    s_tilde = om + nt * fv2 * d2_inv / c["kappa"] ** 2
    s_tilde = xp.maximum(s_tilde, c["stilde_suelo"] * om)
    s_tilde = xp.maximum(s_tilde, 1e-12)

    r = xp.minimum(nt * d2_inv / (s_tilde * c["kappa"] ** 2), c["r_max"])
    g = r + c["cw2"] * (r ** 6 - r)
    fw = g * ((1.0 + c["cw3"] ** 6) / (g ** 6 + c["cw3"] ** 6)) ** (1.0 / 6.0)

    prod = c["cb1"] * s_tilde * nt
    dest = c["cw1"] * fw * nt * nt * d2_inv
    if g_prod is not None:
        prod = g_prod * prod
    if g_dest is not None:
        dest = g_dest * dest
    return prod, dest, fv1


def fuente_logistica(nt, om, d, nu, dt, xp=np, g_prod=None, g_dest=None):
    """`nu_tilde` tras integrar solo la parte fuente, en forma cerrada.

    La fuente del modelo es `a nt - b nt^2` con `a = c_b1 S~` y
    `b = c_w1 f_w / d^2`. Congelando `a` y `b` (dependen de `nt` por `f_v2` y
    `f_w`, que varian mucho mas despacio) la ecuacion es la logistica y se
    integra exacta:

        nt(dt) = nt / (e^{-a dt} + b nt g),   g = (1 - e^{-a dt}) / a

    Positiva siempre, monotona, y con techo el equilibrio local `a/b` --
    justo lo que la produccion explicita no tenia: con `a dt = 0.45` crecia un
    57 % por paso sin nada que la parase.

    `g` se escribe con el desarrollo `dt (1 - a dt/2)` cuando `a dt` es pequeno;
    la forma directa es 0/0 ahi y en float32 se nota. En el otro extremo,
    `a dt` grande hunde `e^{-a dt}` a cero y el equilibrio pasa a valer `a/b`
    exacto -- finito salvo donde `nt` es cero, porque `b` lleva `f_w(nt)`
    congelada y se anula con ella. De ahi el suelo del denominador y el techo
    `chi_max`, que es el que ya declara el modelo como red de seguridad.

    **El acoplo de transicion no rompe nada de esto.** `g_prod` y `g_dest`
    (de `curvo/transicion.py`) escalan `a` y `b`, y la ecuacion sigue siendo la
    misma logistica: positiva, monotona y acotada por `a/b` para cualquier `dt`.
    Con `g_prod -> 0` queda `a = 0` y `nu_tilde` **decae**, que es lo que se
    quiere en la region laminar. Con los dos a `None` el resultado es bit a bit
    el de siempre.
    """
    c = CONSTANTES
    chi = xp.clip(nt / nu, 0.0, c["chi_max"])
    chi3 = chi ** 3
    fv1 = chi3 / (chi3 + c["cv1"] ** 3)
    fv2 = 1.0 - chi / (1.0 + chi * fv1)

    d2_inv = 1.0 / xp.maximum(d * d, 1e-30)
    s_tilde = om + nt * fv2 * d2_inv / c["kappa"] ** 2
    s_tilde = xp.maximum(s_tilde, c["stilde_suelo"] * om)
    s_tilde = xp.maximum(s_tilde, 1e-12)

    r = xp.minimum(nt * d2_inv / (s_tilde * c["kappa"] ** 2), c["r_max"])
    g6 = r + c["cw2"] * (r ** 6 - r)
    fw = g6 * ((1.0 + c["cw3"] ** 6) / (g6 ** 6 + c["cw3"] ** 6)) ** (1.0 / 6.0)

    a = c["cb1"] * s_tilde
    b = c["cw1"] * fw * d2_inv
    if g_prod is not None:
        a = g_prod * a
    if g_dest is not None:
        b = g_dest * b
    z = a * dt
    dec = xp.exp(-z)
    g = dt * xp.where(z > 1e-4, (1.0 - dec) / xp.maximum(z, 1e-30),
                      1.0 - 0.5 * z)
    return xp.minimum(nt / xp.maximum(dec + b * nt * g, 1e-30),
                      c["chi_max"] * nu)


def vorticidad(met, u, v, bc_u, bc_v, corte=None):
    """|omega_z| = |dv/dx - du/dy| por celda, con el gradiente Green-Gauss."""
    dv_dx = op.gradiente(met, v, corte=corte, **bc_v)[0]
    du_dy = op.gradiente(met, u, corte=corte, **bc_u)[1]
    return met.xp.abs(dv_dx - du_dy)


def avanzar_sa(met, nu_tilde, u, v, m_xi, m_eta, d, nu, dt, bc_u, bc_v,
               bc_sa=None, corte=None, correcciones=0, fijos=None,
               activo=None, factores=None, om=None, reuso=None):
    """Un paso de `nu_tilde`. Devuelve `(nu_tilde, nu_t, info)`. `reuso`: ver `cv.avanzar`.

    `nu_tilde` va en forma advectiva: a la matriz conservativa se le resta
    `phi * div(m + w)` con la divergencia **de los mismos flujos de cara** que usa
    la matriz, no la `q` nominal de las fuentes de masa. Asi la diagonal es la
    suma de los flujos entrantes y la matriz es M-matriz en toda celda, cumpla o
    no la continuidad: en las celdas de franja y agujero de una quimera no se
    cumple (|div m| del orden del flujo) y con `q` el multigrid divergia y dejaba
    NaN en toda la malla (DRS, nivel 1.5). Donde div m = q es lo mismo.

    `fijos` va tal cual a `conveccion.avanzar`: conteo fijo de ciclos V sin
    comprobar el residuo. `info["vciclos"]` es lo gastado.

    `d` es la distancia a pared de `distancia_a_pared` (fija, se pasa hecha).
    `bc_sa` sigue el convenio de siempre: `sur = 0.0` en la pared (no
    deslizamiento tambien para `nu_tilde`), `norte` el valor de corriente libre y
    los planos de salida con gradiente nulo.

    `correcciones = 0` **no** es upwind de 1.er orden: el bucle de `avanzar`
    sigue evaluando la correccion diferida una vez, sobre el campo del paso
    anterior. Es Picard retrasado un paso, y marchando en el tiempo llega al
    mismo punto fijo -- medido encadenando sobre la solucion manufacturada,
    mismo error a seis decimales que con 1 o 2, orden 2.00 y 2.02.

    `factores` es la pareja `(g_prod, g_dest)` del modelo de transicion, y `om`
    la vorticidad ya calculada: `transicion.avanzar` corre antes en el paso y ya
    ha hecho los gradientes de `u` y `v`, asi que no hace falta repetirlos.
    """
    xp = met.xp
    c = CONSTANTES
    nt = xp.maximum(nu_tilde, 0.0)
    if om is None:
        om = vorticidad(met, u, v, bc_u, bc_v, corte)
    g_prod, g_dest = factores if factores is not None else (None, None)

    # Fuente s = P - D con diagonal de Newton por puntos:
    #   (nt' - nt)/dt + T(nt') = s(nt) + K (nt - nt'),   K = max(b nt, -ds/dnt).
    # El punto fijo es el del modelo, sea cual sea el dt. K >= b nt deja el termino
    # independiente s + K nt >= P >= 0: positiva (M-matriz). Con K = b nt (Patankar)
    # oscilaba junto a la pared, donde P depende de nt por S~; ds/dnt por diferencia.
    # La logistica integrada en dt (`fuente_logistica`) movia el punto fijo con el dt:
    # Cl 2 % y Cd 9 % por cada mitad de dt (validacion/v22_drs/rc_dt).
    prod, dest, _ = terminos(nt, om, d, nu, xp, g_prod, g_dest)
    fuente = prod - dest
    dnt = 1e-3 * (nt + nu)
    prod2, dest2, _ = terminos(nt + dnt, om, d, nu, xp, g_prod, g_dest)
    K = xp.maximum(dest / xp.maximum(nt, 1e-30), (fuente - (prod2 - dest2)) / dnt)
    fuente = fuente + K * nt

    # c_b2 |grad nt|^2 / sigma = grad(nt^n) . grad(nt^{n+1}) * c_b2/sigma, que es una
    # ADVECCION con w = -(c_b2/sigma) grad(nt^n): implicita y upwind no puede crear
    # extremos. Explicito, en las celdas de estela de 1e-8 c (Re 1e9) aportaba 1e11
    # nu por paso y lo disparaba todo. Flujo de cara con la parte ortogonal del
    # gradiente (a = S.S/V); restar phi*div(w) deja la forma no conservativa.
    # shortcut: sin el termino cruzado b de grad(nt).S, 1.er orden en mallas oblicuas.
    k = c["cb2"] / c["sigma"]
    mw_xi = xp.zeros_like(m_xi)
    mw_eta = xp.zeros_like(m_eta)
    mw_xi[:, 1:-1] = -k * met.a_xi[:, 1:-1] * (nt[:, 1:] - nt[:, :-1])
    mw_eta[1:-1] = -k * met.a_eta[1:-1] * (nt[1:] - nt[:-1])
    if bc_sa is not None and op._per(bc_sa.get("oeste")):   # costura de la malla O
        mw_xi[:, 0] = mw_xi[:, -1] = -k * met.a_xi[:, 0] * (nt[:, 0] - nt[:, -1])
    if corte is not None:                       # cara del corte: vecina = celda espejo
        mw_eta[0] = xp.where(corte, -k * met.a_eta[0] * (nt[0] - nt[0, ::-1]), 0.0)
    div_w = (mw_xi[:, 1:] - mw_xi[:, :-1] + mw_eta[1:] - mw_eta[:-1]
             + m_xi[:, 1:] - m_xi[:, :-1] + m_eta[1:] - m_eta[:-1])

    nuevo, info = cv.avanzar(met, nt, m_xi + mw_xi, m_eta + mw_eta, dt=dt,
                             nu=(nu + nt) / c["sigma"], bc=bc_sa, corte=corte,
                             fuente=fuente, correcciones=correcciones,
                             fijos=fijos, activo=activo,
                             sumidero=-div_w / met.J + K, reuso=reuso)
    # red de seguridad, inactiva en regimen: tope chi_max del modelo
    nuevo = xp.clip(nuevo, 0.0, c["chi_max"] * nu)
    return nuevo, viscosidad_turbulenta(nuevo, nu, xp), info
