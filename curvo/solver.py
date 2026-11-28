r"""Navier-Stokes incompresible sobre la malla C, por paso fraccionado.

Junta lo cerrado en F3 y F4:

1. **momento**, con la conveccion-difusion implicita y conservativa de
   `conveccion`, transportado por los flujos de cara del paso anterior (que son
   solenoidales exactos) y con la presion vieja como termino fuente,
2. **proyeccion** de `proyeccion`: se corrigen los flujos de cara para que vuelvan
   a cerrar el balance, y la velocidad de celda con el gradiente Green-Gauss.

Lo que transporta son **los flujos de cara**, no la velocidad de celda. La
velocidad de celda solo entra en el termino convectivo y en las fuerzas. Que la
correccion de cara use la diferencia compacta `p_{i+1} - p_i` mientras la de
celda va por Green-Gauss es el mecanismo de Rhie-Chow sin el termino explicito, y
es lo que mantiene el desacoplo par-impar fuera (medido en F4: 1e-9 frente al
46.2 % del solver cartesiano).

Fronteras. `j=0` es la pared (no deslizamiento) en el tramo del perfil y **corte
de estela** en el resto, que es cara interior y no frontera. `j=ny-1` es el arco
del campo lejano, con la corriente libre impuesta. `i=0` e `i=nx-1` son el plano
de salida, con gradiente nulo. Para la presion, pared y campo lejano son Neumann
y el plano de salida Dirichlet -- el Poisson necesita una cara Dirichlet y esa es
la unica que lo es fisicamente.

Malla O (`info["topologia"] == "O"`, cuerpos romos, `malla_o.py`): sin corte, `j=0`
es pared entera y `i` da la vuelta (costura `oeste = este = PERIODICO`). El arco
lejano se parte por el signo de `U_inf . n`: entrada con velocidad impuesta y p
Neumann, salida con velocidad de gradiente nulo y p = 0. Sin cabeceo ni transicion.

**El angulo de ataque inclina la corriente, no la geometria**: una sola malla
sirve para la polar entera, y sobre la malla simetrica el Cl a alfa = 0 sale cero
a precision de maquina en vez de a una tolerancia.

**Cabeceo** (`cabeceo=ley`, ver `cabeceo.py`): el perfil gira con `alfa(t)`
alrededor de `pivote`, y se resuelve en **ejes del perfil**, con la malla quieta.
La incognita es la velocidad relativa `w`, y el sistema giratorio (`Omega_z =
-alfa_punto`, positivo a encabritar es giro horario) anade como fuente
`-2 Omega x w - dOmega/dt x r - Omega x (Omega x r)`. La pared sigue siendo
`w = 0` con flujo nulo, asi que proyeccion, SA, transicion y fuerzas no cambian;
lo unico que se mueve es la frontera lejana, `w = U_inf(cos alfa, sin alfa) -
Omega x r` en el punto medio de cada cara del arco: el flujo de un campo lineal
por un segmento recto es exacto ahi, y la suma de flujos del arco cierra a
redondeo (es la ley de conservacion geometrica de un giro rigido). Metricas,
Poisson y jerarquias se construyen una vez, como sin cabeceo. La centrifuga va
como fuente y no dentro de una presion modificada, para que `p = 0` en la salida
siga siendo la presion estatica.

Precision. En GPU conviene float32: la 3070 Ti hace fp64 a 1/64 de fp32. Con
float32 el paso cuesta 0.12 s sobre la malla de 21 000 celdas frente a 1.87 s en
CPU float64, y la respuesta es la misma (ver `tests/test_curvo_gpu.py`).

Con `turbulento=True` se acopla Spalart-Allmaras (`turbulencia.py`): el momento
pasa a difundir con `nu + nu_t` y se transporta `nu_tilde` con el mismo esquema,
con Euler atras siempre porque tiene que ser positiva.

Y encima de SA, `transicion` (`transicion.py`) con `transicion="gamma_retheta"`:
una intermitencia que modula produccion y destruccion de SA para que
la capa limite no sea turbulenta desde el borde de ataque. Corre **antes** que SA
dentro del paso, con la velocidad ya corregida y la `nu_t` del paso anterior, y
le pasa a `avanzar_sa` los factores y la vorticidad que ya ha calculado.
"""

from __future__ import annotations

import json
import os
import time

import numpy as np

from . import conveccion as cv
from . import fuerzas as fz
from . import operadores as op
from . import proyeccion as pr
from . import transicion as tr
from . import turbulencia as tu
from .malla_suelo import SALIDA, SUELO
from .metrica import PERIODICO, Metrica

__all__ = ["Solver"]

# Cada cuantos pasos se resuelve comprobando el residuo para recalibrar los
# conteos fijos de ciclos, y cuantos pasos del arranque van siempre comprobados.
# El transitorio si mueve los conteos; el regimen asentado no (medido: momento
# 2 ciclos, `nu_tilde` 2 y PCG 2-3 durante 800 pasos seguidos).
RECALIBRAR = 50
ARRANQUE = 200
# CUDA Graph del paso en regimen (ver `Solver.paso`). CURVO_GRAFO=0 vuelve a lanzar kernel a kernel.
GRAFO = os.environ.get("CURVO_GRAFO", "1") != "0"
GRAFOS_MAX = 4          # uno por combinacion de conteos fijos; cada uno retiene su memoria


class Solver:
    """Estado del solver y el paso de tiempo. Todo vive en `xp` (numpy o cupy).

    Parametros principales:

    ==============  ===========================================================
    ``X, Y, info``  malla y rangos, tal como los devuelve `malla.generar_c`
    ``nu``          viscosidad cinematica (`conveccion.AIRE["nu"]` por defecto)
    ``u_inf``       modulo de la corriente libre
    ``alfa``        angulo de ataque en grados; inclina la corriente
    ``dt``          paso de tiempo
    ``bdf2``        2.º orden en el tiempo. Gana orden y **pierde monotonia**
                    (barrera de Bolley-Crouzeix, medido en F3: pico 1.077)
    ``turbulento``  acopla Spalart-Allmaras
    ``cabeceo``     ley `t -> (alfa, alfa_punto, alfa_2punto)`; manda sobre `alfa`
    ``pivote``      eje de giro `(x, y)`; por defecto el cuarto de cuerda, el
                    mismo punto respecto al que `fuerzas` da el Cm
    ``cronometro``  reparte el tiempo del paso entre sus etapas (ver `tiempos`)
    ``pared``       `(u_w, v_w)` por cara de `j=0` (ver `pared_activa`): giro,
                    soplado o succion. Las caras del corte se ignoran
    ``fuente_masa`` `f(solver) -> q` caudal por celda (integrado) con div(m) = q;
                    se evalua al empezar cada paso (ver `fuga_lateral`)
    ``u_fuente``    velocidad `(u, v)` con la que entra la masa de q > 0; por
                    defecto `(u_inf, 0)`. La que sale (q < 0) lleva la local
    ``dt_rc``       dt de referencia del termino de Rhie-Chow (fijo: el estacionario
                    no depende del dt del paso)
    ``dt_local``    solo estacionarios: factor maximo `f` del dt por celda en momento,
                    SA y transicion, `dt_c = dt clip(h/(U dt), 1, f)` con `h = sqrt(J)`.
                    La proyeccion sigue con `dt`. El tiempo deja de ser fisico: sin
                    cabeceo ni chimera, y `t = paso_n dt` es un pseudo-tiempo
    ==============  ===========================================================

    `correcciones` basta que sea 1. Lo que fija es la **velocidad** con que la
    correccion diferida llega a su punto fijo, no donde esta ese punto: cada paso
    reanuda la del anterior sobre un campo que apenas se mueve, asi que marchando
    en el tiempo se acumulan miles de iteraciones. Medido sobre la solucion
    manufacturada reanudando como reanuda el solver, 1 y 2 dan el mismo error a
    seis decimales, con orden 2.00 difusivo y 2.02 convectivo. Con una sola
    llamada desde frio no es asi, y por eso el test de orden usa 8.

    `correcciones_p` va por lo mismo y ademas sobre un termino mas pequeno: las
    correcciones cruzadas de la presion las fija la oblicuidad, que sobre perfiles
    reales es p99 = 0.0065 (el caso de test que pide 4 tiene 0.10), y lo que se
    resuelve cada paso es el **incremento** `phi`, casi nulo en regimen asentado.
    Con 1 el residuo de divergencia se asienta algo mas alto dentro de la
    tolerancia del PCG, pero el modo par-impar no crece: medido sobre el campo
    final, la fraccion de tablero en `p` y la oscilacion del Cp de pared en el
    borde de salida salen iguales a tres cifras con 1 y con 2.
    """

    def __init__(self, X, Y, info, nu=None, u_inf=1.0, alfa=0.0, dt=2e-3,
                 xp=np, dtype=np.float64, bdf2=False, correcciones=1,
                 correcciones_p=1, turbulento=False, nu_tilde_inf=3.0,
                 transicion="none", tu_inf=0.1,
                 cronometro=False, recalibrar=RECALIBRAR, cabeceo=None,
                 pivote=None, presion_directa=None, rhie_chow=None, pared=None,
                 fuente_masa=None, u_fuente=None, axisim=False, dt_rc=2.5e-3, dt_local=None):
        self.xp = xp
        self.dtype = np.dtype(dtype)
        # Geometria siempre en float64 y luego al dtype del solver: con la primera
        # celda por debajo de ~1e-6 c (Re >= 1e7 a y+<1) las restas de coordenadas
        # en float32 dan volumenes con error >25 % y celdas J<=0.
        self.o = info.get("topologia") == "O"
        if "norte" in info and float(alfa) != 0.0:
            raise ValueError("con suelo, alfa = 0: el suelo corre en x")
        if (self.o or "norte" in info) and (cabeceo is not None
                                            or (turbulento and transicion != "none")):
            raise ValueError("malla O: sin cabeceo ni transicion (ver docs/MALLA_COCHE.md)")
        self.axisim = bool(axisim)
        if self.axisim and (float(alfa) != 0.0 or cabeceo is not None or fuente_masa is not None):
            raise ValueError("axisim: alfa = 0, sin cabeceo ni fuentes de masa")
        met64 = Metrica(xp.asarray(X, dtype=np.float64), xp.asarray(Y, dtype=np.float64),
                        periodico=self.o, axisim=self.axisim)
        self.met = met64.a(self.dtype)
        self.info = info
        self.corte = cv.corte_de_estela(info, self.met.nx, xp=xp)
        # La misma mascara en la CPU: es geometria fija, y pasarsela a `sistema`
        # evita que `Sistema` la deduzca de la version que vive en la GPU, que
        # cuesta una sincronizacion bloqueante por matriz construida.
        self.corte_cpu = (np.zeros(self.met.nx, bool) if self.corte is None else np.asarray(
            self.corte.get() if xp is not np else self.corte, dtype=bool))
        self.nu = cv.AIRE["nu"] if nu is None else nu
        self.u_inf = float(u_inf)
        self.cabeceo = cabeceo
        self.lejano_propio = True
        self.alfa = float(alfa if cabeceo is None else cabeceo(0.0)[0])
        self.dt = float(dt)
        # Rhie-Chow con dt de referencia fijo: su termino no se anula en estacionario, con
        # self.dt el punto fijo dependia del dt (0.37 % en el DRS cerrado)
        self.dt_rc = float(dt_rc)
        self.bdf2 = bdf2
        if dt_local is not None and (cabeceo is not None or bdf2):
            raise ValueError("dt_local: solo estacionarios (sin cabeceo, Euler atras)")
        self.dt_local = dt_local
        self.correcciones = correcciones
        self.correcciones_p = correcciones_p
        self.paso_n = 0
        self._grafos, self._est = {}, None
        self._mov, self._grabando = None, False     # cabeceo con grafo: escalares en GPU
        self._g_actual = self._huella_g = None
        # Sistema + jerarquia de cada ecuacion, reutilizados entre pasos (ver `cv.avanzar`)
        self._reuso = {"momento": {}, "sa": {}, "gamma": {}, "ret": {}}
        self.cronometro = cronometro
        self.tiempos = {}
        # Conteos de ciclos por etapa, uno por iteracion externa. `None` = se
        # comprueba el residuo. Los rellena el primer paso comprobado.
        self.recalibrar = recalibrar
        self.fijos = {"momento": None, "presion": None, "sa": None,
                      "transicion": None}

        a = np.radians(self.alfa)
        self.U = self.u_inf * float(np.cos(a))
        self.V = self.u_inf * float(np.sin(a))

        # dt de momento, SA y transicion: escalar, o por celda con dt_local (congelado)
        self.dt_m = self.dt
        if dt_local is not None:
            h = xp.sqrt(self.met.J)
            self.dt_m = (self.dt * xp.clip(h / (self.u_inf * self.dt), 1.0, float(dt_local))
                         ).astype(self.dtype)
        self.bc_u = dict(oeste=None, este=None, sur=0.0, norte=self.U)
        self.bc_v = dict(oeste=None, este=None, sur=0.0, norte=self.V)
        self.bc_p = dict(oeste=0.0, este=0.0, sur=None, norte=None)
        self.bc_vel = dict(oeste=None, este=None, sur=(0.0, 0.0),
                           norte=(self.U, self.V))
        # Malla O y malla de dos bloques con suelo: borde norte cara a cara. En la de dos
        # bloques los extremos oeste/este son columnas colapsadas (area nula): da igual su
        # condicion, se dejan en gradiente nulo y la Dirichlet de p la ponen las salidas.
        lado = PERIODICO if self.o else None
        if self.o or "norte" in info:
            # Malla O: costura en xi y el arco lejano partido por el signo de
            # U_inf . n. Entrada: velocidad impuesta y p Neumann; salida: velocidad
            # de gradiente nulo y p = 0, que es la unica Dirichlet del Poisson.
            # NaN marca la cara de gradiente nulo (ver `conveccion.sistema`).
            self.entra = (self.U * self.met.Sx_eta[-1] + self.V * self.met.Sy_eta[-1]) < 0.0
            nan = self.dtype.type(np.nan)
            de = lambda a, b: xp.where(self.entra, self.dtype.type(a), self.dtype.type(b))  # noqa: E731
            un, vn = de(self.U, nan), de(self.V, nan)
            self.suelo = None
            if "norte" in info:
                # Rectangulo con suelo (`malla_suelo.py`): el tipo de cara manda, no el signo
                # de U.n (en el techo U.n = 0 y el signo seria ruido). Suelo movil: pared
                # que corre a u_inf, asi que en velocidad es una entrada mas; nu_tilde = 0.
                tipo = xp.asarray(info["norte"])
                self.suelo = tipo == SUELO
                self.entra = tipo != SALIDA
                un = xp.where(self.entra, self.dtype.type(self.U), nan)
                un = xp.where(self.suelo, self.dtype.type(self.u_inf), un)
                vn = xp.where(self.entra, self.dtype.type(self.V), nan)
                vn = xp.where(self.suelo, self.dtype.type(0.0), vn)
                de = lambda a, b: xp.where(self.entra, self.dtype.type(a), self.dtype.type(b))  # noqa: E731
            self.bc_u = dict(oeste=lado, este=lado, sur=0.0, norte=un)
            self.bc_v = dict(oeste=lado, este=lado, sur=0.0, norte=vn)
            self.bc_p = dict(oeste=lado, este=lado, sur=None, norte=de(nan, 0.0))
            self.bc_vel = dict(oeste=lado, este=lado, sur=(0.0, 0.0), norte=(un, vn))
        self.pared = None
        if pared is not None:
            # Pared que se mueve o respira: la p de pared sigue en Neumann, asi que la
            # proyeccion conserva el flujo impuesto y la matriz del Poisson no cambia.
            uw, vw = (xp.asarray(a, dtype=self.dtype) for a in pared)
            self.pared = (uw, vw)
            self.bc_u["sur"], self.bc_v["sur"] = uw, vw
            self.bc_vel["sur"] = (uw, vw)
        self.fuente_masa = fuente_masa
        self.u_fuente = (self.u_inf, 0.0) if u_fuente is None else tuple(map(float, u_fuente))
        self.q = self.k_q = None
        self.penal = None                       # chimera: dict(k, u, v, nut) por celda
        self.sis_p = pr.sistema_presion(self.met, self.bc_p, self.corte)
        # Con suelo, Poisson directo: la franja corte-suelo tiene aspecto ~1e3 y la
        # correccion diferida de los cruzados diverge (ver `PoissonDirecto`).
        if presion_directa is None:
            presion_directa = "norte" in info
        self.rhie_chow = presion_directa if rhie_chow is None else rhie_chow
        self.directo = (pr.PoissonDirecto(met64, self.bc_p, self.corte, self.dtype)
                        if presion_directa else None)

        if cabeceo is not None:
            if pivote is None:
                g = fz.geometria_pared(self.met, info)
                pivote = (g["x"].min() + 0.25 * g["cuerda"], 0.0)
            self.pivote = tuple(float(c) for c in pivote)
            X, Y = self.met.X, self.met.Y
            self.rx_c = self.met.xc - self.pivote[0]
            self.ry_c = self.met.yc - self.pivote[1]
            self.rx_n = 0.5 * (X[-1, :-1] + X[-1, 1:]) - self.pivote[0]
            self.ry_n = 0.5 * (Y[-1, :-1] + Y[-1, 1:]) - self.pivote[1]

        self.turbulento = turbulento
        if transicion not in tr.MODELOS:
            raise ValueError("transicion: %r no esta en %r"
                             % (transicion, tr.MODELOS))
        self.transicion = transicion if turbulento else "none"
        self.tu_inf = float(tu_inf)
        if turbulento:
            # `nu_tilde` de corriente libre: 3 nu es el valor estandar del modelo
            # para flujo externo.
            self.nu_tilde_inf = nu_tilde_inf * self.nu
            self.bc_sa = dict(oeste=None, este=None, sur=0.0,
                              norte=self.nu_tilde_inf)
            if self.o or "norte" in info:
                self.bc_sa = dict(oeste=lado, este=lado, sur=0.0,
                                  norte=xp.where(self.entra,
                                                 self.dtype.type(self.nu_tilde_inf),
                                                 self.dtype.type(np.nan)))
                if self.suelo is not None:
                    self.bc_sa["norte"] = xp.where(self.suelo, self.dtype.type(0.0),
                                                   self.bc_sa["norte"])
            self.d_pared = tu.distancia_a_pared(met64, info).astype(self.dtype)
        if self.transicion == "gamma_retheta":
            # Pared con flujo nulo (`sur=None`), no Dirichlet como `nu_tilde`:
            # ni `gamma` ni `Re_theta_t` tienen valor de pared en el modelo.
            self.rethetat_inf = float(tr.re_theta_t(self.tu_inf, 0.0))
            self.bc_gamma = dict(oeste=None, este=None, sur=None, norte=1.0)
            self.bc_ret = dict(oeste=None, este=None, sur=None,
                               norte=self.rethetat_inf)

        self.arrancar()

    # ------------------------------------------------------------------
    def arrancar(self):
        """Estado inicial: el flujo potencial alrededor del perfil.

        Se proyecta la corriente libre con la pared ya impermeable. Sale un campo
        de divergencia nula que cumple la condicion de no penetracion, que es
        mucho mejor punto de partida que la corriente uniforme a secas: el
        transitorio de arranque no tiene que expulsar el caudal que atravesaba el
        cuerpo.
        """
        xp, met = self.xp, self.met
        m_xi, m_eta = met.flujo_uniforme(self.dtype.type(self.U),
                                         self.dtype.type(self.V))
        m_eta = m_eta.copy()
        m_w = 0.0 if self.pared is None else (self.pared[0] * met.Sx_eta[0]
                                              + self.pared[1] * met.Sy_eta[0])
        m_eta[0] = m_w if self.corte is None else xp.where(self.corte, m_eta[0], m_w)
        self.m_xi, self.m_eta, _, _ = pr.proyectar(
            met, m_xi, m_eta, bc=self.bc_p, corte=self.corte,
            correcciones=4, sis=self.sis_p, directo=self.directo)
        self.u, self.v = pr.velocidad_de_flujos(met, self.m_xi, self.m_eta)
        self.p = xp.zeros_like(met.J)
        self.u_ant = self.v_ant = None
        if self.turbulento:
            self.nu_tilde = xp.full_like(met.J, self.nu_tilde_inf)
            self.nu_t = tu.viscosidad_turbulenta(self.nu_tilde, self.nu, xp)
        else:
            self.nu_t = None
        self.gamma = self.rethetat = self.gamma_eff = None
        if self.transicion == "gamma_retheta":
            # `gamma = 1` de arranque, no 0: la produccion va como `sqrt(gamma)`
            # y desde cero no tendria de que tirar. El campo baja solo donde el
            # modelo dice que la capa es laminar.
            self.gamma = xp.ones_like(met.J)
            self.rethetat = xp.full_like(met.J, self.rethetat_inf)
            self.gamma_eff = self.gamma

    # ------------------------------------------------------------------
    def _marca(self, nombre, t0):
        """Acumula en `tiempos` lo que ha costado una etapa. Devuelve el reloj.

        Con cupy hay que **sincronizar antes de mirar el reloj**: los lanzamientos
        son asincronos y sin la sincronizacion el reparto mide encolado, no
        trabajo, y se lo carga todo a la primera etapa que baje un dato a la CPU.
        Por eso el cronometro es opcional: la sincronizacion cuesta.
        """
        if self.xp is not np:
            self.xp.cuda.Stream.null.synchronize()
        t = time.perf_counter()
        self.tiempos[nombre] = self.tiempos.get(nombre, 0.0) + (t - t0)
        return t

    def _mover(self, t):
        """Pone el perfil en `alfa(t)`: frontera lejana y fuente no inercial.

        Con `Omega` y su derivada nulas la frontera se queda escalar y no hay
        fuente, que es exactamente el camino sin cabeceo (un array en vez del
        escalar cambiaria la promocion de tipos de la correccion diferida).
        """
        om, om_p = self._angulo(t)
        if self._mov is not None and (om != 0.0 or om_p != 0.0):
            return self._mover_dev()
        un, vn = self.U, self.V
        if om != 0.0:
            un = self.U + om * self.ry_n
            vn = self.V - om * self.rx_n
        if self.lejano_propio:              # en una chimera el borde lo pone el fondo
            self.bc_u["norte"], self.bc_v["norte"] = un, vn
            self.bc_vel["norte"] = (un, vn)
        if om == 0.0 and om_p == 0.0:
            return None
        rx, ry = self.rx_c, self.ry_c
        return self.xp.stack([2.0 * om * self.v + om_p * ry + om * om * rx,
                              -2.0 * om * self.u - om_p * rx + om * om * ry])

    def _angulo(self, t):
        """`alfa(t)`, la corriente y `(Omega, dOmega/dt)`, en la CPU. Con grafo, los sube."""
        alfa, a_p, a_pp = self.cabeceo(t)
        self.alfa = float(alfa)
        a = np.radians(self.alfa)
        self.U = self.u_inf * float(np.cos(a))
        self.V = self.u_inf * float(np.sin(a))
        om, om_p = -float(a_p), -float(a_pp)
        if self._mov is not None and not self._grabando:
            # los productos de escalares, como los haria Python (en doble y luego a float32)
            for k, v in (("U", self.U), ("V", self.V), ("om", om), ("a", 2.0 * om),
                         ("b", -2.0 * om), ("c", om_p), ("d", om * om)):
                self._mov[k].fill(v)
        return om, om_p

    def _mover_dev(self):
        """`_mover` con los escalares en el dispositivo: lo que graba el CUDA Graph.

        Solo con giro: con Omega = 0 va el camino de siempre (frontera escalar, que la correccion
        diferida promociona a doble) y el grafo lo graba con U, V en la clave.
        """
        m = self._mov
        un = m["U"] + m["om"] * self.ry_n
        vn = m["V"] - m["om"] * self.rx_n
        if self.lejano_propio:
            self.bc_u["norte"], self.bc_v["norte"] = un, vn
            self.bc_vel["norte"] = (un, vn)
        rx, ry = self.rx_c, self.ry_c
        return self.xp.stack([m["a"] * self.v + m["c"] * ry + m["d"] * rx,
                              m["b"] * self.u - m["c"] * rx + m["d"] * ry])

    # Lo que cambia de un paso a otro: con esto `poner_estado` deja un Solver recien construido
    # (misma malla y opciones) bit a bit donde estaba. `fijos` (ciclos por etapa) tambien cuenta.
    ESTADO = ("u", "v", "p", "u_ant", "v_ant", "m_xi", "m_eta", "nu_tilde", "nu_t", "gamma", "rethetat",
              "gamma_eff", "q", "k_q")

    def estado(self):
        """{nombre: array numpy} + `paso_n` y `fijos`; los que valen None no van."""
        d = {k: np.asarray(pr._host(getattr(self, k))) for k in self.ESTADO if getattr(self, k, None) is not None}
        if self.pared is not None:              # el ventilador la cambia en marcha
            d["pared_u"], d["pared_v"] = (np.asarray(pr._host(a)) for a in self.pared)
        d["paso_n"] = np.asarray(self.paso_n)
        d["fijos"] = np.asarray(json.dumps(self.fijos, default=lambda o: o.item()))
        return d

    def poner_estado(self, d):
        for k in self.ESTADO:
            if k in d:
                setattr(self, k, self.xp.asarray(d[k]))
            elif getattr(self, k, None) is not None and k in ("u_ant", "v_ant", "q", "k_q"):
                setattr(self, k, None)
        if "pared_u" in d:                      # en su sitio: bc_u/bc_v["sur"] son los mismos arrays
            self.pared[0][...] = self.xp.asarray(d["pared_u"], dtype=self.dtype)
            self.pared[1][...] = self.xp.asarray(d["pared_v"], dtype=self.dtype)
        self.paso_n = int(d["paso_n"])
        self.fijos = json.loads(str(d["fijos"]))
        if self.k_q is not None and self.directo is not None:
            self.directo.fijar_diagonal(self.k_q / self.dt)

    def paso(self):
        """Un paso de tiempo. Devuelve el diccionario de info del Poisson.

        Los tres sistemas se resuelven a **cuenta fija de ciclos**, sin bajar el
        residuo a la CPU: cada bajada drena la tuberia de lanzamientos y son 14
        por paso. El conteo lo fija un paso comprobado, en el arranque y cada
        `recalibrar` pasos; entre medias se reutiliza. Si el paso comprobado
        necesita mas ciclos que el conteo guardado, el conteo sube y manda el
        nuevo. La columna `ciclos_poisson` de la historia delata cualquier
        deriva.
        """
        if self.directo is None:
            g = self._grafo_del_paso()
            if g is None:
                info = self._paso()
                if self._con_grafo():
                    self._a_estaticos()
                return info
            if "paso" not in g and not self._capturar(g, "paso", self._paso_estatico):
                return self._paso()
            self._a_estaticos()                 # por si alguien re-enlazo un campo (poner_estado)
            g["paso"][0].launch(stream=self.xp.cuda.Stream.null)
            self.paso_n += 1
            return g["paso"][1]
        # Poisson directo: la LU va en la CPU, entre el grafo del predictor y el del corrector
        est = self._predictor_g()
        self.m_xi, self.m_eta, phi, info = pr.proyectar(
            self.met, est["mx"], est["me"], dt=self.dt, bc=self.bc_p, corte=self.corte,
            directo=self.directo, fuente=self.q)
        return self._corrector_g(est, phi, info)

    def _grafo_del_paso(self):
        """El juego de grafos de los conteos de ahora, o None si este paso va kernel a kernel."""
        if not self._con_grafo() or self.paso_n < ARRANQUE or self.paso_n % self.recalibrar == 0:
            return None
        h = self._huella()
        if h != self._huella_g:                 # alguien re-enlazo un array o cambio un escalar
            self._grafos.clear()
            self._huella_g = h
        clave = (json.dumps(self.fijos, default=lambda o: o.item()), self.u_ant is not None)
        if self.cabeceo is not None:
            if self._mov is None:
                self._mov = {k: self.xp.zeros((), dtype=self.dtype) for k in "U V om a b c d".split()}
            om, om_p = self._angulo((self.paso_n + 1) * self.dt)    # sube alfa(t) antes de lanzar
            if om == 0.0 and om_p == 0.0:       # quieto: la frontera escalar va grabada
                clave += (self.U, self.V)
        g = self._grafos.get(clave)
        if g is None:
            g = self._grafos[clave] = {}
            if len(self._grafos) > GRAFOS_MAX:
                self._grafos.pop(next(iter(self._grafos)))
        return g

    # fuera de la huella: el estado (lo copia `_a_estaticos`), los conteos (van en la clave)
    # y la contabilidad de los propios grafos; con cabeceo, alfa(t) va en escalares de GPU
    _SIN_HUELLA = frozenset(ESTADO) | {"paso_n", "fijos", "_grafos", "_est", "_mov", "_g_actual",
                                       "_grabando", "_huella_g"}
    _SIN_HUELLA_CABECEO = _SIN_HUELLA | {"alfa", "U", "V"}

    def _huella(self):
        """Direcciones de los arrays y valores de los escalares que el grafo dejo grabados.

        shortcut: mira los atributos del Solver y dos niveles de dict/list/tuple; no ve escalares
        dentro de otros objetos (`met`, `directo`, `sis_p`...) ni el contenido de arrays numpy
        cambiado in situ. Quien toque eso a mitad de corrida: `s._grafos.clear()`.
        """
        def h(v, hondo=2):
            if isinstance(v, self.xp.ndarray) and self.xp is not np:
                return v.data.ptr, v.shape
            if isinstance(v, np.ndarray):
                return id(v)
            if isinstance(v, (bool, int, float, str, type(None), np.generic)):
                return v
            if hondo and isinstance(v, (dict, list, tuple)):
                it = v.items() if isinstance(v, dict) else enumerate(v)
                return tuple((i, h(x, hondo - 1)) for i, x in it)
            return None
        fuera = self._SIN_HUELLA if self.cabeceo is None else self._SIN_HUELLA_CABECEO
        return tuple((k, h(v)) for k, v in vars(self).items() if k not in fuera)

    def _predictor_g(self):
        """`_predictor` en CUDA Graph cuando se puede. Para quien proyecta por su cuenta en la
        CPU (Poisson directo, chimera): el corrector lee los arrays que escribe el predictor,
        asi que se graban y se guardan en pareja (`_corrector_g`)."""
        g = self._g_actual = self._grafo_del_paso()
        if g is None:
            return self._predictor()
        if "pred" not in g:
            g.pop("corr", None)
            if not self._capturar(g, "pred", self._predictor):
                self._g_actual = None
                return self._predictor()
        self._a_estaticos()
        g["pred"][0].launch(stream=self.xp.cuda.Stream.null)
        return g["pred"][1]

    def _corrector_g(self, est, phi, info):
        g = self._g_actual
        if g is None or g.get("pred", (None, None))[1] is not est:
            return self._corrector(est, phi, info)
        if g.get("phi") is None:
            g["phi"] = phi.copy()
        else:
            g["phi"][...] = phi
        self._a_estaticos()
        if "corr" not in g and not self._capturar(
                g, "corr", lambda: self._corrector_estatico(est, g["phi"], info)):
            return self._corrector(est, g["phi"], info)
        g["corr"][0].launch(stream=self.xp.cuda.Stream.null)
        self.paso_n += 1
        return g["corr"][1]

    def _paso_estatico(self):
        info = self._paso()
        self._a_estaticos()
        return info

    def _corrector_estatico(self, est, phi, info):
        info = self._corrector(est, phi, info)
        self._a_estaticos()
        return info

    def _con_grafo(self):
        """El paso es capturable: GPU, sin cronometro, y nada que cambie en la CPU entre pasos.

        Fuera: fuente de masa (callback). Poisson directo y chimera van en dos grafos (predictor
        y corrector) con la proyeccion de la CPU en medio.
        """
        return (GRAFO and self._grafos is not None and self.xp is not np and not self.cronometro
                and self.fuente_masa is None)

    def _a_estaticos(self):
        """Deja el estado en los arrays fijos que lee el grafo, copiando si hace falta.

        El grafo lee y escribe direcciones fijas; el paso de Python re-enlaza (`self.u = ...`).
        Los que apuntan a otro estatico (`u_ant` = la `u` vieja) se copian primero.
        """
        claves = [k for k in self.ESTADO if getattr(self, k, None) is not None]
        if self._est is None or set(self._est) != set(claves):
            if self._grafos:                    # leen los estaticos viejos
                self._grafos.clear()
            self._est = {k: getattr(self, k).copy() for k in claves}
            for k in claves:
                setattr(self, k, self._est[k])
            return
        cur = {k: getattr(self, k) for k in claves}
        ids = {id(a) for a in self._est.values()}
        for k in sorted(claves, key=lambda k: id(cur[k]) not in ids):
            if cur[k] is not self._est[k]:
                self._est[k][...] = cur[k]
                setattr(self, k, self._est[k])

    def _capturar(self, g, nombre, fn):
        """Graba `fn()` en un CUDA Graph y lo deja en `g[nombre] = (grafo, resultado, pool)`.

        La memoria de dentro va a un pool propio que nadie mas usa: el grafo reutiliza esas
        direcciones en cada lanzamiento. Grabar no ejecuta: lo hace el primer `launch`. Si no
        se puede grabar, False y sin grafos en adelante (todo sigue kernel a kernel).
        """
        cp = self.xp
        self._a_estaticos()
        antes = {k: getattr(self, k) for k in self.ESTADO}
        n0 = self.paso_n
        cp.cuda.Stream.null.synchronize()
        pool, st = cp.cuda.MemoryPool(), cp.cuda.Stream(non_blocking=True)
        self._grabando = True
        try:
            with cp.cuda.using_allocator(pool.malloc), st:
                st.begin_capture()
                try:
                    res = fn()
                finally:
                    grafo = st.end_capture()
                    self._grabando = False
        except Exception as e:                  # noqa: BLE001 -- se sigue sin grafo, como antes
            print("[curvo] CUDA Graph desactivado: %s: %s" % (type(e).__name__, e), flush=True)
            self._grafos = None
            for k, v in antes.items():
                setattr(self, k, v)
            self.paso_n = n0
            return False
        self.paso_n = n0
        g[nombre] = (grafo, res, pool)
        return True

    def _paso(self):
        est = self._predictor()
        self.m_xi, self.m_eta, phi, info = pr.proyectar(
            self.met, est["mx"], est["me"], dt=self.dt, bc=self.bc_p, corte=self.corte,
            correcciones=self.correcciones_p, sis=self.sis_p,
            fijos=est["fijos"]["presion"], directo=self.directo, fuente=self.q)
        return self._corrector(est, phi, info)

    def _predictor(self):
        """Momento y flujos provisionales. `paso` = predictor + proyeccion + corrector;
        el chimera hace la proyeccion de todas las mallas a la vez entre medias."""
        met = self.met
        comprobar = self.paso_n < ARRANQUE or self.paso_n % self.recalibrar == 0
        fijos = {k: (None if comprobar else v) for k, v in self.fijos.items()}
        reloj = time.perf_counter() if self.cronometro else None
        # La frontera va al nivel nuevo, como el resto del paso implicito.
        inercial = (None if self.cabeceo is None
                    else self._mover((self.paso_n + 1) * self.dt))
        gx, gy = op.gradiente(met, self.p, corte=self.corte, **self.bc_p)

        bdf2 = self.bdf2 and self.u_ant is not None
        dt = self.dt_m
        nu_ef = self.nu if self.nu_t is None else self.nu + self.nu_t
        # `u` y `v` van en un solo lanzamiento de kernel: comparten matriz y
        # jerarquia -- los coeficientes salen de los flujos, de `nu_ef` y de que
        # caras son Dirichlet, no de su valor -- y el hilo que resuelve una linea
        # los lee una vez y arrastra las dos recursiones de Thomas.
        xp = self.xp
        fuente = -xp.stack([gx, gy])
        if inercial is not None:
            fuente = fuente + inercial
        sumidero = None
        if self.fuente_masa is not None:
            # Forma conservativa con div(m) = q: la masa que sale (q < 0) se lleva su
            # velocidad (diagonal implicita); la que entra trae `u_fuente` (explicito).
            # El momento usa la fuente que de verdad vio la continuidad el paso anterior:
            # con la rigida, q(p^n) y la realizada difieren en la transicion y la diferencia
            # entraba como fuerza espuria (F1 con fuga: p -4 bajo el fondo con u 1.15).
            q_mom = self.q
            self.q = self.fuente_masa(self).astype(self.dtype)
            if q_mom is None:
                q_mom = self.q
            if hasattr(self.fuente_masa, "rigidez") and self.k_q is None:
                if self.directo is None:
                    raise ValueError("fuente de masa rigida: hace falta presion_directa")
                self.k_q = self.fuente_masa.rigidez(self).astype(self.dtype)
                self.directo.fijar_diagonal(self.k_q / self.dt)
            qm, qp = xp.maximum(-q_mom, 0.0), xp.maximum(q_mom, 0.0)
            sumidero = qm / met.J
            fuente = fuente + xp.stack([qp * self.u_fuente[0], qp * self.u_fuente[1]]) / met.J
        if self.penal is not None:
            # chimera: celdas de franja y agujero clavadas a la velocidad objetivo (Brinkman)
            k = self.penal["k"]
            sumidero = k if sumidero is None else sumidero + k
            fuente = fuente + k * xp.stack([self.penal["u"], self.penal["v"]])
        A, b_uv = cv.sistema(met, self.m_xi, self.m_eta, nu_ef, dt,
                             [self.bc_u, self.bc_v], self.corte, bdf2,
                             sumidero=sumidero, activo=self.corte_cpu, xi=False,
                             previo=self._reuso["momento"].get("A"))
        self._reuso["momento"]["A"] = A
        uv, info_m = cv.avanzar(met, xp.stack([self.u, self.v]),
                                self.m_xi, self.m_eta,
                                bc=[self.bc_u, self.bc_v],
                                fuente=fuente,
                                phi_ant=(xp.stack([self.u_ant, self.v_ant])
                                         if bdf2 else None),
                                sis=(A, b_uv), dt=dt, nu=nu_ef,
                                corte=self.corte,
                                correcciones=self.correcciones,
                                fijos=fijos["momento"])
        ue, ve = uv[0], uv[1]
        if self.axisim:
            # aro viscoso de v, -nu v/r^2: implicito puntual (cerca del eje nu dt/r^2 >> 1)
            r = xp.maximum(met.J / met.J2, 1e-30)
            ve = ve / (1.0 + dt * nu_ef / r ** 2)
        if reloj is not None:
            reloj = self._marca("momento", reloj)

        mx, me = pr.flujos_de_velocidad(met, ue, ve, self.bc_vel, self.corte)
        if self.rhie_chow:
            mx, me = pr.rhie_chow(met, mx, me, self.p, gx, gy, self.dt_rc, self.bc_p, self.corte)
        return dict(mx=mx, me=me, ue=ue, ve=ve, fijos=fijos, comprobar=comprobar,
                    reloj=reloj, info_m=info_m)

    def _corrector(self, est, phi, info):
        """Velocidad y presion con el `phi` de la proyeccion, y luego SA y transicion."""
        met, xp = self.met, self.xp
        ue, ve, fijos, comprobar, reloj, info_m = (est[k] for k in (
            "ue", "ve", "fijos", "comprobar", "reloj", "info_m"))
        if self.k_q is not None:
            self.q = self.q - self.k_q * phi       # la fuente que de verdad ha quedado

        self.u_ant, self.v_ant = self.u, self.v
        self.u, self.v = pr.corregir_velocidad(met, ue, ve, phi, self.dt,
                                               self.bc_p, self.corte)
        self.p = self.p + phi
        if reloj is not None:
            reloj = self._marca("presion", reloj)

        factores, om, info_tr = None, None, None
        if self.transicion == "gamma_retheta":
            self.gamma, self.rethetat, factores, info_tr = tr.avanzar(
                met, self.gamma, self.rethetat, self.u, self.v,
                self.m_xi, self.m_eta, self.d_pared, self.nu, self.nu_t,
                self.dt_m, self.bc_u, self.bc_v, self.bc_gamma, self.bc_ret,
                self.tu_inf, self.corte, fijos=fijos["transicion"],
                activo=self.corte_cpu, reuso=(self._reuso["gamma"], self._reuso["ret"]))
            om = info_tr["om"]
            self.gamma_eff = info_tr["gamma_eff"]
            if reloj is not None:
                reloj = self._marca("transicion", reloj)

        if self.turbulento:
            # Euler atras siempre: `nu_tilde` tiene que ser positiva y ningun
            # metodo multipaso de orden > 1 es incondicionalmente monotono.
            self.nu_tilde, self.nu_t, info_sa = tu.avanzar_sa(
                met, self.nu_tilde, self.u, self.v, self.m_xi, self.m_eta,
                self.d_pared, self.nu, self.dt_m, self.bc_u, self.bc_v,
                self.bc_sa, self.corte, fijos=fijos["sa"],
                activo=self.corte_cpu, factores=factores, om=om, reuso=self._reuso["sa"])
            if self.penal is not None:
                m = self.penal["k"] > 0
                self.nu_tilde = xp.where(m, self.penal["nut"], self.nu_tilde)
                self.nu_t = tu.viscosidad_turbulenta(self.nu_tilde, self.nu, xp)
            if reloj is not None:
                reloj = self._marca("turbulencia", reloj)

        if comprobar:
            # Manda lo medido **ahora**, no el maximo historico: el transitorio
            # de arranque gasta mas ciclos que el regimen asentado, y quedarse
            # con su conteo seria pagarlo los 8 000 pasos siguientes. Si el
            # regimen cambia y hace falta mas, el siguiente paso comprobado lo
            # sube; entre medias el sistema se queda con un residuo algo mas
            # alto, que es lo mismo que aflojar `tol` durante 50 pasos.
            self.fijos["momento"] = info_m["vciclos"]
            self.fijos["presion"] = info["vciclos"]
            if self.turbulento:
                self.fijos["sa"] = info_sa["vciclos"]
            if info_tr is not None:
                self.fijos["transicion"] = info_tr["vciclos"]

        self.paso_n += 1
        return info

    def reparto(self):
        """`tiempos` en porcentaje y en ms por paso. Vacio si no hay cronometro."""
        total = sum(self.tiempos.values())
        return {n: {"s": t, "%": 100.0 * t / total,
                    "ms_por_paso": 1e3 * t / max(self.paso_n, 1)}
                for n, t in sorted(self.tiempos.items(), key=lambda x: -x[1])}

    # ------------------------------------------------------------------
    def coeficientes(self):
        """`(Cl, Cd)` del perfil ahora mismo.

        Baja la pared a la CPU, asi que sincroniza la GPU: se llama cada N pasos,
        no cada paso.
        """
        f = fz.fuerzas(self.met, self.u, self.v, self.p, self.info, self.nu,
                       self.u_inf, self.alfa, bc=self.bc_u, bc_v=self.bc_v)
        if self.axisim:
            # fuerzas integra por radian sobre las dos mitades: F = pi * F_malla, y el Cd
            # va referido al area frontal pi R^2 -> Cd = Cd_malla * cuerda / R^2
            R = float(self.xp.abs(self.met.Y[0]).max())
            return f["Cl"] * f["cuerda"] / R ** 2, f["Cd"] * f["cuerda"] / R ** 2
        return f["Cl"], f["Cd"]

    def correr(self, pasos, parada=None, cada=25, traza=None,
               parada_fuerzas=None):
        """Avanza `pasos` pasos, con dos criterios de parada posibles.

        `parada` mira el campo: se para si `max|u^{n+1} - u^n| / (u_inf * dt)`
        baja de ahi, o sea la derivada temporal en unidades de la corriente
        libre, que no depende de `dt` ni de la escala de velocidad.

        `parada_fuerzas` es un `convergencia.ParadaFuerzas` y mira **el numero
        que se publica**: se para cuando Cl y Cd dejan de moverse en el tercer
        decimal. Es el que hay que usar para una polar o un caso suelto; el del
        campo se queda corto porque la estela lejana sigue moviendose mucho
        despues de que la fuerza se haya asentado, y largo porque un residuo
        pequeno no acota lo que a la fuerza le queda por recorrer.

        Los dos se muestrean cada `cada` pasos. Devuelve la historia
        `(paso, cambio)`; lo de las fuerzas se queda en el propio
        `parada_fuerzas` (`resumen()`).
        """
        xp = self.xp
        historia = []
        for k in range(pasos):
            muestra = (k + 1) % cada == 0 or k == pasos - 1
            if muestra:                         # copia: con grafo el paso escribe en los mismos arrays
                previo_u, previo_v = self.u.copy(), self.v.copy()
            self.paso()
            if muestra:
                cambio = float(xp.maximum(xp.abs(self.u - previo_u),
                                          xp.abs(self.v - previo_v)).max())
                cambio /= self.u_inf * self.dt
                historia.append((self.paso_n, cambio))
                if traza is not None:
                    traza(self, cambio)
                if parada is not None and cambio < parada:
                    break
                if parada_fuerzas is not None:
                    cl, cd = self.coeficientes()
                    if parada_fuerzas.anotar(self.paso_n * self.dt, cl, cd)["ok"]:
                        break
        return historia

    # ------------------------------------------------------------------
    def divergencia(self):
        """Maximo de |div(m)| relativo al flujo de cara. Debe quedarse en el ruido."""
        xp = self.xp
        d = op.divergencia(self.m_xi, self.m_eta)
        if self.q is not None:
            d = d - self.q
        esc = (xp.abs(self.m_xi[:, 1:]) + xp.abs(self.m_xi[:, :-1])
               + xp.abs(self.m_eta[1:]) + xp.abs(self.m_eta[:-1]))
        return float(xp.max(xp.abs(d) / xp.maximum(esc, 1e-30)))

    def continuidad(self):
        """Metricas de la app: `div_max` = `divergencia()` y `div_rms` = rms de (div m - q)/J, en U/c."""
        d = op.divergencia(self.m_xi, self.m_eta)
        if self.q is not None:
            d = d - self.q
        return {"div_max": self.divergencia(), "div_rms": float(self.xp.sqrt(self.xp.mean((d / self.met.J) ** 2)))}

    def campos(self):
        """Los campos en CPU y en float64, para dibujar o guardar.

        Lo que exista: `nu_t` solo con `turbulento`, y `gamma`/`rethetat` solo
        con el modelo de transicion de dos ecuaciones.
        """
        def baja(a):
            return np.asarray(a.get() if self.xp is not np else a, dtype=float)
        nombres = ("u", "v", "p", "nu_t", "gamma", "rethetat", "gamma_eff")
        return {n: baja(getattr(self, n)) for n in nombres
                if getattr(self, n, None) is not None}
