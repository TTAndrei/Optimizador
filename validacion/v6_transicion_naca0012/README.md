# Validación 6 — transición sobre NACA 0012, α = 5°, Re = 1e5

> **Estado: las cuatro corridas cerradas.** El protocolo, el mapeo Tu↔Ncrit y los
> criterios de aceptación se fijaron **antes** de mirar ningún número. El criterio
> 4 (`Cd_p` dentro del ±5 %) **no se cumple**, y el Cm además cambia de signo;
> queda dicho abajo, y no se ha tocado ninguna constante para taparlo.

## Qué se compara y por qué

El solver curvilíneo resuelve Spalart–Allmaras **totalmente turbulento desde el
borde de ataque**. A Re = 1e5 eso es física equivocada en buena parte del perfil,
y estaba medido en `validacion/v1_naca0012_re1e5_a5/resultados.json`:

| | curvo (SA) | XFOIL Ncrit=5 | XFOIL Ncrit=9 |
|---|---|---|---|
| Cl | 0.49840 | 0.6026 (−17.3 %) | 0.6141 (−18.8 %) |
| Cd | 0.019312 | 0.01680 (+15.0 %) | 0.01674 (+15.4 %) |
| **Cd presión** | 0.0075729 | 0.00766 (**−1.14 %**) | 0.00843 (−10.2 %) |
| Cd viscoso | 0.0117388 | 0.00914 (+28 %) | 0.00831 (+41 %) |
| x/c transición | — (turbulento en x=0) | 0.2678 | 0.3656 |

**El Cd de presión cuadra al 1.1 %**: el campo de presión y la discretización
están bien, y lo que falta es el estado de la capa límite. De ahí que lo que se
añade sea un modelo de transición y no un cambio de esquema.

## Las cuatro corridas

Mismo caso y **misma malla** que v3/v4/v5 — NACA_0012_sharp, α = 5°, Re = 1e5,
`dn_pared` 8e-5, 37 534 celdas, `dt` 2.5e-3, float32, `t* = 20` fijo — para que la
única variable sea el modelo.

| carpeta | modelo | Tu | equivale a |
|---|---|---|---|
| `sa/` | ninguno (SA puro) | — | la línea base, repetida en esta sesión |
| `sabc/` | SA-BC algebraico | 0.371 % | Ncrit 5 |
| `gr_n5/` | γ-Reθ (Langtry–Menter) | 0.371 % | Ncrit 5 |
| `gr_n9/` | γ-Reθ (Langtry–Menter) | 0.070 % | Ncrit 9 |

```bash
PYTHONPATH=. .venv/bin/python validacion/v6_transicion_naca0012/correr.py \
    validacion/v6_transicion_naca0012/gr_n5 transicion=gamma_retheta tu_inf=0.371
PYTHONPATH=. .venv/bin/python validacion/v6_transicion_naca0012/analizar.py \
    validacion/v6_transicion_naca0012/gr_n5
PYTHONPATH=. .venv/bin/python validacion/v6_transicion_naca0012/comparar.py
```

**`t_final = 20` fijo y `tol_fuerzas = 0`**: aquí se publica el tercer decimal y
la parada por fuerzas avisa ella misma de no usarse cuando se comparan corridas
entre sí (`curvo/convergencia.py:58-60`). En la polar (`scripts/polar_curvo.py`)
sí se usa, porque ahí lo que se compara es la forma de la curva.

### Tu ↔ Ncrit

XFOIL no tiene `Tu`: tiene `Ncrit`. La relación de Mack
`Ncrit = −8.43 − 2.4 ln(Tu)` (con `Tu` en fracción) da

| Ncrit | Tu |
|---|---|
| 5 | 0.371 % |
| 9 | 0.070 % |

Es el único modo de que la comparación con XFOIL sea honesta, y por eso va escrito
aquí y no en un comentario.

## Lo que hay que saber antes de leer los números

**A Re = 1e5 la transición natural del modelo no puede disparar, y eso no es un
fallo de la implementación.** La correlación de Langtry–Menter da
`Re_θt ≈ 1177` con Tu = 0.070 % y `≈ 956` con Tu = 0.371 %; una capa laminar sobre
una cuerda 1 a Re = 1e5 no pasa de `Re_θ ≈ 120`. El criterio de arranque pide
`Re_v > 2.193 Re_θc`, o sea `Re_θ > Re_θc`, y ahí no se llega. Lo que transiciona
a este Reynolds es la **burbuja de separación laminar**, es decir la rama
`γ_sep` del modelo, y que acierte depende de que el solver resuelva la burbuja.

XFOIL sí transiciona porque su método e^N integra la amplificación de ondas de
Tollmien–Schlichting, que crece mucho antes en gradiente adverso; no es el mismo
criterio y la comparación de `x_tr` es de posición, no de definición.

La puerta 1 de abajo separa las dos cosas: si con `Tu` alto el modelo reproduce
SA, la implementación está bien y lo que manda es el punto de trabajo.

## Criterios de aceptación (declarados antes de correr)

1. **Límite totalmente turbulento**: con Tu alto, γ → 1 y las fuerzas de γ-Reθ
   tienen que coincidir con SA dentro del 0.5 %. Si esto falla, el acoplo está
   roto y no hay nada más que leer.
2. **Orden correcto de la transición**: `x_tr(Tu = 0.070) > x_tr(Tu = 0.371)`.
3. **`Cd_v` baja del +28 %** actual. Es el error que el modelo ataca directamente.
4. **`Cd_p` no se estropea**: sigue dentro del ±5 % contra XFOIL N5. Hoy está en
   −1.1 % y es la prueba de que el campo de presión está bien.
5. **Cl se acerca a XFOIL.** Se cita lo que salga, sin prometer umbral: parte del
   −17 % es la burbuja, que 2D URANS no captura necesariamente bien.

## Resultados

NACA 0012, alfa = 5, Re = 1e5, t\* = 20, 37 534 celdas, float32. La corrida `sa/`
reproduce v3/v5 a cinco decimales (Cl 0.49843 frente a 0.498446, Cd 0.019313
frente a 0.0193119), asi que la linea base es la de siempre y lo que cambia es el
modelo.

| | SA | SA-BC 0.371 | γ-Reθ 0.371 | γ-Reθ 0.070 | XFOIL N5 | XFOIL N9 |
|---|---|---|---|---|---|---|
| Cl | 0.49843 | 0.56569 | 0.57977 | 0.57769 | 0.60260 | 0.61410 |
| Cd | 0.019313 | 0.017366 | 0.017688 | 0.018381 | 0.016800 | 0.016740 |
| Cd presión | 0.007567 | 0.011876 | 0.011604 | 0.012716 | 0.007660 | 0.008430 |
| Cd viscoso | 0.011745 | 0.005490 | 0.006084 | 0.005665 | 0.009140 | 0.008310 |
| **Cm** | −0.007918 | **+0.004444** | **+0.006939** | **+0.007488** | −0.006400 | −0.007700 |
| x_tr por max(ν_t/ν)=1 | 0.0782 | 0.4319 | 0.3648 | 0.4319 | 0.2678 | 0.3656 |
| x_tr por mínimo de Cf | 0.9411 | 0.3246 | 0.2977 | 0.2977 | 0.2678 | 0.3656 |
| ms/paso (con volcado) | 51.1 | 58.1 | 86.9 | 81.8 | — | — |

Error frente al XFOIL del `Ncrit` equivalente (N5 para las tres primeras, N9 para
`gr_n9`):

| error [%] | SA | SA-BC 0.371 | γ-Reθ 0.371 | γ-Reθ 0.070 |
|---|---|---|---|---|
| Cl | −17.3 | −6.1 | **−3.8** | −5.9 |
| Cd | +15.0 | +3.4 | +5.3 | +9.8 |
| Cd presión | **−1.2** | +55.0 | +51.5 | +50.8 |
| Cd viscoso | +28.5 | −39.9 | −33.4 | −31.8 |
| Cm | +23.7 | −169.4 | **−208.4** | −197.3 |

### Lo que si

**El hueco de Cl se cierra casi entero: -17.3 % -> -3.8 %.** Ese es el resultado.
El Cd total pasa de +15.0 % a +5.3 % y el `Cd_v` deja de estar un 28 % alto.

Las cuatro series estan asentadas: los cinco ultimos instantes de `Cl` se mueven
en la quinta cifra (`gr_n5`: 0.57987 / 0.57981 / 0.58008 / 0.58012 / 0.57977).

### El punto de transición, medido

| criterio | γ-Reθ Tu 0.371 | γ-Reθ Tu 0.070 | XFOIL equivalente |
|---|---|---|---|
| máx(ν_t/ν)=1 | 0.3648 | 0.4319 | 0.2678 / 0.3656 |
| mínimo de Cf | 0.2977 | 0.2977 | 0.2678 / 0.3656 |

**Criterio 2 cumplido**: `x_tr(Tu=0.070) = 0.432 > x_tr(Tu=0.371) = 0.365` por
`ν_t`. Los dos caen en la ventana [0.20, 0.45] pedida. Como referencia de que la
medida discrimina, SA puro enciende `ν_t` en **x/c = 0.078** —el borde de ataque,
que es justo lo que hace mal— y su mínimo de Cf se va al 0.94, o sea al
desprendimiento del borde de salida, porque no tiene burbuja.

**γ de pared no sirve para medir esto y la fila se ha quitado**: γ vale 1 en la
corriente libre por condición de contorno, y cerca del morro la capa es más fina
que cualquier banda fija, así que el máximo en la normal coge flujo no viscoso.
En la pared γ se queda en su suelo `1/c_e2 = 0.02` (media 0.037) **incluso con la
capa completamente turbulenta** — comprobado con Tu = 10 % y 30 %. Es el valle de
pared conocido del modelo: la γ de Langtry–Menter es intermitencia *efectiva*, no
física.

### Lo que no, y va antes que el titular

**1. El +5.3 % de Cd es cancelación de dos errores de signo contrario, no
acierto.** `Cd_p` se va a **+51 %** (era −1.2 %) y `Cd_v` cae a **−33 %** (era
+28 %). El criterio 4 —que `Cd_p` no se estropeara— **falla con holgura**.

**2. El Cm cambia de signo.** −0.00792 (SA, correcto en signo) → **+0.00694**
(γ-Reθ), contra −0.0064 de XFOIL N5. El momento es la medida más sensible a
*dónde* está la carga, y decir que cambia de signo es decir que **la distribución
de presión está peor que antes**, aunque su integral (el Cl) esté mejor. Los tres
modelos de transición lo hacen, SA-BC incluido, así que no es del acoplo de
γ-Reθ: es que la burbuja de separación laminar sale demasiado larga y adelanta la
carga.

**Conclusión honesta: la mejora de Cl (−17.3 % → −3.8 %) es real pero no se puede
citar sola.** Lo que el modelo arregla es el estado de la capa límite —`Cd_v` deja
de estar un 28 % alto y la transición cae donde XFOIL la pone, en x/c ≈ 0.30—, y
lo que rompe es la resistencia de presión y el momento. A Re = 1e5 este caso vive
o muere por la burbuja, y una malla y⁺<1 en 2D URANS no la cierra bien.

**SA-BC hace casi lo mismo por 0.9 ms/paso** (Cl −6.1 %, Cd +3.4 %, Cm también
con el signo cambiado) frente a los +36 ms de γ-Reθ. Para este caso concreto no
compra nada. Lo que compra γ-Reθ es que la respuesta no salga de una correlación
ajustada a perfiles, y que exista rama de separación y de bypass.

## La polar — α ∈ {0, 2, 4, 6, 8, 10}, contra XFOIL Ncrit 9

`scripts/polar_curvo.py`, dos barridos (SA puro y γ-Reθ a Tu = 0.070 %, el
equivalente de Ncrit 9) con la misma malla y los mismos ángulos de
`validacion_xfoil.json`. Aquí **sí** con `ParadaFuerzas(tol=5e-4)` y `t* = 20` de
tope, porque lo que se compara es la forma de la curva, no el tercer decimal de un
punto.

| α | Cl SA | Cl γ-Reθ | Cl XFOIL | Cd SA | Cd γ-Reθ | Cd XFOIL | L/D SA | L/D γ-Reθ | L/D XFOIL |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.0000 | 0.0000 | 0.0000 | 0.01659 | 0.01620 | 0.01693 | — | — | — |
| 2 | 0.2014 | **0.3730** | 0.3737 | 0.01702 | 0.01515 | 0.01444 | 11.8 | 24.6 | 25.9 |
| 4 | 0.4010 | 0.5093 | 0.5365 | 0.01830 | 0.01645 | 0.01520 | 21.9 | **31.0** | **35.3** |
| 6 | 0.5937 | 0.6322 | 0.6862 | 0.02062 | 0.02058 | 0.01958 | 28.8 | 30.7 | 35.0 |
| 8 | 0.7747 | 0.7557 | 0.8471 | 0.02431 | 0.02826 | 0.02869 | **31.9** | 26.7 | 29.5 |
| 10 | 0.9343 | 0.8146 | 0.9661 | 0.03020 | 0.04540 | 0.04582 | 30.9 | 17.9 | 21.1 |

| error [%] | Cl SA | Cl γ-Reθ | Cd SA | Cd γ-Reθ | conv. SA | conv. γ-Reθ |
|---|---|---|---|---|---|---|
| α=2 | −46.1 | **−0.2** | +17.8 | +4.9 | sí | sí |
| α=4 | −25.3 | −5.1 | +20.4 | +8.2 | NO | sí |
| α=6 | −13.5 | −7.9 | +5.3 | +5.1 | NO | NO |
| α=8 | −8.5 | −10.8 | −15.3 | −1.5 | NO | sí |
| α=10 | −3.3 | −15.7 | −34.1 | **−0.9** | sí | NO |

### El resultado que importa para un optimizador

**SA pone el máximo de L/D en α = 8. XFOIL y γ-Reθ lo ponen en α = 4.** Este repo
es un optimizador de perfiles: con SA puro el algoritmo genético estaba
optimizando en el ángulo equivocado, y eso no se ve mirando un solo punto de la
polar. γ-Reθ recupera el ángulo correcto, con el L/D máximo a 31.0 frente a los
35.3 de XFOIL (−12 %) y los 31.9 de SA **en otro ángulo**.

A α = 2 el Cl de γ-Reθ cuadra al **0.2 %** con XFOIL (0.3730 frente a 0.3737),
frente al −46.1 % de SA. Ese es el régimen en que la burbuja manda, y es donde el
modelo hace lo que promete.

### Y lo que se rompe al subir el ángulo

El signo del error de Cl **se invierte a partir de α ≈ 8**: SA pasa a acertar más
(−3.3 % a α=10 frente a −15.7 % de γ-Reθ) porque una capa turbulenta desde el
morro aguanta el gradiente adverso que la laminar no aguanta. Pero eso es acertar
el Cl por el motivo equivocado: en ese mismo punto **el Cd de SA está un 34 % bajo
y el de γ-Reθ a −0.9 %**. SA no ve la pérdida.

### La pendiente no se puede citar

`dCl/dα` por mínimos cuadrados en α ≤ 5: SA 0.10025, γ-Reθ 0.12733, XFOIL 0.11107,
2π teórico 0.10966. **El ajuste de γ-Reθ no significa nada**: su curva no es
lineal ahí — sube 0.1865/° de α=0 a 2 y se aplana después —, así que la recta mide
el codo y no una pendiente. La de SA sí es lineal y sale un 9.7 % baja.

### Convergencia, declarada

`ParadaFuerzas(tol=5e-4)` **no llega en 5 de los 12 puntos** y agotan el tope de
`t* = 20` (SA en α=4, 6, 8; γ-Reθ en α=6 y 10). El `convergida: false` está en su
fila de `polares/*/polar.json` y se cita así: no es que la corrida sea mala, es
que con ángulo y burbuja la cola de Cl tarda más de 20 tiempos convectivos. Los
valores de esos cinco puntos llevan esa incertidumbre encima.

`x_tr` **no quedó registrado en esta polar**: el script lo medía con γ en la fila
`j=0`, que no vale (γ = 1 en la corriente libre, y con y⁺<1 la primera celda no
dice nada). Ya está corregido a `max(ν_t/ν)` en la normal, pero rehacerlo cuesta
otra hora de GPU y no cambia ninguna fuerza.

## Re-hecha con el SA corregido (2026-11-26)

`polares/none_sa_nuevo/` y `polares/gamma_retheta_sa_nuevo/`: misma malla y ángulos, t* hasta 60,
parada por fuerzas. **Convergen los 12 puntos** (antes 5 no), y⁺ ≤ 0.6. Las de arriba son del SA viejo
(estacionario dependiente del dt) y se archivan.

| α | Cl SA viejo → nuevo | Cd SA viejo → nuevo | Cl γ-Reθ viejo → nuevo | Cd γ-Reθ viejo → nuevo |
|---|---|---|---|---|
| 0 | 0.0000 → 0.0000 | 0.01659 → 0.01654 | 0.0000 → 0.0001 | 0.01620 → 0.01621 |
| 2 | 0.2014 → 0.2014 | 0.01702 → 0.01697 | 0.3730 → 0.3733 | 0.01515 → 0.01517 |
| 4 | 0.4010 → 0.4012 | 0.01830 → 0.01824 | 0.5093 → 0.5096 | 0.01645 → 0.01645 |
| 6 | 0.5937 → 0.5945 | 0.02062 → 0.02052 | 0.6322 → 0.6260 | 0.02058 → 0.02022 |
| 8 | 0.7747 → 0.7757 | 0.02431 → 0.02418 | 0.7557 → 0.7551 | 0.02826 → 0.02824 |
| 10 | 0.9343 → 0.9354 | 0.03020 → 0.03007 | 0.8146 → 0.8092 | 0.04540 → 0.04725 |

- A Re 1e5 el sesgo del dt era pequeño (< 0.5 % salvo γ-Reθ en α 6-10, donde el viejo no convergía).
  Las conclusiones frente a XFOIL de arriba se mantienen: γ-Reθ en α 4 da Cl −5 %, Cd +8 %, L/D 31.0
  frente a 35.3.
- Pendiente dCl/dα (α ≤ 6): SA 0.100, γ-Reθ 0.127, XFOIL 0.111 /grado. Figura: `polares/polar.png`.

## Confirmación a t\* = 40 — el fallo no es transitorio, y la solución es inestacionaria

Dos corridas más, `sa_t40/` y `gr_n5_t40/`, para descartar que el +51 % de `Cd_p`
y el cambio de signo del `Cm` fueran transitorio: la burbuja es lo lento del caso
y merecía comprobarse antes de publicar un fallo.

Media y oscilación sobre la ventana `t* = 30…40` (201 muestras):

| | Cl | Cd | Cd presión | Cd viscoso | Cm |
|---|---|---|---|---|---|
| **SA**, media | +0.498897 | 0.019277 | 0.007534 | 0.011743 | −0.007925 |
| SA, ptp/media | 0.008 % | 0.017 % | 0.041 % | 0.002 % | 0.027 % |
| **γ-Reθ**, media | +0.576949 | 0.017699 | 0.011640 | 0.006060 | **+0.006586** |
| γ-Reθ, ptp/media | 0.094 % | 0.302 % | 0.476 % | 0.110 % | **4.162 %** |

**1. No es transitorio.** De t\*=20 a t\*=40 el `Cd_p` de γ-Reθ se mueve un
+0.31 % (0.011604 → 0.011640) y el `Cm` un −5.1 %, sin acercarse a los valores de
XFOIL: `Cd_p` sigue en **+52 %** y el `Cm` sigue **positivo**. La línea base
tampoco se mueve (SA: Cl +0.09 %, `Cd_p` −0.45 %), o sea que a t\*=20 ya estaba
donde iba a estar. **Los criterios 3, 4 y el `Cm` quedan como están.**

**2. Lo que sí es nuevo: γ-Reθ vuelve el caso inestacionario.** SA está muerto
—oscilación de pico a pico ≤ 0.04 % en todo—, y γ-Reθ respira: 0.09 % en Cl,
0.48 % en `Cd_p` y **4.2 % en `Cm`**. Es la burbuja de separación laminar
soltando, que es lo que físicamente hace a este Reynolds, y SA no puede
reproducirlo porque no tiene burbuja.

Consecuencia práctica: **con transición, el número que se publica es una media de
ventana, no un valor instantáneo**. `ParadaFuerzas` lo aguanta —da `ok` en las dos
con banda 9.2e-7 (SA) y 1.0e-4 (γ-Reθ), las dos por debajo de la tolerancia de
5e-4— precisamente porque usa medias de bloque y no `σ/√N`. El `Cm` de γ-Reθ, con
su 4.2 % de oscilación, **no está determinado al tercer decimal** y no se debe
citar como si lo estuviera.

Errores finales sobre las medias de `t* = 30…40`, contra XFOIL Ncrit 5:

| | Cl | Cd | Cd presión | Cd viscoso | Cm |
|---|---|---|---|---|---|
| SA | −17.2 % | +14.7 % | **−1.7 %** | +28.5 % | +23.8 % |
| γ-Reθ Tu 0.371 | **−4.3 %** | +5.4 % | **+52.0 %** | −33.7 % | **−202.9 %** |

## Coste

| | ms/paso | ×SA |
|---|---|---|
| SA (A/B limpio, 800 pasos) | 61.3 | 1.00 |
| γ-Reθ (A/B limpio, 800 pasos) | ver puerta 1 | — |
| SA (corrida larga, con volcado de campos) | 56.5 | 1.00 |
| γ-Reθ (corrida larga, con volcado) | 84.9–94.2 | 1.50–1.67 |

**Los `ms/paso` de la tabla de resultados llevan dentro el volcado de 201 marcos**
y no son comparables con los 51.4 de la fase 3, que se midieron sin cronómetro ni
volcado. Para comparar coste, el par A/B medido seguido es el único válido: el
mismo código ha dado entre 107.7 y 116.5 ms/paso entre sesiones distintas.

Dos resoluciones de multigrid más por paso y **ninguna línea de CUDA nueva**: las
dos ecuaciones usan `conveccion.avanzar` con `fuente=` y `sumidero=`, que ya
existía y no usaba nadie. No se funden como `u`/`v` porque las difusividades son
`(ν+ν_t)` y `2(ν+ν_t)`: matrices distintas, y los kernels gemelos ganan
precisamente porque el hilo lee los coeficientes una sola vez.

## Ficheros

```
correr.py     una corrida; la carpeta y el modelo van por linea de ordenes
analizar.py   figuras + resultados.json de UNA corrida (copia de la de v1)
comparar.py   la tabla de las cuatro + Cf y gamma superpuestos
<caso>/       campos/, figuras/, historia.npz, caso.json, resultados.json
polares/      lo que deja scripts/polar_curvo.py
```
