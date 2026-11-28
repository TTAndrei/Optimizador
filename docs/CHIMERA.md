# Multicuerpo por mallas solapadas (`curvo/chimera.py`)

Una malla de fondo (C, O o con suelo: la del cuerpo principal) y N componentes en malla O o C alrededor de
cuerpos secundarios (alerón, ruedas). Las mallas son fijas: sin cabeceo ni traslación. Una rueda que
gira es pared que gira (`pared_activa.giro`) en una malla quieta.

```python
fondo = Solver(X0, Y0, info0, nu=..., dt=dt, xp=cp, presion_directa=True)
comp = Solver(X1, Y1, info1, nu=..., dt=dt, xp=cp, presion_directa=True)
ch = Chimera([fondo, comp], frac_agujero=0.4)
for _ in range(n):
    ch.paso()
ch.desequilibrio()      # max |div| relativo en las celdas activas de cada malla
fondo.coeficientes(), comp.coeficientes()   # cada cuerpo en su malla, con su cuerda
```

## Cómo

- **Corte implícito por distancia a pared:** cada celda la resuelve la malla cuya pared está más cerca
  (`turbulencia.distancia_a_pared`; el suelo cuenta como pared del fondo), dentro del anillo del
  componente a `frac_agujero` (0.8) de su espesor. Las celdas del componente fuera del dominio del fondo
  (bajo el suelo, dentro del cuerpo principal o **de otro componente**) son agujero. Así un alerón cerca
  del suelo reparte solo el hueco: la capa límite del suelo queda en el fondo y la del alerón en el
  componente.
- **N a N:** los componentes también se tapan entre sí. Para cada celda de un componente se miran el
  fondo y los otros componentes cuyo anillo la contiene; la tapa (y le da la franja) la que tenga la pared
  más cerca (`dueno_c`). Lo mismo para cada cara del borde exterior (partes por donante). Sin solape
  entre componentes todo queda como antes, bit a bit (DRS, NLR y DRS móvil comprobados en CPU, 17
  re-cortes). Test: `test_componentes_que_se_solapan_entre_si`. Validación: `validacion/v28_30p30n/`.
- **Franja:** las celdas cubiertas a ≤ `capas` (2) de una activa, más las 2 últimas filas del componente
  (y en una C las 2 columnas de cada salida). El resto de cubiertas son **agujero** (u = 0, φ = 0).
  La franja recibe u, v, ν̃ y p de la otra malla con interpolación lineal baricéntrica
  (`scipy.spatial.Delaunay` sobre los centros de celda activos del donante, W dispersa por pareja).
  Los huérfanos fuera de la triangulación (≤ 5 %, en la raya entre mallas) toman el donante más
  cercano; más es error.
- **Momento:** penalización de Brinkman en franja y agujero por la diagonal implícita que ya usaba
  el Solver (`sumidero` + `fuente`, k = 1e6/dt). No se toca el multigrid de línea. El objetivo lleva
  un paso de retraso. SA: ν̃ se impone tras el paso.
- **Poisson global:** bloque diagonal con la A sondeada de cada `PoissonDirecto`. Las filas de franja
  pasan a p_f − Σ W p_donante = 0, con la deriva de p corregida en el lado derecho, y las de agujero
  a φ = 0. Una LU en float64.
- `Solver.paso` está partido en `_predictor()` → proyección → `_corrector()`; `paso()` de una malla
  sola da lo mismo bit a bit (test).
- **Borde exterior del componente** (norte; en una C también oeste/este): velocidad Dirichlet
  interpolada del fondo (o del componente con la pared más cerca que la contenga) y p Neumann. Su nivel de p lo fijan las filas de franja. Las caras de borde
  bajo el suelo dan a celdas agujero y toman el donante más cercano.
- **Masa:** en la franja no se impone la continuidad; solo se mide. En las activas, div ~1e-16.

**Reglas de montaje** (`Chimera` da error si no se cumplen):
1. **El fondo tiene que resolver el entorno del componente.** Celdas del fondo de tamaño parecido
   a las exteriores del componente; con O, limitar `dn_max`.
2. **El agujero tiene que ser grande.** Con el agujero = el cuerpo (fila ny/3, pegada a la pared por
   el agrupamiento), el fondo grueso resolvía la estela de B y se la devolvía por el borde: Cd de B
   +23 % (`v17_chimera/v1_agujero_pequeno/`). Con 0.4-0.8 del espesor, bien.
4. **Alerón como componente: malla C, no O.** La O de un perfil de borde de salida afilado sale con
   J < 0 en el TE. La C de `generar_c` sirve con el contorno antihorario (al invertir el perfil, dar
   la vuelta también al orden de los puntos) y `distancia_lejos` ≥ 1 c, `x_out` 1.5 c.
3. **Solape:** la franja del fondo tiene que caer dentro del anillo de centros de la última fila
   activa del componente.

## Verificación

**V1, dos cilindros lado a lado** (Re 40, `v1_lejano.py`): fondo O de A con `dn_max` 0.25, componente O
de B a dy = 10, `frac_agujero` 0.4.

| | Cd | aislado | Cl |
|---|---|---|---|
| A (fondo) | 1.5737 | 1.5205 | −0.036 |
| B (componente) | 1.5799 | 1.5266 | +0.031 |

Los dos suben lo mismo (+3.5 %) con Cl opuestos: es la interacción y el bloqueo del par, no el
acoplamiento. Siendo A y B tratados de forma distinta (fondo y componente), el resultado sale simétrico
al 0.4 %. div en las activas ~1e-16.

**V3, tándem a Re 100** (`v3_tandem.py`): fondo O de A (`dn_max` 0.1), componente O
de B a L aguas abajo, t = 200, medias y St en t > 100. El tándem simétrico no desprende solo (Cl = 0
exacto a t = 40, `v3_sin_empujon/`): A gira (ωR = 0.5) la primera unidad de tiempo.

| L/D | Cd A | Cd B | St | régimen |
|---|---|---|---|---|
| 2 | 1.148 | −0.081 | 0.12 (Cl rms de B 0.012) | B en la burbuja de A, sin calle propia |
| 5 | 1.259 | 0.727 | 0.15 (A y B) | los dos desprenden |

Cualitativamente es lo publicado (Sharman et al. 2005, Carmo & Meneghini 2006): Cd de B negativo por
debajo del espaciado crítico (~3.5-4 D), salto de Cd de B y de St por encima. Las cifras de referencia
son de memoria, sin confirmar con las fuentes.

**Aplicación: alerón delantero del F1 en efecto suelo** (`f1_aleron.py`, Re 2.3e7, SA, f64, t* = 10): 4412
invertido a 4°, cuerda 0.13 L, borde de ataque en x = −0.35 L (morro en 0). Coeficientes referidos a L.

| h/c | Cl coche | Cd coche | Cl alerón (su cuerda) | Cd alerón (su cuerda) | Cl total |
|---|---|---|---|---|---|
| sin alerón | +0.342 | 0.0275 | — | — | +0.342 |
| 0.1 | +0.315 | 0.0289 | −0.491 | 0.067 | +0.251 |
| 0.15 | +0.305 | 0.0294 | −0.477 | 0.049 | +0.243 |
| 0.2 | +0.307 | 0.0283 | −0.438 | 0.038 | +0.250 |
| 0.3 | +0.347 | 0.0264 | −0.493 | 0.032 | +0.283 |
| 0.5 | +0.343 | 0.0269 | −0.462 | 0.027 | +0.283 |

- El alerón aislado en corriente libre (C normal, Re 3e6) da Cl −0.76. Delante del morro ve u ≈ 0.89
  (q 0.80) y 2° de flujo ascendente (medido en la corrida sin alerón): (−0.76 + 0.1·2)·0.80 ≈ −0.45, lo
  que da la chimera a h/c 0.5. La pérdida es física: el coche detrás.
- El alerón baja la sustentación del coche hasta h/c 0.2 y el total un 17-29 %.
- **No sale la tendencia de efecto suelo** (máximo de carga a h/c 0.1-0.15): el Cl del alerón es plano
  (−0.44 a −0.49) y sin orden. El Cd sí crece al bajar. Hay separación en el extradós desde el 75 % de
  cuerda. Sospecha: el fondo es grueso alrededor del alerón (celdas ~0.02 L, 15 % de su cuerda) e
  incumple la regla 1; el corte cambia con h y mete ruido de ese orden. Pendiente: fondo refinado delante
  del morro, o el alerón aislado en efecto suelo para separar las dos cosas.

## Mallas que se mueven (DRS, `validacion/v22_drs`)

Un componente gira como sólido rígido alrededor de un pivote. Se usa el mismo mecanismo que el
cabeceo del incompresible (`curvo/cabeceo.py`): el `Solver` del componente resuelve en **sus
ejes, que giran**, con Coriolis, Euler y centrífuga como fuentes. La quimera solo cambia de marco
lo que intercambia.

```python
fondo = Solver(X0, Y0, i0, **kw)
flap = Solver(X1, Y1, i1, cabeceo=ley, pivote=(xp, yp), **kw)   # X1, Y1: posicion de referencia, ejes del fondo
ch = Chimera([fondo, flap], umbral=0.05)                         # umbral de re-corte en grados
for _ in range(n):
    ch.paso()
```

- `ley(t) -> (alfa, alfa_punto, alfa_2punto)` en grados (`rampa` y `seno` de `curvo/cabeceo.py`). El
  giro del componente es δ = alfa − alfa del fondo. **δ > 0 sube el borde de ataque** (giro horario).
  Con δ ≡ 0 es bit a bit la quimera fija (test).
- **Marcos:** x_f = P + R(−δ)(x_c − P); u_f = R(−δ) w + Ω×(x_f − P), con Ω_z = −δ̇. p y ν̃ no
  cambian (la centrífuga va como fuente). Funciones puras `girar`, `a_fondo`, `a_componente`.
- **Re-corte por ángulo:** si algún |δ − δ_corte| > `umbral` se rehacen tipos, franja, pesos W, borde
  y la LU global. Cada malla tiene su Delaunay por máscara de activas (cacheada) y solo se giran los
  puntos de consulta. Las celdas que pasan de agujero a activas se inicializan desde el donante,
  también u y v del paso anterior.
- El borde exterior del componente lo pone la quimera: `Solver.lejano_propio = False`.
- Cronómetro en `Chimera.tiempos` (`recorte`, `lu`, `objetivos`, `mallas`), con `n_cortes` y
  `sueltos_max` (huérfanos).
- Coste medido en el DRS (nivel 1, 46k + 37k celdas, f32): fija 95 ms/paso; móvil 235 ms/paso con
  ~12 re-cortes cada 100 pasos (0.5 s de corte + 0.6 s de LU cada uno).
- **SA en franja y agujero:** la forma advectiva de ν̃ resta la divergencia **real** de los flujos de
  cara, no la q nominal (`turbulencia.avanzar_sa`). En franja y agujero no se impone la continuidad
  (|div m| del orden del flujo). Con q, la matriz perdía la dominancia diagonal en 22 celdas del hueco
  entre elementos, el multigrid divergía y ν̃ era NaN en toda la malla. Rompía el DRS cerrado en t ≈ 2
  (nivel 1 con dt 2.5e-3, nivel 1.5 con cualquier dt).

## Fuera
- más de un nivel de anidamiento (componente dentro de componente);
- corrección conservativa en la franja.
