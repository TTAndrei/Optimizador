# Cosas a mejorar

Lista de lo aparcado para que no se pierda. Cada punto: qué pasa, qué se sabe, por dónde seguir.

## Aparcado: Re > 1e8 (2026-11-20)

Por ahora no se trabaja por encima de Re 1e8. Lo que se sabe (detalle en
`validacion/v10_mallas_ymas/README.md`):

- **Funciona**: con el arreglo de SA (c_b2 implícito + TVD apagado con CFL > 1) Re 1e9 y 1e10
  son estables en f64, dt 2.5e-3, y⁺ máx 0.65 / 0.55 a t*=15 (`pruebas_cal/`).
- **No es creíble todavía**: Re 1e9 y 1e10 dan el mismo Cl 0.981 y Cd 0.0114 a t*=15. En
  turbulento el Cd debería seguir bajando con Re. Sospechas, sin medir:
  1. resolución tangencial (256 puntos en superficie; ds 1e-3–1.3e-2 c) que no escala con Re;
  2. SA en celdas de 1e-8 c: el arreglo apaga la corrección de 2.º orden donde CFL > 1, así que
     ν̃ va a 1.er orden en la zona cercana a pared/estela — difusión numérica que puede fijar el Cd;
  3. transición γ-Reθ casi en el borde de ataque a ese Re.
- **y⁺ con dn ~ Re^-0.9 caía a la mitad por década** de 1e8 a 1e10 (también la mediana), cuando
  debería quedar casi constante. Mismo síntoma que el Cd plano: algo no escala con Re.
- **Coste**: 0.6–0.9 pasos/s por caso en f64 (malla 170–179×400); f32 imposible (NaN, precisión).
- Para retomar: comparar Cf(x) de Re 1e8/1e9/1e10 contra una correlación turbulenta de placa
  plana; estudio n_sup 256/384/512 a Re 1e9; medir cuánto de la malla cae en celdas con CFL > 1.

## Hecho: estudio de resolución en α=12°, Re 1e5 (2026-11-20)

`AnalisisGanador/resolucion/` (resumen.json, cl_t.png, campos.png). 8 mallas n_sup × crecimiento,
t*=40, media t* 20-40:

| malla | celdas | Cl | Cd | Cl pico a pico |
|---|---|---|---|---|
| 256 / 1.12 (actual) | 41k | 1.210 | 0.1558 | 0.40 |
| 512 / 1.08 | 110k | 1.203 | 0.1492 | 0.37 |
| 768 / 1.08 | 163k | 1.199 | 0.1475 | 0.36 |

- El pixelado era visual: la dinámica (oscilación lenta de periodo ~16 t*, mismo vórtice) es igual
  en las 8. Cl −0.9 %, Cd −5 % de la malla actual a la más fina; monótono, el Cd aún no convergido.
- Manda n_sup (tangencial); el crecimiento normal pesa menos (1.12→1.08: Cd −1.5 %).
- Uso: 256/1.12 vale para el GA y comparar; para cifras post-pérdida citables, 512/1.08.
- Ojo: el "Strouhal" de comparar.py sale en el bin más bajo (0.010): la ventana 20-40 abarca ~1.25
  periodos de la oscilación lenta; no hay desprendimiento periódico resuelto. La media depende de la
  ventana: para cifras absolutas, correr más (t*≥60) y promediar periodos enteros.
- Flujo pegado (α 4 y 8, convergidos, `casos_a04_a08/`):

  | malla | α4 Cl | α4 Cd | α8 Cl | α8 Cd |
  |---|---|---|---|---|
  | 256/1.12 | 1.0252 | 0.0196 | 1.2567 | 0.0471 |
  | 384/1.08 | 1.0168 | 0.0191 | 1.2497 | 0.0467 |
  | 512/1.08 | 1.0110 | 0.0190 | 1.2441 | 0.0466 |
  | 768/1.08 | 1.0066 | 0.0190 | 1.2386 | 0.0463 |

  512/1.08 a ≤0.6 % de la 768 en Cl y Cd. El Cl baja con razón ~0.75 por refinado: convergencia
  lenta, el valor extrapolado anda ~1 % por debajo de la 768. Cd convergido a <1 % desde 384.
- La polar de AnalisisGanador (dn 8e-5, y⁺ 1.2) da α4 Cl 1.0673; con y⁺<1 (dn 4.5e-5) sale 1.0252:
  −4 %. Otra razón para rehacer las polares con el protocolo.
- Pendiente: la banda de líneas apretadas sobre el TE (x≈1.05) del generador de la cola.

## Abiertos tras la re-validación (2026-11-26, `resultados/RESULTADOS.md`)

- **Cd a Re 6e6 con α > 0** (v25): +20 % frente a CFL3D-SA a α 10-15 (α 0: +0.5 %). Malla convergida al 1 %;
  el Cd sube al alejar el lejano (8 → 50 c). Mirar la parte de presión y la condición de lejano.
- **dt local** (v27): diverge con factor ≥ 4. Haría falta dt de proyección por celda.
- ~~Parada por NaN~~: hecho (2026-11-27), `ParadaFuerzas` para al primer Cl/Cd no finito (`divergida`).
- **y⁺ con el lejano**: a Re 6e6, con lejano 8 / 25 c el y⁺ máx sale 2.8 / 2.1 (con 50 c, 0.77).
  `malla_para_re` no lo garantiza para cualquier `distancia_lejos`.
- **NLR 7301**: Re usado sobre la cuerda del ala (2.51e6; el real son 2.36e6); Cd sin converger (−9 % entre niveles).

## Otros pendientes

- **Lanzador**: cola que mande cada caso a la GPU más libre (4 por GPU en f32, 6 en f64),
  no reparto alterno.
- **Resolución tangencial** a Re 1e5 y 1e6: n_sup 256/384/512.
- **Polares de AnalisisGanador**: rehacerlas con las reglas de malla/precisión/dt actuales.
- **Signo del Cm** (v6): revisar el convenio antes de citarlo.
- **dn a Re 1e5** sigue en el valor validado (4.5e-5, y⁺ 0.64): podría engrosarse a ~5.7e-5
  como las demás décadas, pero cambia la malla de los resultados validados del GA.

## El estacionario dependía del dt: corregido (2026-11-25, `validacion/v22_drs/`)

- Causa: el SA. La fuente logística integrada en dt (punto fijo con error O(dt)) y `cfl_limitada` en la
  corrección TVD de ν̃ (esquema espacial dependiente del dt). Arreglo en `curvo/turbulencia.py:avanzar_sa`:
  diagonal de Newton por puntos y sin límite de CFL. Ver `validacion/v22_drs/README.md` § dt.
- Ahora: principal solo ΔCl 0.01 % y ΔCd ≤ 0.5 % por mitad de dt; DRS cerrado 0.37 %.
- **Queda:**
  - ~~Rhie-Chow ∝ dt~~: hecho, `Solver(dt_rc=2.5e-3)` fijo; DRS cerrado 0.12 % Cl por mitad de dt (2026-11-26).
  - **Los resultados anteriores llevan el sesgo viejo** (Cl −5 %, Cd +20 % en el DRS cerrado; Cd −9 %
    por mitad de dt en el principal): campañas del GA, polares, v6, coches, quimera, estudio de malla
    del DRS (este ya rehecho). Rehechos el 2026-11-26: polares Re 1e5 (v6, < 0.5 %) y GA (v26, Spearman
    0.997, mismo ganador). Quedan coches y quimera. Repetido: estáticos del DRS y v1 (a Re 1e5 apenas cambia: 0.1 % Cl, 0.3 % Cd; el sesgo pesa a Re alto).
  - Sin límite de CFL no se ha re-probado Re > 1e8 (aparcado), que fue por lo que se añadió.
  - γ-Reθ tiene sumidero implícito tipo Patankar (punto fijo exacto) y no usa `cfl_limitada`; el SA del
    compresible va en el residuo del tiempo dual. Ninguno tiene el defecto, pero no se ha medido.

## DRS (2026-11-25, `validacion/v22_drs/`)

- **Picos de re-corte:** saltos de un paso en Cl y Cd (hasta 1.25 y 0.6) en cada re-corte durante las
  rampas. Candidatos: las celdas que pasan de agujero a activas, que se inicializan interpolando, y el
  salto del Poisson global con la LU nueva. Hoy se quitan con una mediana móvil.
- **Malla del cerrado** (SA corregido): Cl en banda de ~1 % entre niveles, pero sin orden asintótico (p 0.03); Cd 2.4 % entre 1.5 y 2.25. Sin GCI limpio.
- Sin validación experimental de dos elementos (NLR 7301, AGARD AR-303 A2).
- En el vídeo, puntos sueltos junto al flap (huérfanos o agujero) y una costura en el borde de la
  malla del flap.

## Cabeceo compresible (2026-11-25, `validacion/v23_cabeceo_compresible/`)

- Sin Cm experimental de CT5: las tablas de AGARD-R-702 no están accesibles (DTIC 403).
- Ondulación del Cm junto a los α extremos, sin estudiar.
- ~~URANS~~ hecho (2026-11-26): SA da Cl mín +0.8 % pero Cl máx −11 %; bucle simétrico frente al ensayo asimétrico.

## Suelo móvil, chimera (2026-11-22)

- **Alerón F1 sin efecto suelo** (`validacion/v17_chimera/f1_aleron/`, `docs/CHIMERA.md`): el valor absoluto
  cuadra (aislado −0.76, corregido por el morro ≈ −0.45, chimera −0.46), pero el Cl es plano con la altura
  (−0.44 a −0.49 entre h/c 0.1 y 0.5, sin orden). Sospecha: el fondo es grueso alrededor del alerón (celdas
  ~0.02 L, un 15 % de su cuerda) e incumple la regla 1 de montaje. Para separar causas:
  - (a) refinar el fondo delante del morro;
  - (b) el alerón solo en efecto suelo, sin coche.
  y⁺ del alerón sin medir en el barrido.
- **Fiat con ventilador + fuga** (`validacion/v12_suelo/fiat_vent_fuga/`): con ventilador el y⁺ máximo del
  cuerpo llega a 1.0-1.7 e incumple y⁺ < 1. Repetir con malla más fina antes de citar las cifras.
- **Ruedas F1 girando con chimera** (aplicación b del plan): sin empezar. Ruedas en O con
  `pared_activa.giro` y un hueco mínimo con el suelo, porque el contacto es singular.
- **Difusor θ15 con fuga**: oscila ±0.2 en Cl; para la tendencia hace falta una ventana más larga que t* = 10.
- **Tándem**: confirmar en las fuentes (Sharman 2005, Carmo & Meneghini 2006) las cifras de referencia, puestas de memoria.
- **Huérfanos de chimera**: hasta un 5 % de la franja usa el donante más cercano (orden 0). Medir cuántos
  hay en cada caso o sustituirlo por donantes de franja.

## Compresible (2026-11-22)

- **Cilindro M 3: estela no estacionaria**: el pseudo-tiempo da Cd 1.343 y el tiempo dual 1.324 (media de
  t* 30-40, ventana corta). Para cifras citables, tiempo dual con ventana larga.
- **M < 0.2 no soportado**: no hay precondicionado de bajo Mach (decisión: lo cubre el incompresible).
- **Residuo que cicla en el remanso** con el limitador recortado: las fuerzas se fijan pero el
  residuo L2 se queda en 1e-4-1e-5. La parada va por fuerzas.
- ~~URANS~~: SA en tiempo dual hecho (2026-11-26, test `test_sa_urans_con_dt_grande_da_el_estacionario`).
- **Signo del Cm en `curvo/fuerzas.py`** (incompresible): el docstring dice "positivo a encabritar"
  pero la fórmula da positivo a picar. El compresible usa el estándar. Sin tocar.
- Fuera de alcance: γ-Reθ compresible, corrección de vórtice en el lejano, adaptación de malla a
  choques, GA/GUI con Mach, gas real, pared isoterma.
- **Aceleración (v21, 2026-11-24)**:
  - Rombo en tiempo dual por punto (t = 20): M 0.62-0.85 oscila con histéresis (costuras hasta
    63 %), M 1.05-1.15 sin asentar (costuras 3.5-10 %), M 0.7975 diverge. Haría falta t ≥ 100 por
    punto o quedarse con el transitorio. 17 puntos supersónicos viejos (M 1.2-1.79) al tope sin media.
  - NACA M 1.105 (tramo viejo) al tope sin media.
  - Sin corrección de vórtice en el lejano (dominio 100c); transitorio solo Euler (SA dual
    pendiente); ley M(t) lineal. CUDA Graphs descartado con dato (CPU 1.6 ms frente a GPU
    12.6 ms por iteración a 320k: ya solapa).
- RAE 2822: solo el caso 6 (datos NPARC). Caso 9 (AR-138) sin datos descargados.
