# Axisimétrico (`Solver(..., axisim=True)`)

Cuerpos de revolución alrededor del eje x a α = 0: proyectiles, fuselajes, esferas. No hay swirl.

## Cómo

Volumen finito con pesos r sobre la malla **entera** (las dos mitades), con r = |y|:

- `Metrica(axisim=True)`: S de cada cara × r̄ (media de |y| en sus extremos, exacta si el segmento
  no cruza el eje) y J = ∫r dA (momento de primer orden del cuadrilátero, exacto). Se guarda el área
  plana en `J2`.
- Con eso la divergencia, la convección, la difusión, el Poisson (que `PoissonDirecto` saca por
  sondeo) y SA son los cilíndricos sin tocar nada. GCL: ∮ r n_x ds = 0 y ∮ r n_y ds = A (exactos).
- Lo que no es flujo:
  - `operadores.gradiente`: Green-Gauss con pesos r da ∂φ/∂r + φ/r, así que se resta φ·J2/J
    en la componente y. Ese único cambio arregla la corrección de presión, el `gx/gy` de Rhie-Chow
    y la vorticidad de SA, y hace que una p uniforme no empuje.
  - Aro viscoso de v, −ν_ef v/r²: implícito puntual tras el momento (cerca del eje ν dt/r² ≫ 1).
- Fuerzas: `fuerzas()` integra por radián sobre las dos mitades. `Solver.coeficientes` devuelve el Cd
  referido al área frontal π R², con R = max|y| de la pared.

**Malla:** la O de `generar_o` con el contorno **cerrado** que empieza en θ = 0 (`linspace(0, 2π,
n+1)`, sin quitar el último punto). Así las columnas de los dos remansos van por el eje y ninguna
celda lo cruza; si alguna lo hiciera, `Metrica` da error. Las caras sobre el eje tienen r = 0 y flujo
nulo, así que el eje no necesita condición propia.

**Presión:** `presion_directa=True`. Con el PCG va a 2 pps en una O de 75×129: las celdas junto al eje
tienen volumen ~r y el multigrid converge mal. Para que `PoissonDirecto` funcione en la O hubo que
arreglar el sondeo, que pisaba colores en la costura cuando nx no es múltiplo de 3.

## Verificación

| comprobación | resultado |
|---|---|
| corriente uniforme | div 1e-13 |
| Σ r n_y por celda = área plana | 2e-12 |
| p uniforme no empuja | gradiente 1e-10 |
| arranque potencial de la esfera, u en el ecuador (analítico 1.5 U) | 1.494 |

## Esfera laminar (`validacion/v16_axisim/esfera.py`)

Malla O n128, dn 5e-3, lejano a 30 D, dt 0.005. Referencias: Johnson & Patel (1999) y Clift, Grace &
Weber (1978).

| Re | Cd | referencia | separación | burbuja L/D |
|---|---|---|---|---|
| 20 | 2.719 | ≈ 2.7 | — | 0 |
| 50 | 1.578 | 1.57 | 136° | 0.40 |
| 100 | 1.092 (n128) · 1.088 (n256) | 1.087 | 125-126° (ref ≈ 127°) | 0.81-0.84 (ref 0.87) |
| 150 | 0.893 | ≈ 0.9 | 120° | 1.04 |

Cd dentro del ±1 % en las cuatro (t* = 40-60, estacionario a 4 cifras). La burbuja sale un 4-7 % corta
a Re 100; la malla fina la acorta, no la alarga, así que no es resolución de la estela.
`validacion/v16_axisim/re*_n*.log`.

## Fuera
- swirl (proyectil girando: u_θ y el término u_θ²/r);
- ángulo de ataque;
- fuentes de masa en axisimétrico (`Solver` lo rechaza).
