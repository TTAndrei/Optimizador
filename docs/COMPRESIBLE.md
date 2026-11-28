# Solver compresible (`curvo/compresible.py`)

Euler / Navier-Stokes laminar / RANS-SA con densidad variable, para transónico y supersónico.
Corre sobre las mismas mallas que el incompresible (C con corte, O periódica, rectángulos) y con la
misma `Metrica`. El incompresible (`curvo.Solver`) sigue siendo el de M < 0.2-0.3: aquí no hay
precondicionado de bajo Mach.

```python
from curvo import malla as M, compresible as C
X, Y, info = M.generar_c(px, py, distancia_lejos=100, **M.malla_para_re(re))
s = C.SolverCompresible(X, Y, info, mach=0.729, re=6.5e6, alfa=2.31, turbulento=True)
s.correr(30000, tol_cl=2e-4, tol_cd=1e-5)
cl, cd, cm = s.coeficientes(); w = s.pared()     # x, y, cp, cf, y_mas, T
```

`re=None` → Euler. `dt=...` → tiempo dual BDF2 (no estacionario, solo laminar/Euler).
`contorno=dict(sur=, norte=, oeste=, este=)` para rectángulos: `PARED, CORTE, LEJANO, PERIODICO,
SIMETRIA, EXTRAPOLA` (escalar o un código por cara).

## Esquema

- Adimensional ρ∞ = U∞ = c = 1: p∞ = 1/(γM²), μ∞ = 1/Re, T∞ = 1. Gas ideal γ 1.4, Pr 0.72,
  Pr_t 0.9, Sutherland (110.4 K / `t_inf`).
- Flujo no viscoso **AUSM⁺-up** (Liou 2006), MUSCL en el marco de la cara (ρ, u_n, u_t, p) con
  Van Albada recortado (EPS 1e-6): invariante a giro y reflexión de pared exacta. En pared y
  simetría solo el flujo de presión (el "pistón" de AUSM metía +13 % de Cd en el diamante).
- Viscoso: gradiente en cara con métrica completa, esfuerzos completos, calor con c_p.
  Pared adiabática no deslizante.
- Implícito **DPLR**: Euler atrás en pseudo-tiempo con dt local, CFL SER 2 → 200. Bloques 4×4
  por líneas η (las dos columnas del corte forman una línea de 2·ny), rojo-negro en ξ, 8 barridos
  (Jacobi diverge; con 3 la malla media del GCI cicla con el choque). Acoplamiento de las
  fantasmas en la diagonal (sin él se estanca en el borde de ataque). Radio espectral: máximo de
  las dos celdas, no la media (con la media el diamante M2 diverge).
- Limitador de actualización: cambio relativo de ρ y p ≤ 0.3, positividad por bisección.
- Arranque: con M > 1 y cuerpo (malla C/O) la velocidad inicial se frena junto a la pared,
  u = U∞ tanh(d/c). El impulsivo vacía la base de un romo (cilindro M 3: ρ → 1e-10 y diverge,
  también a CFL 1 y 1.er orden); desde la solución estacionaria el implícito aguanta.
- **SA-noft2** escalar desacoplado tras el paso del medio: upwind de 1.er orden con los flujos
  másicos del medio, difusión con c_b2 a la CFL3D, fuentes iguales a `turbulencia.terminos`,
  Thomas por líneas + rojo-negro (2 barridos). μ_t = ρν̃ f_v1 entra en esfuerzos y calor (Pr_t).
- Todo en GPU: 15 kernels fundidos (`cp.RawModule`). Precisión por la malla
  (`precision_de_malla`): f64 si la arista mínima < 2e-6, si no f32; la métrica en f64 solo si el
  redondeo de f32 de las coordenadas pesa frente a la arista mínima.
- Cm positivo a encabritar (convenio estándar).

## Validación (`validacion/v18_euler`, `v19_ns_laminar`, `v20_sa_compresible`)

| Caso | Medido | Referencia | Error |
|---|---|---|---|
| Rampa 15°, M 2.5 | p₂/p₁, β | choque oblicuo exacto | 0.02 %, 0.03 % |
| Diamante t/c 0.1, M 2, α 2° | Cl 0.08256, Cd 0.02654 | choque-expansión | +0.6 %, +1.5 % |
| NACA 0012 M 0.85 α 1° Euler | Cl 0.3586, Cd 0.0584 | Pulliam 0.358 / 0.058 | <1 % |
| NACA 0012 M 0.8 α 1.25° GCI 3 mallas | Cl 0.338-0.340, Cd 0.02192 | AR-211 | Cd convergido, Cl no monótono |
| Cilindro M 3, medio frontal | Pitot, despegue 0.700 R | Rayleigh, Billig 0.649 R | +0.36 %, +7.9 % |
| Cilindro M 3 completo (malla O) | Pitot, despegue 0.698 R; Cd 1.343 (pseudo-t) / 1.324 (dual, estela no estacionaria) | Rayleigh, Billig | −0.04 %, +7.7 % |
| Placa laminar M 2, Re 1e5 | Cf√Re_x 0.6378, T_w 1.6761 | Eckert 0.6301, T_r 1.6788 | +1.2 %, −0.16 % |
| NACA 0012 M 0.5 Re 5000 | Cd 0.0557, x_sep 0.806 | GAMM | — |
| Cilindro Re 100 M 0.2 (BDF2) | St 0.162, Cd 1.349, Cl' 0.324 | 0.164 / 1.34 / 0.33 | −1.2 %, +0.7 % |
| Placa SA, M 0.2 Re 5e6 (TMR) | Cf(0.97) 0.002728 | SA 0.00271 | +0.7 % |
| Placa SA M 2, Re 1e7 | Cf x 0.5-1.8 | van Driest II | −2.9 % medio |
| RAE 2822 caso 6 SA | Cl 0.721, Cd 0.0128, choque 0.53 c | exp. 0.743 / 0.0127 / 0.55 c | −3 %, +0.4 %, −0.02 c |

Puente con el incompresible (NACA 0012 Re 5000 α 2): ver `v19_ns_laminar/resultados.json`
(`puente`): el compresible extrapolado en M² a M → 0 desde M 0.3 y 0.2.

Coste: 3-6 ms/iteración con 42k-197k celdas; RAE 2822 (59k celdas, f64) 2800 iteraciones en 33 s.

## Reglas de uso

- M ≥ 0.2. A M 0.1 no converge (sin precondicionado): usar el incompresible.
- Euler con borde de salida afilado (`NACA_0012_sharp`): el romo da estela no estacionaria.
- Lejano a 100c en sustentación (sin corrección de vórtice; a 30c el Cl del RAE baja 1.1 %).
- y⁺ < 1 como en el incompresible: `malla_para_re(re)`.
- Estela de cilindros/romos: crecimiento radial 1.04 (con 1.12 St sale −6 %).

## Aceleración (`curvo/aceleracion.py`, `validacion/v21_aceleracion`)

- `referencia="a"`: ρ∞ = a∞ = 1, p∞ = 1/γ, |U∞| = M (por defecto `"u"`, |U∞| = 1, bit a bit
  igual que antes). Con viscosidad, μ∞ = M0/Re fijo: Re ∝ M, como a altitud constante.
- `fijar_corriente(M, alfa, dmdt)` cambia la corriente libre en caliente; con `dmdt` añade la
  fuerza ficticia ρ dU/dt (marco del cuerpo). La corriente uniforme acelerada es solución exacta.
- Tiempo dual: primer paso BDF1 (antes BDF2 con Qn1 = Qn, inconsistente; el cilindro M3 dual
  re-corrido da Cd 1.3241 frente a 1.3243). `tol_interna` opcional;
  el residuo interno se queda en ~1e-2 por el ciclo del limitador en el remanso, pero las
  fuerzas se fijan en 5-10 internas.
- Cuasi-estacionario por continuación (`escalar_velocidad`) y transitorio con M(t) lineal;
  fotogramas en float16 y vídeo offline (`scripts/acelerar.py`, `scripts/video_aceleracion.py`).
- Punto que agota iteraciones: guarda la media del último 25 % de la historia (`promediado`,
  `banda_cl`, `banda_cd`); el campo sigue siendo la instantánea. `--dual DT T` resuelve cada
  punto en tiempo dual hasta t = T y cuenta como convergido si la banda de Cl < 1e-3.
- El Cd transitorio a M bajo es masa añadida compresible (crece como 1/β³ + 3M²/β⁵ sobre la
  potencial; α = 0 da lo mismo).
- Resultados: `validacion/v21_aceleracion/README.md`.

## Cabeceo (`cabeceo=ley`, `validacion/v23_cabeceo_compresible`)

`SolverCompresible(..., dt=dt, cabeceo=ley, pivote=(x, y))` hace cabecear el perfil durante la
simulación, solo en tiempo dual. Las leyes `rampa` y `seno` son las de `curvo/cabeceo.py` (grados,
positivo = morro arriba). Se resuelve en **ejes del perfil que giran** (Ω_z = −α̇); la malla no se
mueve.

- En cada paso físico: `fijar_corriente(M, α(t))`, así que Cl y Cd van en ejes de viento. Las fuentes
  del sistema que gira son −ρ(2Ω×w + Ω×(Ω×r)) en el momento y ρ w·(−Ω×(Ω×r)) en la energía
  (Coriolis no trabaja).
- **El cambio de Ω no va como término de Euler (−Ω̇×r):** se re-expresan Q y Qⁿ en los ejes nuevos,
  w −= ΔΩ×r con ρ y p fijos (`_cambio_marco`). Con el término de Euler, el salto de Ω del arranque
  (la ley `seno` empieza con α̇ máximo) metía una vorticidad uniforme que Euler no disipa. En CT5 el
  Cl derivaba ciclo a ciclo (0.8 → 1.5) hasta divergir. Con el cambio de marco, el campo exacto en
  un dominio de 200c se mantiene a 1e-6 en el centro.
- Lejano por cara w∞ = U(α) − Ω×r_cara; las capas fantasma se corrigen con −Ω×(r_fantasma − r_cara).
- Fiable (CT5): malla `malla_para("..._sharp", 1)` (lejano 100c), T/1000 por ciclo, 10 internas,
  4 ciclos (el 4.º difiere del 3.º en Cl 1e-3). Nivel 0.67 cambia Cl < 0.4 % y cuesta la mitad.
- Vídeo: `scripts/video_cabeceo.py`. Resultados y coste en `validacion/v23_cabeceo_compresible/README.md`.

## Límites conocidos

Ver `docs/COSAS_A_MEJORAR.md` § Compresible.
