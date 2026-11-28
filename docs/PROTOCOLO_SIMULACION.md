# Protocolo de simulación (solver curvo)

Leer **antes de lanzar cualquier simulación** y siempre que haya dudas de parámetros.
Si algo de aquí cambia, se actualiza aquí en el mismo momento.

## 1. Reglas que no se negocian

1. **y⁺ < 1 en toda la pared, siempre.** Se cumple ajustando la malla al Reynolds
   (sección 3), no aceptando la malla por defecto. Tras cada corrida se mira el
   y⁺ máximo medido (`resultados.json` → `y_mas` / figura `pared_cp_ymas.png`).
   Si y⁺ máx ≥ 1, el caso **no vale**: se baja `dn_pared` y se repite.
2. **Doble GPU** para cualquier lote de 2 o más sims: 4 por GPU con MPS
   (`scripts/paralelo.sh` o cola como `AnalisisGanador/campana.py`).
3. **Parada por convergencia activa** (`tol_fuerzas=1e-3`) con tope `t_final`
   y **`min_t = 15`** (con el 5 por defecto, α=11 se dio por convergido en t*=5.7,
   en pleno transitorio).
4. Resultados fuera de `runs/` si son análisis (p. ej. `AnalisisGanador/`); nunca
   en el scratchpad (se borra a medianoche).
5. Los commits los hace el usuario.

## 2. Configuración estándar

| Parámetro | Valor | Dónde |
|---|---|---|
| Transición | Re_Gamma (γ-Reθ), Ncrit 9 → `tu_inf = tu_de_ncrit(9.0)` (0.0701 %) | `curvo.transicion` |
| Turbulencia | SA + γ-Reθ (`turbulento=True`) | `Solver` |
| Precisión | `precision_para_re(re)`: f32 hasta Re 1e6, f64 desde 1e7 | §3 |
| dt | `dt_para_re(re)`: 2.5e-3 en todo el rango. Estacionario independiente del dt desde 2026-11-25 (< 0.5 % por mitad de dt con quimera, 0.01 % en Cl sin ella, `validacion/v22_drs/README.md` § dt); resultados anteriores sesgados | §3 |
| Tope | t* = 40 | |
| Parada | `ParadaFuerzas(tol=1e-3, ventana=1, min_t=15, sostenido=3)` | `curvo/convergencia.py` |
| Malla | C monobloque, 256 puntos en superficie, 64 en estela, campo lejano 8c, salida x=18c, crecimiento 1.12, 15 capas de pared sin crecer | `curvo/malla.py` |
| Volcado campos | cada 80 pasos (vídeo offline, nunca `save_frame` del solver) | |
| Lanzar | desde la raíz con `PYTHONPATH=.` | |

Punto de entrada recomendado: `validacion/v6_transicion_naca0012/correr.py:main(carpeta, **cambios)`
(vuelca historia, campos, convergencia, malla). Ejemplo: `AnalisisGanador/caso.py`.
Los kwargs de malla van en `malla={...}` (se pasan a `generar_c`).

## 3. Malla, precisión y dt según el Reynolds (y⁺ < 1)

**Usar siempre** de `curvo.malla`: `malla_para_re(re)` (kwargs de `generar_c`; en v6
`malla=...`), `precision_para_re(re)` (en v6 `dtype=...`) y `dt_para_re(re)` (en v6 `dt=...`).
Estado detallado, mediciones y pendientes: `validacion/v10_mallas_ymas/README.md`.
Lo aparcado (p. ej. Re > 1e8): `docs/COSAS_A_MEJORAR.md`.

| Re | malla | dn_pared | dtype | dt | y⁺ máx (t*=15) |
|---|---|---|---|---|---|
| 1e3–1e4 | 99×394 | 8e-5 | f32 | 2.5e-3 | 0.02 / 0.16 (t*=8) ✓ |
| 1e5 | 104×400 | 4.5e-5 | f32 | 2.5e-3 | 0.64 (t*=8) ✓ |
| 1e6 | 119×400 | 8.6e-6 | f32 | 2.5e-3 | 0.82 ✓ |
| 1e7 | 135×400 | 1.39e-6 | f64 | 2.5e-3 | 0.72 ✓ |
| 1e8 | 155×400 | 1.54e-7 | f64 | 2.5e-3 | 0.76 ✓ |
| 1e9 | 170×400 | 2.66e-8 | f64 | 2.5e-3 | 0.65 ✓ — **aparcado**, ver COSAS_A_MEJORAR |
| 1e10 | 179×400 | 9.5e-9 | f64 | 2.5e-3 | 0.55 ✓ — **aparcado** |

- La geometría del solver va siempre en f64 (bajada luego al dtype).
- f32 da NaN desde Re 1e7 (dn < 2e-6) con cualquier dt: es precisión. f64 sí escala con
  procesos por GPU (medido Re 1e8, `v10_mallas_ymas/paralelo_f64.sh`): **6 por GPU** (12 = nº de
  núcleos). Total pasos/s 3070 Ti / 3060: N=1 2.6/2.2, N=4 6.8/4.9, N=6 8.3/5.5, N=8 8.8/5.9.
- **SA arreglado (2026-11-20)** para Re alto: el término c_b2|∇ν̃|² va como advección
  implícita y la corrección TVD de ν̃ se apaga en caras con CFL > 1 (`curvo/turbulencia.py`,
  `curvo/conveccion.py`). Antes ν̃ explotaba en las celdas de estela de 1e-8 c y el tope
  χ ≤ 5000 lo tapaba. Regresión Re 1e5: Cl +0.05 %, Cd −0.03 %.
- El solver aborta solo si diverge (`FloatingPointError` en v6 `correr.py`).
- Siempre: `M.jacobiano_de_esquina(X, Y).min() > 0` y mirar la figura de malla.

### Modo exactitud (cuando se pidan cifras citables)

`malla_precisa(re)` en vez de `malla_para_re(re)`: misma primera celda (y⁺ < 1) más 512 puntos
en superficie, 128 en estela y crecimiento 1.08 (~110k celdas a Re 1e5, ×2.7). Precisión y dt
iguales (`precision_para_re`, `dt_para_re`).

| | estándar (GA, comparar) | exactitud |
|---|---|---|
| malla | `malla_para_re(re)` (256 / 1.12) | `malla_precisa(re)` (512 / 1.08) |
| error frente a 768/1.08 (Re 1e5, α 4/8/12) | Cl 1.5–2 %, Cd 2–5 % | Cl y Cd ≤ 0.6 % |
| duración | tope t* 40 | estacionario: igual; oscilante: t* ≥ 60 y media sobre periodos enteros |
| coste por caso (8 en paralelo) | 1× | ~1.3–1.5× |

- El Cl aún baja ~1 % más al extrapolar: citar con esa banda.
- Medido solo a Re 1e5; a otros Re, comprobar con una terna corta (256/384/512) antes de citar.
- Estudio: `AnalisisGanador/resolucion/` (casos/, casos_a04_a08/).

## 4. Checklist antes de lanzar

- [ ] Perfil correcto (`.dat`, ruta relativa a `profiles/`) y α, Re.
- [ ] Malla = `malla_para_re(re)` (§3), o `malla_precisa(re)` si se piden cifras exactas.
- [ ] Malla válida: jacobiano de esquina > 0, figura revisada.
- [ ] dtype = `precision_para_re(re)`, dt = `dt_para_re(re)`.
- [ ] `tu_inf = tu_de_ncrit(9)`, `tol_fuerzas=1e-3`, `min_t=15`, `t_final=40`.
- [ ] Modelos locales liberados (`curl -s -X POST localhost:8080/api/models/unload`)
      y `cuda-mps.service` activo.
- [ ] Reparto en las 2 GPUs (`CUDA_DEVICE_ORDER=PCI_BUS_ID`, `OMP_NUM_THREADS=1`): 4 por GPU en f32, 6 en f64; cola a la GPU más libre, no reparto alterno.
- [ ] Vigilante si dura más de ~1 h; comprobar con `ps`/`nvidia-smi` que corre de verdad.
- [ ] Estimación de tiempo dada al usuario.

## 5. Checklist después

- [ ] y⁺ máx < 1 en todos los casos; si no, repetir con dn menor.
- [ ] El y⁺ depende también del lejano: a Re 6e6, `--lejos 50` da 0.77 y 8 c da 2.8 (v25). Medirlo siempre.
- [ ] Sin `dt_local` (diverge, v27). `dt_rc` queda fijo en 2.5e-3 por defecto.
- [ ] Resultados nuevos: README en `validacion/vNN_*/` y una fila en `resultados/RESULTADOS.md`.
- [ ] ¿Convergió? Si llegó al tope, reportar media + banda del último 25 %.
- [ ] Cm: el signo está en duda (v6); no citarlo sin revisar el convenio.
- [ ] Borrar `campos/` cuando ya estén los vídeos (ocupa ~100 MB/caso).

## 6. Compresible (`curvo/compresible.py`, M ≥ 0.2)

- M < 0.2: incompresible (`Solver`). M ≥ 0.3 o choques: `SolverCompresible`. Entre 0.2 y 0.3 vale
  cualquiera; casan al ~2 % extrapolando el compresible en M² (v19 `puente`).
- Malla: `malla_para_re(re)` igual (y⁺ < 1), `distancia_lejos=100` si hay sustentación.
- Euler: perfil con borde de salida afilado.
- Parámetros por defecto (cfl 200, 8 barridos, f32/f64 por la malla) son los validados; no tocar.
- Parada: `correr(iters, tol_cl, tol_cd)` por fuerzas; el residuo puede quedarse en 1e-5.
- Detalle y validación: `docs/COMPRESIBLE.md`.
