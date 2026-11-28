# Solver 3D por piezas (`curvo3d/`)

URANS incompresible en 3D sobre **quimera de bloques estructurados**: cada pieza (ala, cola,
fuselaje) lleva su malla pegada al cuerpo con y⁺ < 1 y se solapa con un fondo cartesiano.
Semimodelo con plano de simetría z = 0. Mismo esquema numérico que el 2D (`curvo/`), y en un
bloque extruido periódico da el mismo resultado que el 2D hasta el cuarto decimal (v30).

Estado a 2026-11-28 (tarde): funcional para esfera, ala sola, ala volante y dron (fuselaje + ala +
cola en V + hélice como disco actuador). SA, con Re_Gamma 3D opcional. Cajas de refino anidadas. Una
o dos GPUs por caso. En la app: estudio `incompresible3d` con visor 3D (pyvista).

## Uso

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. \
  python -m curvo3d.correr <ala_sola|ala_volante|dron|config.json> <carpeta> --t 12 --min-t 8 [--alfa 5 --re 1e6 --dt 5e-3]
```

Salida en `<carpeta>`:

- `historia.json`: CL, CD y CY por muestra, con CL/CD/CDp/CDv por bloque;
- `resultados.json`: media de la ventana de `ParadaFuerzas`, y⁺ por pared, celdas, s/paso, carga Cl(z);
- `campos/*.vts`: un fichero por bloque para ParaView (p, u, v, w, |ω|, ν_t/ν y `tipo`, que vale
  0 activa, 1 franja, 2 agujero; filtrar tipo = 0);
- `cortes.png`.

Si el y⁺ máximo sale ≥ 1 se imprime un AVISO, y el caso no vale (protocolo).

Opciones: `--refino 0|1|2` (cajas automáticas), `--transicion gamma_retheta --ncrit 9`,
`--gpus auto|0,1`. Plantillas: `esfera`, `ala_sola`, `ala_volante`, `dron`.

Vistas sin pantalla (PNG en `<carpeta>/vistas/`):

```bash
python -m curvo3d.vista <carpeta> [--vistas solido,malla,corte_z,corte_x,iso,corrientes] [--x 1.5,3]
```

Config JSON (ver `aeronave.py`):

```json
{"re": 1e6, "alfa": 5, "dt": 5e-3, "turbulento": true,
 "piezas": [{"tipo": "ala", "semienvergadura": 3, "estrechamiento": 0.6, "flecha": 10,
             "diedro": 3, "torsion": -2, "origen": [0, 0, 0], "perfil": "profiles/X"},
            {"tipo": "fuselaje", "largo": 3.6, "diametro": 0.42, "origen": [-1, 0, 0]},
            {"tipo": "disco", "centro": [2.75, 0, 0], "eje": [1, 0, 0], "radio": 0.25, "empuje": 0.04}],
 "fondo": {"h": 0.06, "margen": 0.45, "razon": 1.25}}
```

- Unidades: la cuerda de referencia es 1 y U∞ = 1, así que ν = 1/re.
- `"refinos": [{"caja": [x0, x1, y0, y1, z0, z1], "h": h}]` o `"refino": n`: cajas cartesianas
  anidadas en el fondo. Entre bloques sin pared cubre y dona el de celda más fina.
- `"transicion": "gamma_retheta"`, `"ncrit": 9`, `"gpus": "auto" | [0, 1]`.
- Cola en V: un `ala` cuyo nombre empiece por `cola` y con diedro; no entra en `s_ref`.
- `empuje` es el de la hélice entera, adimensionalizado con ρU²c².

## Módulos

| fichero | qué |
|---|---|
| `metrica3d.py` | Áreas de cara S = ½ (d₁ × d₂) por diagonales, con la GCL exacta (1e-13 en mallas retorcidas y de revolución). Volumen por el teorema de la divergencia. Coeficientes de Jasak `a = \|S\|²/(S·d)` y `kv`. |
| `operadores3d.py` | Valores y diferencias en caras, divergencia y gradiente Green-Gauss, con fronteras por cara (Dirichlet, Neumann o periódica) y el corte de estela en j0. |
| `multigrid3d.py` | `Sistema3D` de 7 puntos. Suavizador: planos rojo-negro con el 2D en lote (líneas η y ξ) y líneas k (Thomas, un hilo por columna). Engrosado: aglomeración en plano, más parejas en k si `razon_k` > 0.5. `fijar` pone filas Dirichlet de quimera sin romper la simetría. |
| `conveccion3d.py` | Upwind más difusión ortogonal implícitos (M-matriz). Van Leer y término no ortogonal diferidos. |
| `proyeccion3d.py` | Flujos de cara, Rhie-Chow con `dt_rc` fijo y proyección por PCG. |
| `bloque.py` | El paso por bloque (predictor, proyectar, corrector, SA con la diagonal de Newton). Fuerzas por pared y y⁺. |
| `quimera3d.py` | Corte por distancia a pared con solape, franja, interpolación LS, Brinkman y Schwarz de presión (3 pasadas). Con varias GPUs: un hilo por GPU y Schwarz Jacobi. |
| `transicion3d.py` | Re_Gamma: los términos puntuales de `curvo/transicion.py`; S, \|ω\| y dU/ds con los 9 gradientes; transporte advectivo. |
| `vista.py` | pyvista: carga de `campos/`, fluido activo fusionado, cortes, isosuperficies, líneas de corriente y PNG. |
| `piezas.py` | `ala` (C-H), `revolucion`, `esfera`, `fuselaje_ojiva`, `fondo` y `disco_actuador`. |
| `aeronave.py` | Config y plantillas → `Quimera3D`. |
| `correr.py` | CLI, parada, volcado `.vts` y figura. |

## Decisiones y lecciones (las que costaron)

- **Multigrid 3D.**
  - Con k fuerte (dz ≪ tamaño en plano), aglomerar en k a ciegas mezcla planos casi
    independientes: el PCG se queda en 0.8.
  - Se empareja en k solo si (aB+aT)/(aW+aE+aS+aN) > 0.5. Donde k domina, lo resuelven las líneas k.
  - Los planos van en rojo-negro: en orden Jacobi el modo alterno en k no se amortigua.
  - Límite conocido: el C extruido entero con dz ≈ 0.01 c sigue en factor 0.6–0.9, porque en el
    campo lejano k domina y cerca de la pared domina el plano. En la quimera no aparece: los bloques
    de cuerpo llegan a ~1 c y el fondo es cartesiano. En el bloque de cuerpo el factor medido es
    0.07 (dz 0.125) y 0.22 (dz 0.05).
- **Interpolación de franja.**
  - Con los 8 vecinos más cercanos sale degenerada: en capa límite quedan alineados en una línea j.
  - Se usa el cubo 2×2×2 de centros que rodea al punto, con LS lineal (y 3×3×3 si hay donantes
    inactivos).
  - Junto al plano de simetría solo hay una capa de centros en k. El ridge va solo sobre ∂/∂z, que es
    lo que impone la simetría; si va sobre las tres componentes, el error es de 1e-2. Exacta para
    campos lineales (9e-6 en f32).
- **Solape.**
  - Si el fondo queda cubierto justo hasta la franja del bloque de cuerpo, las dos franjas
    interpolan una encima de otra. El Schwarz de presión oscila y diverge: |p| ×10 cada 20 pasos en
    la esfera.
  - Ahora el bloque de cuerpo solo cubre a más de `capas + solape` (2 + 4) capas de su borde.
- **Arranque de un bloque de quimera.** No tiene p Dirichlet propia, así que su Poisson es singular:
  arranque impulsivo, sin proyección potencial.
- **Punta del ala.**
  - El espesor cae a 0 (elíptico) en el último 3 % de la semienvergadura, y la punta cierra en una
    lámina.
  - Los planos de lámina más allá de la punta (`n_mas`) revientan: las celdas del borde de ataque
    colapsan a V ~ 1e-13.
  - Desactivados: el torbellino de punta lo resuelve el fondo, más grueso.
- **Generador C de cuerpo cercano.** `distancia_lejos = 0.5` con `x_out = 1` da celdas J < 0 en la
  estela; usar 1.0 / 2.0.
- **y⁺** con el convenio del proyecto, sqrt(|u₁| d₁/ν), con d₁ la distancia del primer centro.
- **Eje de los cuerpos de revolución.** En las celdas cuña junto al eje (cara de área nula) el
  gradiente de Green-Gauss no es consistente, y el Rhie-Chow realimentaba un modo que crece más
  cuanto menor es dt:
  - dt 0.02 → ×1.7 cada 100 pasos; 0.01 → ×3; 0.005 → ×10.
  - En la v31 no se vio porque corrió con dt 0.02 y no se miraba el y⁺; el Cd no lo notaba.
  - Ahora esas caras van sin Rhie-Chow (`Bloque._caras_eje`). Con dt 0.005, |u| del polo queda en
    4.5e-4.
- **Contención en la quimera.** Con celdas estiradas ×4 (fondo frente a caja de refino), el centro
  más cercano no es el de la celda que contiene al punto. Se usa el radio máximo de los 27 vecinos;
  sin eso, la franja de la caja se quedaba sin donante.
- **Dos GPUs.**
  - Funcionan: bloques por dispositivo, franja interpolada en el donante, un hilo por GPU y
    Schwarz Jacobi entre bloques. Mismo resultado que con una (ΔCD 1e-5).
  - No aceleran: ×0.99 en el ala de 1.4M celdas y ×0.75 en la esfera. El paso lo limita el
    lanzamiento de kernels desde Python (GIL, GPU al ~45 %), no la GPU. Además las dos tarjetas
    no tienen P2P y la franja pasa por el host.
  - `auto` usa una GPU si el caso cabe y reparte solo si no. El hardware se exprime con un caso en
    cada GPU (`validacion/v37_dos_gpus`).
  - Lo siguiente para la velocidad: fundir kernels o CUDA Graphs en el paso del bloque.
- **Escalares de NumPy en código compartido con CuPy.** `np.sqrt(c)` o `np.exp(c)` devuelven
  np.float64, y con las reglas de NumPy 2 promueven a f64 los arrays f32 de CuPy. En Re_Gamma eso
  metía un término fuente f64 en un sistema f32, y el kernel del suavizador por líneas leía fuera de
  memoria (`CUDA_ERROR_ILLEGAL_ADDRESS`). Los escalares van con `float(...)`.
- **Isosuperficie de Q.** En la capa límite Q es ~10 veces el del torbellino de punta, que con SA
  sale difuso (Q ≈ 0.12·½ω² en el núcleo). `vista.iso` quita las celdas de bloques de pared sobre
  el cuerpo, y `q_auto` toma la mitad del máximo de Q aguas abajo.

## Validación

| caso | resultado | referencia |
|---|---|---|
| v30 NACA 0012 extruido periódico, Re 1e5, α 5, SA, t* = 5 | Cl 0.45563, Cd 0.02202 | 2D: Cl 0.45547, Cd 0.02203 (Δ 0.04 % / 0.05 %) |
| v31 esfera Re 100, laminar, quimera revolución + fondo | Cd 1.092 | 1.087, Clift (+0.5 %) |
| v32 ala rectangular NACA 0012, AR 6, Re 1e6, α 5, SA | CL 0.368 (1.35M celdas) / 0.357 (2.5M); la diferencia está en la punta | línea sustentadora con el Cl 2D del solver: 0.379–0.385 (−3 a −7 %); sin convergencia de malla en la punta |
| v34 ala v32 + caja de refino en la punta (h/2, h/4) | CL 0.3669 → 0.3538 → 0.3515 (r1 − r2: 0.65 %); la punta se descarga de forma monótona | línea sustentadora 0.385: queda en −8.5 %, el hueco no es de malla |
| v35 esfera v31 + caja de estela h/2 | Cd 1.0926 → 1.0915 (−0.1 %) | Clift 1.087 |
| v36 ala v34 r1 con Re_Gamma, Ncrit 9 | CL 0.349, CD 0.0154 (CDv −47 % frente a SA); extradós laminar hasta x/c ≈ 0.3, intradós casi entero | reparto de XFOIL; el extruido cuadra con el 2D (ΔCl 5e-4) |
| v37 dos GPUs | ΔCD 1e-5 frente a una GPU; ×0.99 de velocidad (ala), ×0.75 (esfera) | — |
| v33 dron, Re 2e5, α 4, 2.1M celdas | CL 0.264, CD 0.0253 (ala 0.236 / 0.0175, cola en V 0.022 / 0.0035, fuselaje 0.005 / 0.0043); converge a t = 11.5 | estable; CL del ala con la línea sustentadora ≈ 0.25 |

## Pendiente (por orden)

1. Velocidad: el paso está limitado por Python (GPU al ~45 %). Fundir kernels o capturar el paso
   con CUDA Graphs.
2. SA-R (corrección de rotación): el torbellino de punta se apaga a ~1.5 c del borde de salida
   aunque la caja lo resuelva con h 0.0175 (v34).
3. Hueco del CL del ala frente a la línea sustentadora (−8.5 % con malla convergida): Cl 2D
   convergido en t y sección real.
4. Planos de lámina en la punta con el borde de ataque bien tratado (redondeo en planta o malla O
   en la punta). Hoy el torbellino lo resuelven las cajas de refino.
5. Re_Gamma 3D: validar contra un caso con datos de transición en 3D (hoy solo contra el 2D
   extruido).
6. Deriva vertical y modelo completo con deslizamiento; mallas collar en la unión ala-fuselaje.
7. Hélice girando (quimera móvil) en lugar del disco actuador.
8. En la app, piezas combinadas (dron/aeronave) además de esfera y ala; compresible 3D.
