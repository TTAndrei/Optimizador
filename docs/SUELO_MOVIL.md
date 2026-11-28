# Suelo móvil — diseño y estado (noche 2026-11-20/21)

Objetivo: simular coches cerca del suelo con suelo móvil (u = U∞, como un túnel con cinta). Primero el
Fiat 500, después una sección 2D de F1 (fondo plano, difusor) y un alerón invertido en efecto suelo.

Código: `curvo/malla_suelo.py` (generador), `curvo/solver.py` (contornos y `presion_directa`),
`curvo/proyeccion.py` (`PoissonDirecto`), `curvo/multigrid.py` (parada por estancamiento).
Scripts y resultados: `validacion/v12_suelo/`. Tests: `tests/test_malla_suelo.py`.

Uso: `python validacion/v12_suelo/caso_suelo.py CUERPO RE T_FINAL salida.npz [HUECO]`
(CUERPO = .dat con el suelo en y = 0, o `naca:4412:4` = alerón invertido; HUECO en cuerdas).
Barridos: `scripts/paralelo.sh trabajos.txt` y luego `validacion/v12_suelo/barrido.py DIR`;
Cp arriba/abajo con su aporte al Cl: `validacion/v12_suelo/cp_cuerpo.py a.npz ... out.png`.

## Diseño final: un bloque C con el suelo en el borde exterior

No hay solver multibloque. La malla es una sola C, `(M, N+1)`, como la de los perfiles:

- **Sur (j = 0)**: corte trasero (rama de abajo) → cola → fondo → morro → techo → cola → corte
  trasero (rama de arriba). El corte solo va **detrás**, en la estela, y empareja la celda i con la
  N−1−i igual que en un perfil. Columnas extremas colapsadas en P_out (área nula: no acoplan nada).
- **Norte (j = M)**: salida baja → **suelo** → entrada → semielipse (campo lejano) → P_out.
  `info["norte"]` da el tipo de cada cara: suelo = (U∞, 0), ν̃ = 0, p Neumann; entrada/salida por
  el signo de U·n, como en la malla O.
- Columnas: Hermite → Laplace (Winslow) → mezcla con la recta normal cerca de la pared y del suelo →
  reparto 1D exacto (dn_pared en el cuerpo, dn_suelo en el suelo, sin tope de aspecto).
- Debajo del coche las columnas bajan en vertical (reparto por x). Las del morro y la parte delantera
  del techo (`VENTANA_MORRO` = 0.65 del lado) barren el suelo aguas arriba, la entrada y el arco con
  crecimiento geométrico desde los dos extremos.
- Las filas finas del suelo siguen pegadas a todo el borde bajo (salida, suelo, entrada) y engordan
  a lo largo del arco (`LAMBDA_SUELO`). Si se cortan, vuelven al cuerpo en un bucle con pliegues.
- `_desenredar`: red de seguridad para las celdas invertidas sueltas (media de 4 vecinos). Con la
  ventana actual no actúa en Fiat, F1, cilindro ni alerón.
- `alfa` tiene que ser 0 con suelo (el suelo corre en x). Para dar incidencia se gira el cuerpo.

### Poisson directo (`PoissonDirecto`)

Con suelo, la presión se resuelve **exacta** con LU dispersa del operador de métrica completa
(9 puntos, cruzados incluidos), factorizado una vez. La matriz se saca sondeando el propio
`flujos_de_presion`, así que es el operador del solver por construcción; se comprueba contra un
vector al azar. Motivo: las franjas de celdas de aspecto 1e3–1e5 (suelo, corte) con algo de
oblicuidad dan |b|/a ~ 2000 (p99) y la corrección diferida de los cruzados **diverge**; Anderson
tampoco la salva. Coste: Fiat, 113k celdas: sondeo 2 s, LU 0.5 s, solve ~18 ms/paso en CPU.
Divergencia tras proyectar: 1e-12 (absoluta).

### Parada del multigrid por estancamiento

Con celdas de aspecto 1e5 el residuo se clava tras 1 ciclo V (f64: ~3e-11; f32: algo menos de 1e-3)
por encima de la tolerancia (1e-13 / 2e-6), y se gastaban los 60 ciclos en cada paso: Fiat a 1.1 pps.
Ahora `resolver` para si el residuo baja menos de un 10 % y ya está por debajo de max(1e-8, 1e3·tol).
Fiat: 10.6 pps.

### Rhie-Chow con la presión total (`proyeccion.rhie_chow`)

La p de pared salía con diente de sierra par-impar: d2 p95 0.37 en Fiat/F1, frente a 0.03 en la
malla O, y crecía con t. Causa: los flujos de cara se interpolan desde la velocidad de celda,
que lleva el gradiente Green-Gauss de p; ese gradiente es ciego al par-impar, y solo `phi` va por
el gradiente compacto. Así, el tablero de p no lo ve ningún flujo y `p += phi` lo acumula
(memoria `tablero-en-p-acumulada`). Con el Poisson exacto crece sin freno. Arreglo: en las caras
interiores se cambia el gradiente promediado de p que arrastra el flujo por el compacto de cara:
m = interp(u* + dt·GG p)·S − dt·G_cara(p).
Fiat, 1600 pasos: d2 p95 0.32 (subiendo) → **0.005** (estable); Cl y Cd se mueven < 3 %.
Activo por defecto con suelo (`rhie_chow=None` → igual que `presion_directa`). En las mallas C/O
sin suelo sigue apagado para no mover resultados ya validados: activarlo allí es una decisión
aparte. Test: `test_rhie_chow_amortigua_tablero`.

### Proyección directa en float64

En float32 (Re < ~1e6, alerón) los flujos de presión de las celdas de aspecto 1e5 cancelan mal
y la divergencia tras proyectar quedaba en 0.8 (f64: 5e-8). `proyectar(directo=...)` hace
div, solve y corrección en float64 y vuelve al dtype del campo: 5.7e-8 en f32.

### Llegada de las columnas a la pared y al suelo (malla v2, 2026-11-21)

El alerón a h/c = 2 daba Cl −1.68 y Cd −0.18 sin RC, y con RC reventaba en 20 pasos. Causa: la columna de
Laplace trae ~m vértices (0.05 L entre ellos cerca del suelo con h/c 2) y la mezcla con la recta
normal (anchura `RECTA_MAX` = 0.05) caía en **un solo segmento**. Las columnas de la estela baja
llegaban al suelo a 40-58° de la normal (h/c 4: 80°, casi tumbadas), y la presión acumulaba un salto
en esas celdas de aspecto 1e5 oblicuas. También dejaba la pared del cuerpo a 18° de mínimo.

Arreglo en `_bloque`: remuestrear la columna fina (paso ≤ l/10) antes de mezclar, y peso **lorentziano**
1/(1+(d/l)²) en vez de gaussiano. Con la gaussiana la columna que llega tumbada se plegaba: |d·w'| llega
a 0.74 y aquí a 0.5. Lleva además el factor (1−s/L)², o (s/L)² en el otro lado, que clava los dos
extremos; sin él, la cola movía el suelo 2e-3 y la pared. Probado y descartado: proyectar por altura
(cruza columnas vecinas, 3500 celdas invertidas) y el peso (1+x²)⁻² (crecimiento 29 en h/c 4).

| | malla v1 | malla v2 |
|---|---|---|
| llegada al suelo, desvío máximo (alerón h/c 0.15 / 2 / 4) | 60° / 58° / 80° | 0.9° / 1.3° / 1.2° |
| ortogonalidad mínima de pared (alerón) | 18° | 64-72° |
| crecimiento máximo | 1.13-1.22 | 1.13 |

Las celdas con J ≤ 0 en esquina que da `calidad` son las de las columnas colapsadas en P_out (área nula,
por diseño). Cuerpos con esquinas vivas convexas (difusor a 5° contra la base recta) siguen cruzando
columnas: hay que redondearlas (r ≥ 0.01 L).
**Dominio (arreglado):** un techo alto con la entrada corta plegaba el arco: (5, 15, 12) y (15, 20, 20)
a h/c 0.15 daban 1400-2400 celdas invertidas, unas 7000 en crudo sin desenredo. La causa era la
ventana del morro (`VENTANA_MORRO` = 0.65 del lado de arriba): las columnas de detrás de la ventana se
cruzaban con el abanico que barre la entrada y el arco delantero. Con 0.8 bajan a 60-80 en crudo y no
cambia nada en alerón, Fiat, F1, difusor ni cilindro (Jneg, ortogonalidad y crecimiento iguales).
Cl del alerón a h/c 0.15: −1.3935 con el dominio por defecto, −1.3925 con (5, 15, 12) y −1.3866 con
(15, 20, 20), un 0.5 % de bloqueo.

## Paredes activas y fuentes de masa (2026-11-21)

Código: `curvo/pared_activa.py` (giro, soplado/succión, ventilador, fuga lateral) y los kwargs
`pared` y `fuente_masa`/`u_fuente` del `Solver`. Tests: `tests/test_pared_activa.py`.
Validación: `validacion/v15_pared_activa/`.

- **Pared que se mueve o respira** (`pared=(u_w, v_w)` por cara de j = 0): se mete en
  `bc_u/bc_v/bc_vel["sur"]`. La p de pared sigue siendo Neumann, así que la proyección conserva el
  flujo impuesto y **la LU del `PoissonDirecto` no cambia**. La convección del sur ya hacía upwind con
  flujo de pared distinto de cero.
- **`fuerzas`**: el cortante va contra la velocidad de pared. Antes estaba fijo a 0: bug latente con
  pared móvil. Además suma el flujo de cantidad de movimiento que cruza la pared, −Σ u_w (u_w·S)
  (`F_chorro`, `Cl_chorro`, `Cd_chorro`). Es la fuerza sobre el cuerpo con el aire que lleva dentro.
- **Ventilador**: aspira Q por un tramo y lo sopla por otro, así que la masa se conserva por
  construcción. En `caso_suelo.py`, `VENT="x0,x1,dp0,Qmax"`: aspira por el fondo entre x0 y x1 y sopla
  por la trasera. La curva es Δp = dp0 (1 − (Q/Qmax)²); cada 100 pasos Q se acerca un 20 % al punto de
  funcionamiento, con Δp = p̄_salida − p̄_entrada.
- **Fuente de masa en volumen** (div m = q): solo cambia el lado derecho del Poisson. El momento va en
  forma conservativa: la masa que sale (q < 0) se lleva su velocidad (diagonal implícita, `sumidero`)
  y la que entra trae `u_fuente` (por defecto U∞). SA va en forma advectiva (`div_m`).
- **Fuga lateral 2.5D** (`FUGA="ancho[,cd]"`): orificio en los dos costados bajo el cuerpo,
  q = 2 cd sign(Δp) √(2|Δp|)/ancho por unidad de volumen, con Δp = p∞ − p. Es **rígida**: a 4 mm
  entra unas 4 veces lo que pasa por el hueco, y retrasada un paso revienta (Qfuga −200 en 200 pasos).
  Va implícita: q_ef = q(pⁿ) − k·φ, con k/dt en la diagonal del Poisson (`PoissonDirecto.fijar_diagonal`,
  una sola factorización). Dos trampas, medidas en F1 a 8 y 12 mm (Cl hasta −544 y LU singular):
  - Con k = −dq/dp de Newton, recortado en `dp_min` y refrescado cada 50 pasos, el sistema oscila en
    periodo 2 donde Δp ≈ 0, en el borde de la máscara junto a la base, porque √ tiene derivada infinita en 0.
    Ahora k es constante e igual a la cota superior c√(2/dp_min). Con k sobrestimado no puede
    pasarse, y en régimen φ → 0 da q_ef → q(p) exacto.
  - **Ley a trozos:** orificio c·sign(Δp)√(2|Δp|) si |Δp| ≥ dp_min, y lineal Δp√(2/dp_min) por debajo
    (continua en dp_min). La primera versión, suave en todo el rango (q ∝ 2Δp/√(2|Δp| + 2dp_min)),
    movía el Cl del F1 a 60 mm un 7 % al cambiar dp_min, porque deformaba la ley también lejos de 0.
    Con la de trozos: dp_min 0.005 → Cl 0.2655, 0.01 → 0.2681, 0.02 → 0.2730. Por defecto 0.005 (~1 %
    frente al límite). `FUGA="ancho[,cd[,dp_min]]"`. Las corridas con la ley suave están en
    `*/v1_ley_suave/` y `sens/v1_suave/`.
  - El momento tiene que inyectar la fuente que vio la continuidad, es decir la q_ef del paso anterior.
    Con q(pⁿ) la diferencia entraba como una fuerza en x: p llegó a −4 bajo el fondo con u ≈ 1.15.
  Las corridas malas están en `f1_fuga/v1_inestable/`.

| comprobación | resultado |
|---|---|
| soplado radial desde un cilindro en reposo (arranque = potencial) | u_r = Q/(2πr) al 0.1 %; caudal en el borde lejano = caudal de pared a 1e-6 |
| fuente en volumen (anillo de celdas) | u_r al 3 %; el borde lejano evacua Q |
| ventilador Q_in = Q_out | div 1e-8 (PCG), F_chorro = −v_j Q al 5 % |
| balance de cantidad de movimiento en anillos r = 0.6 / 1.1 / 5.6 (cilindro Re 40 con ventilador) | 3e-5 / 7e-4 / 3e-4 frente a pared + chorro |
| cilindro giratorio Re 200, α = ωR/U = 4 / 5, malla O n256 y n512 (Padrino & Joseph 2006, Mittal & Kumar 2003: −17.58/−17.60, −27.03/−27.06) | CL −17.56 / −27.09 (n256) y −17.56 / −27.13 (n512): 0.2 / 0.3 % |

Lo que se aleja del analítico al marchar en el soplado radial (4 % en r 5-9) es la salida de gradiente
nulo, que no sabe que u_r cae como 1/r. No es la pared.

## Lo que se descartó (y por qué)

1. **O sobre rectángulo** (malla O del cuerpo cerrada contra un rectángulo con el suelo): oblicuidad
   inherente en el empalme; la corrección cruzada convergía, pero lenta (×0.8 por corrección).
2. **Dos bloques U/L** con cortes delante y detrás: la fila de pared gira 90° justo en el punto de
   remanso del morro. El Cp oscilaba de 0.35 a 1.54 donde la malla O da 0.60: el cilindro a Re 40
   salía con Cd +20 % (1.86 frente a 1.548) y empeoraba al refinar (1.94). Los abanicos de columnas en
   la esquina reventaban el Poisson. Con la C desaparece la esquina delantera; la de la cola está en
   la estela y no se nota (Cp trasero idéntico al de la malla O).

## Verificación

| caso | resultado |
|---|---|
| Mallas Fiat, F1 (5 alturas), cilindro (G/D 0.5, 10), alerón (8 alturas) | J > 0 en todas, crecimiento máx 1.24 |
| Proyección de la corriente libre (cilindro) | div 1e-15 |
| Cilindro Re 40, G/D = 10, t = 20 (192 pts, dn 2e-3) | Cd 1.616 (Cd_p 1.063, Cd_v 0.553) frente a 1.548 sin suelo: +4 %, del orden del bloqueo de un dominio con suelo a 10 D |
| Tests | `tests/test_malla_suelo.py` 5/5 |

## Resultados

### Fiat 500, Re 7.1e6, suelo móvil, f64 (`fiat/`)

| | Cl | Cd | régimen |
|---|---|---|---|
| sin suelo (malla O, v11) | −0.41 medio | 0.322 | desprende, St 0.67 |
| con suelo (C, t = 40, RC) | −0.0806 | 0.1727 | estacionario |

y⁺ cuerpo 0.62, suelo 0.21. Sin Rhie-Chow (`fiat/sin_rc/`): Cl −0.0795, Cd 0.1754; con RC el Cd baja un 1.5 %. Con suelo el desprendimiento desaparece y el Cd cae a la mitad. El fondo
plano da Cp ≈ −1.1 (carga, −0.72 de Cl) y la cara de arriba compensa (+0.64).
Bug de malla visto aquí y arreglado (afecta a corridas nuevas): la columna 0 (borde de
salida) no se re-repartía y su celda de suelo medía 9e-4; el y⁺ del suelo subía hasta 6 en
esa esquina, a 15 L del coche.

### Alerón invertido NACA 4412, α = 4°, Re 5e5 (`ala/`)

Dominio por defecto (entrada 5 c, techo 8 c, salida 15 c), t = 12, medias de la 2.ª mitad:

| h/c | Cl | Cd | −Cl/Cd |
|---|---|---|---|
| 0.05 | −1.110 | 0.0768 | 14.4 |
| 0.10 | −1.309 | 0.0557 | 23.5 |
| 0.15 | **−1.380** | 0.0412 | 33.5 |
| 0.20 | −1.355 | 0.0326 | 41.6 |
| 0.30 | −1.219 | 0.0251 | 48.7 |
| 0.50 | −1.041 | 0.0204 | 51.0 |
| 1.00 | −0.898 | 0.0181 | 49.6 |

Con Rhie-Chow; sin él (`ala/sin_rc/`) la carga salía un 1–3 % mayor y con la misma forma.
Carga máxima en h/c ≈ 0.15 y caída por debajo, con forma cualitativa de Zerihan & Zhang
(perfil Tyrrell, máximo en ≈ 0.08–0.1). h/c = 1 ≈ perfil aislado (≈ −0.9). y⁺ < 0.5 en cuerpo y suelo.
La primera tanda en f32 (`ala/f32_roto/`, div 0.8 tras proyectar) dio los mismos números a
4 decimales.

**Malla v2** (columnas normales al suelo; ver arriba), t = 12, medias de la 2.ª mitad:

| h/c | Cl | Cd | −Cl/Cd |
|---|---|---|---|
| 0.05 | −1.140 | 0.0792 | 14.4 |
| 0.10 | −1.331 | 0.0568 | 23.4 |
| 0.15 | **−1.393** | 0.0415 | 33.6 |
| 0.20 | −1.360 | 0.0327 | 41.6 |
| 0.30 | −1.216 | 0.0250 | 48.6 |
| 1.00 | −0.894 | 0.0180 | 49.6 |
| 2.00 | −0.831 | 0.0177 | 47.1 |
| 4.00 | −0.807 | 0.0183 | 44.2 |

h/c 2 y 4 ya son sanos: monótonos hacia el perfil aislado y con Cd > 0. Bloqueo con el dominio
(10, 20, 12): Cl −1.389 a h/c 0.15 (0.3 %) y −0.911 a h/c 1 (1.9 %). Frente a la malla v1, la carga
sube un 1 % en h ≤ 0.3. Las corridas v1 están en `ala/malla_v1/`.

### Sección F1 (5 m), Re 2.3e7, f64 (`f1/`)

| hueco | Cl | Cd | Cl fondo | Cl arriba |
|---|---|---|---|---|
| 20 mm (0.004 L) | +0.675 | 0.026 | +0.230 | +0.442 |
| 40 mm | +0.464 | 0.026 | +0.031 | +0.430 |
| 60 mm | +0.342 | 0.027 | −0.084 | +0.424 |
| 100 mm | +0.232 | 0.027 | −0.186 | +0.417 |
| 200 mm | +0.117 | 0.027 | −0.282 | +0.398 |

(Con Rhie-Chow. Sin él, en `f1/sin_rc/`, el Cl salía entre 0.01 y 0.03 más alto.)

**El 2D no representa un F1.** El fondo da carga a partir de unos 50 mm, pero al bajar se
**ahoga**: la capa límite (≈ 35 mm a media longitud) llena el hueco, L/h vale 250–1250 y en 2D no
hay alimentación lateral. Cp ≈ +1 bajo el morro a 20 mm. La joroba de la cabina (Cp −1.75) da
siempre sustentación. Para ver efecto suelo útil: el alerón invertido (arriba) o un cuerpo corto
con difusor (tipo Ruhrmann–Zhang). El multicuerpo (alerón + coche) está en `docs/CHIMERA.md`. Falta 3D.

**Con fuga lateral** (`f1_fuga/`, `FUGA=0.28`: ancho del fondo 1.4 m, cd 0.6, dp_min 0.005), media de t 7-10:

| hueco | Cl sin fuga | Cl con fuga | Cd con fuga | Q fuga (entra +) |
|---|---|---|---|---|
| 20 mm | +0.675 | +0.321 | 0.043 | +0.0029 |
| 40 mm | +0.464 | +0.279 | 0.041 | +0.0055 |
| 60 mm | +0.342 | +0.266 | 0.039 | +0.0081 |
| 100 mm | +0.232 | +0.247 | 0.039 | +0.0144 |
| 200 mm | +0.117 | +0.244 | 0.035 | +0.0251 |

A 20 mm el fondo deja de ahogarse: el morro descarga por los lados y la sustentación cae a la mitad. Por
encima de ~100 mm la fuga **rellena** la succión del fondo y lo que se pierde es carga. Es la tendencia
real: los faldones y los sellos laterales existen por eso. Con fuga el Cl apenas varía (0.32 a 0.24),
frente a 0.68 a 0.12 sin ella. Sigue habiendo sustentación neta (la joroba de la cabina manda), así que
no es un F1. El Cd sube por la cantidad de movimiento del aire lateral, que entra con U∞.

Sensibilidad a 60 mm: cd 0.5 → Cl 0.274, 0.6 → 0.266, 0.8 → 0.243 (−9 % entre extremos). El cd es un
parámetro físico incierto (0.5-0.8 en orificios reales) y pesa más que dp_min.

### Fiat 500 con ventilador en el fondo (`fiat_vent/`), Re 7.1e6, t = 40

Aspira por el fondo entre x = 0.2 y 0.8 y sopla por la trasera. Curva Δp = 1·(1 − (Q/Qmax)²).

| Qmax | Q (funcionamiento) | Δp | potencia Q·Δp | Cl | Cd |
|---|---|---|---|---|---|
| 0 (sin) | 0 | | 0 | −0.099 | 0.182 |
| 0.01 | 0.0065 | 0.580 | 0.0038 | −0.599 | 0.171 |
| 0.02 | 0.0100 | 0.751 | 0.0075 | −0.886 | 0.162 |
| 0.04 | 0.0129 | 0.895 | 0.0115 | −1.132 | 0.154 |

La carga crece unas 10 veces con 1 % de caudal: es el efecto Brabham BT46B/Chaparral 2J. El Cd baja
por el empuje del chorro trasero. **Sobrestima:** el 2D equivale a faldones perfectos. y⁺ máx 0.79.

**Con fuga lateral** (`fiat_vent_fuga/`, `FUGA=0.4`), estacionario a t = 40:

| Qmax | Cl | Cd |
|---|---|---|
| 0 (sin) | +0.451 | 0.202 |
| 0.01 | +0.393 | 0.208 |
| 0.02 | +0.335 | 0.212 |
| 0.04 | +0.185 | 0.208 |

Sin faldones el fondo deja de dar carga (Cl −0.10 → +0.45) y el ventilador solo recupera 0.27 de Cl en
el mejor caso, frente a 1.03 sellado: casi todo lo que aspira entra por los lados. Por eso el BT46B y el
2J llevaban faldones. **Ojo:** con ventilador el y⁺ máximo del cuerpo sube a 1.0-1.7 (la succión
acelera el flujo en el fondo); incumple y⁺ < 1 y hay que repetir con malla más fina para citar cifras.

### Cuerpo con difusor (`v14_difusor/`), Re 2e6, f32, t = 10

Generador: `cuerpos/coches/difusor.py`. L = 1, H = 0.25, morro elíptico, fondo plano y difusor de ángulo θ
desde x = 0.7, con la esquina redondeada (r = 0.01). Cl < 0 es carga; media de la 2.ª mitad.

| θ \ h/H | 0.05 | 0.1 | 0.2 | 0.3 | 0.5 | 1.0 |
|---|---|---|---|---|---|---|
| 5° | −0.263 | −0.488 | −0.614 | **−0.698** | −0.653 | −0.392 |
| 10° | −0.044 | −0.255 | −0.494 | −0.742 | **−0.948** | −0.752 |
| 15° | +0.138 | −0.031 | −0.221 | −0.368 | −0.704 | **−0.930** |
| 20° | +0.236 | +0.096 | −0.052 | −0.163 | −0.402 | **−0.539** |

Las dos tendencias de Ruhrmann-Zhang (2003) **salen cualitativamente**:
- La carga crece al bajar el cuerpo hasta una altura crítica y por debajo cae.
- La altura crítica sube con θ: 0.3 → 0.5 → ≥ 1.

**No salen las cifras.** En el experimento el máximo está en h/d ≈ 0.05-0.1, y aquí entre 0.3 y 1. Es el
mismo ahogo 2D del F1: sin aire lateral, el difusor se desprende en cuanto baja el hueco (a θ15 y h/H 0.05
da sustentación, ver `t15_h0.05_flujo.png`). Con h/H ≥ 0.3 la desviación típica sube a 0.1-0.2: la estela
de la base desprende y 10 tiempos se quedan cortos para medias firmes.

**Con fuga** (θ15, `FUGA=0.36`, dp_min 0.005): Cl medio de +0.21 a +0.36 en todas las alturas, sin
carga. Desde h/H 0.2 oscila ±0.17-0.20 y las medias de 3 tiempos no sirven para una tendencia. La fuga
(Q ≈ 0.07) es del orden del caudal del hueco y llena la succión. El modelo se pasa:
- toma p_lado = p∞, cuando el costado real de un coche está en succión;
- mete fuga también en el difusor, que en el experimento tiene paredes laterales.

Para cifras hace falta 3D, o al menos p_lado sacado del campo y una máscara sin el difusor.

### Rhie-Chow en la malla C libre (`v13_rc_libre/`)

v1: NACA 0012, Re 1e5, α 5, SA, f32. Media de t 10-20.

| | Cl | Cd | d2 p95 del Cp de pared (t 20) |
|---|---|---|---|
| sin RC (por defecto) | 0.4964 | 0.01946 | 0.189 |
| con RC | 0.5019 (+1.1 %) | 0.01949 (+0.2 %) | **0.014** |

RC quita el diente de sierra (×14) y apenas mueve las fuerzas: el Cl un 1 %, ya más que la banda de
parada de 1e-3. **Pendiente de que decida el usuario** si se enciende por defecto en C/O libres; eso
movería un 1 % los resultados validados. El caso v3 previsto no se corrió.

## Abierto

- F1 2D poco representativo (ver arriba).
- `test_gui_*` no se recogen (`ModuleNotFoundError: gui.campana`); es anterior a esto.
  El resto: 199 tests OK.
