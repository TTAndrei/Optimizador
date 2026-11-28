# Guía de estudios

Qué hace cada estudio, qué ficheros necesita, cómo se configura y qué deja al terminar. Esta guía también
se ve dentro de la app (página **Guía**, y el panel **Ayuda** de cada estudio muestra su sección).

## Ficheros de entrada

**Geometría `.dat` (formato Selig).** Primera línea: el nombre. Después, una pareja `x y` por línea:

- Empieza en el **borde de salida**, recorre el **extradós** (cara de arriba) hasta el **borde de
  ataque** y vuelve por el **intradós** (cara de abajo) hasta el borde de salida. Es el sentido
  antihorario.
- Cuerda 1, con el borde de ataque en x = 0 y el de salida en x = 1. La app **no escala, no gira y no
  recorta** el perfil. El ángulo de ataque se aplica inclinando la corriente.
- Un borde de salida con espesor vale (perfiles «romos»). La malla lo cierra con una cola o malla su base
  plana; ver el bloque *Malla: borde de salida*.
- Dónde van:
  - `profiles/`: perfiles.
  - `profiles/cilindro_D1.dat`: el cilindro de diámetro 1, centrado en x 0.5.
  - `cuerpos/coches/`: coches y difusores. Están dibujados con el **suelo en y = 0** y su longitud vale 1.
  - `cuerpos/multielemento/`: parejas principal + flap ya colocadas.
- Cualquier otra ruta se puede escribir a mano en el campo *Geometría*.

**Caso `caso.json`.** Es lo que guardan *Guardar…* y la CLI, y lo que lee *Abrir…*:

```json
{"modulo": "incompresible", "params": {"re": 1e5, "alfa": [0, 2, 4, 6], "perfil": "profiles/AG24"}}
```

Los parámetros que faltan toman su valor por defecto. Una **lista** en un parámetro barrible (marcado en
la ayuda) lanza un **lote** con un caso por valor, repartido en las dos GPUs. Con varias listas se lanza
su producto.

## Ficheros de salida

Cada caso es una carpeta `runs/estudio/<fecha>_<estudio>_<nombre>/`:

| Fichero | Qué es |
|---|---|
| `caso.json` | parámetros completos (para repetirlo exacto) |
| `estado.json` | corriendo / terminado / parado / error, progreso, avisos |
| `resultados.json` | cifras finales: `Cl`, `Cd`, `Cm`, `L_D`, `y_mas_max`, `motivo` (convergido, tope, parado, divergido) |
| `historia.npz` | `columnas` + `datos`: Cl, Cd... frente a t (o iteración, o Mach) |
| `malla.npz` | `X`, `Y` (vértices) y el contorno; `calidad.json` con las métricas |
| `final.npz` | campos finales (celdas): velocidad, presión, ν_t... |
| `pared.npz` | Cp sobre la pared, se reescribe en vivo (pestaña **Cp**). Incompresible (mallas C): `x_intr`, `cp_intr`, `x_extr`, `cp_extr` con x/c. Compresible: x, y, Cp, Cf, y⁺ de toda la pared |
| `convergencia.json` | cómo se decidió la parada por fuerzas |
| `figuras/*.png` | malla, Cp, fuerzas frente a Mach, perfiles del GA... |
| `log.txt`, `eventos.jsonl` | registro y métricas en vivo |

Un lote es una carpeta con una subcarpeta `000`, `001`... por caso.

**Qué se guarda** (selector junto a la GPU al lanzar): *Guardar todo* (campos cada N pasos + punto de
reanudación); *Solo resultados* (sin campos intermedios ni puntos periódicos; pausar sigue guardando);
*Prueba: no guardar* (igual, y la carpeta se borra al volver a abrir la app). GPU automática = la 3070 Ti.

**Varias simulaciones a la vez**: «Lanzar» no se bloquea. Cada lanzamiento abre una pestaña arriba
(como un navegador) con su Vista / Fuerzas / Cp, sus cifras y Pausar / Reanudar / Parar; el *nombre del
caso* es el título de la pestaña. Cerrar la pestaña no para el run (sigue en Resultados). La pestaña
«Malla» es la vista previa del caso que se está preparando.

**Fuerzas en vivo**: Cl, Cd, L/D y, en incompresible, `div_max` = residuo de continuidad tras la
proyección, máximo por celda relativo al flujo que cruza la celda (escala log). En float32 lo normal
es ~1e-4–1e-5; si sube por encima de ~1e-2 la presión no está cerrando (dt grande o malla mala).
`div_rms` (U/c) va en la historia.

**La regla que no se negocia:** `y_mas_max < 1`. Si sale ≥ 1, el caso **no vale**: hay que bajar la
*altura de la 1.ª celda* (botón ↺ sugerido) y repetir.

## La malla depende del estudio

Todos los estudios con malla propia generan la suya al lanzar, con los parámetros de su página. Cada uno
pide cosas distintas:

| Estudio | Topología | 1.ª celda | Dominio alrededor | Por detrás (x) | Otros |
|---|---|---|---|---|---|
| Incompresible | C, O o suelo | según Re (y⁺ < 1) | 8 c | 18 | 256 puntos |
| Incompresible con cabeceo | **solo C** | según Re | 8 c | 18 | |
| Incompresible: giro, soplado | C u O | según Re | 8 c (cilindro 30 D) | 18 | |
| Incompresible: ventilador | **suelo** | según Re | por delante 5, detrás 15, encima 8 (L) | | |
| Compresible NS / SA | C u O | según Re | **100 c** | **100** | 400 puntos, crecimiento 1.10 |
| Compresible Euler | C u O | **8e-5 c** (no depende del Re) | **100 c** | **100** | borde de salida afilado |
| Compresible con cabeceo | **solo C** | como compresible | 100 c | 100 | |
| Multielemento | una C por elemento (automáticas) | según Re de cada uno | principal 8 c; cada elemento 1 c suya | 18; elemento 1.5 c suya | mallas de elementos sin pisarse |
| Optimización GA | C (automática) | según Re | | | límites v8 |

¿Por qué cambia?

- **Re** → **1.ª celda.** La capa límite es más fina a Re alto: 4.5e-5 c a Re 1e5, 1.4e-6 c a Re 1e7.
  Desde ~Re 1e7 la celda es tan fina que hace falta float64.
- **Compresible** → **100 c.** Las ondas de presión llegan lejos. Con un dominio corto el borde exterior
  las refleja y cambia la sustentación.
- **Euler** → no hay capa límite, así que el y⁺ no aplica. Sin viscosidad, un borde de salida romo no
  tiene condición de Kutta: tiene que ser afilado.
- **Cabeceo** → solo C. La malla gira con el perfil, y la O (sin corte de estela) y la de suelo no pueden
  girar.

En la página de cada estudio pulsa ↺ sugerido: aplica la malla de su fila de la tabla.

### Qué significa cada medida del dominio

```
               ↑  Tamaño del dominio (arriba)
   ←  Tamaño   (  perfil  )  ———— estela ————→  Fin del dominio por detrás (x)
      (delante)    x=0  x=1
               ↓  Tamaño del dominio (abajo)
```

- **Tamaño del dominio (arriba, abajo y delante)**: distancia del cuerpo al borde exterior. Es la misma
  en las tres direcciones; en malla O, en todas.
- **Fin del dominio por detrás (x)**: coordenada x del borde trasero, por donde sale el aire. 18 deja 17
  cuerdas de estela.
- **Suelo**: *por delante*, *por detrás* y *por encima* se miden desde el morro, la cola y el punto más
  alto del cuerpo. *Hueco entre cuerpo y suelo*: del punto más bajo al suelo.

## La malla va dentro de cada estudio

No hay página de malla aparte: cada estudio trae sus bloques *Malla: …* y la pestaña **Malla** enseña
la vista previa con **esos** parámetros, sin GPU (jacobiano, ortogonalidad, oblicuidad, crecimiento,
y⁺ estimado en *Comprobaciones*). Así la malla que ves es la que se lanza.

1. *Geometría* y *Topología*: C para perfiles con borde de salida; O para cuerpos romos; suelo.
2. *Reynolds* y ↺ (sugerido) en *Altura de la 1.ª celda*: cada estudio sugiere su dominio y su malla.
   *Modo exactitud* + ↺ = 512 puntos, 128 en estela, crecimiento 1.08 (cifras citables).
3. Una malla «NO válida» no se puede lanzar.
4. Al re-mallar, la vista conserva el zoom que tengas (para ver cambios pequeños junto al cuerpo).

## Incompresible (`incompresible`)

Perfil o cuerpo fijo a M < 0.2: polares Cl, Cd, Cm y L/D.

- Básico:
  - *Reynolds*, después ↺ en la malla.
  - *Ángulo de ataque*: una lista = polar.
  - *Turbulencia* SA + transición Re_Gamma con Ncrit 9 (protocolo).
- Para cuando Cl y Cd varían < 1e-3 sostenido, a partir de t* 15. Tope: t* 40.
- O y suelo: sin transición. Suelo: α = 0, porque la incidencia se pone girando el `.dat`. Axisimétrico
  (cuerpos de revolución): solo O con α = 0.
- Ejemplos:
  - NACA 0012 a Re 1e5 y α 5 (v6).
  - Polar 0-10°.
  - Cilindro a Re 100.

## Incompresible 3D (`incompresible3d`)

Esfera o ala finita en 3D (`curvo3d/`, ver `docs/SOLVER3D.md`). Semimodelo con plano de simetría
z = 0. Cada pieza lleva su malla pegada al cuerpo (y⁺ < 1 según Re) y se solapa (quimera) con un
fondo cartesiano.

- **Básico:**
  - *Pieza* y su forma: semienvergadura, estrechamiento, flecha, diedro y torsión, o el radio de
    la esfera.
  - *Reynolds* (con la cuerda de raíz o el diámetro) y *ángulo de ataque*.
  - *Turbulencia*: SA, más Re_Gamma por debajo de Re 1e6 (↺ lo propone). Esfera a Re < 1e4:
    laminar.
- **Malla:**
  - *Paso del fondo*: 0.07 c en el ala y 0.08 D en la esfera.
  - *Cajas de refino*: 1 añade una caja con la mitad de paso en la punta del ala (torbellino,
    prolongada 3 c aguas abajo) o en la estela de la esfera; 2, un cuarto de paso.
  - *Malla del ala*: secciones en envergadura y agrupamiento hacia la punta.
- **Vista previa de la malla** en la pestaña *Malla*, sin GPU: el sólido con su malla, cada bloque en
  el plano de simetría, las cajas de refino y hasta 3 planos de corte (solapes y refinos), con celdas y
  memoria de GPU estimada por bloque. Se rehace al cambiar geometría, flujo o malla.
- **Columnas plegables:** *◧ Parámetros* y *Guía ◨* en la cabecera, y *›* en el visor para el panel
  de capas.
- **Visor 3D** (pestaña *Vista* de cada run y *Malla* para la previa; en Resultados, *Campo 3D*):
  - barra superior: vistas iso/planta/frente/lado, *⤢ Cuerpo* y *⤢ Dominio* (encuadre), proyección
    paralela, ejes, **sonda** (tecla P sobre un punto: bloque, celda (i, j, k), activa/franja/agujero,
    h y valores del campo) y captura PNG;
  - **Bloques de malla:** tabla con cada bloque (marca para ocultarlo, su color, celdas y reparto
    activa · franja · agujero) y representación en *aristas*, *caras exteriores* (1 de cada N líneas)
    o *plano de simetría*; *Dominio entero* quita el recorte a la zona del cuerpo;
  - **Sólido:** gris o coloreado por Cp, |ω| de pared, γ, νt/ν o h; malla y opacidad;
  - **Planos de corte** (3), coloreados por el *campo*, por *bloque* (la malla de cada uno, para ver
    solapes), por *quimera* (activa en el color del bloque, franja en rojo, agujero en gris) o por
    *tamaño de celda* (escala log); la posición sale en coordenadas;
  - isosuperficie (por defecto Q a la mitad del máximo de la estela) con opacidad; sin *Dominio
    entero* se recorta a la zona del cuerpo (lejos solo están el torbellino de arranque y el ruido
    del fondo grueso);
  - líneas de corriente desde una línea de semillas A→B editable (se dibuja en blanco), aguas
    abajo, arriba o ambas, hasta salir del dominio; usan interpolación por celdas, porque la de
    puntos se para en cada frontera entre bloques;
  - en la vista previa la quimera se corta en CPU (~3 s con 1.4M celdas, igual que la del solver): las
    franjas sin donante salen como fallo antes de gastar GPU.
  - **Dónde refinar:** el indicador h·|ω|/U∞ marca las celdas donde la velocidad cambia de golpe en
    una sola celda. Valores > 0.3 fuera de la capa límite (la estela y el núcleo del torbellino) piden
    una caja de refino.
- **En marcha:** el visor recarga cada *Vista en vivo cada* (60 s) un volcado submuestreado ×2.
- **Al acabar:**
  - `campos/` completo, un `.vts` por bloque más la superficie, que también abre ParaView;
  - `figuras/` con las vistas fijas;
  - `config.json` y `resultados.json`, con CL, CD, L/D, el y⁺ por pared y la carga Cl(z) del ala.
- **GPUs:** *automático* usa una GPU si el caso cabe y reparte los bloques entre las dos si no.
  Repartir un caso que cabe no acelera; para aprovechar el hardware, un caso en cada GPU.
- **Ejemplos:** esfera a Re 100 (v31/v35) y ala AR 6 NACA 0012 a Re 1e6 y α 5 (v32/v34).

## Incompresible móvil (`incompresible_movil`)

Incompresible con algo que se mueve. *Qué se mueve*:

- **Cabeceo senoidal**: α = α0 ± amplitud, frecuencia reducida k. Malla C. Duración: 4 ciclos tras el
  *tiempo quieto* (↺). Se compara con Theodorsen.
- **Cabeceo en rampa**: de α a *ángulo al acabar*, con perfil coseno (v9).
- **Giro de la pared**: cilindro que gira (efecto Magnus). *Velocidad de giro* en rad por c/U, con el
  antihorario positivo.
- **Soplado / succión**: ranura entre *empieza en x* y *acaba en x*, en la cara elegida.
- **Ventilador + fuga**: coche sobre suelo móvil. Aspira por abajo y sopla por detrás; opcionalmente con
  fuga lateral (2.5D).

La parada por fuerzas está apagada: con movimiento las fuerzas no se asientan.

## Multielemento (`multielemento`)

Varios perfiles con **mallas solapadas (quimera)**, SA, incompresible. Armas el conjunto **pieza a
pieza**, con tantos elementos como quieras: alerón de 2, 3 u 8 planos, slat + ala + flap, DRS…

### La lista de elementos

Con los botones **+ Añadir**, **Duplicar**, **Quitar**, **↑** y **↓**. Al elegir una fila se ve su ficha:

| Campo | Qué es |
|---|---|
| Nombre | Para reconocerlo en la lista y en los resultados. |
| Perfil | 4 cifras = NACA generado (`4412`). Si no, un fichero .dat Selig de la lista o una ruta. |
| Invertir | Lo refleja arriba-abajo: empuja hacia abajo, como un alerón de coche. |
| Posición x, y | Donde va su morro, en cuerdas del principal. |
| Cuerda | Relativa al principal. |
| Ángulo de calado | Giro alrededor de su morro. + = el borde de salida baja (horario). |
| Movimiento | Fijo, por puntos o seno; gira alrededor de la *Bisagra* (0 = morro, 1 = borde de salida). |
| Su malla (avanzado) | Margen alrededor y detrás, en cuerdas del elemento. Vacío = automático. |

- **Fila 1 = principal**:
  - es la referencia (morro en 0, cuerda 1);
  - su malla C es el dominio entero: 8 c alrededor y 18 detrás;
  - no se mueve.
- **Cada fila más** lleva su propia malla C encima de la del principal: 1 c suya alrededor y 1.5 detrás.
- **Un .dat ya colocado** respecto al principal (como el flap del NLR 7301) se usa tal cual con x = y = 0,
  cuerda 1 y calado 0.

### Movimiento

- **Por puntos**: `t:ángulo, t:ángulo, ...`, con t en c/U y el giro en grados respecto a lo dibujado.
  Entre dos puntos pasa con una rampa coseno, con velocidad cero en cada punto. Ejemplo DRS:
  `0:0, 15:0, 25:25, 40:25, 50:0` (cerrado, abre 25°, abierto, cierra).
- **Seno**: amplitud, periodo y cuándo empieza.
- La vista previa dibuja cada elemento en sus giros extremos, en línea discontinua.
- ↺ en *Duración* la ajusta al movimiento: el último punto más 15 c/U, o 3 periodos.

### Vista previa y reglas

La vista previa se actualiza sola al cambiar la lista:

- la malla del principal, en gris;
- las de los elementos, en verde;
- los giros extremos, en discontinua.

La calidad avisa de mallas que no valen y de mallas de elementos que **se solapan**, y da error si
un perfil se mete dentro de otro.

- Las mallas pueden solaparse entre sí sin límite (slat y flap sobre el ala, alerón de 8 planos):
  cada celda la resuelve la malla con la pared más cerca, sea el principal u otro elemento.
- Geometrías con cove (bolsillo) o borde de salida muy romo pueden no mallar en C: cerrar el borde de
  salida y sellar el cove (ejemplo: `validacion/v28_30p30n/extraer_geometria.py`).
- **Alfa** gira todo el conjunto alrededor del morro del principal (+ = morro arriba). Sin movimiento,
  una lista de α es una polar en las dos GPUs.
- Con movimiento no hay barridos y la parada por fuerzas va a 0.
- Las mallas se generan solas con la *Finura* común. La 1.ª celda sale del Re de cada elemento (y⁺ < 1).

### Resultados

- `Cl` y `Cd` del conjunto, y `Cl_eN` / `Cd_eN` de cada elemento (`e1` = principal; `nombres` dice cuál
  es cuál).
- `Cm_bisagra_eN` de cada elemento que se mueve.
- `y_mas_eN` de cada malla.

### Ejemplos (cargan la lista; todo se puede editar después)

- *DRS que abre y cierra (v22)*: NACA 6412 + 4412 invertidos, Re 1.5e6. La geometría de v22 escrita en
  x, y y calado.
- *NLR 7301 + flap (v24)*: dos .dat colocados, Re 2.51e6, α 6°. Bit a bit igual que la validación v24.
- *Flap que oscila ±5°*.

## Compresible (`compresible`)

M ≥ 0.2, subsónico a supersónico, estacionario (pseudo-tiempo implícito).

- *Modelo*:
  - **Euler**: sin viscosidad, perfil afilado, 1.ª celda 8e-5.
  - **Laminar** (Navier-Stokes).
  - **SA** (RANS).
- *Mach*: una lista = barrido.
- Malla: dominio **100 c** con ↺.
- Numérica: CFL 200 y 8 barridos. Son los valores validados; no tocarlos.
- Para cuando Cl y Cd se quedan quietos en 3 comprobaciones. El residuo puede no bajar de 1e-5 (el
  remanso cicla) aunque las fuerzas ya estén fijas.
- Deja `pared.npz` (Cp, Cf, y⁺) y `figuras/cp_pared.png`.
- Ejemplos:
  - NACA 0012 a M 0.8, α 1.25, Euler (AGARD).
  - M 0.75 Re 6e6 SA.
  - Cilindro supersónico a M 2.

## Compresible móvil (`compresible_movil`)

- **Cabeceo** (seno o rampa):
  - Primero calcula el estacionario en α inicial y después avanza en tiempo dual (BDF2 con iteraciones
    internas).
  - *Pasos por ciclo*: 1000 (CT5 validado).
  - Resultado: bucles Cl-α y Cm-α. Malla C.
- **Aceleración** de *Mach* a *Mach al acabar*:
  - **cuasi-estacionario**: una solución estacionaria por cada punto de la rejilla de Mach.
  - **transitorio**: M(t) lineal en *Duración de la aceleración*. Incluye la masa añadida, así que el Cd
    del transitorio es mayor que el cuasi.
  - Deja `fotogramas/` y `figuras/fuerzas_mach.png`.
- Ejemplos:
  - CT5: NACA 0012 a M 0.755, 0.016 ± 2.51°, k 0.0814 (v23).
  - Aceleración M 0.5 → 2 (v21).

## Optimización GA (`optimizacion`)

Algoritmo genético sobre la forma del perfil. Maximiza el L/D medio en los *ángulos* pedidos; cada
individuo es un caso incompresible con Re_Gamma.

- *Perfil base*: un perfil con borde de salida. No sirven cilindros ni coches.
- *Población* × *ángulos* = simulaciones por generación. Con 8 huecos en 2 GPUs, ~0.8 h por generación
  de 12 individuos a 1 ángulo.
- Para por *paciencia*: N generaciones sin mejorar más que *tolerancia de mejora*. *Parar* deja acabar
  las simulaciones en curso; relanzar la misma carpeta continúa la campaña.
- Deja `ga/mejor.dat`, `ga/evaluaciones.jsonl` y `figuras/perfiles.png`.
- **Verifica el ganador** en *Incompresible* con malla de exactitud antes de citarlo.

## Agentes de IA y línea de órdenes

```bash
PYTHONPATH=. .venv/bin/python -m estudio describir multielemento          # esquema con ayudas y rangos
PYTHONPATH=. .venv/bin/python -m estudio sugerir compresible -p re=6e6     # valores del protocolo
PYTHONPATH=. .venv/bin/python -m estudio lanzar incompresible -p alfa='[0,4,8]' --nombre polar
PYTHONPATH=. .venv/bin/python -m estudio estado <id>
```

El servidor MCP (`.mcp.json`) ofrece las mismas órdenes como herramientas. Para añadir un estudio nuevo,
ver `docs/MODULOS.md`.
