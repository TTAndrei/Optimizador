# Validación 7 — mallado del borde de salida recto (base plana real)

**Pregunta**: por qué la malla C solo funcionaba con TE en punta, si se puede mallar la
base plana real y si merece la pena. **Respuesta corta**: sí se puede, en monobloque,
hasta un gap de 0.6 % de cuerda. Es `malla.BASE_RECTA`, activo por defecto.

## Contenido

| fichero | qué es |
|---|---|
| `uiuc/` | base de coordenadas UIUC completa (1673 `.dat`, formato Selig), descargada el 2026-10-16 de `m-selig.ae.illinois.edu/ads/coord_seligFmt/` |
| `bateria_base.json` | batería **antes** del cambio: `recto` = marcha sola con `cola_te=0`; `cola` = `cola_te=4` |
| `bateria_recta.json` | batería **después**: `recto` = `base_recta=True` (con vuelta a la cola por encima de `GAP_RECTA_MAX`); `cola` = `base_recta=False` |
| `correr.py` | corrida del solver (caso de v6, SA puro) con `recta` o `cola` |
| `fuerzas/` | las corridas del solver: NACA_0012 real y AG24, recta y cola |

```bash
PYTHONPATH=. .venv/bin/python scripts/bateria_mallas.py --etiqueta recta   # ~3 min, 12 procesos
PYTHONPATH=. .venv/bin/python validacion/v7_mallado_te_recto/correr.py <carpeta> NACA_0012 recta
```

La batería son 6888 perfiles: UIUC (1663 legibles, 10 descartados por multielemento),
historial del GA (5044), NACA 4 y 5 dígitos generados (162: espesor 6–21 %, camber 0–6 %,
gap 0 a 1e-2) y los 9 del repo. Cada uno se normaliza (LE en el origen, TE en (1, 0)).

## Por qué solo funcionaba en punta

Colgar el corte de estela del punto medio de la base plana deja, **a cada lado**, una
esquina en la que el fluido tiene 90° **cóncavos**: las líneas η que salen de la base (+x)
y las del corte (−y) convergen. La marcha hiperbólica es inestable ahí. Medido en AG24, el
primer nodo de la base cruza el corte en j=5.

Dos cosas lo agravaban y no se veían:

1. **Salto de espaciado ×25 en la esquina**: la estela arrancaba con `ds_te` (el espaciado
   de superficie, 2e-3) y la base iba a 0.8e-4. La diferencia centrada de r_ξ en la
   esquina queda dominada por la estela, y la normal apunta casi a −y.
2. **`calidad()` no veía las pajaritas**: J es el área con signo del cuadrilátero, y una
   celda cruzada puede tenerla positiva. Con volumen escalado en la esquina la columna
   atravesaba el **cuerpo** con J>0 en todas las celdas. Ahora `calidad()` cuenta con
   `jacobiano_de_esquina` (los cuatro triángulos). De paso destapó **274 mallas
   "válidas" del GA con pajaritas en el morro** (cuyos perfiles tienen un pico en el LE;
   fuera de alcance).

## Lo que no funciona (medido, para no repetirlo)

| intento | resultado |
|---|---|
| disipación reforzada en ventana alrededor de la base | ort 22→36°, J≤0 sigue en 27/27 |
| bisectriz forzada en el nodo de esquina | pliega (18–70 celdas) |
| relajar el nodo hacia la bisectriz o hacia la media de vecinos | pliega |
| volumen escalado 1/sin(θ/2) | J>0, pero son pajaritas a través del cuerpo |
| disipación consistente con el ángulo | la esquina se pasa ×5 |
| Winslow local sobre la marcha plegada | quedan pajaritas, esquina convexa a 3° |
| más nodos en la base (`N_BASE_MAX` 64) | peor: el andamio se estropea |
| soltar j=1 en la esquina convexa | ortogonalidad de pared 1–12° |
| soltar j=1 en el corte de estela | ortogonalidad del corte ~20° |

## Lo que funciona

Andamio con cola (estela a `K_ESTELA_BASE`=4 × ds_base, base a `PASO_BASE`=3 × dn) +
parche de `L_PARCHE`=4 gaps con j=0 = base real, j=1 = desplazamiento normal exacto
(dn del plan, y⁺ intacto), interior por Winslow (P de j=0, Q del andamio) y
reespaciado de columnas con la distribución del andamio. Detalle en el docstring de
`malla.BASE_RECTA`.

Mallas válidas sobre los romos de UIUC + NACA + repo (733), por gap relativo:

| gap / c | n | **base recta** | cola |
|---|---|---|---|
| < 1e-3 | 147 | **92.5 %** | 82.3 % |
| 1e-3 – 3e-3 | 241 | **99.2 %** | 93.4 % |
| 3e-3 – 6e-3 | 216 | 95.4 % | 98.1 % |
| > 6e-3 (vuelve a la cola) | 128 | 78.9 % | 78.9 % |

Totales: NACA romos **98.5 %** (cola 88.9 %), UIUC romos **91.8 %** (cola 90.1 %). Los
TE en punta salen **idénticos bit a bit** (test). NACA_0012 romo sigue siendo espejo
exacto (3.9e-13), así que Cl = 0 a α = 0 sigue siendo exacto.

**Precio**, todo como aviso, nada bloquea:
- las 4 celdas de esquina a ~45° (cóncava) y 43–90° (convexa): es el límite de una malla
  monobloque. `calidad()` las da aparte (`ortogonalidad_esquina_te`) y el bloqueante de
  30° las sigue viendo;
- crecimiento normal ~1.4 en la columna de estela junto al punto medio de la base;
- oblicuidad p99 > 0.30 en la mitad de las mallas (zona de giro detrás de la base).

**Por encima de gap 6e-3** la oblicuidad del parche pasa del bloqueante (0.60) y ningún
ajuste la baja (barridos de K_ESTELA_BASE, PASO_BASE, N_BASE_MAX_RECTA y L_PARCHE: mediana
0.65–0.80). Ahí `generar_c` vuelve a la cola y lo dice en `info["te_modelo"]`. Para mallar
bases más gruesas hace falta multibloque (bloque H detrás de la base).

## Efecto en las fuerzas

Caso de v6 con SA puro (α = 5°, Re = 1e5, dt = 2.5e-3, t* = 20, float32), media de la
ventana t* ∈ [15, 20]. La oscilación en la ventana es ≤ 8e-4 en Cl y ≤ 7e-5 en Cd.

**Ojo con la normalización**: `fuerzas` toma la cuerda de la pared, **con la cola**
(NACA_0012 1.0096, AG24 1.0039). Las filas "cola, cuerda real" reescalan Cl y Cd a la
cuerda del perfil, que es la comparación física.

| perfil | malla | Cl | Cd | Cd_p | Cd_v | Cm |
|---|---|---|---|---|---|---|
| NACA_0012 (gap 0.24 %) | **recta** | **0.4862** | **0.01941** | 0.00806 | 0.01135 | −0.0053 |
| | cola | 0.4649 | 0.01913 | 0.00782 | 0.01131 | −0.0102 |
| | cola, cuerda real | 0.4693 (**−3.5 %**) | 0.01931 (−0.5 %) | 0.00790 (−2.0 %) | 0.01142 | |
| AG24 (gap 0.10 %) | **recta** | **0.7917** | **0.01989** | 0.00833 | 0.01156 | 0.0586 |
| | cola | 0.7803 | 0.01986 | 0.00827 | 0.01159 | 0.0556 |
| | cola, cuerda real | 0.7833 (**−1.1 %**) | 0.01994 (+0.2 %) | 0.00830 | 0.01163 | |

**Conclusión: el cambio merece la pena.** La cola no es inocua: le quita al Cl entre un
1.1 % y un 3.5 %, **y el sesgo crece con el gap** (la cola mide 4 gaps). Un optimizador
con cola habría visto un castigo artificial al TE grueso. 3.5 % es del orden del error de
malla citable del Cl (GCI 1–4 %), así que tampoco se puede despreciar como ruido. El Cd
apenas se mueve (≤ 0.5 %), y el Cm sí cambia mucho (×2 en NACA_0012), porque el TE es
donde más brazo tiene.

Coste: ninguno en el solver (17.85 it/s con base recta frente a 17.68 de v6). La malla
tarda 0.15–0.25 s en vez de 0.04 s.
