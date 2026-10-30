# v8 — límites geométricos y estructurales del GA (2026-10-16)

    PYTHONPATH=. .venv/bin/python validacion/v8_limites_ga/explorar.py           # paseo neutro
    PYTHONPATH=. .venv/bin/python validacion/v8_limites_ga/explorar.py --fino    # con presión a adelgazar
    PYTHONPATH=. .venv/bin/python validacion/v8_limites_ga/explorar.py D [--fino] # figura de extremos

Sin CFD, 16 s cada uno. Paseo de mutación desde los 9 perfiles de `profiles/`, 16 cadenas × 40
pasos con las sigmas del GA; se acepta el hijo si pasa `Base.validar`. `--fino` solo acepta si
además baja la inercia: es lo que hacía el GA del cartesiano, que acabó en cuerpos del 2 %.
El estado final se compara con la envolvente p1–p99 de **1642 perfiles UIUC**
(`uiuc_propiedades.json`) y 4 por base se mallan.

## Lo que dicen los UIUC

| magnitud | p1 | p5 | p50 | p95 | p99 |
|---|---|---|---|---|---|
| `I / t_max³` | 0.032 | 0.034 | 0.041 | 0.063 | 0.101 |
| `A / t_max` | 0.48 | 0.59 | 0.66 | 0.73 | 0.77 |
| `r_le / t_max²` | 0.29 | **0.385** | 0.81 | 1.75 | 3.09 |
| `r_le` [c] | 1.7e-3 | 3.5e-3 | 1.1e-2 | 3.3e-2 | 6.4e-2 |
| `t(0.05) / t_max` | **0.39** | 0.42 | 0.57 | 0.73 | 0.84 |
| inflexiones extradós ≤ 1 / ≤ 2 | | | 81 % / 91 % | | |
| inflexiones intradós ≤ 2 / ≤ 3 | | | 73 % / 84 % | | |

`I/t³` y `A/t` son casi constantes: **las restricciones de inercia y de área son, en la
práctica, un suelo de espesor máximo**, `t_max ≥ f_I^(1/3) · t_base`. La de 0.80 dejaba
adelgazar solo un 7 %. El área es redundante con la inercia y se quita.

## Dos fallos de la parametrización que salieron aquí

1. **Splines por 8 nodos libres ondulaban**: el paseo acababa con 4–5 inflexiones por cara
   (jorobas, cintura de avispa, morro en gancho con radio y t05 pasando). Se cambia a
   **Bernstein de grado 6**: disminuye la variación, `|dt| ≤ max|coef|` sin rebote, y ni con
   coeficientes alternos al tope de la caja produce una inflexión. El límite de inflexiones
   (`≤ 2` extradós, `≤ 3` intradós, o las del base) queda de guarda. Las sigmas suben ×2 porque
   la perturbación efectiva de Bernstein es ~0.4× la del coeficiente.
2. **El gap del TE no era su gen**: el factor `exp(dt(1))` multiplicaba también el gap del
   base. Ahora `t(1) = gap` exacto.

## Juegos probados (paseo con presión a adelgazar, `--fino`)

| juego | f_I / f_A / f_cajón | t/t_base p5–p50–p95 | fuera UIUC | malla |
|---|---|---|---|---|
| A (anterior) | 0.80 / 0.85 / 0.85 | 0.87–0.91–0.96 | 20 % | 36/36 |
| B | 0.60 / 0.70 / 0.70 | 0.76–0.83–0.90 | 17 % | 36/36 |
| C | 0.50 / – / 0.60 | 0.69–0.77–0.82 | 20 % | 36/36 |
| **D (elegido)** | **0.40 / – / 0.50** | **0.67–0.71–0.77** | 19 % | 36/36 |
| E sin estructura | – | 0.62–0.66–0.75 (la caja de genes) | 17 % | 36/36 |
| E sin guardas de morro | – | 0.62–0.66–0.75 | 23 %, **morro r/t² 0.21, t05 0.33** | 36/36 |

"Fuera UIUC" es casi todo camber negativo sobre bases simétricas (p1 del camber es 0), que no
es un perfil imposible. En el paseo neutro, todos los juegos: aceptación 85–94 %, espesor
0.8–1.3× el base, camber ±0.018 c en 40 pasos, 36/36 mallan.

## Límites que quedan (`ga.geometria.LIMITES`)

| límite | valor | por qué |
|---|---|---|
| inercia | ≥ 0.40 I_base | t_max ≳ 0.74 t_base (AG24 8.4 % → 6.2 %): arriesgado, no absurdo |
| área | — | redundante con la inercia |
| cajón x∈[0.15, 0.65] | t(x) ≥ 0.50 t_base(x) | contra el pellizco local; casi nunca manda |
| gap TE | 0.25–0.54 % c | fabricable / base recta del mallador |
| r_le | ≥ min(2e-3, base) | mallable |
| **r_le / t_max²** | ≥ min(**0.38**, base) | **morro romo**: p5 UIUC, más estricto que p1 a propósito |
| **t(0.05) / t_max** | ≥ min(**0.39**, base) | sin cuña detrás de la punta (p1 UIUC) |
| inflexiones | ≤ 2 sup / ≤ 3 inf, o las del base | guarda de ondulación |
| caja de genes | dt ∈ [−0.5, 0.5] (×0.61–1.65), dc ±0.03 c | máximos: el arrastre castiga lo grueso, no hace falta tope estructural |

Los de morro van con `min(umbral, el del base)`: el base es aceptable por definición (el
`NACA_0012` de 33 puntos tiene r/t² = 0.33).
