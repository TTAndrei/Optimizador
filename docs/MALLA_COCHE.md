# Mallado de cuerpos romos (coche) — directrices

Prueba del 2026-11-20: silueta lateral de un Fiat 500 a tamaño real, en aire libre (sin suelo).
El solver de `curvo/` corre sobre la O desde 2026-11-20 (ver "Simular en O").

## Qué no funciona: malla C

`curvo.malla.generar_c` asume perfil. Con la base trasera del coche (19 % de la longitud):

- `BASE_RECTA` solo cubre bases de hasta `GAP_RECTA_MAX = 0.6 %` de cuerda; por encima cae al modelo
  "cola" y añade una cola afilada de `COLA_TE = 4` gaps = **75.6 % de la longitud**. Cuerpo inventado.
- La marcha se cruza en las zonas cóncavas (capó-parabrisas, cola): 20 celdas con J ≤ 0, ortogonalidad 42°.

No van en `profiles/`: `tests/test_ga.py` trata cada entrada como perfil base del GA. Cuerpos en `cuerpos/`.

Cualquier cuerpo con base gruesa (coche, camión, cilindro, perfil truncado) → **malla O**.

## Qué funciona: malla O (`curvo/malla_o.py`)

```bash
.venv/bin/python cuerpos/coches/fiat500.py                      # regenera el .dat
.venv/bin/python -m curvo.malla_o cuerpos/coches/fiat500.dat --dn-pared 1.8e-6 --figura DIR
```

Misma marcha hiperbólica que la C (ortogonalidad + volumen), con `xi` periódico y sistema cíclico
(`scipy.sparse`). Sin corte de estela. Salida `(M, N+1)`: la última columna repite la primera.
El agrupamiento sobre la superficie sale de la curvatura medida, sin focos a mano.

Resultado Fiat 500 (`dn = 1.8e-6 L`, 400 puntos, 8 L de radio): **BUENA**, 133×400 = 52 800 celdas,
ortogonalidad en pared 86.1°, p5 88.6°, crecimiento 1.126, oblicuidad p99 0.035, aspecto 107, J ≤ 0: 0,
div(u∞) 8e-16. Tarda 2 s.

Robustez medida (todas BUENA, 0 celdas invertidas):

| variante | celdas | ort. pared | oblic. p99 |
|---|---|---|---|
| dn 8.6e-6 (Re 1e6) | 47 200 | 86.1° | 0.035 |
| dn 1.8e-6 (Re 7e6), 256 pts | 33 792 | 84.2° | 0.055 |
| dn 1.8e-6, 600 pts | 79 200 | 87.3° | 0.025 |
| dn 1.4e-7 (Re 1e8) | 61 600 | 86.1° | 0.036 |
| dn 1.8e-6, radio 20 L | 56 000 | 86.1° | 0.034 |

## Directrices

1. **Tamaño real no es problema**: todo va en longitudes de coche. Lo que cambia es Re
   (Fiat 500 a 108 km/h: Re = 30·3.546/1.5e-5 ≈ 7e6) y por tanto `dn`. Un orden más de Re solo
   añade unas 10–20 capas.
2. **`dn_pared`**: interpolar en log-log `DN_POR_DECADA` de `curvo/malla.py` (checkout principal):
   Re 7e6 → 1.8e-6 L. Está calibrado sobre perfiles; **verificar y⁺ < 1 en la primera corrida**
   del coche (el pico de u_τ estará en el morro y en las esquinas del techo).
3. **Redondear las esquinas vivas** del contorno (aquí `R_ESQUINA = 25 mm`, convolución gaussiana
   periódica). Los coches reales las tienen redondeadas y una esquina viva deja la normal de la
   marcha indefinida.
4. **Contorno en orden Selig** (antihorario). `superficie_cerrada` lo invierte para que la normal
   apunte al fluido; un contorno en el otro sentido marcha hacia dentro.
5. **Estela pobre por diseño de la O**: las líneas radiales divergen detrás de la base. Tamaño de
   celda en la estela (|y − 0.2| < 0.2): 0.009 L en x = 1.1, 0.027 L en 1.5, **0.048 L en 2.0**,
   0.089 L en 3.0. La burbuja de recirculación de un coche mide ~1 L, así que a partir de ~0.5 L
   tras la base está mal resuelta. Para una estela fiable: más puntos en la base o malla C/H con
   bloque de estela.
6. **Rayo denso** desde la junta capó-parabrisas hacia el campo lejano: el agrupamiento por curvatura
   se propaga por las columnas. No es un error (aspecto ≤ 107), pero gasta celdas lejos.

## Simular en O

`Solver(X, Y, info)` con `info["topologia"] == "O"` (lo pone `generar_o`) activa:

- **Costura periódica en xi**: `oeste = este = PERIODICO` (`curvo/metrica.py`). La cara 0 (≡ N-1) acopla
  la celda nx-1 con la 0 vía `aW[:,0]` / `aE[:,-1]`, que en la C valen 0. Los kernels del multigrid leen
  el vecino con vuelta (`OW`/`OE`) y las líneas xi llevan la costura retrasada al término independiente,
  como el corte. La C sale **idéntica bit a bit** (CPU f64 y GPU f32, NACA 0012, 25 pasos SA).
- **Arco lejano partido por el signo de U∞·n**: entrada = velocidad y `nu_tilde` impuestas, p Neumann;
  salida = gradiente nulo, p = 0. Se codifica con un array por cara en `bc["norte"]` con NaN donde es
  gradiente nulo.
- Sin cabeceo ni transición γ-Reθ (Re_Gamma): `Solver` lanza error. Tampoco valen `lazo`/`circulacion`
  ni `delta_cp_te` de `fuerzas.py` (asumen corte y TE). `fuerzas()`/`coeficientes()` sí, referidos a la
  longitud del cuerpo.

Verificación (scripts y registros en `validacion/v11_malla_o/`):

| prueba | resultado | referencia |
|---|---|---|
| arranque potencial, cilindro | \|u\| máx pared 1.999, div 5e-12 | 2.0 |
| costura girada 10 columnas | \|Δu\| 2e-15, \|Δp\| 2e-14 | 0 (máquina) |
| cilindro Re 40, 192 pts, dn 2e-3, R = 20 D | Cd 1.548 estacionario | 1.50–1.59 |
| cilindro Re 100 | St 0.160, Cd 1.335, Cl ±0.35 | St 0.164–0.166, Cd 1.33–1.35 |
| Fiat 500 Re 7.1e6, SA, f64, 56k celdas | estable a t* = 40, y⁺ máx 0.83 | y⁺ < 1 |

Fiat 500 (t* 3–10, `dt_para_re`, `malla_para_re(7.1e6)` → dn 1.82e-6, 9 pasos/s en f64): Cd medio 0.278
y Cl medio −0.30 referidos a la **longitud**; con la altura (0.42 L) como referencia, Cd ≈ 0.66. Cl oscila
±0.45 por desprendimiento en la base: no es estacionario y t* = 10 no da una media convergida.
La divergencia relativa máxima (hasta 0.2) está en celdas de pared con flujo casi nulo; la absoluta es
1e-10 y el p99 3e-8, igual que en la C al mismo Re.

Media larga (`fiat_t40.log/.npz`, t* 10–40, historia cada 0.1 t*): **Cd 0.322, Cl −0.41** (longitud);
Cd ≈ 0.77 por altura. Mitades 10–25 / 25–40: Cd 0.3227 / 0.3213, Cl −0.407 / −0.415. Bloques de 5 t*:
Cd ±0.005, Cl ±0.05 → Cd fijado al 2 %, Cl al ~10 %. La media de t* 3–10 (0.278) era transitorio.
St = 0.67 por longitud (0.28 por altura), resolución ±0.03.

Suite completa (2026-11-21, `suite.log`): 230/231; el único fallo es `test_float32_da_la_misma_respuesta`,
que ya fallaba en HEAD sin la malla O.

Tests: `tests/test_malla_o.py` (malla de cilindro, arranque potencial, costura invariante).

## Pendiente

- **Suelo**: un coche a 115 mm del asfalto está dominado por el efecto suelo. Requiere suelo con pared
  móvil y otra topología (multibloque). Sin suelo, el Cl no es el de un coche real.
- **2D**: sin ruedas, pasos de rueda ni flujo lateral; el solver ya da Cd +25–40 % en cilindro.
  El Cd será tendencia, no valor citable.
- **Silueta aproximada**: cotas oficiales (3546 × 1488, batalla 2300, altura libre 115 mm), puntos
  intermedios a ojo. Para la forma real, blueprint SVG/DXF de pago (getoutlines, the-blueprints).
