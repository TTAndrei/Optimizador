# Resultados — solver curvo 2D (estado 2026-11-26)

Todo con el SA corregido (estacionario independiente del dt) y `dt_rc` fijo. Detalle y scripts en
`validacion/vNN_*/README.md`. Las figuras de esta carpeta son copias.

## Validación frente a referencias externas

| caso | qué se mide | curvo | referencia | error | ¿citable? | figura |
|---|---|---|---|---|---|---|
| NACA 0012 Re 6e6, SA (v25) | Cl α 0-15 | 0.216 … 1.508 | Ladson (exp.) | < 1 % | sí | `v25_naca0012_re6e6_polar.png` |
| | Cl α 10 / 15 | 1.0585 / 1.5077 | CFL3D-SA (TMR) | −3.0 % / −2.5 % | sí | |
| | Cd α 0 | 0.00823 | CFL3D-SA 0.00819 | +0.5 % | sí | |
| | Cd α 10 / 15 | 0.01474 / 0.02518 | CFL3D-SA 0.01231 / 0.02124 | +20 % / +19 % | **no** (abierto) | |
| | Cp α 0, 10, 15 | | Gregory, CFL3D | calcado | sí | `v25_naca0012_re6e6_cp.png` |
| NLR 7301 + flap (v24) | Cl α 6 / 13.1 | 2.378 / 3.129 | AR-303 (sin Cl numérico) | — | Cl de malla sí (0.1 %) | |
| | Cp ala / flap | | AR-303 Fig. 2 digitalizada | mediana |ΔCp| 0.06 / 0.01-0.04 | sí | `v24_nlr7301_cp.png` |
| 30P30N 3 elementos (v28) | Cl α 5.5 / 9.5 / 14 | 2.643 / 3.092 / 3.584 | RANS SA APC-IV 2.877 / 3.331 / 3.777 | −8 / −7 / −5 % | malla sí (GCI 0.7 %); el déficit no está explicado | `validacion/v28_30p30n/cp.png` |
| NACA 0012 Re 1e5 γ-Reθ (v6) | α 4: Cl, Cd, L/D | 0.510, 0.0165, 31.0 | XFOIL Ncrit 9: 0.537, 0.0152, 35.3 | −5 %, +8 %, −12 % | tendencias | `v6_polar_re1e5_xfoil.png` |
| CT5 cabeceo, URANS-SA (v23) | Cl máx / mín | 0.328 / −0.322 | Landon 0.370 / −0.319 | −11 % / +0.8 % | sí (RANS Kaul ±0.34: 3-4 %) | `v23_ct5_bucles.png` |
| CT5 cabeceo, Euler (v23) | Cl máx / mín | 0.363 / −0.356 | Landon | −1.8 % / +11 % | sí | |
| RAE 2822 caso 6, SA (v20) | Cl, Cd | | exp. | −3 %, +0.4 % | sí | `v20_rae2822_cp.png` |
| Placa SA M2 (v20) | Cf | | van Driest II | −2.9 % | sí | `v20_placa_m2.png` |
| NACA 0012 M 0.85, Euler (v18) | Cp, choque | | Pulliam | = | sí | `v18_naca0012_m085_cp.png` |
| Cilindro Re 100 (v19) | St | | exp. | −1.2 % | sí | `v19_cilindro_re100.png` |

## Verificación interna

| caso | resultado | figura |
|---|---|---|
| DRS dt frente a dt/2, con `dt_rc` (v22) | ΔCl 0.12 %, ΔCd 0.04 % (antes 0.37 % y 0.33 %) | `v22_drs_historia.png` |
| DRS cerrado / abierto 25° (v22) | Cl −3.82 / −1.79, Cd 0.077 / 0.027; malla ~1 % en Cl | `v22_drs_historia.png` |
| GA re-evaluado (v26) | 16 individuos, Spearman 0.997, el mismo ganador (+71 % de L/D sobre la base): **no hace falta repetir la campaña** | `v26_ga_ranking.png` |
| 3D extruido periódico frente a 2D (v30) | ΔCl 0.04 %, ΔCd 0.05 % a t* = 5 | |
| 3D quimera: esfera Re 100 (v31) | Cd 1.092 frente a 1.087 de Clift (+0.5 %) | |
| 3D ala AR 6 NACA 0012, Re 1e6, α 5 (v32) | CL 0.368 / 0.357 (malla base / fina); línea sustentadora 0.379–0.385 (−3 a −7 %); punta sin convergir | `validacion/v32_ala_ar6/cortes.png` |
| 3D ala + caja de refino en la punta (v34) | CL 0.3669 → 0.3538 → 0.3515; −8.5 % frente a la línea sustentadora con malla convergida | `validacion/v34_refino_ala/r2/vistas/` |
| 3D esfera + caja de estela (v35) | Cd 1.0915 (−0.1 % frente a sin caja; Clift +0.4 %) | `validacion/v35_esfera_refino/r1/vistas/` |
| 3D ala con Re_Gamma (v36) | CDv −47 % frente a SA; transición en el extradós a x/c ≈ 0.3 | `validacion/v36_ala_regamma/r1/vistas/gamma.png` |
| 3D dron, Re 2e5, α 4 (v33) | CL 0.264, CD 0.0253, por pieza; estable | `validacion/v33_dron/cortes.png` |
| Polares Re 1e5 SA viejo → nuevo (v6) | cambio < 0.5 % (γ-Reθ α 10: Cd +4 %); ahora convergen los 12 puntos | |
| CT5 SA: malla, dt e internas (v23) | < 0.3 % en Cl | |
| Re 6e6: malla 27k/56k/119k (v25) | Cl convergido; Cd al 1 % | |
| dt local (v27) | **diverge** con factor ≥ 4 a Re 1e5 y 6e6 → apagado | |
| Aceleración M 0.5 → 2 (v21) | cuasi-estacionario y transitorio | `v21_aceleracion_cl_cd_mach.png` |
| NACA 0012 Re 1e5 α 5, y⁺ (v1) | Cp y y⁺ de pared | `v1_naca0012_re1e5_cp_ymas.png` |

## Abiertos

- Cd a Re 6e6 con α > 0: +20 % frente a CFL3D. No es la malla ni el dt; se sospecha del lejano o del Cd de presión.
- Cl máx de CT5: el SA da un bucle simétrico y el ensayo no lo es.
- dt local: inestable; haría falta un dt de proyección por celda.
- Re > 1e8: aparcado.
- Ala 3D (v34): CL −8.5 % frente a la línea sustentadora con la punta ya convergida en malla.
- Torbellino de punta 3D difuso: falta SA-R.

## Fuentes de datos externos

- NASA TMR, NACA 0012: tmbwg.github.io/turbmodels (Ladson, Gregory, CFL3D-SA).
- NLR 7301: AGARD AR-303 Vol. II caso A9 (copia en abbottaerospace.com); geometría de NPARC/WIND
  `nlrflap` (grc.nasa.gov/www/wind/valid/nlrflap).
- CT5: Landon (AGARD R-702), en `validacion/v23_cabeceo_compresible/referencia_landon.json`.
- XFOIL: `validacion/datos/`.
