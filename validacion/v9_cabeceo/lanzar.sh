#!/bin/bash
# Corridas de aceptacion del cabeceo, en serie (GPU compartida), cada una con tope de 45 min.
cd "$(dirname "$0")/../.."
export PYTHONPATH=.
D=validacion/v9_cabeceo
P=archivo/resultados_polares_curvo/NACA_0012_sharp
C="timeout 2700 .venv/bin/python scripts/cabeceo_curvo.py"
set -x
# cuasiestatico: misma config que la polar guardada (laminar, nu AIRE, dt 2e-3)
for a in 2 4 6; do
  $C --ley fijo --a0 $a --t-final 20 --pasos-max 10000 --salida $D/estatico_a$a
done
$C --ley rampa --a0 0 --a1 6 --k 0.002 --t0 5 --t-final 33 --pasos-max 17000 \
   --polar $P --estaticos $D/estatico_a2 $D/estatico_a4 $D/estatico_a6 --salida $D/rampa_k0002
# dinamico: Re 1e5 + SA, en dos tramos
S="--ley seno --turbulento --re 1e5 --dt 2.5e-3 --a0 4 --A 2 --k 0.1 --t0 8 --salida $D/seno_k01"
$C $S --t-final 55 --pasos-max 19000
$C $S --t-final 103 --pasos-max 20000 --reanudar
# coste: mismo caso fijo y oscilando, alternados
for r in 1 2; do
  $C --ley fijo --turbulento --re 1e5 --dt 2.5e-3 --a0 4 --t-final 3 --salida $D/coste_fijo_$r
  $C --ley seno --turbulento --re 1e5 --dt 2.5e-3 --a0 4 --A 2 --k 0.1 --t-final 3 --salida $D/coste_seno_$r
done
