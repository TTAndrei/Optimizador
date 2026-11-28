#!/bin/bash
# Cuasiestatico con SA a Re 1e5: el laminar a nu AIRE no tiene estatico asentado.
cd "$(dirname "$0")/../.."
export PYTHONPATH=.
D=validacion/v9_cabeceo
C="timeout 2700 .venv/bin/python scripts/cabeceo_curvo.py --turbulento --re 1e5 --dt 2.5e-3"
while kill -0 90779 2>/dev/null; do sleep 30; done  # PID de lanzar.sh
set -x
for a in 2 4 6; do
  $C --ley fijo --a0 $a --t-final 15 --pasos-max 6000 --salida $D/sa_estatico_a$a
done
$C --ley rampa --a0 0 --a1 6 --k 0.001 --t0 6 --t-final 60 --pasos-max 24000 \
   --polar archivo/resultados_polares_curvo/NACA_0012_sharp \
   --estaticos $D/sa_estatico_a2 $D/sa_estatico_a4 $D/sa_estatico_a6 --salida $D/sa_rampa_k0001
