#!/bin/bash
# Las cuatro corridas de v6, en serie (una GPU). Cada una a t*=20 fijo.
set -u
cd /home/ttandrei/Proyectos/Optimizador/Optimizador
V=validacion/v6_transicion_naca0012
run () {
  echo "=== $1 ($2 Tu=$3) $(date +%H:%M:%S) ==="
  PYTHONPATH=. .venv/bin/python $V/correr.py "$V/$1" transicion="$2" tu_inf="$3" \
      > "$V/$1.log" 2>&1 && echo "OK $1" || echo "FALLO $1"
  tail -4 "$V/$1.log"
}
run sa     none          0.371
run sabc   sa_bc         0.371
run gr_n5  gamma_retheta 0.371
run gr_n9  gamma_retheta 0.070
echo "=== campana terminada $(date +%H:%M:%S) ==="
