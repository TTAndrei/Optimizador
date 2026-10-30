#!/bin/bash
# Cola nocturna. Arranca cuando termine polares.sh (pid pasado por $1).
set -u
cd /home/ttandrei/Proyectos/Optimizador/Optimizador
SP=/tmp/claude-1000/-home-ttandrei-Proyectos-Optimizador-Optimizador/a0629037-80d8-4d70-9dfd-fa69ccf7c8bd/scratchpad
V=validacion/v6_transicion_naca0012

while kill -0 "$1" 2>/dev/null; do sleep 30; done
echo "=== polares terminadas $(date +%H:%M:%S) ==="

# 1. Confirmacion larga: el criterio 4 (Cd_p +51 %) y el cambio de signo del Cm
#    fallan a t*=20. Antes de publicarlos como resultado hay que descartar que
#    sean transitorio. t*=40, mismo caso que gr_n5.
echo "=== gr_n5 a t*=40 $(date +%H:%M:%S) ==="
PYTHONPATH=. .venv/bin/python $V/correr.py "$V/gr_n5_t40" \
    transicion=gamma_retheta tu_inf=0.371 t_final=40.0 cada_campo=200 \
    > "$V/gr_n5_t40.log" 2>&1 && echo "OK gr_n5_t40" || echo "FALLO gr_n5_t40"
tail -5 "$V/gr_n5_t40.log"

# 2. Mismo para SA, para que la comparacion a t*=40 sea contra una base del
#    mismo tiempo fisico y no contra la de t*=20.
echo "=== sa a t*=40 $(date +%H:%M:%S) ==="
PYTHONPATH=. .venv/bin/python $V/correr.py "$V/sa_t40" \
    transicion=none tu_inf=0.371 t_final=40.0 cada_campo=200 \
    > "$V/sa_t40.log" 2>&1 && echo "OK sa_t40" || echo "FALLO sa_t40"
tail -5 "$V/sa_t40.log"

# 3. Resumen crudo de las dos colas, sin figuras: lo unico que hace falta para
#    decidir si el fallo del criterio 4 es fisica asentada o transitorio.
echo "=== colas $(date +%H:%M:%S) ==="
PYTHONPATH=. .venv/bin/python - <<'PY'
import numpy as np, os
V = "validacion/v6_transicion_naca0012"
for tag in ("sa", "sa_t40", "gr_n5", "gr_n5_t40"):
    f = os.path.join(V, tag, "historia.npz")
    if not os.path.isfile(f):
        print("%-10s (sin historia)" % tag); continue
    h = np.load(f); c = list(h["columnas"]); d = h["datos"]
    g = lambda n: d[-1][c.index(n)]
    print("%-10s t=%.1f Cl %.5f Cd %.6f Cd_p %.6f Cd_v %.6f Cm %+.6f"
          % (tag, g("t"), g("Cl_sup"), g("Cd"), g("Cd_p"), g("Cd_v"), g("Cm")))
    for n in ("Cl_sup", "Cd_p", "Cm"):
        s = d[:, c.index(n)]
        print("           %-7s ultimos 5: %s" % (n, np.round(s[-5:], 6)))
PY
echo "=== cola terminada $(date +%H:%M:%S) ==="
