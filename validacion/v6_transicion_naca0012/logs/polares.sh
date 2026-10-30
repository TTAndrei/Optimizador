#!/bin/bash
cd /home/ttandrei/Proyectos/Optimizador/Optimizador
echo "=== polar SA $(date +%H:%M:%S) ==="
PYTHONPATH=. .venv/bin/python scripts/polar_curvo.py --modelo none
echo "=== polar gamma-Retheta Tu=0.070 $(date +%H:%M:%S) ==="
PYTHONPATH=. .venv/bin/python scripts/polar_curvo.py --modelo gamma_retheta --tu 0.070
echo "=== comparar polares $(date +%H:%M:%S) ==="
PYTHONPATH=. .venv/bin/python scripts/polar_curvo.py --comparar none gamma_retheta_tu0.070
