#!/bin/bash
# Corre una lista de comandos (uno por linea) repartidos en las dos GPUs.
#
#   scripts/paralelo.sh trabajos.txt          # 10 por GPU (con MPS)
#   POR_GPU=3 scripts/paralelo.sh trabajos.txt # sin MPS el optimo es 3
#
# Medido 2026-11-28 con CUDA Graph (malla de produccion, 37.5k celdas, Re_Gamma): con MPS
# 10+10 = 355 pasos/s (antes 4+4 = 80). La 3070 Ti (8 GB) se queda sin memoria con 16.
# MPS lo da el servicio de usuario cuda-mps.service; si esta parado, CUDA
# ignora la variable y corre normal.
# shortcut: reparto estatico (linea i -> hueco i % huecos); si los trabajos
# duran muy distinto, cambiar a una cola compartida.
set -u
cd "$(dirname "$0")/.."
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_MPS_PIPE_DIRECTORY=/run/user/$(id -u)/mps \
       PYTHONPATH=. OMP_NUM_THREADS=1
POR_GPU=${POR_GPU:-10}
HUECOS=$((2 * POR_GPU))
mapfile -t CMDS < <(grep -v '^\s*\(#\|$\)' "$1")
systemctl --user is-active -q cuda-mps.service || echo "aviso: cuda-mps.service parado, corre sin MPS" >&2

for h in $(seq 0 $((HUECOS - 1))); do
    (
        export CUDA_VISIBLE_DEVICES=$((h % 2))
        for ((i = h; i < ${#CMDS[@]}; i += HUECOS)); do
            echo "[gpu$CUDA_VISIBLE_DEVICES] ${CMDS[i]}" >&2
            bash -c "${CMDS[i]}"
        done
    ) &
done
wait
