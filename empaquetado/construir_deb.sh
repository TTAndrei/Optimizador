#!/bin/bash
# Construye estudio_<version>_all.deb: codigo en /opt/estudio, Python y Qt del sistema.
# GPU (cupy) no esta en apt: `pip install --user --break-system-packages cupy-cuda12x` o ESTUDIO_PY=<venv>/bin/python.
set -euo pipefail
cd "$(dirname "$0")/.."
VERSION=${1:-1.0.0}
D=$(mktemp -d)
trap 'rm -rf "$D"' EXIT
O=$D/opt/estudio
mkdir -p "$O/validacion/v22_drs" "$O/docs" "$D/usr/bin" "$D/usr/share/applications" "$D/DEBIAN"
cp -r estudio curvo ga profiles cuerpos "$O/"
cp validacion/v22_drs/drs.py "$O/validacion/v22_drs/"
cp docs/ESTUDIOS.md docs/MODULOS.md "$O/docs/"
find "$O" -name __pycache__ -prune -exec rm -rf {} +

cat > "$D/usr/bin/estudio" <<'SH'
#!/bin/sh
# Sin argumentos abre la GUI; con argumentos es la CLI (estudio --help). Runs en ~/.local/share/estudio.
export PYTHONPATH=/opt/estudio${PYTHONPATH:+:$PYTHONPATH}
export ESTUDIO_RUNS=${ESTUDIO_RUNS:-${XDG_DATA_HOME:-$HOME/.local/share}/estudio/runs}
exec "${ESTUDIO_PY:-/usr/bin/python3}" -m estudio "$@"
SH
cat > "$D/usr/bin/estudio-mcp" <<'SH'
#!/bin/sh
export PYTHONPATH=/opt/estudio${PYTHONPATH:+:$PYTHONPATH}
export ESTUDIO_RUNS=${ESTUDIO_RUNS:-${XDG_DATA_HOME:-$HOME/.local/share}/estudio/runs}
exec "${ESTUDIO_PY:-/usr/bin/python3}" -m estudio.mcp_servidor "$@"
SH
chmod 755 "$D/usr/bin/estudio" "$D/usr/bin/estudio-mcp"

cat > "$D/usr/share/applications/estudio.desktop" <<'DT'
[Desktop Entry]
Type=Application
Name=Estudio
Comment=Simulador CFD: mallado, incompresible, compresible y optimizacion
Exec=estudio
Icon=applications-science
Terminal=false
Categories=Science;Physics;Engineering;
DT

cat > "$D/DEBIAN/control" <<CT
Package: estudio
Version: $VERSION
Architecture: all
Maintainer: TTAndrei
Depends: python3 (>= 3.12), python3-pyqt6, python3-pyqtgraph, python3-numpy, python3-scipy, python3-matplotlib
Suggests: nvidia-cuda-toolkit
Description: Estudio, simulador CFD 2D sobre malla curvilinea
 GUI Qt, CLI JSON (estudio --help) y servidor MCP (estudio-mcp) sobre el solver curvo:
 mallado C/O/suelo, incompresible SA/Re_Gamma, cabeceo y pared activa, compresible
 Euler/NS/SA con cabeceo y aceleracion, y optimizacion GA. GPU con cupy (pip).
CT
mkdir -p dist
dpkg-deb --root-owner-group --build "$D" "dist/estudio_${VERSION}_all.deb"
