r"""Validacion 7: que le hace la base recta del TE a las fuerzas.

El caso es el de v6 con SA puro (`transicion=none`, la referencia): alfa = 5,
Re = 1e5, dt = 2.5e-3, t* = 20, float32. La unica variable es la malla del TE:

    correr.py <carpeta> <perfil> recta    base plana real (BASE_RECTA)
    correr.py <carpeta> <perfil> cola     cola de cierre de 4 gaps (lo de antes)

Reutiliza `validacion/v6_transicion_naca0012/correr.py` entero; solo cambia
`malla.BASE_RECTA`, que `generar_c` lee en cada llamada.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                                "v6_transicion_naca0012"))
import correr as v6  # noqa: E402
from curvo import malla as M  # noqa: E402

if __name__ == "__main__":
    carpeta, perfil, modelo = sys.argv[1:4]
    M.BASE_RECTA = modelo == "recta"
    v6.main(carpeta, perfil=perfil, transicion="none")
