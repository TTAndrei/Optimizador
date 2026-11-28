"""Evaluador rapido: Hess-Smith + capa limite integral, sin malla ni LES.

    Cl: invisico con condicion de Kutta (panel_cp_inviscid).
    Cd: viscoso de Squire-Young sobre la capa limite integral (Thwaites/Michel/Head).
    Sin resistencia de presion: el Cd de separacion no aparece.
"""
import os
import sys

import numpy as np

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(RAIZ, "archivo", "Sim_Cartesiano"))
import bl_correction as B  # noqa: E402


def evaluar(px, py, alfa_deg, re, n_paneles=100):
    """px, py en orden Selig (TE extradós -> LE -> TE intradós), cuerda unidad."""
    i = int(np.argmin(px))
    xu, yu = px[:i + 1][::-1], py[:i + 1][::-1]
    xl, yl = px[i:], py[i:]
    a = np.radians(alfa_deg)
    x, cpu, cpl = B.panel_cp_inviscid(xu, yu, xl, yl, a, n_paneles)
    cl = B.cl_from_delta_cp(x, cpu, cpl, a)
    nu = 1.0 / re                      # U_inf = 1, cuerda = 1
    ue_u = np.sqrt(np.maximum(1.0 - cpu, 1e-6))
    ue_l = np.sqrt(np.maximum(1.0 - cpl, 1e-6))
    bl_u = B.integrate_bl(x, ue_u, nu, re)
    bl_l = B.integrate_bl(x, ue_l, nu, re)
    cd_u, reg_u, _ = B._cd_visc_surface(bl_u, x, ue_u, 1.0, 1.0)
    cd_l, reg_l, _ = B._cd_visc_surface(bl_l, x, ue_l, 1.0, 1.0)
    cd = cd_u + cd_l
    # separacion masiva: _cd_visc_surface pone Cd_visc=0 (pensado para Cd_p de la CFD);
    # sin ese termino el Cd queda subestimado y el GA lo explota (L/D ~360)
    valido = "sep_masiva" not in (reg_u, reg_l) and cd > 0
    return dict(cl=cl, cd=cd, ld=cl / cd if valido else float("nan"),
                regimen=(reg_u, reg_l), x_tr=(bl_u["trans_idx"], bl_l["trans_idx"]))


if __name__ == "__main__":
    import time
    from curvo import malla as M
    px, py = M.leer_dat(os.path.join(RAIZ, "profiles/NACA_0012"))
    for alfa in [0.0, 4.0]:
        t = time.time()
        r = evaluar(px, py, alfa, 1e5)
        print("alfa %.1f  Cl %.4f  Cd %.5f  L/D %.2f  %s  %.4f s" % (
            alfa, r["cl"], r["cd"], r["ld"], r["regimen"], time.time() - t))
