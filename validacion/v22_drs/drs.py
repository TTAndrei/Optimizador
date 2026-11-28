"""DRS 2D: aleron trasero de dos elementos (principal + flap) con el flap que abre y cierra.

Quimera con el flap como componente que gira (`curvo/chimera.py`). Incompresible, SA
(totalmente turbulento), Re por la cuerda del principal; coeficientes referidos a esa cuerda,
ejes del viento (x aguas abajo, Cl > 0 hacia arriba: el aleron da Cl < 0, carga).

    PYTHONPATH=. python validacion/v22_drs/drs.py SALIDA [--nivel 1] [--delta 0] [--mover]
        [--dt 2.5e-3] [--t_fin 40] [--foto 0.1] [--umbral 0.05] [--meseta 15] [--solo_malla]
        [--geo validacion/v24_nlr7301/geo.json] [--alfa 6]

Sin `--mover`: estatico con el flap girado `--delta` grados (malla del flap cerrada girada
como solido rigido: la misma que ve la corrida movil), parada por fuerzas (tol 1e-3, min_t 15).
Con `--mover`: cerrado T0, abre en TA (rampa coseno), abierto T1, cierra en TA, cerrado T2.

Escribe en SALIDA: historia.json (t, delta, Cl/Cd/Cm de cada elemento y total, momento de
bisagra), malla.npz, f_XXXX.npz (fotogramas float16 para `scripts/video_drs.py`),
estadisticas.json (coste) y resultados.json (medias finales, y+, desequilibrio).
"""
import argparse
import json
import os
import subprocess
import sys
import time

import cupy as cp
import numpy as np

RAIZ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(RAIZ, "scripts"))
from bateria_mallas import naca  # noqa: E402

from curvo import fuerzas as fz  # noqa: E402
from curvo import malla as M  # noqa: E402
from curvo.cabeceo import rampa  # noqa: E402
from curvo.chimera import Chimera, a_fondo, girar  # noqa: E402
from curvo.convergencia import ParadaFuerzas  # noqa: E402
from curvo.proyeccion import _host  # noqa: E402
from curvo.solver import Solver  # noqa: E402

# geometria (orientacion normal, sustentando; al final se invierte en y)
GEO = dict(re=1.5e6, principal="6412", flap="4412", cf=0.45, alfa=4.0, deflexion=30.0,
           hueco=0.015, solape=0.01, pivote=0.95, abre=25.0)
SECUENCIA = dict(T0=15.0, TA=10.0, T1=15.0, T2=15.0)
VENTANA = (-0.4, 2.2, -1.0, 0.6)


def geometria(g=GEO):
    """Principal y flap cerrados (invertidos: carga hacia abajo) y el pivote del flap.

    Con `g["dat"] = (principal, flap)`: dos .dat Selig ya colocados (p. ej. NLR 7301 + flap),
    sin hueco/solape/deflexion ni inversion; solo se aplica `alfa`. Pivote = morro del flap.
    """
    if g.get("dat"):
        (mx, my), (fx, fy) = (M.leer_dat(os.path.join(RAIZ, r)) for r in g["dat"])
        a = np.radians(g["alfa"])
        rot = lambda x, y: (x * np.cos(a) + y * np.sin(a), -x * np.sin(a) + y * np.cos(a))  # noqa: E731
        (mx, my), (fx, fy) = rot(mx, my), rot(fx, fy)
        k = _morro(fx, fy)
        return (mx, my), (fx, fy), (float(fx[k]), float(fy[k]))
    mx, my = naca(g["principal"], 0.0)
    fx, fy = naca(g["flap"], 0.0)
    d = np.radians(g["deflexion"])
    fx, fy = g["cf"] * (fx * np.cos(d) + fy * np.sin(d)), g["cf"] * (-fx * np.sin(d) + fy * np.cos(d))
    te = np.array([mx[0], my[0]])

    def hueco(h):
        return np.hypot(fx + 1 - g["solape"] - te[0], fy - h - te[1]).min()
    lo, hi = 0.0, 0.5                       # el flap baja hasta que el hueco es el pedido
    for _ in range(60):
        h = 0.5 * (lo + hi)
        lo, hi = (lo, h) if hueco(h) > g["hueco"] else (h, hi)
    fx, fy = fx + 1 - g["solape"], fy - h
    piv = np.array([1 - g["solape"], -h]) + g["pivote"] * g["cf"] * np.array([np.cos(d), -np.sin(d)])
    a = np.radians(g["alfa"])               # incidencia: borde de ataque arriba (giro horario)
    rot = lambda x, y: (x * np.cos(a) + y * np.sin(a), -x * np.sin(a) + y * np.cos(a))  # noqa: E731
    (mx, my), (fx, fy), piv = rot(mx, my), rot(fx, fy), np.array(rot(*piv))
    # invertido: y -> -y y el contorno vuelve a antihorario
    return (mx[::-1], -my[::-1]), (fx[::-1], -fy[::-1]), (float(piv[0]), float(-piv[1]))


def _morro(x, y):
    """Indice del punto mas lejano al borde de salida (punto medio de los extremos)."""
    return int(np.argmax(np.hypot(x - 0.5 * (x[0] + x[-1]), y - 0.5 * (y[0] + y[-1]))))


def mallas(nivel=1.0, g=GEO):
    """Fondo (C del principal) y flap (C con cuerda 1, lejano 1 c y salida 1.5 c, escalada)."""
    (mx, my), (fx, fy), piv = geometria(g)
    r = float(nivel)
    base = dict(n_sup=int(256 * r), n_estela=int(64 * r), crecimiento=1.12 ** (1 / r))
    X0, Y0, i0 = M.generar_c(mx, my, **{**base, **M.malla_para_re(g["re"])})
    # el flap se malla con la cuerda en x y luego se gira: con 34 grados de incidencia la C
    # sale con J < 0 en el borde de salida
    if g.get("dat"):                        # cuerda y angulo del flap, de su geometria
        le = _morro(fx, fy)
        tx, ty = 0.5 * (fx[0] + fx[-1]), 0.5 * (fy[0] + fy[-1])
        cf, ang = np.hypot(tx - fx[le], ty - fy[le]), np.arctan2(ty - fy[le], tx - fx[le])
    else:
        le, cf = len(fx) // 2, g["cf"]
        ang = np.radians(g["deflexion"] + g["alfa"])      # cuerda del flap invertido: sube al TE
    x0, y0 = fx[le], fy[le]
    ux, uy = girar((fx - x0) / cf, (fy - y0) / cf, (0.0, 0.0), -ang)
    X1, Y1, i1 = M.generar_c(ux, uy, distancia_lejos=1.0, x_out=1.5,
                             **{**base, **M.malla_para_re(g["re"] * cf)})
    X1, Y1 = girar(cf * X1, cf * Y1, (0.0, 0.0), ang)
    return (X0, Y0, i0), (x0 + X1, y0 + Y1, i1), piv


def ley_drs(abre, s=SECUENCIA):
    """delta(t) en grados (positivo = abre) y sus derivadas en rad: cerrado, abre, abierto, cierra."""
    t1 = s["T0"] + s["TA"] + s["T1"]
    a, c = rampa(0.0, abre, s["TA"], t0=s["T0"]), rampa(abre, 0.0, s["TA"], t0=t1)
    return lambda t: a(t) if t < t1 else c(t)


def _vort(xc, yc, u, v):
    """dv/dx - du/dy por regla de la cadena en indices (centros de una malla estructurada)."""
    xe, xx = np.gradient(xc)
    ye, yx = np.gradient(yc)
    J = xx * ye - xe * yx
    ue, ux = np.gradient(u)
    ve, vx = np.gradient(v)
    return ((vx * ye - ve * yx) - (ux * (-xe) + ue * xx)) / J


def y_mas(s):
    """y+ de la primera celda por cara de pared, sqrt(|w| d1 / nu) (w relativa: la pared quieta)."""
    c = fz._celdas_perfil(s.info)
    g = fz.geometria_pared(s.met, s.info)
    xc, yc = _host(s.met.xc[0])[c], _host(s.met.yc[0])[c]
    d1 = np.abs((xc - g["x"]) * g["nx"] + (yc - g["y"]) * g["ny"])
    w = np.hypot(_host(s.u[0])[c], _host(s.v[0])[c])
    return np.sqrt(w * d1 / s.nu)


def fuerzas(ch, t, piv):
    """Fuerzas en ejes del fondo (viento en x), coeficientes con la cuerda del principal (q = 1/2)."""
    out = {}
    tot = np.zeros(2)
    for nombre, g, x in (("principal", 0, ch.s[0]), ("flap", 1, ch.s[1])):
        f = fz.fuerzas(x.met, x.u, x.v, x.p, x.info, x.nu, x.u_inf, 0.0, bc=x.bc_u, bc_v=x.bc_v)
        F = f["F_presion"] + f["F_viscosa"]
        d, _ = ch.giro(g, t)
        F = np.array(girar(F[0], F[1], (0.0, 0.0), -d))       # ejes del flap -> fondo
        tot += F
        out[nombre] = dict(Cl=F[1] / 0.5, Cd=F[0] / 0.5)
    out["total"] = dict(Cl=tot[1] / 0.5, Cd=tot[0] / 0.5)
    # momento de bisagra del flap (presion), respecto al pivote, positivo a encabritar
    fl = ch.s[1]
    c = fz._celdas_perfil(fl.info)
    gw = fz.geometria_pared(fl.met, fl.info)
    pw = _host(fl.p[0])[c]
    fx, fy = -pw * gw["nx"] * gw["ds"], -pw * gw["ny"] * gw["ds"]
    out["flap"]["Cm_bisagra"] = float(((gw["y"] - piv[1]) * fx - (gw["x"] - piv[0]) * fy).sum() / 0.5)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("salida")
    p.add_argument("--nivel", type=float, default=1.0)
    p.add_argument("--delta", type=float, default=0.0)
    p.add_argument("--mover", action="store_true")
    p.add_argument("--dt", type=float, default=2.5e-3)
    p.add_argument("--t_fin", type=float, default=40.0)
    p.add_argument("--foto", type=float, default=0.1, help="t* entre fotogramas (0: ninguno)")
    p.add_argument("--umbral", type=float, default=0.05, help="grados de giro entre re-cortes")
    p.add_argument("--meseta", type=float, default=0.0, help="T0 = T1 = T2 (0: los de SECUENCIA)")
    p.add_argument("--solo_malla", action="store_true")
    p.add_argument("--geo", help="JSON que actualiza GEO (p. ej. validacion/v24_nlr7301/geo.json)")
    p.add_argument("--alfa", type=float, help="sobrescribe GEO['alfa']")
    a = p.parse_args()
    if a.meseta:
        SECUENCIA.update(T0=a.meseta, T1=a.meseta, T2=a.meseta)
    if a.geo:
        GEO.update(json.load(open(a.geo)))
    if a.alfa is not None:
        GEO["alfa"] = a.alfa
    os.makedirs(a.salida, exist_ok=True)
    json.dump(dict(vars(a), geometria=GEO, secuencia=SECUENCIA), open(os.path.join(a.salida, "args.json"), "w"),
              indent=1)
    t_ini = time.time()
    (X0, Y0, i0), (X1, Y1, i1), piv = mallas(a.nivel)
    for nombre, (X, Y, i) in (("principal", (X0, Y0, i0)), ("flap", (X1, Y1, i1))):
        q = M.calidad(X, Y, perfil=i)
        print(nombre, X.shape, "celdas", (X.shape[0] - 1) * (X.shape[1] - 1), "valida", q["valida"],
              "J esquina min %.2e" % M.jacobiano_de_esquina(X, Y).min(), flush=True)
    re = GEO["re"]
    kw = dict(nu=1 / re, dt=a.dt, xp=cp, dtype=M.precision_para_re(re), turbulento=True,
              presion_directa=True)
    fondo = Solver(X0, Y0, i0, **kw)
    if a.mover:
        ley = ley_drs(GEO["abre"])
        flap = Solver(X1, Y1, i1, cabeceo=ley, pivote=piv, **kw)
        t_fin = sum(SECUENCIA.values()) + SECUENCIA["TA"]
    else:
        if a.delta:
            X1, Y1 = girar(X1, Y1, piv, -np.radians(a.delta))
        flap = Solver(X1, Y1, i1, **kw)
        ley, t_fin = None, a.t_fin
    t_c = time.time()
    ch = Chimera([fondo, flap], umbral=a.umbral)
    t_ch = time.time() - t_c
    tp = [x.copy() for x in ch.tipo]
    # regla 1: celdas del fondo junto al borde exterior del flap frente a las de ese borde
    cf = np.column_stack(ch.centros_en_fondo(1, 0.0))
    area0 = _host(fondo.met.J).ravel()
    xc0, yc0 = ch.c[0]
    caja = (xc0 > cf[:, 0].min()) & (xc0 < cf[:, 0].max()) & (yc0 > cf[:, 1].min()) & (yc0 < cf[:, 1].max())
    area1 = _host(flap.met.J)[-3:].ravel()
    print("chimera %.1f s (corte %.2f, lu %.2f); franja/agujero fondo %d/%d flap %d/%d; "
          "celda del fondo junto al flap / borde del flap: %.2f" % (
              t_ch, ch.tiempos["recorte"], ch.tiempos["lu"], (tp[0] == 1).sum(), (tp[0] == 2).sum(),
              (tp[1] == 1).sum(), (tp[1] == 2).sum(),
              np.sqrt(np.median(area0[caja & (tp[0].ravel() == 1)]) / np.median(area1))), flush=True)
    fot = os.path.join(a.salida, "f_%04d.npz")
    mx, my = 0.08 * (VENTANA[1] - VENTANA[0]), 0.08 * (VENTANA[3] - VENTANA[2])   # margen: bordes limpios
    vent = ((xc0 > VENTANA[0] - mx) & (xc0 < VENTANA[1] + mx) & (yc0 > VENTANA[2] - my) &
            (yc0 < VENTANA[3] + my))
    np.savez(os.path.join(a.salida, "malla.npz"), X0=X0, Y0=Y0, X1=X1, Y1=Y1, perfil0=i0["perfil"],
             perfil1=i1["perfil"], pivote=piv, ventana=np.flatnonzero(vent), ventana_xy=VENTANA)
    if a.solo_malla:
        return
    paso = int(round(t_fin / a.dt))
    cada_f = 20
    cada_foto = int(round(a.foto / a.dt)) if a.foto else 0
    parada = None if a.mover else ParadaFuerzas(tol=1e-3, min_t=15, sostenido=3)
    hist, ms, n_foto, volcado = [], [], 0, False
    nvidia = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                            capture_output=True, text=True).stdout.split()
    t0 = time.time()
    for k in range(paso):
        tk = time.perf_counter()
        ch.paso()
        ms.append(1e3 * (time.perf_counter() - tk))
        t = fondo.paso_n * a.dt
        if os.environ.get("DRS_VOLCAR") and not volcado and k % 20 == 0:
            if not all(bool(cp.isfinite(x.nu_tilde).all()) for x in ch.s):
                volcado = True
                np.savez(os.path.join(a.salida, "volcado_previo.npz"), **previo)
                print("volcado en t %.4f (estado previo t %.4f)" % (t, previo["t"]), flush=True)
            else:                                   # ultimo estado sano, 20 pasos antes
                previo = dict(t=t, **{f"{n}{g}": _host(getattr(x, n)) for g, x in enumerate(ch.s)
                                      for n in ("nu_tilde", "nu_t", "u", "v", "p", "d_pared", "m_xi", "m_eta")},
                              **{f"q{g}": (_host(x.q) if x.q is not None else 0) for g, x in enumerate(ch.s)},
                              **{f"tipo{g}": ch.tipo[g] for g in range(2)})
        if t > float(os.environ.get("DRS_DIAG_T", "1e9")):    # diagnostico de divergencias, paso a paso
            for g, x in enumerate(ch.s):
                sp = np.nan_to_num(_host(cp.hypot(x.u, x.v)), nan=1e30)
                nt = np.nan_to_num(_host(x.nu_t), nan=1e30) / x.nu
                xf, yf = (np.ravel(c) for c in ch.centros_en_fondo(g, t))
                k1, k2 = sp.argmax(), nt.argmax()
                nn = _host(x.nu_tilde)
                bad = ~np.isfinite(nn)
                kmin = np.nan_to_num(nn, nan=1e30).argmin()
                print("   nu_tilde: %d no finitos (primero j,i %s), min %.3g en j,i %s x %.4f y %.4f tipo %d" % (
                    bad.sum(), np.argwhere(bad)[:3].tolist(), nn.flat[kmin], np.unravel_index(kmin, nn.shape),
                    xf[kmin], yf[kmin], ch.tipo[g].flat[kmin]), flush=True)
                print("t %.5f malla %d |u| %.3g (j,i %s, x %.4f y %.4f tipo %d) nu_t/nu %.3g (j,i %s, x %.4f "
                      "y %.4f tipo %d)" % (t, g, sp.flat[k1], np.unravel_index(k1, sp.shape), xf[k1], yf[k1],
                                           ch.tipo[g].flat[k1], nt.flat[k2], np.unravel_index(k2, nt.shape),
                                           xf[k2], yf[k2], ch.tipo[g].flat[k2]), flush=True)
        if (k + 1) % cada_f == 0:
            f = fuerzas(ch, t, piv)
            d = ley(t)[0] if ley else a.delta
            hist.append(dict(t=t, delta=d, **{f"{e}_{c}": v for e, fe in f.items() for c, v in fe.items()}))
            if (k + 1) % (cada_f * 20) == 0:
                print("t %6.2f delta %5.2f Cl %.4f Cd %.4f | flap Cl %.4f bisagra %.4f | %.1f pps" % (
                    t, d, f["total"]["Cl"], f["total"]["Cd"], f["flap"]["Cl"], f["flap"]["Cm_bisagra"],
                    (k + 1) / (time.time() - t0)), flush=True)
            vmax = [float(cp.nan_to_num(cp.hypot(x.u, x.v), nan=1e30).max()) for x in ch.s]
            if not np.isfinite(f["total"]["Cl"]) or max(vmax) > 10:
                for g, x in enumerate(ch.s):
                    sp = np.nan_to_num(_host(cp.hypot(x.u, x.v)), nan=1e30)
                    j, i = np.unravel_index(sp.argmax(), sp.shape)
                    xf, yf = ch.centros_en_fondo(g, t)
                    print("malla %d |u|max %.3g en (j %d, i %d) x %.4f y %.4f tipo %d nu_t/nu %.3g" % (
                        g, sp[j, i], j, i, np.ravel(xf)[sp.argmax()], np.ravel(yf)[sp.argmax()],
                        ch.tipo[g].ravel()[sp.argmax()], float(_host(x.nu_t)[j, i]) / x.nu), flush=True)
                raise FloatingPointError("divergido en t %.3f" % t)
            if parada is not None and parada.anotar(t, f["total"]["Cl"], f["total"]["Cd"])["ok"]:
                break
        if cada_foto and (k + 1) % cada_foto == 0:
            d, om = ch.giro(1, t)
            fr = dict(t=t, delta=np.degrees(d))
            for g, x in enumerate(ch.s):
                u, v = _host(x.u).astype(float), _host(x.v).astype(float)
                xc, yc = _host(x.met.xc).astype(float), _host(x.met.yc).astype(float)
                w = _vort(xc, yc, u, v) - (2 * om if g else 0.0)      # vorticidad absoluta
                if g:
                    xf, yf = ch.centros_en_fondo(1, t)
                    u, v = a_fondo(u.ravel(), v.ravel(), xf, yf, piv, d, om)
                    sel = slice(None)
                else:
                    sel = vent
                pp = _host(x.p).astype(float).ravel()
                for nombre, arr in (("u", u), ("v", v), ("p", pp), ("w", w), ("tipo", ch.tipo[g])):
                    fr[f"{nombre}{g}"] = np.asarray(arr).ravel()[sel].astype(np.float16 if nombre != "tipo" else np.int8)
            np.savez(fot % n_foto, **fr)
            n_foto += 1
    seg = time.time() - t0
    json.dump(hist, open(os.path.join(a.salida, "historia.json"), "w"))
    h = {k: np.array([e[k] for e in hist]) for k in hist[0]}
    cola = h["t"] >= h["t"][-1] - 0.25 * (h["t"][-1] - h["t"][0]) if not a.mover else h["t"] >= h["t"][-1] - 5
    yp = [y_mas(x) for x in ch.s]
    res = dict(t_final=float(h["t"][-1]), convergido=bool(parada and parada.resumen()["convergida"]),
               medias={k: float(v[cola].mean()) for k, v in h.items() if k not in ("t", "delta")},
               bandas={k: float(np.ptp(v[cola])) for k, v in h.items() if k not in ("t", "delta")},
               y_mas_max=dict(principal=float(yp[0].max()), flap=float(yp[1].max())),
               desequilibrio=ch.desequilibrio(), huerfanos_max=ch.sueltos_max)
    json.dump(res, open(os.path.join(a.salida, "resultados.json"), "w"), indent=1)
    cpw = {}                                # Cp de pared por elemento (q = 1/2, u_inf = 1)
    for n, x in zip(("principal", "flap"), ch.s):
        gp = fz.geometria_pared(x.met, x.info)
        cpw.update({f"x_{n}": gp["x"], f"y_{n}": gp["y"],
                    f"cp_{n}": _host(fz.coeficiente_de_presion(x.met, x.p, x.info, x.u_inf))})
    np.savez(os.path.join(a.salida, "cp_pared.npz"), **cpw)
    ms = np.array(ms)
    props = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    est = dict(gpu=props["name"].decode(), procesos_en_gpus_al_lanzar=len(nvidia),
               celdas=dict(principal=int(fondo.met.J.size), flap=int(flap.met.J.size)),
               dtype=str(fondo.dtype), dt=a.dt, pasos=len(ms), t_simulado=float(h["t"][-1]),
               segundos_malla_y_montaje=round(t0 - t_ini, 1), segundos_simulacion=round(seg, 1),
               ms_por_paso=dict(media=float(ms.mean()), mediana=float(np.median(ms)),
                                p95=float(np.percentile(ms, 95))),
               chimera_s=dict(ch.tiempos), cortes=ch.n_cortes, fotogramas=n_foto,
               segundos_por_t_estrella=round(seg / max(h["t"][-1], 1e-9), 2))
    json.dump(est, open(os.path.join(a.salida, "estadisticas.json"), "w"), indent=1)
    print(json.dumps(res["medias"]), "\n", json.dumps(est), flush=True)


if __name__ == "__main__":
    main()
