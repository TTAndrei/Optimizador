"""Compresible con movimiento: cabeceo en tiempo dual (CT5 de AGARD) y cuerpo que acelera entre dos Mach
(cuasi-estacionario por tramos o transitorio con la fuerza ficticia)."""
import time

import numpy as np

from estudio import comun as K
from estudio.modulos import compresible as COMP
from estudio.nucleo.esquema import Aviso, Bloque, Param

ID, NOMBRE, ICONO, ORDEN = "compresible_movil", "Compresible móvil", "mach_movil", 50
ICONO_NAV = "⟳"
DESCRIPCION = ("Compresible con movimiento: perfil que cabecea en transónico (bucles Cl-α y Cm-α, choque que "
               "se desplaza) y cuerpo que acelera de un Mach a otro, por tramos estacionarios o en transitorio real.")

MOVIMIENTOS = (("seno", "Cabeceo senoidal"), ("rampa", "Cabeceo en rampa"),
               ("cuasi", "Aceleración: cuasi-estacionario"), ("trans", "Aceleración: transitorio"))
CABECEO = ("seno", "rampa")
ACEL = ("cuasi", "trans")

BLOQUE_MOVIMIENTO = Bloque("Movimiento", (
    Param("movimiento", "Qué se mueve", "c", "seno",
          "Cabeceo: primero el estacionario en alfa y luego tiempo dual BDF2 con alfa(t); el solver gira la "
          "corriente y mete Omega. Aceleración (referencia a∞ = 1): cuasi = una solución estacionaria por Mach "
          "encadenadas; transitorio = M(t) lineal con la fuerza ficticia rho dU/dt (masa añadida compresible).",
          opciones=MOVIMIENTOS),
    Param("k", "Frecuencia reducida k", "f", 0.0814,
          "Seno: k = omega c / (2 U). Rampa: (a1 - a0) c / (2 U T). CT5: 0.0814.", rango=(1e-4, 5.0),
          visible_si={"movimiento": CABECEO}),
    Param("amplitud", "Amplitud de la oscilación (±)", "f", 2.51, "alfa = alfa0 + A sin(omega t). CT5: 2.51°.", unidad="°",
          rango=(0.0, 30.0), visible_si={"movimiento": "seno"}),
    Param("alfa_final", "Ángulo al acabar la rampa", "f", 5.0, "Rampa coseno de alfa a este ángulo.", unidad="°",
          rango=(-30.0, 30.0), visible_si={"movimiento": "rampa"}),
    Param("pasos_ciclo", "Pasos por ciclo", "i", 1000,
          "Pasos físicos por periodo (o por rampa). CT5 validado con 1000 (2000 cambia < 0.5 %).",
          rango=(20, 1_000_000), visible_si={"movimiento": CABECEO}),
    Param("ciclos", "Ciclos de oscilación", "i", 4, "Periodos a simular; el primero es transitorio.", rango=(1, 1000),
          visible_si={"movimiento": "seno"}),
    Param("internas", "Iteraciones internas por paso", "i", 10,
          "Iteraciones de pseudo-tiempo por paso físico (tiempo dual). 10 en CT5; 20 cambia < 0.1 %.",
          rango=(1, 200), nivel="avanzado"),
    Param("pivote_x", "Eje de giro (x sobre la cuerda)", "f", 0.25, "Eje de giro (c/4).", unidad="c", rango=(-2.0, 3.0), nivel="avanzado",
          visible_si={"movimiento": CABECEO}),
    Param("mach_final", "Mach al acabar", "f", 1.5, "Aceleración de 'Mach' a este.", rango=(0.05, 6.0),
          visible_si={"movimiento": ACEL}),
    Param("dm", "Cada cuánto Mach guardar un punto", "f", 0.01,
          "Rejilla de Mach objetivo: un punto (cuasi) o un fotograma (transitorio) por cada uno.",
          rango=(1e-4, 1.0), visible_si={"movimiento": ACEL}),
    Param("T", "Duración de la aceleración", "f", 200.0,
          "Transitorio: M(t) lineal en T, en unidades c / a∞. T grande = casi cuasi-estacionario.",
          unidad="c/a∞", rango=(0.1, 1e6), visible_si={"movimiento": "trans"}),
    Param("dt", "Paso de tiempo", "f", 0.02, "Transitorio: paso del tiempo dual (si un paso diverge, se repite "
          "con dt/2 desde el último control).", unidad="c/a∞", rango=(1e-6, 10.0),
          visible_si={"movimiento": "trans"}),
), "Qué se mueve y cómo.")

BLOQUES = [
    BLOQUE_MOVIMIENTO,
    K.p_geometria(topologias=("C", "O")),
    COMP.bloque_flujo(),
    *COMP.BLOQUES_MALLA_COMP,
    COMP.BLOQUE_NUMERICA,
    COMP.bloque_ejecucion(),
]
PRESETS = {
    "CT5 · NACA 0012 · M 0.755 Euler (v23)": {"movimiento": "seno", "modelo": "euler", "mach": 0.755,
                                               "alfa": 0.016, "amplitud": 2.51, "k": 0.0814, "dn_pared": 8e-5},
    "CT5 con SA · Re 5.5e6": {"movimiento": "seno", "modelo": "sa", "mach": 0.755, "re": 5.5e6, "alfa": 0.016,
                              "amplitud": 2.51, "k": 0.0814},
    "Acelera M 0.5→2 · cuasi (v21)": {"movimiento": "cuasi", "modelo": "euler", "mach": 0.5, "mach_final": 2.0,
                                      "dm": 0.0025, "alfa": 1.25, "n_sup": 600, "n_estela": 250,
                                      "crecimiento": 1.04, "dn_pared": 8e-5, "iters": 4000},
    "Acelera M 0.5→2 · transitorio T 200": {"movimiento": "trans", "modelo": "euler", "mach": 0.5,
                                            "mach_final": 2.0, "T": 200.0, "dt": 0.02, "alfa": 1.25,
                                            "dn_pared": 8e-5},
}
VISTAS = COMP.VISTAS
GRAFICAS = (("t", "Cl"), ("mov", "Cl"), ("mov", "Cd"))


def sugerir(p):
    return COMP.sugerir(p)


def validar(p):
    a = [x for x in COMP.validar(p) if x.clave != "mach" or p["movimiento"] in CABECEO]
    if p["movimiento"] in CABECEO and p["topologia"] != "C":
        a.append(Aviso("error", "cabeceo solo con malla C", "topologia"))
    if p["movimiento"] in ACEL:
        if p["mach_final"] == p["mach"]:
            a.append(Aviso("error", "Mach final igual al inicial", "mach_final"))
        if p["modelo"] != "euler":
            a.append(Aviso("aviso", "aceleración validada en Euler (v21); con viscosidad el Re crece con M", "modelo"))
        if p["movimiento"] == "trans" and max(p["mach"], p["mach_final"]) > 0.95 and p["dt"] > 0.05:
            a.append(Aviso("aviso", "transónico: dt grande, el transitorio no cicla pero es lento (protocolo)", "dt"))
    if isinstance(p.get("mach"), list):
        a.append(Aviso("error", "con movimiento el Mach es un solo valor (usa la aceleración para barrer)", "mach"))
    return a


def correr(p, carpeta, ev):
    from curvo.compresible import SolverCompresible
    X, Y, info = COMP.preparar(p, carpeta, ev)
    t0 = time.time()
    if p["movimiento"] in CABECEO:
        return cabeceo(p, carpeta, ev, X, Y, info, t0)
    return aceleracion(p, carpeta, ev, X, Y, info, t0, SolverCompresible)


def cabeceo(p, carpeta, ev, X, Y, info, t0):
    from curvo.cabeceo import rampa, seno
    from curvo.compresible import SolverCompresible
    kw = COMP.kwargs_solver(p)
    s = SolverCompresible(X, Y, info, internas=p["internas"], **kw)
    pt = ev.tomar("dual")                   # reanudando ya en el tiempo dual: el estacionario esta hecho
    if pt is None:
        ev.log("estacionario en alfa inicial")
        motivo = COMP.estacionario(s, p, ev, X, Y, progreso=(0.0, 0.15), etiqueta="estacionario · ")
        if motivo in ("divergido", "parado"):
            return COMP.cerrar(s, p, carpeta, ev, X, Y, motivo, t0)
        est = s.coeficientes()
    else:
        est = tuple(pt[0]["est"])
    if p["movimiento"] == "seno":
        T = 2 * np.pi / (2 * p["k"])            # referencia "u": U = c = 1
        ley = seno(p["alfa"], p["amplitud"], 1 / T)
        pasos = p["pasos_ciclo"] * p["ciclos"]
    else:
        T = np.radians(abs(p["alfa_final"] - p["alfa"])) / (2 * p["k"])
        ley = rampa(p["alfa"], p["alfa_final"], T)
        pasos = int(1.5 * p["pasos_ciclo"])
    dt = T / p["pasos_ciclo"]
    d = SolverCompresible(X, Y, info, dt=dt, cabeceo=ley, pivote=(p["pivote_x"], 0.0),
                          internas=p["internas"], **{k: v for k, v in kw.items() if k != "alfa"})
    k0 = 0
    if pt is None:
        d.Q[...] = s.Q
        if p["modelo"] == "sa":
            d.NT[...] = s.NT
            d.primitivas()
            d._fantasmas_mean()
            d._mut()
        ev.historia.clear()
    else:
        d.poner_estado(pt[1]["s0"])
        k0 = pt[0]["k"]
    del s
    motivo = "tope"
    cada = max(1, p["pasos_ciclo"] // 200)
    for k in range(k0, pasos):
        if ev.toca_guardar():
            ev.guardar(meta={"fase": "dual", "k": k, "est": list(est)}, s0=d.estado())
        r = d.paso()
        if (k + 1) % cada == 0 or k == pasos - 1:
            cl, cd, cm = d.coeficientes()
            if not np.isfinite(r + cl):
                ev.aviso(f"divergido en t={d.t:.3f}", "error")
                motivo = "divergido"
                break
            ev.metricas(paso=k + 1, t=d.t, mov=d.alfa, Cl=cl, Cd=cd, Cm=cm, residuo=float(r), fase=(d.t % T) / T)
            ev.progreso(0.15 + 0.85 * (k + 1) / pasos, f"t {d.t:.2f}  ciclo {d.t / T:.2f}  α {d.alfa:+.3f}  Cl {cl:+.4f}")
            ev.campo(X, Y, COMP.campos_vivos(d), t=d.t)
            if ev.parada_pedida():
                motivo = "parado"
                break
    res = COMP.cerrar(d, p, carpeta, ev, X, Y, motivo, t0)
    res.update(estacionario={"Cl": est[0], "Cd": est[1], "Cm": est[2]}, T=T, dt=dt)
    h = ev.historia
    if p["movimiento"] == "seno" and h:
        ult = [r for r in h if r["t"] >= h[-1]["t"] - T]
        res["ultimo_ciclo"] = {f"{c}_{f.__name__}": float(f([r[c] for r in ult])) for c in ("Cl", "Cd", "Cm")
                               for f in (np.min, np.max, np.mean)}
    return res


def aceleracion(p, carpeta, ev, X, Y, info, t0, SolverCompresible):
    from curvo import aceleracion as A
    kw = COMP.kwargs_solver(p)
    m0, m1 = p["mach"], p["mach_final"]
    paso = p["dm"] if m1 > m0 else -p["dm"]
    rejilla = np.round(np.arange(m0, m1 + paso / 2, paso), 6)
    kw.update(referencia="a")
    s = SolverCompresible(X, Y, info, internas=p["internas"], **kw)

    class _Parar(Exception):
        pass

    grab = A.Grabador(s, str(carpeta / "fotogramas"), (-2.5, 3.5, -1.7, 1.7), rejilla)
    guardar = grab.guardar

    def guardar_y_contar(s_, n, **extra):
        d = guardar(s_, n, **extra)
        ev.metricas(**{"t": d["n"], **{k: v for k, v in d.items() if k != "M"}, "mov": d["M"], "paso": s_.iter})
        ev.progreso(0.05 + 0.95 * (n + 1) / len(rejilla), f"M {d['M']:.4f}  Cl {d['Cl']:+.4f}  Cd {d['Cd']:.5f}")
        ev.campo(X, Y, COMP.campos_vivos(s_), t=extra.get("t"))
        if p["movimiento"] == "cuasi":       # cada Mach hecho es un punto de reanudacion
            ev.guardar(meta={"fase": "acel", "n": int(n)}, s0=s_.estado())
        if ev.parada_pedida():
            raise _Parar
        return d
    grab.guardar = guardar_y_contar
    motivo = "terminado"
    try:
        pt = ev.tomar("acel")
        if pt is None:
            ev.log(f"M {m0} en frio")
            COMP.estacionario(s, {**p, "iters": 3 * p["iters"]}, ev, X, Y, progreso=(0.0, 0.05), etiqueta="frio · ",
                              fase="frio")
            ev.historia.clear()
            grab.guardar(s, 0, convergido=True, iteraciones=int(s.iter), frio=True)
        else:
            s.poner_estado(pt[1]["s0"])
            # un Mach grabado despues del ultimo punto (muerte entre ambos) se repite
            grab.man[:] = [f for f in grab.man if f["n"] <= pt[0].get("n", len(rejilla))]
        if p["movimiento"] == "cuasi":
            # punto tras cada Mach: un SIGTERM sale ya y se repite solo el Mach que estaba a medias
            ev.salida_inmediata = True
            A.cuasiestacionario(s, rejilla[1:], grab, iters=p["iters"], tol_cl=p["tol_cl"], tol_cd=p["tol_cd"],
                                log=ev.log, indices=np.arange(1, len(rejilla)))
        else:
            if pt is None:
                s.dt = p["dt"]
                s.Qn = None
            t_ini, pasos_ini = (pt[0]["t"], pt[0]["pasos"]) if pt else (0.0, 0)

            def al_paso(t, pasos):
                if ev.toca_guardar():
                    ev.guardar(meta={"fase": "acel", "t": t, "pasos": pasos, "dt": s.dt}, s0=s.estado())
            if pt:
                s.dt = pt[0]["dt"]
            A.transitorio(s, m0, m1, p["T"], grab, log=ev.log, t=t_ini, pasos=pasos_ini, al_paso=al_paso)
    except _Parar:
        motivo = "parado"
    res = COMP.cerrar(s, p, carpeta, ev, X, Y, motivo, t0)
    res["puntos"] = len(grab.man)
    figura_mach(carpeta, grab.man)
    return res


def figura_mach(carpeta, man):
    if not man:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    (carpeta / "figuras").mkdir(exist_ok=True)
    M_ = [f["M"] for f in man]
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for a, c in zip(ax, ("Cl", "Cd")):
        a.plot(M_, [f[c] for f in man], "-", lw=1.2)
        a.set_xlabel("Mach")
        a.set_ylabel(c)
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(carpeta / "figuras" / "fuerzas_mach.png", dpi=130)
    plt.close(fig)
