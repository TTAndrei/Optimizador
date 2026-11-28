"""Compresible estacionario: `curvo.compresible.SolverCompresible` (Euler, Navier-Stokes o RANS-SA)."""
import time

import numpy as np

from curvo import malla as M
from estudio import comun as K
from estudio.nucleo.esquema import Aviso, Bloque, Param

ID, NOMBRE, ICONO, ORDEN = "compresible", "Compresible", "mach", 40
ICONO_NAV = "◭"
DESCRIPCION = ("Flujo compresible (M ≥ 0.2) subsónico, transónico o supersónico: Euler, Navier-Stokes o "
               "RANS-SA con AUSM+-up, MUSCL e implícito. Choques, Cp de pared y polares en Mach.")

MODELOS = (("sa", "RANS Spalart-Allmaras"), ("laminar", "Navier-Stokes laminar"), ("euler", "Euler (no viscoso)"))
VISCOSO = {"modelo": ("sa", "laminar")}
_M6 = M.malla_para_re(6e6)             # el defecto es el preset SA a Re 6e6
DN_6E6, ASP_6E6 = float(_M6["dn_pared"]), float(_M6["aspecto_max"])


def bloque_flujo():
    return Bloque("Flujo", (
        Param("mach", "Mach", "f", 0.75,
              "Mach de la corriente libre. Por debajo de 0.2 usa el incompresible; entre 0.2 y 0.3 casan "
              "al ~2 % (v19). Lista de valores = barrido en las dos GPUs.", rango=(0.05, 6.0), barrible=True),
        Param("modelo", "Modelo", "c", "sa",
              "Euler: sin viscosidad (perfil de borde de salida afilado). Laminar: Navier-Stokes. SA: RANS "
              "totalmente turbulento.", opciones=MODELOS),
        Param("re", "Reynolds", "f", 6.0e6,
              "Con la cuerda. Fija el paso de pared (y+ < 1) igual que en incompresible: pulsa 'sugerido'.",
              rango=(1.0, 1e10), barrible=True, visible_si=VISCOSO),
        Param("alfa", "Ángulo de ataque", "f", 2.0, "Inclina la corriente.", unidad="°", rango=(-90.0, 90.0),
              barrible=True),
        Param("t_inf", "Temperatura del aire", "f", 288.15, "De la corriente libre (Sutherland).", unidad="K",
              rango=(10.0, 3000.0), nivel="avanzado", visible_si=VISCOSO),
        Param("nu_tilde_inf", "ν̃ infinito", "f", 3.0, "Variable de SA en la corriente libre, en multiplos de nu.",
              rango=(0.0, 100.0), nivel="avanzado", visible_si={"modelo": "sa"}),
    ), "Mach, modelo y Reynolds.")


BLOQUE_NUMERICA = Bloque("Numérica", (
    Param("cfl", "CFL máximo", "f", 200.0,
          "Pseudo-tiempo implícito con rampa SER desde CFL0. Los defectos son los validados: no tocar "
          "(protocolo §6).", rango=(0.1, 1e5), nivel="avanzado"),
    Param("cfl0", "CFL inicial", "f", 2.0, "CFL con el que arranca la rampa hasta el CFL máximo.", rango=(0.01, 1e3), nivel="avanzado"),
    Param("barridos", "Barridos del implícito por iteración", "i", 8, "Barridos por líneas del implícito. 8 es lo validado.", rango=(1, 64),
          nivel="avanzado"),
    Param("orden", "Orden espacial", "c", 2, "MUSCL de 2.º orden o 1.º orden (solo para arrancar casos duros).",
          opciones=((2, "2.º orden (MUSCL)"), (1, "1.er orden")), nivel="avanzado"),
    Param("precision", "Precisión", "c", "auto",
          "auto = la que pide la malla (f64 si la arista más corta < 2e-6). fp64 en la 3070 Ti es x64 más lento.",
          opciones=(("auto", "Automática"), ("float32", "float32"), ("float64", "float64")), nivel="avanzado"),
), "Esquema implícito.")


def bloque_ejecucion():
    return Bloque("Ejecución", (
        Param("iters", "Iteraciones máximas", "i", 6000, "Tope del pseudo-tiempo.", rango=(10, 10_000_000)),
        Param("tol_cl", "Parar cuando Cl varíe menos de", "f", 2e-5,
              "Para cuando Cl y Cd no cambian más que esto en 3 muestras seguidas. El residuo puede quedarse "
              "en 1e-5 (el MUSCL cicla en el remanso) con las fuerzas ya quietas.", rango=(0.0, 1.0)),
        Param("tol_cd", "... y Cd varíe menos de", "f", 2e-6, "Ver la de Cl: hacen falta las dos.", rango=(0.0, 1.0)),
        Param("cada", "Comprobar fuerzas cada (iteraciones)", "i", 200, "Iteraciones entre comprobaciones de fuerzas.", rango=(1, 100000),
              nivel="avanzado"),
        K.P_GUARDAR,
    ), "Pseudo-tiempo y parada por fuerzas.")


BLOQUES_MALLA_COMP = K.con_defectos(K.BLOQUES_MALLA, quitar=("hueco", "entrada", "salida", "techo", "dn_suelo"),
                                    distancia_lejos=100.0, x_out=100.0, n_sup=400, n_estela=120,
                                    crecimiento=1.10, dn_pared=DN_6E6, base_recta=False, aspecto_max=ASP_6E6)

BLOQUES = [
    K.p_geometria(topologias=("C", "O")),
    bloque_flujo(),
    *BLOQUES_MALLA_COMP,
    BLOQUE_NUMERICA,
    bloque_ejecucion(),
]
PRESETS = {
    "NACA 0012 · M 0.8 · α 1.25 Euler (AGARD)": {"modelo": "euler", "mach": 0.8, "alfa": 1.25, "dn_pared": 8e-5},
    "NACA 0012 · M 0.75 · Re 6e6 SA": {"modelo": "sa", "mach": 0.75, "re": 6e6, "alfa": 2.0},
    "Barrido de Mach 0.5→0.85 (Euler)": {"modelo": "euler", "mach": [0.5, 0.6, 0.7, 0.75, 0.8, 0.85],
                                         "alfa": 1.25, "dn_pared": 8e-5},
    "Cilindro supersónico M 2 (O, Euler)": {"modelo": "euler", "perfil": "profiles/cilindro_D1.dat",
                                            "topologia": "O", "mach": 2.0, "alfa": 0.0, "dn_pared": 5e-3,
                                            "distancia_lejos": 20.0},
}
VISTAS = ("mach", "cp", "rho")
GRAFICAS = (("iter", "Cl"), ("iter", "Cd"), ("iter", "residuo"))


def sugerir(p):
    out = K.sugerir_malla({**p, "re": p["re"] if p.get("modelo") != "euler" else None})
    out.pop("dtype", None)
    out["distancia_lejos"] = 100.0
    if p.get("topologia") == "C":
        out["x_out"] = 100.0
    return out


def validar(p):
    a = []
    if p.get("modelo") != "euler":
        a += K.avisos_malla(p)
    m = max(p["mach"]) if isinstance(p["mach"], list) else p["mach"]
    mn = min(p["mach"]) if isinstance(p["mach"], list) else p["mach"]
    if mn < 0.2:
        a.append(Aviso("aviso", "M < 0.2: el incompresible es más rápido y preciso ahi", "mach"))
    if m > 1.0 and p.get("topologia") == "C" and p.get("distancia_lejos", 100) < 20:
        a.append(Aviso("aviso", "supersónico: el choque de proa necesita un dominio amplio (tamaño arriba/abajo/delante >= 20 c)", "distancia_lejos"))
    if p.get("distancia_lejos", 100) < 50 and p.get("alfa") not in (0, 0.0):
        a.append(Aviso("aviso", "con sustentación el tamaño del dominio (arriba/abajo/delante) va a 100 c (protocolo §6)", "distancia_lejos"))
    if p.get("orden") == 1:
        a.append(Aviso("info", "1.er orden: solo para arrancar; difunde los choques", "orden"))
    return a


def kwargs_solver(p):
    kw = dict(mach=p["mach"], alfa=p["alfa"], cfl=p["cfl"], cfl0=p["cfl0"], barridos=p["barridos"],
              orden=int(p["orden"]), dtype=None if p["precision"] == "auto" else p["precision"])
    if p["modelo"] != "euler":
        kw.update(re=p["re"], t_inf=p["t_inf"], turbulento=p["modelo"] == "sa", nu_tilde_inf=p["nu_tilde_inf"])
    return kw


def preparar(p, carpeta, ev):
    ev.progreso(0.0, "generando malla")
    X, Y, info = K.generar_malla(p)
    q = K.calidad(X, Y, info)
    K.guardar_malla(carpeta, X, Y, info, q)
    if not q["valida"]:
        raise ValueError("malla no válida: " + "; ".join(q["fallos"]))
    ev.log(f"malla {X.shape}  {q.get('n_celdas')} celdas")
    return X, Y, info


def campos_vivos(s):
    c = s.campos()
    out = {"mach": c["mach"], "cp": (c["p"] - s.p_inf) / s.q_inf, "rho": c["rho"]}
    if "mu_t" in c:
        out["nu_t"] = c["mu_t"]
    return out


def metricas(s, r):
    cl, cd, cm = s.coeficientes()
    return {"iter": int(s.iter), "Cl": cl, "Cd": cd, "Cm": cm, "residuo": float(r), "cfl": float(s.cfl)}


def estacionario(s, p, ev, X, Y, progreso=(0.0, 1.0), etiqueta="", fase="estacionario"):
    """Pseudo-tiempo con el criterio de `SolverCompresible.correr`, informando al emisor y guardando
    punto de reanudacion (fase `fase`)."""
    quietas, ant, motivo, n0 = 0, None, "tope", 0
    a, b = progreso
    pt = ev.tomar(fase)
    if pt is not None:
        meta, grupos = pt
        s.poner_estado(grupos["s0"])
        n0, quietas, ant = meta["k"], meta["quietas"], meta["ant"]
    for n in range(n0, p["iters"]):
        if ev.toca_guardar():
            ev.guardar(meta={"fase": fase, "k": n, "quietas": quietas, "ant": ant}, s0=s.estado())
        r = s.paso()
        if not np.isfinite(r):
            ev.aviso(f"divergido en la iteración {s.iter}: baja CFL o prueba 1.er orden para arrancar", "error")
            return "divergido"
        if (n + 1) % p["cada"] == 0:
            m = metricas(s, r)
            ev.metricas(**m)
            ev.progreso(a + (b - a) * (n + 1) / p["iters"],
                        f"{etiqueta}it {s.iter}  Cl {m['Cl']:+.5f}  Cd {m['Cd']:.5f}  r {r:.1e}")
            ev.campo(X, Y, campos_vivos(s), t=None)
            ev.pared(**s.pared())
            if ant is not None and abs(m["Cl"] - ant[0]) < p["tol_cl"] and abs(m["Cd"] - ant[1]) < p["tol_cd"]:
                quietas += 1
                if quietas >= 3:
                    return "convergido"
            else:
                quietas = 0
            ant = (m["Cl"], m["Cd"])
            if ev.parada_pedida():
                return "parado"
    return motivo


def cerrar(s, p, carpeta, ev, X, Y, motivo, t0):
    cl, cd, cm = s.coeficientes()
    res = {"motivo": motivo, "iter": int(s.iter), "segundos": time.time() - t0, "Cl": cl, "Cd": cd, "Cm": cm,
           "L_D": cl / cd if cd else None, "mach": float(s.mach), "dtype": str(s.dtype),
           "celdas": int((X.shape[0] - 1) * (X.shape[1] - 1))}
    pw = s.pared()
    if s.viscoso:
        res["y_mas_max"] = float(np.nanmax(pw["y_mas"]))
    np.savez_compressed(carpeta / "pared.npz", **pw)
    np.savez_compressed(carpeta / "final.npz", **s.campos())
    ev.campo(X, Y, campos_vivos(s), final=True)
    h = ev.historia
    if h:
        np.savez_compressed(carpeta / "historia.npz", columnas=np.array(list(h[0])),
                            datos=np.array([[r.get(c, np.nan) for c in h[0]] for r in h], float))
    if res.get("y_mas_max", 0) >= 1:
        ev.aviso(f"y+ max {res['y_mas_max']:.2f} >= 1: el caso NO vale (protocolo). Baja dn_pared.")
    figura_cp(carpeta, pw, f"M {s.mach:.3f}  α {s.alfa:.2f}°  Cl {cl:.4f}  Cd {cd:.5f}")
    return res


def figura_cp(carpeta, pw, titulo):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    (carpeta / "figuras").mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(pw["x"], pw["cp"], ".", ms=2)
    ax.invert_yaxis()
    ax.set_xlabel("x/c")
    ax.set_ylabel("Cp")
    ax.set_title(titulo, fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(carpeta / "figuras" / "cp_pared.png", dpi=130)
    plt.close(fig)


def correr(p, carpeta, ev):
    from curvo.compresible import SolverCompresible
    X, Y, info = preparar(p, carpeta, ev)
    ev.progreso(0.0, "preparando solver")
    s = SolverCompresible(X, Y, info, **kwargs_solver(p))
    ev.log(f"precisión {s.dtype}")
    t0 = time.time()
    motivo = estacionario(s, p, ev, X, Y)
    return cerrar(s, p, carpeta, ev, X, Y, motivo, t0)
