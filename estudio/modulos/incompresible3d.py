"""Incompresible 3D: quimera por piezas de `curvo3d` (esfera o ala finita) sobre fondo cartesiano."""
import numpy as np

from estudio import comun as K
from estudio.nucleo.esquema import Aviso, Bloque, Param

ID, NOMBRE, ICONO, ORDEN = "incompresible3d", "Incompresible 3D", "flujo", 25
ICONO_NAV = "◈"
DESCRIPCION = ("Flujo incompresible 3D (URANS SA, Re_Gamma opcional) sobre una esfera o un ala finita: "
               "semimodelo con plano de simetría, malla pegada al cuerpo con y+ < 1 solapada con un fondo "
               "cartesiano y cajas de refino. CL, CD, carga en envergadura y campo 3D.")
VISOR = "3d"
GRÁFICAS = (("t", "CL"), ("t", "CD"), ("t", "L/D"))

ES_ALA = {"pieza": "ala"}
ES_ESFERA = {"pieza": "esfera"}

BLOQUES = [
    Bloque("Geometría", (
        Param("pieza", "Pieza", "c", "ala",
              "Esfera (cuerpo de revolución) o ala finita (malla C-H). Semimodelo: se simula z >= 0 con "
              "plano de simetría en z = 0.", opciones=(("ala", "Ala finita"), ("esfera", "Esfera"))),
        Param("perfil", "Perfil", "perfil", "profiles/NACA_0012_sharp",
              "Perfil de la sección (cuerda 1, borde de ataque en x = 0).", visible_si=ES_ALA),
        Param("semienvergadura", "Semienvergadura", "f", 3.0,
              "Media envergadura b/2 en cuerdas de raíz. AR = 2 b/2 / c media.", unidad="c", rango=(0.2, 20.0),
              visible_si=ES_ALA),
        Param("estrechamiento", "Estrechamiento", "f", 1.0, "Cuerda de punta / cuerda de raíz.",
              rango=(0.1, 1.0), visible_si=ES_ALA),
        Param("flecha", "Flecha del borde de ataque", "f", 0.0, "", unidad="°", rango=(-45.0, 60.0),
              visible_si=ES_ALA),
        Param("diedro", "Diedro", "f", 0.0, "", unidad="°", rango=(-20.0, 45.0), visible_si=ES_ALA),
        Param("torsion", "Torsión en la punta", "f", 0.0, "Lineal; negativa = lavado (la punta pica).",
              unidad="°", rango=(-10.0, 10.0), visible_si=ES_ALA),
        Param("radio", "Radio", "f", 0.5, "Radio de la esfera (D = 1 con 0.5: Re referido al diámetro).",
              unidad="c", rango=(0.05, 5.0), visible_si=ES_ESFERA),
    ), "Pieza y forma."),
    Bloque("Flujo", (
        K.p_reynolds(1e6),
        Param("alfa", "Ángulo de ataque", "f", 5.0, "Inclina la corriente, no la geometría.", unidad="°",
              rango=(-30.0, 30.0)),
    ), "Reynolds (con la cuerda de raíz o el diámetro) e incidencia."),
    Bloque("Turbulencia y transición", (
        Param("turbulento", "Turbulencia (Spalart-Allmaras)", "b", True,
              "Sin ella, laminar (esfera a Re bajo, validaciones)."),
        Param("transicion", "Modelo de transición", "c", "none",
              "SA puro es turbulento desde el borde de ataque. Re_Gamma (γ-Reθ, Langtry-Menter con SA) "
              "predice la zona laminar: baja el arrastre viscoso a Re < 1e6. Coste ~x1.3.",
              opciones=(("none", "SA puro"), ("gamma_retheta", "Re_Gamma (γ-Reθ)")),
              visible_si={"turbulento": True}),
        Param("ncrit", "Ncrit (limpieza del flujo)", "f", 9.0, "El de XFOIL, pasado a Tu por Mack.",
              rango=(0.5, 14.0), visible_si={"turbulento": True, "transicion": "gamma_retheta"}),
    ), "Protocolo: SA (+ Re_Gamma a Re < 1e6)."),
    Bloque("Malla", (
        Param("h_fondo", "Paso del fondo cartesiano", "f", 0.07,
              "Tamaño de celda del fondo cerca del cuerpo. La malla del cuerpo llega a ~1 c; el fondo "
              "resuelve la estela y el torbellino de punta.", unidad="c", rango=(0.01, 0.5)),
        Param("margen", "Margen del fondo uniforme", "f", 0.5, "Distancia de la caja uniforme a las piezas; "
              "fuera crece geométricamente hasta 10-20 c.", unidad="c", rango=(0.1, 5.0), nivel="avanzado"),
        Param("refino", "Cajas de refino", "i", 1,
              "0 = solo fondo. 1 = cajas con la mitad de paso en la punta del ala (prolongada 3 c en la "
              "estela) o en la estela de la esfera. 2 = un cuarto de paso (x8 celdas en la caja).",
              rango=(0, 3)),
        Param("n_secc", "Secciones en envergadura", "i", 32, "Planos de la malla C-H del ala.",
              rango=(8, 200), visible_si=ES_ALA),
        Param("agrupar_punta", "Agrupamiento hacia la punta", "f", 0.5,
              "0 uniforme; 0.5 da en la punta la mitad de paso que en la raíz; más fino empeora el Poisson.",
              rango=(0.0, 0.9), nivel="avanzado", visible_si=ES_ALA),
        Param("n_sup", "Puntos sobre el perfil", "i", 192, "", rango=(64, 600), nivel="avanzado",
              visible_si=ES_ALA),
        Param("n_mer", "Puntos en el meridiano", "i", 64, "", rango=(16, 400), visible_si=ES_ESFERA),
        Param("n_theta", "Puntos en el ángulo (semiesfera)", "i", 24, "", rango=(8, 200), visible_si=ES_ESFERA),
        Param("dn_esfera", "Primera celda (esfera)", "f", 0.005, "Normal a la pared, en c.", unidad="c",
              rango=(1e-6, 0.1), nivel="avanzado", visible_si=ES_ESFERA),
    ), "Fondo, refinos y malla del cuerpo (y+ < 1 se ajusta solo con Re en el ala)."),
    Bloque("Integración temporal", (
        Param("dt", "Paso de tiempo", "f", 5e-3, "", unidad="c/U", rango=(1e-5, 0.1)),
    ), "Paso temporal."),
    K.bloque_ejecucion(t_final=15.0, min_t=8.0, extra=(
        Param("gpus", "GPUs por caso", "c", "auto",
              "auto = una GPU si el caso cabe en ella y las dos (bloques repartidos por memoria) si no. "
              "Repartir un caso que cabe no acelera (limita Python, no la GPU: x0.99 medido); para "
              "exprimir el hardware, un caso en cada GPU. 'Dos' fuerza el reparto.",
              opciones=(("auto", "Automático"), ("dos", "Dos GPUs")), nivel="avanzado"),
        Param("vivo_s", "Vista en vivo cada", "f", 60.0,
              "Volcado submuestreado del campo 3D para el visor (~10 MB).", unidad="s", rango=(5.0, 3600.0),
              nivel="avanzado"),
    )),
]
PRESETS = {
    "Esfera · Re 100 laminar (v31)": {"pieza": "esfera", "re": 100.0, "alfa": 0.0, "turbulento": False,
                                      "h_fondo": 0.08, "dt": 0.01, "t_final": 30.0, "min_t": 20.0,
                                      "refino": 1},
    "Ala AR 6 · NACA 0012 · Re 1e6 · α 5 (v32)": {"pieza": "ala", "re": 1e6, "alfa": 5.0,
                                                   "semienvergadura": 3.0, "h_fondo": 0.07, "refino": 1,
                                                   "t_final": 15.0, "min_t": 8.0},
}
VISTAS = ("vel", "p")


def config(p):
    """Parametros de la app -> config de `curvo3d.aeronave`."""
    cfg = {"re": float(p["re"]), "alfa": float(p["alfa"]), "dt": float(p["dt"]),
           "turbulento": bool(p["turbulento"]),
           "transicion": p.get("transicion", "none") if p["turbulento"] else "none",
           "ncrit": float(p.get("ncrit") or 9.0), "refino": int(p["refino"]),
           "gpus": [0, 1] if p.get("gpus") == "dos" else "auto"}
    if p["pieza"] == "esfera":
        r = float(p["radio"])
        cfg["piezas"] = [{"tipo": "esfera", "radio": r, "n_mer": int(p["n_mer"]), "n_theta": int(p["n_theta"]),
                          "dn": float(p["dn_esfera"]), "crecimiento": 1.1, "distancia": 2.0 * r}]
        cfg["s_ref"] = float(np.pi * r * r / 2)
        e = 3.2 * r
        cfg["fondo"] = {"caja": [-e, 6.0 * r, -e, e, e], "h": float(p["h_fondo"]), "razon": 1.2}
    else:
        cfg["piezas"] = [{"tipo": "ala", "perfil": str(K.ruta_geometria(p["perfil"])),
                          "semienvergadura": float(p["semienvergadura"]),
                          "estrechamiento": float(p["estrechamiento"]), "flecha": float(p["flecha"]),
                          "diedro": float(p["diedro"]), "torsion": float(p["torsion"]),
                          "n_secc": int(p["n_secc"]), "agrupar_punta": float(p["agrupar_punta"]),
                          "n_sup": int(p["n_sup"])}]
        cfg["fondo"] = {"h": float(p["h_fondo"]), "margen": float(p["margen"]), "razon": 1.25}
    return cfg


def sugerir(p):
    out = {}
    if p.get("pieza") == "esfera" and p.get("re"):
        out["dt"] = 0.01 if float(p["re"]) <= 1e3 else 5e-3
        out["turbulento"] = float(p["re"]) > 2e5
    elif p.get("re"):
        out["transicion"] = "gamma_retheta" if float(p["re"]) < 1e6 else "none"
    return out


def _celdas(piezas):
    return [int(np.prod([n - 1 for n in np.shape(a["X"])])) for a in piezas]


# la vista previa remalla solo con lo que cambia la geometria de los bloques
CLAVES_PREVIA = [q.clave for b in BLOQUES if b.nombre in ("Geometría", "Flujo", "Malla") for q in b.params]


def previsualizar(p):
    """(piezas, None, info, calidad): bloques, corte de la quimera en CPU (activa/franja/agujero) y
    memoria estimada, sin GPU."""
    from curvo3d import aeronave as ae
    from curvo3d.quimera3d import tipos_sin_solver
    piezas, _, cfg = ae.piezas_de(config(p))
    fallos, avisos = [], []
    try:
        tipos, huerfanas = tipos_sin_solver(piezas)
    except ValueError as e:              # volumen <= 0 en algun bloque
        tipos, huerfanas = None, 0
        fallos.append(str(e))
    n = _celdas(piezas)
    if huerfanas:
        fallos.append(f"{huerfanas} celdas de franja sin donante: agranda el fondo o la caja de refino")
    gb = sum(n) * ae.KB_CELDA / 1e6
    if gb > 0.85 * 12:
        avisos.append(f"{gb:.1f} GB de GPU estimados: se repartirá entre las dos GPUs")
    info = {"bloques": [(a["nombre"], a["tipo"], c) for a, c in zip(piezas, n)], "gb": gb,
            "refinos": cfg["refinos"], "tipo": tipos, "huerfanas": huerfanas}
    q = {"valida": not fallos, "fallos": fallos, "avisos": avisos, "n_celdas": sum(n)}
    if tipos is not None:
        q["activas"] = int(sum((t == 0).sum() for t in tipos))
    return piezas, None, info, q



def validar(p):
    a = K.avisos_ejecucion(p)
    if p.get("pieza") == "esfera" and p.get("turbulento") and float(p.get("re") or 0) < 1e4:
        a.append(Aviso("aviso", "esfera a Re < 1e4: el flujo es laminar (desactiva la turbulencia)", "turbulento"))
    if p.get("transicion") == "gamma_retheta" and not p.get("turbulento"):
        a.append(Aviso("error", "Re_Gamma necesita SA (turbulencia activada)", "transicion"))
    if p.get("dtype") == "float64":
        a.append(Aviso("info", "float64 en la 3070 Ti va a 1/64: solo para comprobar", "dtype"))
    return a


def correr(p, carpeta, ev):
    from curvo.convergencia import ParadaFuerzas
    from curvo3d import aeronave as ae, correr as cr
    ev.progreso(0.0, "generando mallas y cortando la quimera")
    q, cfg = ae.construir(config(p), dtype=np.dtype(p["dtype"]))
    res = q.resumen()
    ev.log("quimera: " + "  ".join(f"{k} {v['celdas']:,} ({v['activas']:,} act)" for k, v in res.items()
                                   if isinstance(v, dict))
           + "  GPU " + ", ".join(f"{x.nombre}:{x.dev.id}" for x in q.b))
    if res["huerfanas"]:
        ev.aviso(f"{res['huerfanas']} celdas de franja con donante lejano", "aviso")
    tol = float(p.get("tol_fuerzas") or 0.0)
    parada = ParadaFuerzas(tol=tol if tol > 0 else 1e-12, min_t=p.get("min_t") or 0.0)
    k0 = 0
    pt = ev.tomar("incompresible3d")
    if pt is not None:
        meta, grupos = pt
        for g, x in enumerate(q.b):
            with x.dev:
                x.poner_estado(grupos[f"s{g}"])
        k0 = int(meta["k"])
        for r in ev.historia:
            parada.anotar(r["t"], r["CL"], r["CD"])
    import time
    t0 = time.time()
    out = cr.marchar(q, cfg, carpeta, p["t_final"], min_t=p.get("min_t") or 0.0, tol=tol,
                     cada=int(p["cada_historia"]), ev=ev, vivo_s=p.get("vivo_s"), k0=k0, parada=parada)
    r = out["resumen"]
    h = ev.historia
    conv = bool(r.get("convergida"))
    cl = r.get("Cl") if conv else (h[-1]["CL"] if h else None)
    cd = r.get("Cd") if conv else (h[-1]["CD"] if h else None)
    ymax = max(out["y_mas"].values(), default=None)
    res = {"motivo": out["motivo"], "t": out["t"], "CL": cl, "CD": cd,
           "L_D": cl / cd if cl is not None and cd else None, "y_mas_max": ymax,
           "celdas": sum(v["celdas"] for v in res.values() if isinstance(v, dict)),
           "s_por_paso": out["s_por_paso"], "segundos": time.time() - t0, "detalle": out}
    try:        # figuras sin pantalla para la pagina Resultados (el visor 3D lee campos/)
        from curvo3d import vista as V
        V.render(str(carpeta), ["solido", "malla", "corte_z", "corte_x", "iso", "corrientes"],
                 xs=(1.5, 3.0) if p["pieza"] == "ala" else (0.0, 1.5), salida=str(carpeta) + "/figuras")
    except Exception as e:  # noqa: BLE001  las figuras no deben tumbar un caso ya calculado
        ev.aviso(f"figuras 3D: {e}", "info")
    if ymax is not None and ymax >= 1.0:
        ev.aviso(f"y+ max medido {ymax:.2f} >= 1: el caso NO vale (protocolo)")
    ev.log(f"fin ({out['motivo']}) t*={out['t']:.2f}  CL {cl}  CD {cd}  y+max {ymax}")
    return res
