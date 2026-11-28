"""Piezas que comparten los modulos: geometria, bloques de malla, sugerencias del protocolo,
y+ y el bucle del solver incompresible.

Las ayudas son las de `archivo/gui_vieja/gui/params_spec.py` (resumidas de los docstrings de `curvo/malla.py`:
numeros medidos). Los defectos son la configuracion estandar de docs/PROTOCOLO_SIMULACION.md.
"""
import time
from pathlib import Path

import numpy as np

from estudio.nucleo.esquema import Aviso, Bloque, Param

RAIZ = Path(__file__).resolve().parents[1]

C, O, SUELO = "C", "O", "suelo"
SOLO_C = {"topologia": C}
SOLO_O = {"topologia": O}
SOLO_SUELO = {"topologia": SUELO}
C_U_O = {"topologia": (C, O)}


def geometrias():
    """Rutas relativas de las geometrias disponibles: todo profiles/ y los .dat de cuerpos/coches/."""
    out = [f for f in sorted((RAIZ / "profiles").iterdir()) if f.is_file()]
    out += sorted((RAIZ / "cuerpos" / "coches").glob("*.dat"))
    return [str(f.relative_to(RAIZ)) for f in out]


def ruta_geometria(nombre):
    p = Path(nombre)
    for c in (p, RAIZ / p, RAIZ / "profiles" / p):
        if c.is_file():
            return c
    raise FileNotFoundError(f"no existe la geometría: {nombre}")


# --------------------------------------------------------------------- parametros
def p_geometria(defecto="profiles/NACA_0012_sharp", topologias=(C, O, SUELO)):
    ops = {C: (C, "C (perfil)"), O: (O, "O (cuerpo romo)"), SUELO: (SUELO, "C sobre suelo")}
    return Bloque("Geometría", (
        Param("perfil", "Geometría", "perfil", defecto,
              "Fichero .dat Selig (perfiles en profiles/, cuerpos en cuerpos/coches/). No se escala, no "
              "se rota y no se recorta el borde de salida: el ángulo se aplica inclinando la corriente."),
        Param("topologia", "Topología de malla", "c", topologias[0],
              "C: perfil con borde de salida y corte de estela (lo estándar).\n"
              "O: cuerpo cerrado romo (cilindro, coche); sin corte, costura periódica. Sin cabeceo ni "
              "transición.\n"
              "Suelo: C que cierra contra un suelo móvil (efecto suelo, alerón, coche). alfa = 0: el "
              "suelo corre en x; la incidencia se pone girando la geometría.",
              opciones=tuple(ops[t] for t in topologias), nivel="basico"),
    ), "Qué cuerpo y qué tipo de malla.")


def p_reynolds(defecto=1e5):
    return Param("re", "Reynolds", "f", defecto,
                 "Re con la cuerda (o la longitud del cuerpo). Fija la malla (y+ < 1), la precisión y el dt "
                 "sugeridos: pulsa 'sugerido' al cambiarlo.\n"
                 "  1e5 -> dn 4.5e-5, float32\n  1e6 -> dn 8.6e-6, float32\n  1e7 -> dn 1.4e-6, float64",
                 rango=(1.0, 1e10), barrible=True)


BLOQUES_MALLA = (
    Bloque("Malla: junto a la pared", (
        Param("dn_pared", "Altura de la 1.ª celda (pared)", "f", 4.5e-5,
              "Grosor de la primera celda pegada al cuerpo. Es el parámetro que manda: fija la capa límite y casi todo lo "
              "demas.\n  2e-3 -> y+ ~ 10 a Re=1e5\n  4.5e-5 -> y+ < 1 en toda la pared a Re=1e5\n"
              "Regla del protocolo: y+ max < 1 SIEMPRE; si sale >= 1 el caso no vale.",
              unidad="c", rango=(1e-9, 0.1)),
        Param("n_capas_pared", "Capas finas junto a la pared", "i", 15,
              "Capas pegadas a la pared con espaciado casi constante (bloque de capa límite).\n"
              "Medido: 25 dan el mismo y+ y reparto que 15.", rango=(0, 200), nivel="avanzado"),
        Param("crecimiento_pared", "Crecimiento de las capas finas", "f", 1.0,
              "Razón de crecimiento dentro del bloque de capa límite. 1.0 = espaciado constante.",
              rango=(1.0, 1.5), nivel="avanzado"),
        Param("ajustar_dn_pared", "Ajuste por radio de morro", "f", 0.0,
              "Recorta la altura de la 1.ª celda a este factor por el radio del borde de ataque. 0 = desactivado.\n"
              "AVISO medido: sobre el historial del GA EMPEORA (12.1 % de mallas válidas frente a 15.9 %).",
              rango=(0.0, 10.0), nivel="avanzado", visible_si=SOLO_C),
    ), "Primera celda y bloque de capa límite."),
    Bloque("Malla: puntos sobre el cuerpo", (
        Param("exactitud", "Modo exactitud", "b", False,
              "Malla para cifras citables: 512 puntos en superficie, 128 en estela, crecimiento 1.08 "
              "(~x2.7 celdas). Cl/Cd a <= 0.6 % de la malla 768 (la estándar a 1.5-5 %). Pulsa 'sugerido'."),
        Param("n_sup", "Puntos sobre el cuerpo", "i", 256,
              "Puntos a lo largo del contorno del cuerpo (extradós + intradós). Estándar 256 (perfil) o 400 (malla O); exactitud 512.\n"
              "Medido: 256 -> 512 da Cl/Cd a <= 0.6 % de la malla 768 (la estándar a 1.5-2 % / 2-5 %).",
              rango=(16, 4096)),
        Param("razon_le", "Concentración en el borde de ataque", "f", 0.08,
              "Separacion de puntos en el borde de ataque (morro) como fracción de la separacion máxima. Más bajo = más puntos en el morro.",
              rango=(0.001, 1.0), nivel="avanzado", visible_si=SOLO_C),
        Param("ancho_le", "Zona concentrada en el borde de ataque", "f", 0.05,
              "Anchura del agrupamiento del borde de ataque, en fracción del arco total.",
              rango=(0.001, 0.5), nivel="avanzado", visible_si=SOLO_C),
        Param("razon_te", "Concentración en el borde de salida", "f", 0.15,
              "Como la del borde de ataque, en el borde de salida (cola).",
              rango=(0.001, 1.0), nivel="avanzado", visible_si=SOLO_C),
        Param("ancho_te", "Zona concentrada en el borde de salida", "f", 0.05,
              "Anchura del agrupamiento del borde de salida, en fracción del arco total.",
              rango=(0.001, 0.5), nivel="avanzado", visible_si=SOLO_C),
        Param("razon_curvatura", "Concentración en esquinas", "f", 0.15,
              "Malla O: espaciado mínimo/máximo en los puntos de curvatura alta (esquinas, morro).",
              rango=(0.01, 1.0), nivel="avanzado", visible_si={"topologia": (O, SUELO)}),
    ), "Reparto de puntos sobre el cuerpo."),
    Bloque("Malla: borde de salida", (
        Param("base_recta", "Mallar la base plana del borde de salida", "b", False,
              "Malla la base plana real de un borde de salida romo (con espesor) (parche Winslow). 97 % de mallas válidas con gap <= "
              "0.6 % c. OJO: con dn < 6e-5 da J<=0 en la esquina; el sugerido para Re > 1e5 la apaga.",
              nivel="avanzado", visible_si=SOLO_C),
        Param("cola_te", "Cola que cierra el borde de salida", "f", 4.0,
              "Si el borde de salida tiene espesor (gap) y no se malla su base, se cierra con una cola en "
              "punta de esta longitud, en multiplos del gap. Ventana útil 2.5-6. "
              "Es geometría inventada: se avisa por encima del 1 % de cuerda.",
              unidad="gaps", rango=(0.0, 20.0), nivel="avanzado", visible_si=SOLO_C),
    ), "Solo actúa si el perfil tiene base finita."),
    Bloque("Malla: tamaño del dominio", (
        Param("distancia_lejos", "Tamaño del dominio (arriba, abajo y delante)", "f", 8.0,
              "Distancia desde el cuerpo hasta el borde exterior de la malla, la misma hacia arriba, hacia "
              "abajo y por delante (en malla O, en todas direcciones). Hacia atrás manda 'Fin del dominio "
              "por detrás'.\n  Incompresible: 8 c\n  Compresible con sustentación: 100 c (las ondas de "
              "presión llegan lejos)\nEl y+ también depende de esto (v25: 50 c da 0.77, 8 c da 2.8 a Re 6e6).",
              unidad="c", rango=(1.0, 500.0), visible_si=C_U_O),
        Param("x_out", "Fin del dominio por detrás (x)", "f", 18.0,
              "Coordenada x del borde trasero de la malla, por donde sale el flujo. El borde de ataque esta "
              "en x = 0 y el de salida en x = 1: 18 deja 17 cuerdas de estela detrás del perfil. Pesa más "
              "que el tamaño lateral: cortar la estela es el error dominante.", unidad="c", rango=(1.5, 500.0), visible_si=SOLO_C),
        Param("n_estela", "Puntos en la estela", "i", 64,
              "Puntos a lo largo de la estela, desde el borde de salida hasta el final del dominio. Se "
              "ponen los mismos encima y debajo de la línea de corte de la malla C.",
              rango=(8, 2048), nivel="avanzado", visible_si=SOLO_C),
        Param("crecimiento", "Crecimiento de las capas hacia fuera", "f", 1.12,
              "Cuánto más gruesa es cada capa de celdas que la anterior al alejarse del cuerpo (fuera del "
              "bloque de pared). 1.12 = 12 % más por capa. Estándar 1.12, exactitud 1.08.",
              rango=(1.01, 1.5)),
        Param("dn_max", "Grosor máximo de capa", "f", None,
              "Tope al grosor de las capas lejos del cuerpo. Vacío = sin tope (la más gruesa mide ~1/8 de "
              "su distancia al cuerpo).",
              unidad="c", rango=(1e-6, 100.0), nivel="avanzado", opcional=True),
        Param("aspecto_max", "Alargamiento máximo de la 1.ª celda", "f", 177.8,
              "Largo/alto máximo de la primera celda junto a la pared y la estela: donde los puntos estan "
              "muy separados (estela lejana) engorda la primera capa para no pasar de esto. El sugerido lo "
              "ajusta al paso de pared para Re > 1e5.", rango=(1.0, 1e7), nivel="avanzado"),
    ), "Hasta donde llega la malla alrededor del cuerpo. Arriba/abajo/delante y detrás se fijan por separado."),
    Bloque("Malla: suelo (efecto suelo)", (
        Param("hueco", "Hueco entre cuerpo y suelo", "f", None,
              "Distancia vertical del punto más bajo del cuerpo al suelo, en longitudes del cuerpo. Vacío = el suelo "
              "es y = 0 del .dat (los coches de cuerpos/ vienen así). Alerón: carga máxima en h/c 0.15-0.2 "
              "(v12).", unidad="L", rango=(1e-3, 10.0), visible_si=SOLO_SUELO, opcional=True),
        Param("entrada", "Dominio por delante", "f", 5.0, "Distancia del morro del cuerpo al borde delantero (por donde entra el aire).", unidad="L",
              rango=(1.0, 100.0), nivel="avanzado", visible_si=SOLO_SUELO),
        Param("salida", "Dominio por detrás", "f", 15.0, "Distancia de la cola del cuerpo al borde trasero (por donde sale el aire).", unidad="L",
              rango=(1.0, 200.0), nivel="avanzado", visible_si=SOLO_SUELO),
        Param("techo", "Dominio por encima", "f", 8.0, "Distancia del punto más alto del cuerpo al borde superior.", unidad="L",
              rango=(1.0, 100.0), nivel="avanzado", visible_si=SOLO_SUELO),
        Param("dn_suelo", "Altura de la 1.ª celda sobre el suelo", "f", None,
              "Grosor de la primera celda pegada al suelo. Vacío = el mismo que el del cuerpo.",
              unidad="L", rango=(1e-9, 0.1), nivel="avanzado", visible_si=SOLO_SUELO, opcional=True),
    ), "Malla C que cierra contra un suelo móvil."),
    Bloque("Malla: generador (avanzado)", (
        Param("mezcla_volumen", "Suavizado de volumen", "f", 0.30,
              "0 = el area de cada celda sigue el espaciado exacto; 1 = versión suavizada. Subirlo alisa "
              "el campo lejano (94 -> 30 celdas cruzadas).", rango=(0.0, 1.0), nivel="avanzado"),
        Param("disipacion", "Disipación de marcha", "f", 0.30,
              "Amortiguacion implícita sobre el INCREMENTO de cada paso; sostiene las zonas concavas.",
              rango=(0.0, 5.0), nivel="avanzado"),
        Param("disipacion_curva", "Disipación por curvatura", "f", 8.0,
              "Refuerzo donde la superficie es concava. Reforzar las convexas EMPEORA (25 -> 41 celdas "
              "cruzadas).", rango=(0.0, 100.0), nivel="avanzado"),
    ), "Generador hiperbólico (avanzado)."),
)

CLAVES_MALLA = [p.clave for b in BLOQUES_MALLA for p in b.params]


P_GUARDAR = Param("guardar_min", "Guardar punto de reanudación cada", "f", 10.0,
                  "Cada cuánto se guarda el estado para poder seguir tras pausar, apagar el PC o un corte de luz "
                  "(Pausar y el apagado normal guardan en el momento). Lo que se pierde en un corte es como mucho "
                  "esto.", unidad="min", rango=(0.5, 1440.0), nivel="avanzado")


def bloque_ejecucion(t_final=40.0, tol=1e-3, min_t=15.0, con_parada=True, extra=()):
    ps = [Param("t_final", "Duración máxima simulada", "f", t_final,
                "Tope en tiempos convectivos c/U (1 = lo que tarda el aire en recorrer una cuerda). Protocolo: 40 en estacionarios; oscilantes >= 60 y media "
                "sobre periodos enteros.", unidad="c/U", rango=(0.01, 1e5))]
    if con_parada:
        ps += [Param("tol_fuerzas", "Parar cuando Cl y Cd varíen menos de", "f", tol,
                     "Para cuando Cl y Cd dejan de moverse por encima de esta tolerancia absoluta "
                     "(1e-3 = protocolo). 0 = correr hasta el tope (estudios de malla).",
                     rango=(0.0, 1.0)),
               Param("min_t", "Duración mínima antes de poder parar", "f", min_t,
                     "Antes de esto no se declara convergido. Con 5, alfa=11 se dio por convergido en "
                     "pleno transitorio: 15 es el protocolo.", unidad="c/U", rango=(0.0, 1e5),
                     nivel="avanzado")]
    ps += [Param("cada_historia", "Guardar Cl/Cd cada (pasos)", "i", 20,
                 "Cada cuantos pasos se apunta Cl/Cd (baja la pared a la CPU: sincroniza la GPU).",
                 rango=(1, 100000), nivel="avanzado"),
           Param("cada_campo", "Guardar campo completo cada (pasos)", "i", 80,
                 "Cada cuantos pasos se guarda un campo a disco (para video offline). 0 = solo el final.",
                 rango=(0, 1000000), nivel="avanzado"),
           Param("backend", "Cálculo en", "c", "cupy", "GPU (cupy) o CPU (numpy). Kernels fundidos: x15.9 en GPU.",
                 opciones=(("cupy", "GPU"), ("numpy", "CPU")), nivel="avanzado"),
           Param("dtype", "Precisión", "c", "float32",
                 "En la 3070 Ti fp64 va a 1/64 de fp32. float32 hasta Re 1e6; float64 desde 1e7 (dn < 2e-6 "
                 "da NaN en f32). f64 cambia Cl 0.96 %, irrelevante frente al error de malla.",
                 opciones=("float32", "float64")), P_GUARDAR]
    return Bloque("Ejecución", tuple(ps) + tuple(extra), "Duración, parada y recursos.")


# --------------------------------------------------------------------- sugerencias
def figura_malla(X, Y, info, ruta, titulo):
    """PNG de la malla segun su topologia (C, O o suelo)."""
    topo = info.get("topologia")
    if topo == "O":
        from curvo.malla_o import dibujar_o
        dibujar_o(X, Y, str(ruta), titulo)
    elif topo == "C_suelo":
        from curvo.malla_suelo import dibujar_suelo
        dibujar_suelo(X, Y, info, str(ruta), titulo)
    else:
        from curvo import malla as M
        M.dibujar(X, Y, str(ruta), titulo=titulo)


def sugerir_malla(p):
    """Malla, precision y dt del protocolo para el Re (y+ < 1)."""
    from curvo import malla as M
    re = p.get("re")
    if isinstance(re, list):
        re = max(re)
    out = {}
    if re:
        kw = M.malla_para_re(float(re))
        out.update(dn_pared=kw.get("dn_pared", M.DN_PARED), base_recta=kw.get("base_recta", True),
                   aspecto_max=kw.get("aspecto_max", M.ASPECTO_MAX), dtype=M.precision_para_re(float(re)))
    if p.get("topologia") == O:
        out["n_sup"] = 400
    if p.get("exactitud"):
        out.update(n_sup=512, n_estela=128, crecimiento=1.08)
    return out


# --------------------------------------------------------------------- malla
def generar_malla(p):
    """(X, Y, info) segun la topologia; kwargs tomados de los parametros del esquema."""
    from curvo import malla as M
    px, py = M.leer_dat(ruta_geometria(p["perfil"]))
    comun = dict(dn_pared=p["dn_pared"], crecimiento=p["crecimiento"], n_sup=p["n_sup"],
                 n_capas_pared=p["n_capas_pared"], crecimiento_pared=p["crecimiento_pared"],
                 aspecto_max=p["aspecto_max"], dn_max=np.inf if p.get("dn_max") is None else p["dn_max"],
                 mezcla_volumen=p["mezcla_volumen"], disipacion=p["disipacion"],
                 disipacion_curva=p["disipacion_curva"])
    topo = p.get("topologia", C)
    if topo == O:
        from curvo.malla_o import generar_o
        return generar_o(px, py, distancia_lejos=p["distancia_lejos"], razon=p["razon_curvatura"], **comun)
    if topo == SUELO:
        from curvo.malla_suelo import generar_suelo
        comun.pop("dn_max")
        return generar_suelo(px, py, 0.0 if p.get("hueco") is None else float(np.min(py)) - p["hueco"], dn_suelo=p.get("dn_suelo"),
                             entrada=p["entrada"], salida=p["salida"], techo=p["techo"],
                             razon=p["razon_curvatura"], **comun)
    return M.generar_c(px, py, distancia_lejos=p["distancia_lejos"], x_out=p["x_out"], n_estela=p["n_estela"],
                       razon_le=p["razon_le"], ancho_le=p["ancho_le"], razon_te=p["razon_te"],
                       ancho_te=p["ancho_te"], ajustar_dn_pared=p["ajustar_dn_pared"],
                       cola_te=p["cola_te"], base_recta=p["base_recta"], **comun)


def calidad(X, Y, info):
    from curvo import malla as M
    q = M.calidad(X, Y, perfil=info)
    if info.get("topologia") == "C_suelo":
        # los extremos de los cortes son columnas colapsadas en un punto (area nula a proposito):
        # `calidad` las cuenta como J<=0 y oblicuas. Vale el volumen por vertices.
        q["avisos"] = q.get("avisos", []) + [f"(suelo) {f}" for f in q.get("fallos", [])]
        q["fallos"] = [] if M.metricas(X, Y)["J"].min() > 0 else ["volumen de celda <= 0"]
        q["valida"] = not q["fallos"]
        return q
    q["jacobiano_esquina_min"] = float(M.jacobiano_de_esquina(X, Y).min())
    if q["jacobiano_esquina_min"] <= 0:
        q["valida"] = False
        q.setdefault("fallos", []).append("jacobiano de esquina <= 0 (pajaritas)")
    return q


def ymas_estimado(p):
    """y+ de la primera celda con Cf de placa plana turbulenta (orientativo, se mide al correr)."""
    re = p.get("re")
    if not re or isinstance(re, list) or "dn_pared" not in p:
        return None
    cf = 0.026 / float(re) ** (1 / 7)
    return float(p["dn_pared"] * float(re) * np.sqrt(cf / 2) * 1.6)  # x1.6: pico de succion del morro


def avisos_malla(p):
    a = []
    yp = ymas_estimado(p)
    if yp is not None and yp >= 1.0:
        a.append(Aviso("aviso", f"y+ estimado {yp:.2f} >= 1: baja 'Paso de pared' (pulsa sugerido)", "dn_pared"))
    if p.get("topologia") == C and p.get("base_recta") and p.get("dn_pared", 1) < 6e-5:
        a.append(Aviso("aviso", "base recta con dn < 6e-5 da J<=0 en la esquina del TE: apagala", "base_recta"))
    return a


def avisos_ejecucion(p):
    a = []
    re = p.get("re")
    if re and not isinstance(re, list):
        from curvo import malla as M
        if M.precision_para_re(float(re)) == "float64" and p.get("dtype") == "float32":
            a.append(Aviso("error", "float32 da NaN con la malla de este Re (dn < 2e-6): usa float64", "dtype"))
    if p.get("tol_fuerzas", 1) > 0 and p.get("min_t", 15) < 15:
        a.append(Aviso("aviso", "min_t < 15: puede darse por convergido en pleno transitorio", "min_t"))
    return a


# --------------------------------------------------------------------- solver
def xp_de(p):
    if p.get("backend") == "cupy":
        import cupy as cp
        return cp
    return np


def a_cpu(a):
    return np.asarray(a.get() if hasattr(a, "get") else a)


def celdas_pared(info):
    if "pared" in info:
        return np.flatnonzero(np.asarray(info["pared"]))
    i0, i1 = info["perfil"]
    return np.arange(int(i0), int(i1) - 1)


def ymas(s, info):
    """y+ de la primera celda en la pared, sqrt(|u1| d1 / nu)."""
    c = celdas_pared(info)
    u = np.hypot(a_cpu(s.u[0])[c], a_cpu(s.v[0])[c])
    if getattr(s, "d_pared", None) is not None:
        d1 = a_cpu(s.d_pared[0])[c]
    else:   # laminar: sin distancia de SA, la del centro a la cara (scripts/polar_curvo.py)
        from curvo import fuerzas as fz
        g = fz.geometria_pared(s.met, info)
        d1 = np.abs((a_cpu(s.met.xc[0])[c] - g["x"]) * g["nx"] + (a_cpu(s.met.yc[0])[c] - g["y"]) * g["ny"])
    return np.sqrt(u * d1 / s.nu)


def guardar_malla(carpeta, X, Y, info, q):
    from estudio.nucleo.eventos import escribir_json
    np.savez_compressed(Path(carpeta) / "malla.npz", X=X, Y=Y, perfil=np.asarray(info["perfil"]))
    escribir_json(Path(carpeta) / "calidad.json", q)


def cp_cuerda(s, info, g):
    """Cp(x/c) de intrados y extrados: la pared de j=0 partida por el borde de ataque. `g` =
    `fz.geometria_pared` (se calcula una vez)."""
    from curvo import fuerzas as fz
    cp = fz.coeficiente_de_presion(s.met, s.p, info, s.u_inf)
    x = (g["x"] - g["x"].min()) / g["cuerda"]
    a, b = slice(None, g["i_le"] + 1), slice(g["i_le"], None)
    if np.mean(g["y"][a]) > 0:                  # que la primera rama sea el intrados
        a, b = b, a
    return {"x_intr": x[a], "cp_intr": cp[a], "x_extr": x[b], "cp_extr": cp[b]}


def campos_vivos(s):
    c = s.campos()
    out = {"vel": np.hypot(c["u"], c["v"]), "p": c["p"]}
    for k in ("nu_t", "gamma"):
        if k in c:
            out[k] = c[k] / s.nu if k == "nu_t" else c[k]
    return out


def bucle_incompresible(s, p, carpeta, ev, X, Y, info, extra=None, al_paso=None, estado_extra=None):
    """Marcha en el tiempo con parada por fuerzas, NaN, PARAR, volcado y punto de reanudacion.

    `extra(s)` -> dict de metricas adicionales por muestra (alfa en cabeceo, Q del ventilador...).
    `al_paso(s, k)` se llama tras cada paso (actualizar ventilador, chimera...).
    `estado_extra`: dict de escalares del modulo que cambian en marcha (se guarda y se restaura).
    """
    from curvo import convergencia as cvg
    from curvo import fuerzas as fz
    carpeta = Path(carpeta)
    (carpeta / "campos").mkdir(exist_ok=True)
    pasos = int(round(p["t_final"] / s.dt))
    tol = p.get("tol_fuerzas", 0.0)
    parada = cvg.ParadaFuerzas(tol=tol, min_t=p.get("min_t", 15.0)) if tol > 0 else None
    cada, cada_c = int(p["cada_historia"]), int(p["cada_campo"]) if ev.guardar_todo else 0
    t0, k_prev, t_prev, motivo = time.time(), 0, time.time(), "tope"
    k0 = reanudar_solver(ev, "incompresible", [s], parada, estado_extra)
    k_prev = max(k0, 0)
    g_pared = fz.geometria_pared(s.met, info) if info.get("topologia", "C") != "O" else None
    for k in range(max(k0, 0), pasos + 1):
        if (k % cada == 0 or k == pasos) and k != k0:
            f = fz.fuerzas(s.met, s.u, s.v, s.p, info, s.nu, s.u_inf, s.alfa, bc=s.bc_u, bc_v=s.bc_v)
            cl, cd = s.coeficientes() if s.axisim else (f["Cl"], f["Cd"])
            ahora = time.time()
            m = {"paso": k, "t": k * s.dt, "Cl": cl, "Cd": cd, "Cm": f.get("Cm", np.nan),
                 "Cd_p": f.get("Cd_presion", np.nan), "Cd_v": f.get("Cd_viscoso", np.nan),
                 "pps": (k - k_prev) / max(ahora - t_prev, 1e-9)}
            k_prev, t_prev = k, ahora
            m.update(s.continuidad())
            if extra:
                m.update(extra(s))
            ev.metricas(**m)
            if g_pared is not None:
                ev.pared(**cp_cuerda(s, info, g_pared))
            ev.progreso(k / max(pasos, 1), f"t* {k * s.dt:.2f}  Cl {cl:+.4f}  Cd {cd:.5f}")
            ev.campo(X, Y, campos_vivos(s), t=k * s.dt)
            if not (np.isfinite(cl) and np.isfinite(cd)) or abs(cl) > 50:
                motivo = "divergido"
                ev.aviso(f"divergido en t*={k * s.dt:.3f} (Cl={cl}): baja dt o revisa la malla", "error")
                break
            if parada is not None and parada.anotar(k * s.dt, cl, cd)["ok"]:
                motivo = "convergido"
                break
        if cada_c and k % cada_c == 0:
            np.savez_compressed(carpeta / "campos" / f"campo_{k:07d}.npz", t=k * s.dt, **s.campos())
        if ev.parada_pedida():
            motivo = "parado"
            break
        if k < pasos and ev.toca_guardar():
            esc = {a: float(b) for a, b in (estado_extra or {}).items() if isinstance(b, (int, float))}
            ev.guardar(meta={"fase": "incompresible", "k": k, "extra": esc}, s0=s.estado())
        if k < pasos:
            s.paso()
            if al_paso:
                al_paso(s, k)
    if g_pared is not None:
        ev.pared(forzar=True, **cp_cuerda(s, info, g_pared))
    return cerrar_incompresible(s, carpeta, ev, X, Y, info, parada, motivo, time.time() - t0)


def reanudar_solver(ev, fase, solvers, parada=None, estado_extra=None, cl="Cl", cd="Cd"):
    """Si el punto guardado es de `fase`: estado de cada solver (s0, s1...), escalares del modulo y la
    parada por fuerzas re-alimentada con la historia (determinista). Devuelve el indice del bucle o -1."""
    pt = ev.tomar(fase)
    if pt is None:
        return -1
    meta, grupos = pt
    for g, x in enumerate(solvers):
        x.poner_estado(grupos[f"s{g}"])
    if estado_extra is not None:
        estado_extra.update(meta.get("extra", {}))
    if parada is not None:
        for r in ev.historia:
            parada.anotar(r["t"], r[cl], r[cd])
    return int(meta["k"])


def cerrar_incompresible(s, carpeta, ev, X, Y, info, parada, motivo, segundos):
    from estudio.nucleo.eventos import escribir_json
    h = ev.historia
    cols = list(h[0]) if h else []
    np.savez_compressed(Path(carpeta) / "historia.npz", columnas=np.array(cols),
                        datos=np.array([[r.get(c, np.nan) for c in cols] for r in h], float))
    np.savez_compressed(Path(carpeta) / "final.npz", **s.campos())
    ev.campo(X, Y, campos_vivos(s), t=s.paso_n * s.dt, final=True)
    yp = ymas(s, info)
    t = s.paso_n * s.dt
    cola = [r for r in h if r["t"] >= 0.75 * t] or h[-1:]
    res = {"motivo": motivo, "t": t, "pasos": s.paso_n, "segundos": segundos, "celdas": int((X.shape[0] - 1) * (X.shape[1] - 1)),
           "Cl": h[-1]["Cl"] if h else None, "Cd": h[-1]["Cd"] if h else None,
           "Cm": h[-1]["Cm"] if h else None,
           "Cl_media": float(np.mean([r["Cl"] for r in cola])) if cola else None,
           "Cd_media": float(np.mean([r["Cd"] for r in cola])) if cola else None,
           "y_mas_max": float(np.nanmax(yp)) if yp.size else None,
           "y_mas_media": float(np.nanmean(yp)) if yp.size else None}
    if res["Cl_media"] is not None and res["Cd_media"]:
        res["L_D"] = res["Cl_media"] / res["Cd_media"]
    if parada is not None:
        r = parada.resumen()
        escribir_json(Path(carpeta) / "convergencia.json", r)
        res["convergencia"] = r
        if r.get("convergida"):
            res["Cl"], res["Cd"] = r["Cl"], r["Cd"]
            res["L_D"] = r["Cl"] / r["Cd"] if r["Cd"] else None
    if res["y_mas_max"] is not None and res["y_mas_max"] >= 1.0:
        ev.aviso(f"y+ max medido {res['y_mas_max']:.2f} >= 1: el caso NO vale (protocolo). Baja dn_pared.")
    ev.log(f"fin ({motivo}) t*={t:.2f}  Cl {res['Cl']}  Cd {res['Cd']}  y+max {res['y_mas_max']}")
    return res


def con_defectos(bloques, quitar=(), **defectos):
    """Copia de los bloques con otros defectos (p. ej. lejano 100 c en compresible) y sin `quitar`."""
    import dataclasses
    out = []
    for b in bloques:
        ps = tuple(dataclasses.replace(p, defecto=defectos.get(p.clave, p.defecto)) for p in b.params
                   if p.clave not in quitar)
        if ps:
            out.append(dataclasses.replace(b, params=ps))
    return out
