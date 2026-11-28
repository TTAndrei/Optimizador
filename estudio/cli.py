"""Linea de ordenes de Estudio. Todo sale en JSON por stdout: pensada para agentes.

    python -m estudio modulos
    python -m estudio describir incompresible
    python -m estudio sugerir incompresible -p re=1e6
    python -m estudio validar incompresible caso.json -p alfa=4
    python -m estudio malla incompresible -p perfil=profiles/E387.dat
    python -m estudio lanzar incompresible -p re=1e5 -p alfa=[0,4,8] --nombre polar
    python -m estudio estado ID | parar ID | resultados ID | runs

`-p clave=valor` acepta JSON (listas para lotes) o texto. Un caso.json puede ser
`{"modulo":..., "params":{...}}` o solo el dict de parametros.
"""
import argparse
import json
import sys
from pathlib import Path

from estudio.nucleo import cola, esquema, registro, runs
from estudio.nucleo.eventos import a_json


def _valor(texto):
    try:
        return json.loads(texto)
    except json.JSONDecodeError:
        return texto


def leer_params(caso=None, pares=()):
    p = {}
    if caso:
        d = json.loads(Path(caso).read_text(encoding="utf-8"))
        p.update(d.get("params", d) if isinstance(d, dict) else {})
    for par in pares:
        k, _, v = par.partition("=")
        p[k.strip()] = _valor(v)
    return p


# --- funciones de la API (las mismas que usa el servidor MCP) ---------------------------
def modulos():
    return [{"id": m.ID, "nombre": m.NOMBRE, "descripcion": m.DESCRIPCION} for m in registro.modulos().values()]


def describir(modulo):
    return esquema.describir(registro.modulo(modulo))


def sugerir(modulo, params):
    m = registro.modulo(modulo)
    p = esquema.completar(m, params)
    return m.sugerir(p) if hasattr(m, "sugerir") else {}


def validar(modulo, params):
    m = registro.modulo(modulo)
    p, avisos = esquema.comprobar(m, esquema.completar(m, params))
    return {"valido": not any(a.nivel == "error" for a in avisos), "avisos": [a.a_dict() for a in avisos],
            "casos": len(esquema.expandir(m, p)), "sugerido": m.sugerir(p) if hasattr(m, "sugerir") else {}}


def malla(modulo, params, figura=None):
    from estudio import comun as K
    m = registro.modulo(modulo)
    p, avisos = esquema.comprobar(m, esquema.completar(m, params))
    if any(a.nivel == "error" for a in avisos):
        return {"valido": False, "avisos": [a.a_dict() for a in avisos]}
    p = esquema.expandir(m, p)[0]
    if getattr(m, "VISOR", "2d") == "3d":            # bloques 3D: celdas, memoria y validez
        _, _, info, q = m.previsualizar(p)
        return {"valido": q["valida"], "calidad": q, "bloques": info["bloques"], "gb_gpu": info["gb"],
                "refinos": info["refinos"]}
    X, Y, info = K.generar_malla(p)
    q = K.calidad(X, Y, info)
    out = {"valido": q["valida"], "forma": list(X.shape), "calidad": q, "y_mas_estimado": K.ymas_estimado(p)}
    if figura:
        K.figura_malla(X, Y, info, figura, p.get("perfil", ""))
        out["figura"] = str(Path(figura).resolve())
    return out


def lanzar(modulo, params, nombre=None, gpu=None, guardar="todo"):
    m = registro.modulo(modulo)
    p, avisos = esquema.comprobar(m, esquema.completar(m, params))
    errores = [a.a_dict() for a in avisos if a.nivel == "error"]
    if errores:
        return {"lanzado": False, "errores": errores}
    casos = esquema.expandir(m, p)
    if len(casos) == 1:
        carpeta = runs.crear(modulo, casos[0], nombre, guardar=guardar)
        runs.lanzar(carpeta, gpu)
    else:
        carpeta = cola.crear_lote(modulo, casos, nombre, guardar)
        cola.lanzar_lote(carpeta)
    return {"lanzado": True, "id": carpeta.name, "carpeta": str(carpeta), "casos": len(casos),
            "avisos": [a.a_dict() for a in avisos]}


def estado(id_):
    return runs.estado(runs.ruta(id_))


def parar(id_):
    runs.parar(runs.ruta(id_))
    return {"parada_pedida": id_}


def pausar(id_):
    runs.pausar(runs.ruta(id_))
    return {"pausa_pedida": id_}


def reanudar(id_, gpu=None):
    runs.reanudar(runs.ruta(id_), gpu)
    return {"reanudado": id_}


def resultados(id_):
    c = runs.ruta(id_)
    est = runs.estado(c)
    if est.get("lote"):
        return {"lote": id_, "casos": [{"id": h["id"], "params": json.loads((c / h["id"] / "caso.json").read_text())["params"],
                                        "resultados": runs.resultados(c / h["id"])} for h in est["hijos"]]}
    figs = sorted(str(f) for f in (c / "figuras").glob("*.png")) if (c / "figuras").exists() else []
    return {"id": id_, "estado": est.get("estado"), "resultados": runs.resultados(c), "figuras": figs}


def lista_runs(limite=30):
    return [{k: e.get(k) for k in ("id", "modulo", "nombre", "estado", "progreso", "texto", "resumen")}
            for e in runs.listar(limite)]


def main(argv=None):
    a = argparse.ArgumentParser(prog="estudio", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = a.add_subparsers(dest="orden", required=True)
    sub.add_parser("modulos")
    sub.add_parser("describir").add_argument("modulo")
    for n in ("sugerir", "validar", "malla", "lanzar"):
        s = sub.add_parser(n)
        s.add_argument("modulo")
        s.add_argument("caso", nargs="?")
        s.add_argument("-p", "--param", action="append", default=[], metavar="CLAVE=VALOR")
        if n == "lanzar":
            s.add_argument("--nombre")
            s.add_argument("--gpu", type=int)
        if n == "malla":
            s.add_argument("--figura")
    for n in ("estado", "parar", "pausar", "reanudar", "resultados"):
        sub.add_parser(n).add_argument("id")
    sub.add_parser("runs").add_argument("--limite", type=int, default=30)
    o = a.parse_args(argv)

    if o.orden == "modulos":
        r = modulos()
    elif o.orden == "describir":
        r = describir(o.modulo)
    elif o.orden in ("sugerir", "validar", "malla", "lanzar"):
        p = leer_params(o.caso, o.param)
        if o.orden == "lanzar":
            r = lanzar(o.modulo, p, o.nombre, o.gpu)
        elif o.orden == "malla":
            r = malla(o.modulo, p, o.figura)
        else:
            r = globals()[o.orden](o.modulo, p)
    elif o.orden == "runs":
        r = lista_runs(o.limite)
    else:
        r = {"estado": estado, "parar": parar, "pausar": pausar, "reanudar": reanudar,
             "resultados": resultados}[o.orden](o.id)
    json.dump(a_json(r), sys.stdout, indent=1, ensure_ascii=False)
    print()


if __name__ == "__main__":
    main()
