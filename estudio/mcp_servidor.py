"""Servidor MCP (stdio, JSON-RPC 2.0 por lineas) sobre las mismas funciones que la CLI.

Sin dependencias: el protocolo que hace falta aqui (initialize, tools/list, tools/call, ping) son
cuatro mensajes. Registro en Claude Code:

    claude mcp add estudio -- /ruta/.venv/bin/python -m estudio.mcp_servidor

(con el directorio del repo como cwd o en PYTHONPATH). Los runs lanzados aqui se ven en la GUI.
"""
import contextlib
import json
import sys
import traceback

from estudio import cli
from estudio.nucleo.eventos import a_json

VERSION = "2025-06-18"
_ID = {"type": "string", "description": "id del run (carpeta en runs/estudio) que devolvio 'lanzar' o 'runs'"}
_MOD = {"type": "string", "description": "id del modulo: ver 'modulos'"}
_PAR = {"type": "object", "description": "parametros {clave: valor}; los que falten toman su defecto. "
                                         "Una lista en un parametro barrible lanza un lote (2 GPUs)."}

HERRAMIENTAS = {
    "modulos": ("Lista los analisis disponibles (mallado, incompresible, compresible, con movimiento, GA).",
                {}, [], lambda a: cli.modulos()),
    "describir": ("Esquema completo de un modulo: cada parametro con tipo, defecto, unidad, rango, ayuda "
                  "(valores medidos), nivel y cuando aplica; ademas ejemplos (presets). Leelo antes de lanzar.",
                  {"modulo": _MOD}, ["modulo"], lambda a: cli.describir(a["modulo"])),
    "sugerir": ("Valores que propone el protocolo para estos parametros (malla para y+ < 1 segun Re, precision, "
                "dt, t_final...). Aplicalos salvo motivo.", {"modulo": _MOD, "params": _PAR}, ["modulo"],
                lambda a: cli.sugerir(a["modulo"], a.get("params") or {})),
    "validar": ("Comprueba un caso sin lanzarlo: errores, avisos, numero de casos del lote y sugerencias.",
                {"modulo": _MOD, "params": _PAR}, ["modulo"], lambda a: cli.validar(a["modulo"], a.get("params") or {})),
    "malla": ("Genera la malla del caso (CPU, segundos) y devuelve su calidad e y+ estimado; con 'figura' "
              "(ruta .png) la dibuja.", {"modulo": _MOD, "params": _PAR, "figura": {"type": "string"}}, ["modulo"],
              lambda a: cli.malla(a["modulo"], a.get("params") or {}, a.get("figura"))),
    "lanzar": ("Lanza el caso en segundo plano (GPU) y devuelve su id. Listas en parametros barribles = lote "
               "repartido en las dos GPUs. Sigue el progreso con 'estado'.",
               {"modulo": _MOD, "params": _PAR, "nombre": {"type": "string"},
                "gpu": {"type": "integer", "description": "GPU para un caso suelto; omitir = la principal (3070 Ti)"},
                "guardar": {"type": "string", "enum": ["todo", "resultados", "nada"],
                            "description": "todo (defecto); resultados = sin campos intermedios ni reanudacion; "
                                           "nada = prueba, se borra al acabar"}},
               ["modulo"], lambda a: cli.lanzar(a["modulo"], a.get("params") or {}, a.get("nombre"), a.get("gpu"),
                                                a.get("guardar", "todo"))),
    "estado": ("Estado de un run: corriendo/pausado/interrumpido/terminado/error, progreso, ultimas metricas (Cl, Cd...), avisos.",
               {"id": _ID}, ["id"], lambda a: cli.estado(a["id"])),
    "parar": ("Pide parar un run o lote (acaba limpio y guarda lo que lleve).", {"id": _ID}, ["id"],
              lambda a: cli.parar(a["id"])),
    "pausar": ("Pausa un run o lote: guarda su estado y sale (queda 'pausado'). Se sigue con 'reanudar'.",
               {"id": _ID}, ["id"], lambda a: cli.pausar(a["id"])),
    "reanudar": ("Sigue un run pausado o interrumpido (apagado, corte de luz) desde su último punto guardado.",
                 {"id": _ID, "gpu": {"type": "integer"}}, ["id"], lambda a: cli.reanudar(a["id"], a.get("gpu"))),
    "resultados": ("Resultados de un run (Cl, Cd, L/D, y+ max, convergencia, figuras) o de cada caso de un lote.",
                   {"id": _ID}, ["id"], lambda a: cli.resultados(a["id"])),
    "runs": ("Ultimos runs (de la GUI, la CLI o agentes) con su estado y resumen.",
             {"limite": {"type": "integer"}}, [], lambda a: cli.lista_runs(a.get("limite", 30))),
}


def _herramientas():
    return [{"name": n, "description": d, "inputSchema": {"type": "object", "properties": props, "required": req}}
            for n, (d, props, req, _) in HERRAMIENTAS.items()]


def atender(msg):
    """Un mensaje JSON-RPC -> respuesta (None para notificaciones)."""
    metodo, mid = msg.get("method"), msg.get("id")
    if mid is None:
        return None
    if metodo == "initialize":
        r = {"protocolVersion": msg.get("params", {}).get("protocolVersion", VERSION),
             "capabilities": {"tools": {}}, "serverInfo": {"name": "estudio", "version": "1.0"},
             "instructions": "Simulador CFD curvo. Flujo: modulos -> describir -> sugerir/validar -> lanzar -> "
                             "estado -> resultados. Regla del protocolo: y+ max < 1 o el caso no vale."}
    elif metodo == "tools/list":
        r = {"tools": _herramientas()}
    elif metodo == "tools/call":
        p = msg.get("params", {})
        h = HERRAMIENTAS.get(p.get("name"))
        if h is None:
            return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32602, "message": f"herramienta desconocida: {p.get('name')}"}}
        try:
            with contextlib.redirect_stdout(sys.stderr):   # stdout es el canal del protocolo
                out = h[3](p.get("arguments") or {})
            r = {"content": [{"type": "text", "text": json.dumps(a_json(out), ensure_ascii=False, indent=1)}],
                 "isError": False}
        except Exception as e:  # el error vuelve al agente como resultado, no tumba el servidor
            traceback.print_exc(file=sys.stderr)
            r = {"content": [{"type": "text", "text": f"{type(e).__name__}: {e}"}], "isError": True}
    elif metodo == "ping":
        r = {}
    else:
        return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"metodo no soportado: {metodo}"}}
    return {"jsonrpc": "2.0", "id": mid, "result": r}


def main():
    salida = sys.stdout
    for linea in sys.stdin:
        if not linea.strip():
            continue
        try:
            resp = atender(json.loads(linea))
        except json.JSONDecodeError:
            resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "JSON no valido"}}
        if resp is not None:
            salida.write(json.dumps(resp, ensure_ascii=False) + "\n")
            salida.flush()


if __name__ == "__main__":
    main()
