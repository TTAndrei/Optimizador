"""Proceso que corre UN caso: `python -m estudio.nucleo.trabajador runs/estudio/<id>`.

Lee `caso.json`, valida con el esquema del modulo, llama `modulo.correr(p, carpeta, ev)`
y deja `resultados.json` y el estado final. Es el unico sitio que toca la GPU.
"""
import signal
import sys
import time
import traceback
from pathlib import Path

from . import esquema, registro
from .eventos import Emisor, Pausa, escribir_json, leer_json


def correr(carpeta):
    carpeta = Path(carpeta).resolve()
    caso = leer_json(carpeta / "caso.json")
    ev = Emisor(carpeta)
    ev.guardar_todo = caso.get("guardar", "todo") == "todo"
    # apagado del PC: systemd manda SIGTERM y da ~90 s; el bucle guarda su punto y sale pausado
    def _term(*_):
        ev.senal = True
        if ev.salida_inmediata:
            raise Pausa()
    signal.signal(signal.SIGTERM, _term)
    ev.actualizar(forzar=True, estado="corriendo", inicio=ev.estado.get("inicio") or time.time())
    try:
        mod = registro.modulo(caso["modulo"])
        params, avisos = esquema.comprobar(mod, esquema.completar(mod, caso["params"]))
        for a in avisos:
            ev.aviso(a.texto, a.nivel)
        if any(a.nivel == "error" for a in avisos):
            raise ValueError("caso no valido: " + "; ".join(a.texto for a in avisos if a.nivel == "error"))
        ev.guardar_s = 60.0 * float(params.get("guardar_min") or 10.0)
        ev.punto = ev.reanudacion()
        try:
            res = mod.correr(params, carpeta, ev) or {}
        except Pausa:
            ev.actualizar(forzar=True, estado="pausado", pausa=time.time())
            ev.evento("fin", estado="pausado")
            return 0
        escribir_json(carpeta / "resultados.json", res)
        fin = "parado" if ev.parada_pedida() else "terminado"
        ev.actualizar(forzar=True, estado=fin, fin=time.time(), progreso=1.0,
                      resumen={k: res[k] for k in res if not isinstance(res[k], (dict, list))})
        ev.evento("fin", estado=fin)
        return 0
    except Exception as e:  # cualquier fallo del solver acaba aqui: se reporta, no se pierde
        traceback.print_exc()
        ev.actualizar(forzar=True, estado="error", fin=time.time(), texto=f"{type(e).__name__}: {e}")
        ev.evento("fin", estado="error", texto=str(e))
        return 1
    finally:
        ev.cerrar()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("uso: python -m estudio.nucleo.trabajador CARPETA_DEL_RUN")
    sys.exit(correr(sys.argv[1]))
