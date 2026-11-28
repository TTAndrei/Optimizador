"""Runs en disco: crear, lanzar, consultar, parar y listar. Lo comparten GUI, CLI y MCP.

    runs/estudio/<id>/caso.json      {modulo, version, params}
    runs/estudio/<id>/estado.json    preparado | en_cola | corriendo | pausado | interrumpido | terminado |
                                     parado | error
    runs/estudio/<id>/reanudar.npz   ultimo punto de reanudacion (pausado / interrumpido siguen desde aqui)
    runs/estudio/<id>/resultados.json
    runs/estudio/<id>/log.txt
"""
import datetime as dt
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from .eventos import PARAR, PAUSAR, PUNTO, escribir_json, leer_json

RAIZ = Path(__file__).resolve().parents[2]
RUNS = Path(os.environ.get("ESTUDIO_RUNS", RAIZ / "runs" / "estudio"))  # el .deb lo manda a ~/.local/share
PY = sys.executable
VIVOS = ("en_cola", "corriendo")
REANUDABLES = ("pausado", "interrumpido")


def entorno(gpu=None):
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", PYTHONPATH=str(RAIZ),
               OMP_NUM_THREADS="1", CUDA_MPS_PIPE_DIRECTORY="/run/user/%d/mps" % os.getuid())
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    return env


def _slug(texto):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", texto).strip("_")[:64]


GUARDAR = (("todo", "Guardar todo"), ("resultados", "Solo resultados"), ("nada", "Prueba: no guardar"))


def crear(modulo, params, nombre=None, padre=None, guardar="todo"):
    """Carpeta nueva con `caso.json`; no lanza nada. `guardar`: "todo"; "resultados" (sin campos
    intermedios ni puntos de reanudacion); "nada" (igual, y `limpiar_pruebas` lo borra al acabar)."""
    base = Path(padre) if padre else RUNS
    sello = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    carpeta = base / _slug(f"{sello}_{modulo}_{nombre or ''}")
    n = 1
    while carpeta.exists():
        n += 1
        carpeta = base / _slug(f"{sello}_{modulo}_{nombre or ''}_{n}")
    carpeta.mkdir(parents=True)
    escribir_json(carpeta / "caso.json", {"modulo": modulo, "version": 1, "nombre": nombre, "params": params,
                                          "guardar": guardar})
    escribir_json(carpeta / "estado.json", {"id": carpeta.name, "modulo": modulo, "nombre": nombre,
                                            "estado": "preparado", "creado": time.time(), "guardar": guardar})
    return carpeta


def ruta(id_o_ruta):
    p = Path(id_o_ruta)
    if p.is_dir():
        return p.resolve()
    for c in (RUNS / id_o_ruta, *RUNS.glob(f"*/{id_o_ruta}")):
        if c.is_dir():
            return c
    raise FileNotFoundError(f"no existe el run {id_o_ruta}")


def lanzar(carpeta, gpu=None):
    """Trabajador en segundo plano, desligado de quien lo lanza (sobrevive a la GUI)."""
    carpeta = Path(carpeta)
    if gpu is None:                         # la principal (3070 Ti), no la que CUDA ponga primero
        from .cola import gpus
        gpu = (gpus() or [None])[0]
    (carpeta / PARAR).unlink(missing_ok=True)
    (carpeta / PAUSAR).unlink(missing_ok=True)
    log = open(carpeta / "log.txt", "ab")
    p = subprocess.Popen([PY, "-u", "-m", "estudio.nucleo.trabajador", str(carpeta)], cwd=RAIZ,
                         env=entorno(gpu), stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    est = leer_json(carpeta / "estado.json", {})
    est.update(estado="corriendo", pid=p.pid, gpu=gpu, inicio=time.time(), progreso=0.0)
    escribir_json(carpeta / "estado.json", est)
    return p


def vivo(pid, marca="estudio.nucleo"):
    """pid vivo Y es nuestro (un pid reciclado no cuenta)."""
    try:
        return marca in Path(f"/proc/{int(pid)}/cmdline").read_bytes().decode(errors="ignore")
    except (OSError, TypeError, ValueError):
        return False


def estado(carpeta):
    carpeta = Path(carpeta)
    est = leer_json(carpeta / "estado.json", {}) or {}
    est.setdefault("id", carpeta.name)
    est["carpeta"] = str(carpeta)
    if est.get("estado") == "corriendo" and est.get("pid") and not vivo(est["pid"]):
        if (carpeta / PUNTO).exists():      # apagon o kill: sigue desde el ultimo punto guardado
            est["estado"] = "interrumpido"
            est["texto"] = "el proceso se cortó; reanudable desde el último punto guardado"
        else:
            est["estado"] = "error"
            est["texto"] = "el proceso murio sin cerrar (ver log.txt)"
        escribir_json(carpeta / "estado.json", {k: v for k, v in est.items() if k != "carpeta"})
    if est.get("lote"):
        hijos = [estado(h) for h in sorted(carpeta.iterdir()) if (h / "caso.json").exists()]
        est["hijos"] = [{k: h.get(k) for k in ("id", "estado", "progreso", "ultimas", "gpu")} for h in hijos]
        hechos = sum(h["estado"] in ("terminado", "error", "parado") for h in hijos)
        if est.get("estado") not in ("terminado", "parado", "error") and any(h["estado"] in REANUDABLES for h in hijos) \
                and not any(h["estado"] in VIVOS for h in hijos):
            est["estado"] = "pausado"
        est["progreso"] = hechos / max(len(hijos), 1)
    return est


def parar(carpeta):
    carpeta = Path(carpeta)
    (carpeta / PARAR).touch()
    for h in carpeta.iterdir():
        if (h / "caso.json").exists() and h.is_dir():
            (h / PARAR).touch()


def pausar(carpeta):
    """Guarda el punto de reanudacion y sale (el trabajador lo ve en <= un paso). Lote: todos sus casos."""
    carpeta = Path(carpeta)
    for c in [carpeta] + [h for h in carpeta.iterdir() if h.is_dir() and (h / "caso.json").exists()]:
        (c / PAUSAR).touch()
        est = leer_json(c / "estado.json", {}) or {}
        if est.get("estado") == "corriendo" and est.get("pid") and vivo(est["pid"]) and not est.get("lote"):
            os.kill(est["pid"], signal.SIGTERM)     # mismo camino que el apagado


def reanudar(carpeta, gpu=None):
    """Relanza un caso pausado/interrumpido desde `reanudar.npz` (sin el, desde cero). Lote: re-encola."""
    carpeta = Path(carpeta)
    est = estado(carpeta)
    if est.get("lote"):
        from . import cola
        return cola.reanudar_lote(carpeta)
    if est.get("estado") not in REANUDABLES:
        raise ValueError(f"{carpeta.name} está {est.get('estado')}: solo se reanuda un caso pausado o interrumpido")
    return lanzar(carpeta, gpu if gpu is not None else est.get("gpu"))


def listar(limite=200):
    if not RUNS.exists():
        return []
    carpetas = sorted((c for c in RUNS.iterdir() if (c / "estado.json").exists()),
                      key=lambda c: c.name, reverse=True)[:limite]
    return [estado(c) for c in carpetas]


def resultados(carpeta):
    return leer_json(Path(carpeta) / "resultados.json")


def limpiar_pruebas():
    """Borra los runs lanzados como prueba (guardar="nada") que ya no corren ni se pueden reanudar."""
    if not RUNS.is_dir():
        return
    for c in RUNS.iterdir():
        if (leer_json(c / "caso.json", {}) or {}).get("guardar") == "nada" \
                and estado(c).get("estado") not in (*VIVOS, *REANUDABLES):
            shutil.rmtree(c, ignore_errors=True)


def borrar(carpeta):
    carpeta = Path(carpeta).resolve()
    if RUNS.resolve() not in carpeta.parents:
        raise ValueError("solo se borran runs de runs/estudio")
    if estado(carpeta).get("estado") in VIVOS:
        raise RuntimeError("el run sigue vivo: pararlo antes")
    shutil.rmtree(carpeta)
