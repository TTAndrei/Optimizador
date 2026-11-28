"""Lotes en las dos GPUs: `python -m estudio.nucleo.cola CARPETA_DEL_LOTE`.

Cola compartida (no reparto estatico): cada hueco coge el siguiente caso pendiente en
cuanto acaba el suyo. 4 huecos por GPU en float32 y 6 en float64 con MPS (medido,
docs/PROTOCOLO_SIMULACION.md); 3 sin MPS.
"""
import queue
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import runs
from .eventos import PARAR, PAUSAR, escribir_json, leer_json


def mps_activo():
    return subprocess.run(["systemctl", "--user", "is-active", "-q", "cuda-mps.service"]).returncode == 0


def liberar_modelos_locales():
    """La GPU es compartida con los modelos locales (protocolo, checklist antes de lanzar)."""
    try:
        subprocess.run(["curl", "-s", "-m", "5", "-X", "POST", "localhost:8080/api/models/unload"],
                       capture_output=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        pass


PRINCIPAL = "3070 Ti"     # la mas rapida: recibe los casos sueltos y el primero de cada lote


def gpus():
    """Indices (orden PCI_BUS_ID) con la PRINCIPAL primero."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10).stdout
        filas = [f.split(",", 1) for f in out.strip().splitlines() if "," in f]
        return [int(i) for i, n in sorted(filas, key=lambda f: PRINCIPAL not in f[1])] or [0]
    except (OSError, subprocess.TimeoutExpired):
        return []


def huecos_por_gpu(dtype="float32"):
    if not mps_activo():
        return 3
    # con CUDA Graph el proceso apenas usa CPU: 10 por GPU dan 355 pasos/s en las dos (v38)
    return 6 if dtype == "float64" else 8


def crear_lote(modulo, casos, nombre=None, guardar="todo"):
    lote = runs.crear(modulo, {}, nombre=f"lote_{nombre or ''}", guardar=guardar)
    est = leer_json(lote / "estado.json")
    est.update(lote=True, n=len(casos))
    escribir_json(lote / "estado.json", est)
    for i, c in enumerate(casos):
        runs.crear(modulo, c, nombre=f"{i:03d}", padre=lote, guardar=guardar)
    return lote


def lanzar_lote(lote):
    p = subprocess.Popen([runs.PY, "-u", "-m", "estudio.nucleo.cola", str(lote)], cwd=runs.RAIZ,
                         env=runs.entorno(), stdout=open(Path(lote) / "log.txt", "ab"),
                         stderr=subprocess.STDOUT, start_new_session=True)
    est = leer_json(Path(lote) / "estado.json")
    est.update(estado="corriendo", pid=p.pid, inicio=time.time())
    escribir_json(Path(lote) / "estado.json", est)
    return p


def correr(lote):
    lote = Path(lote).resolve()
    hijos = sorted(h for h in lote.iterdir() if (h / "caso.json").exists())
    pendientes = [h for h in hijos if runs.estado(h).get("estado") in ("preparado", "en_cola", *runs.REANUDABLES)]
    # apagado: el lote deja de repartir y sus casos (que reciben su propio SIGTERM) se pausan
    signal.signal(signal.SIGTERM, lambda *_: (lote / PAUSAR).touch())
    dtype = leer_json(hijos[0] / "caso.json")["params"].get("dtype", "float32") if hijos else "float32"
    liberar_modelos_locales()
    lista = gpus() or [None]
    n = huecos_por_gpu(dtype)
    print(f"lote {lote.name}: {len(pendientes)} casos, {n} huecos x GPU {lista}, MPS {mps_activo()}", flush=True)
    cola = queue.Queue()
    for h in pendientes:
        est = leer_json(h / "estado.json")
        est["estado"] = "en_cola"
        escribir_json(h / "estado.json", est)
        cola.put(h)

    def hueco(gpu):
        while not (lote / PARAR).exists() and not (lote / PAUSAR).exists():
            try:
                h = cola.get_nowait()
            except queue.Empty:
                return
            print(f"[gpu{gpu}] {h.name}", flush=True)
            runs.lanzar(h, gpu).wait()

    # intercalados: con menos casos que huecos, cada GPU recibe la mitad
    hilos = [threading.Thread(target=hueco, args=(g,)) for _ in range(n) for g in lista]
    for t in hilos:
        t.start()
    for t in hilos:
        t.join()
    for h in hijos:
        e = leer_json(h / "estado.json")
        if e.get("estado") == "en_cola":
            e["estado"] = "pausado" if (lote / PAUSAR).exists() else "parado"
            escribir_json(h / "estado.json", e)
    est = leer_json(lote / "estado.json")
    if (lote / PAUSAR).exists():
        est.update(estado="pausado")
    else:
        est.update(estado="parado" if (lote / PARAR).exists() else "terminado", fin=time.time(), progreso=1.0)
    escribir_json(lote / "estado.json", est)


def reanudar_lote(lote):
    """Vuelve a repartir los casos pausados, interrumpidos o sin empezar; cada uno sigue de su punto."""
    lote = Path(lote)
    for c in (lote / PAUSAR, lote / PARAR):
        c.unlink(missing_ok=True)
    return lanzar_lote(lote)


if __name__ == "__main__":
    correr(sys.argv[1])
