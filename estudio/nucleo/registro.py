"""Descubre los modulos de analisis: cada fichero de `estudio/modulos/` con un `ID` es uno.

Anadir un analisis = soltar ahi un fichero que cumpla el contrato de `docs/MODULOS.md`.
"""
import importlib
import pkgutil

from estudio import modulos as _paquete

OBLIGATORIO = ("ID", "NOMBRE", "DESCRIPCION", "BLOQUES", "validar", "correr")


def modulos():
    """{id: modulo}, en el orden de `ORDEN` (y por nombre de fichero si empatan)."""
    encontrados = []
    for info in pkgutil.iter_modules(_paquete.__path__):
        if info.name.startswith("_"):
            continue
        m = importlib.import_module(f"{_paquete.__name__}.{info.name}")
        if not hasattr(m, "ID"):
            continue
        falta = [n for n in OBLIGATORIO if not hasattr(m, n)]
        if falta:
            raise TypeError(f"modulo {info.name}: falta {', '.join(falta)}")
        encontrados.append(m)
    encontrados.sort(key=lambda m: (getattr(m, "ORDEN", 99), m.__name__))
    return {m.ID: m for m in encontrados}


def modulo(id_):
    ms = modulos()
    if id_ not in ms:
        raise KeyError(f"modulo desconocido: {id_} (hay: {', '.join(ms)})")
    return ms[id_]
