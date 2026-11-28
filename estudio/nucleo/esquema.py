"""Esquema declarativo de parametros: lo unico que un modulo escribe para tener GUI, CLI y MCP.

Un `Param` lleva todo lo que necesita una interfaz para pintarlo y validarlo sin
conocer el modulo: tipo, defecto, unidad, rango, ayuda larga, nivel (basico/avanzado),
cuando se ve (`visible_si`) y si admite una lista de valores para un barrido.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass

TIPOS = {"f": "real", "i": "entero", "b": "si/no", "c": "opcion", "s": "texto", "perfil": "geometria",
         "tabla": "lista de filas (cada una con sus columnas)"}


@dataclass(frozen=True)
class Param:
    clave: str
    etiqueta: str
    tipo: str                       # f i b c s perfil tabla
    defecto: Any
    ayuda: str = ""
    unidad: str = ""
    rango: tuple | None = None      # (min, max) inclusive; None en un lado = sin limite
    opciones: tuple = ()            # valores sueltos o pares (valor, etiqueta)
    nivel: str = "basico"           # basico | avanzado
    visible_si: dict | None = None  # {clave: valor | tupla de valores}
    barrible: bool = False          # admite lista -> lote
    opcional: bool = False          # None = vacio (p. ej. "sin tope")
    columnas: tuple = ()            # tabla: un Param por columna; su visible_si mira la propia fila

    def valores_opcion(self):
        return [o[0] if isinstance(o, tuple) else o for o in self.opciones]


@dataclass(frozen=True)
class Bloque:
    nombre: str
    params: tuple
    descripcion: str = ""


@dataclass
class Aviso:
    nivel: str          # error | aviso | info
    texto: str
    clave: str | None = None

    def a_dict(self):
        return asdict(self)


def params_de(mod):
    return [p for b in mod.BLOQUES for p in b.params]


def defectos(mod):
    return {p.clave: p.defecto for p in params_de(mod)}


def completar(mod, valores):
    """Defectos + lo dado; las claves desconocidas se conservan (las ve `comprobar`)."""
    return {**defectos(mod), **(valores or {})}


def visible(p, valores):
    if not p.visible_si:
        return True
    for k, v in p.visible_si.items():
        permitidos = v if isinstance(v, tuple) else (v,)
        if valores.get(k) not in permitidos:
            return False
    return True


def convertir(p, valor):
    """Texto o JSON -> tipo del parametro. Lanza ValueError si no se puede."""
    if p.tipo == "tabla":
        return _tabla(p, json.loads(valor) if isinstance(valor, str) else valor)
    vacio = ("", "none", "vacio") if p.tipo in ("f", "i") else ("",)
    if valor is None or (isinstance(valor, str) and valor.strip().lower() in vacio):
        if p.opcional:
            return None
        raise ValueError(f"{p.etiqueta}: obligatorio")
    if p.tipo == "f":
        if isinstance(valor, str) and valor.strip().lower() == "inf":
            return float("inf")
        return float(valor)
    if p.tipo == "i":
        f = float(valor)
        if f != int(f):
            raise ValueError(f"{p.etiqueta}: debe ser entero")
        return int(f)
    if p.tipo == "b":
        if isinstance(valor, str):
            return valor.strip().lower() in ("1", "true", "si", "sí", "on")
        return bool(valor)
    return str(valor) if p.tipo in ("s", "perfil") else valor


def _tabla(p, filas):
    """Lista de dicts -> filas con todas las columnas convertidas y en rango (ValueError con la fila)."""
    if not isinstance(filas, (list, tuple)) or not filas:
        raise ValueError(f"{p.etiqueta}: hace falta al menos una fila")
    out = []
    for n, f in enumerate(filas, 1):
        fila = {}
        for c in p.columnas:
            v = convertir(c, f.get(c.clave, c.defecto))
            if c.tipo == "c" and c.opciones and v not in c.valores_opcion():
                raise ValueError(f"fila {n}, {c.etiqueta}: '{v}' no es una opción")
            if c.rango and c.tipo in ("f", "i") and v is not None:
                lo, hi = c.rango
                if (lo is not None and v < lo) or (hi is not None and v > hi):
                    raise ValueError(f"fila {n}, {c.etiqueta} = {v} fuera de [{lo}, {hi}]")
            fila[c.clave] = v
        out.append(fila)
    return out


def comprobar(mod, valores):
    """Tipos, rangos y opciones del esquema + `mod.validar`. Devuelve (valores convertidos, avisos)."""
    avisos, out = [], dict(valores)
    conocidas = {p.clave for p in params_de(mod)}
    for k in valores:
        if k not in conocidas:
            avisos.append(Aviso("error", f"parametro desconocido: {k}", k))
    for p in params_de(mod):
        v = valores.get(p.clave, p.defecto)
        lista = isinstance(v, (list, tuple)) and p.tipo not in ("c", "tabla")
        if lista and not p.barrible:
            avisos.append(Aviso("error", f"{p.etiqueta}: no admite lista", p.clave))
            continue
        try:
            conv = [convertir(p, x) for x in v] if lista else convertir(p, v)
        except (TypeError, ValueError) as e:
            avisos.append(Aviso("error", str(e) if p.etiqueta in str(e) else f"{p.etiqueta}: {e}", p.clave))
            continue
        out[p.clave] = conv
        for x in (conv if lista else [conv]):
            if x is None:
                continue
            if p.tipo == "c" and p.opciones and x not in p.valores_opcion():
                avisos.append(Aviso("error", f"{p.etiqueta}: '{x}' no es una opcion", p.clave))
            if p.rango and p.tipo in ("f", "i"):
                lo, hi = p.rango
                if (lo is not None and x < lo) or (hi is not None and x > hi):
                    avisos.append(Aviso("error", f"{p.etiqueta} = {x} fuera de [{lo}, {hi}]", p.clave))
    if any(a.nivel == "error" for a in avisos):
        return out, avisos
    if not any(isinstance(out.get(p.clave), list) for p in params_de(mod)):
        avisos += list(mod.validar(out))
    else:
        for caso in expandir(mod, out):
            avisos += [a for a in mod.validar(caso) if a.texto not in {b.texto for b in avisos}]
    return out, avisos


def expandir(mod, valores):
    """Producto cartesiano de los parametros dados como lista (lote)."""
    casos = [dict(valores)]
    for p in params_de(mod):
        v = valores.get(p.clave)
        if p.barrible and isinstance(v, list):
            casos = [dict(c, **{p.clave: x}) for c in casos for x in v]
    return casos


def describir(mod):
    """El modulo entero en JSON: lo que un agente necesita para usarlo sin leer codigo."""
    return {
        "id": mod.ID, "nombre": mod.NOMBRE, "descripcion": mod.DESCRIPCION,
        "presets": getattr(mod, "PRESETS", {}),
        "vistas": list(getattr(mod, "VISTAS", ())),
        "bloques": [{"nombre": b.nombre, "descripcion": b.descripcion,
                     "params": [{k: v for k, v in asdict(p).items() if v not in (None, (), "")}
                                | {"tipo": TIPOS.get(p.tipo, p.tipo)} for p in b.params]}
                    for b in mod.BLOQUES],
    }
