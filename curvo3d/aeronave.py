r"""Configuracion JSON -> piezas -> bloques -> `Quimera3D`.

```json
{"re": 1e6, "alfa": 5, "dt": 5e-3, "turbulento": true,
 "s_ref": 3.0, "c_ref": 1.0,
 "piezas": [
   {"tipo": "ala", "semienvergadura": 3.0, "perfil": "profiles/NACA_0012_sharp", ...},
   {"tipo": "fuselaje", "largo": 4.0, "diametro": 0.5, "origen": [-1, 0, 0]},
   {"tipo": "ala", "nombre": "cola_v", "diedro": 35, "origen": [3.2, 0.1, 0], ...},
   {"tipo": "disco", "centro": [3.9, 0, 0], "eje": [1, 0, 0], "radio": 0.3, "empuje": 0.05}],
 "fondo": {"h": 0.06, "margen": 0.6}}
```

`transicion`: "none" (SA totalmente turbulento) o "gamma_retheta" (Re_Gamma, con `ncrit`, 9 por
defecto = Tu 0.070 %).

`re` con la cuerda de referencia (= 1) y U = 1: nu = 1/re. Cada pieza genera su malla con
y+ < 1 para el Re de su propia cuerda. El fondo cubre la caja de todas las piezas mas
`margen`, con paso uniforme `h` (o la `caja` (x0, x1, y0, y1, z1) que se le de).
`s_ref` por defecto: el area del semimodelo de las alas que no se llamen cola*, o el area
frontal del semimodelo si solo hay cuerpos de revolucion.

Refino: `"refinos": [{"caja": [x0, x1, y0, y1, z0, z1], "h": h}]` cajas cartesianas anidadas
(quimera: cubren al fondo por ser mas finas) y/o `"refino": n` (0, 1, 2) automatico con
h = h_fondo / 2^n: en la punta de cada ala (torbellino, prolongada `LARGO_ESTELA` cuerdas aguas
abajo) y en la estela de los cuerpos de revolucion (4 diametros).
"""

from __future__ import annotations

import json

import numpy as np

from curvo import transicion as tr

from . import piezas as pz
from .bloque import Bloque
from .quimera3d import Quimera3D

PLANTILLAS = {
    "esfera": {
        "re": 100.0, "alfa": 0.0, "dt": 0.01, "turbulento": False, "s_ref": float(np.pi / 8),
        "piezas": [{"tipo": "esfera", "radio": 0.5, "n_mer": 64, "n_theta": 24, "dn": 0.005,
                    "crecimiento": 1.1, "distancia": 1.0}],
        "fondo": {"caja": [-1.6, 3.0, -1.6, 1.6, 1.6], "h": 0.08, "razon": 1.2}},
    "ala_sola": {
        "re": 1e6, "alfa": 5.0, "dt": 5e-3, "turbulento": True,
        "piezas": [{"tipo": "ala", "semienvergadura": 3.0, "n_secc": 32}],
        "fondo": {"h": 0.07, "margen": 0.5, "razon": 1.25}},
    "ala_volante": {
        "re": 1e6, "alfa": 4.0, "dt": 5e-3, "turbulento": True,
        "piezas": [{"tipo": "ala", "semienvergadura": 2.5, "estrechamiento": 0.4,
                    "flecha": 25.0, "torsion": -3.0, "perfil": "profiles/NACA_0012_sharp",
                    "n_secc": 32}],
        "fondo": {"h": 0.07, "margen": 0.5, "razon": 1.25}},
    # dron de ala alta: fuselaje + ala con diedro + cola en V + helice propulsora
    "dron": {
        "re": 2e5, "alfa": 4.0, "dt": 5e-3, "turbulento": True,
        "piezas": [
            {"tipo": "fuselaje", "largo": 3.6, "diametro": 0.42, "origen": [-1.0, 0.0, 0.0],
             "n_mer": 120, "n_theta": 24},
            {"tipo": "ala", "nombre": "ala", "semienvergadura": 3.0, "estrechamiento": 0.6,
             "diedro": 3.0, "torsion": -2.0, "origen": [0.0, 0.16, 0.0], "n_secc": 28},
            {"tipo": "ala", "nombre": "cola_v", "semienvergadura": 0.8, "cuerda_raiz": 0.45,
             "estrechamiento": 0.6, "flecha": 20.0, "diedro": 35.0, "origen": [2.05, 0.02, 0.0],
             "n_secc": 16, "n_sup": 128, "n_estela": 24},
            {"tipo": "disco", "centro": [2.75, 0.0, 0.0], "eje": [1.0, 0.0, 0.0],
             "radio": 0.25, "espesor": 0.04, "empuje": 0.04}],
        "fondo": {"h": 0.06, "margen": 0.45, "razon": 1.25}},
}


def cargar(cfg):
    if isinstance(cfg, str):
        cfg = PLANTILLAS[cfg] if cfg in PLANTILLAS else json.load(open(cfg))
    return json.loads(json.dumps(cfg))


LARGO_ESTELA = 3.0


def refinos_auto(piezas, nivel, h, alfa):
    """Cajas de refino de nivel `nivel` (h / 2^nivel) en las zonas que el fondo no resuelve."""
    if not nivel:
        return []
    hr = h / 2 ** nivel
    tg = np.tan(np.radians(alfa))
    out = []
    for a in piezas:
        X, Y, Z = a["X"][:, 0], a["Y"][:, 0], a["Z"][:, 0]
        if a.get("tipo") == "ala":
            ip = np.flatnonzero(~a["corte"][-1])
            xt, yt = X[-1, ip[0]:ip[-1] + 2], Y[-1, ip[0]:ip[-1] + 2]
            c = xt.max() - xt.min()
            b = Z.max()
            dy = LARGO_ESTELA * max(tg, 0.0)
            out.append(dict(caja=[xt.min() - 0.3 * c, xt.max() + LARGO_ESTELA, yt.min() - 0.3 * c,
                                  yt.max() + 0.3 * c + dy, b - 0.15 * c - 0.3, b + 0.3],
                            h=hr, nombre=f"refino_{a['nombre']}"))
        elif a.get("tipo") == "revolucion":
            d = 2.0 * max(np.abs(Y).max(), Z.max())
            out.append(dict(caja=[0.5 * (X.min() + X.max()), X.max() + 4.0 * d, Y.mean() - 0.75 * d,
                                  Y.mean() + 0.75 * d, 0.0, 0.75 * d],
                            h=hr, nombre=f"refino_{a['nombre']}"))
    return out


KB_CELDA = 0.8      # memoria GPU medida por celda (f32, SA)


def repartir(celdas, gpus="auto"):
    """Dispositivo de cada bloque: voraz por celdas, ponderado por la memoria de cada GPU.

    `auto`: una GPU (la primera visible) si el caso cabe en el 85 % de su memoria; si no, todas.
    Repartir un caso que cabe no acelera: el paso esta limitado por el lanzamiento de kernels
    desde Python (GIL), no por la GPU (ala 1.4M celdas: x0.99; esfera: x0.75, validacion/v37)."""
    import cupy as cp
    if gpus in ("auto", None):
        n = cp.cuda.runtime.getDeviceCount()
        cabe = sum(celdas) * KB_CELDA * 1e3 < 0.85 * cp.cuda.runtime.getDeviceProperties(0)["totalGlobalMem"]
        ids = [0] if cabe else list(range(n))
    else:       # con CUDA_VISIBLE_DEVICES de una sola GPU, [0, 1] se queda en [0]
        ids = [int(g) for g in gpus if int(g) < cp.cuda.runtime.getDeviceCount()] or [0]
    cap = np.array([cp.cuda.runtime.getDeviceProperties(i)["totalGlobalMem"] for i in ids], float)
    carga = np.zeros(len(ids))
    dev = [ids[0]] * len(celdas)
    for b in np.argsort(celdas)[::-1]:
        k = int(np.argmin((carga + celdas[b]) / cap))
        carga[k] += celdas[b]
        dev[b] = ids[k]
    return dev


def piezas_de(cfg):
    """(piezas con fondo y refinos al final, discos, cfg ampliado). Solo numpy: sirve para la vista
    previa de la app sin GPU."""
    cfg = cargar(cfg)
    re = float(cfg["re"])
    piezas, discos = [], []
    s_ref = 0.0
    for p in cfg["piezas"]:
        p = dict(p)
        t = p.pop("tipo")
        if t == "ala":
            p.setdefault("re", re)
            a = pz.ala(**p)
            if not a["nombre"].startswith("cola"):
                s_ref += a["s_ref"]
            piezas.append(dict(a, tipo="ala"))
        elif t == "fuselaje":
            p.setdefault("re", re)
            piezas.append(dict(pz.fuselaje_ojiva(**p), tipo="revolucion"))
        elif t == "esfera":
            piezas.append(dict(pz.esfera(**p), tipo="revolucion"))
        elif t == "disco":
            discos.append(p)
        else:
            raise ValueError(f"pieza desconocida: {t}")
    # fondo: caja de todo + margen
    lo = np.min([[a["X"].min(), a["Y"].min()] for a in piezas], 0)
    hi = np.max([[a["X"].max(), a["Y"].max(), a["Z"].max()] for a in piezas], 0)
    f = cfg.get("fondo", {})
    mg = float(f.get("margen", 0.5))
    hf = float(f.get("h", 0.06))
    caja = f.get("caja") or (lo[0] - mg, hi[0] + mg, lo[1] - mg, hi[1] + mg, hi[2] + mg)
    fo = pz.fondo(caja, hf, razon=float(f.get("razon", 1.2)),
                  lejos=tuple(f.get("lejos", (10.0, 20.0, 10.0, 10.0, 10.0))))
    refinos = list(cfg.get("refinos", [])) + refinos_auto(piezas, int(cfg.get("refino", 0)), hf,
                                                          cfg.get("alfa", 0.0))
    cfg["refinos"] = refinos
    cfg.pop("refino", None)
    piezas += [dict(pz.caja_refino(r["caja"], r["h"], r.get("nombre", f"refino{n}")), tipo="refino")
               for n, r in enumerate(refinos)]
    piezas.append(dict(fo, tipo="fondo"))
    cfg["s_ref"] = float(cfg.get("s_ref", s_ref or 1.0))
    cfg["c_ref"] = float(cfg.get("c_ref", 1.0))
    return piezas, discos, cfg


def construir(cfg, xp=None, dtype=np.float32):
    """Devuelve (quimera, cfg ampliado con s_ref, c_ref, refinos)."""
    piezas, discos, cfg = piezas_de(cfg)
    nu = 1.0 / float(cfg["re"])
    dev = repartir([np.prod(np.shape(a["X"])) for a in piezas], cfg.get("gpus", "auto"))
    bl = [Bloque(a["X"], a["Y"], a["Z"], a["caras"], nu=nu, alfa=cfg.get("alfa", 0.0),
                 dt=cfg.get("dt", 5e-3), turbulento=cfg.get("turbulento", True), corte=a["corte"],
                 grupos=a["grupos"], nombre=a["nombre"], xp=xp, dtype=dtype, dispositivo=d,
                 transicion=cfg.get("transicion", "none"), tu_inf=tr.tu_de_ncrit(cfg.get("ncrit", 9.0)))
          for a, d in zip(piezas, dev)]
    for d in discos:
        for x in bl:
            fz, dentro = pz.disco_actuador(x.m64, d["centro"], d["eje"], d["radio"],
                                           d.get("espesor", 0.04), d["empuje"])
            if dentro.any():
                with x.dev:
                    x.fuente_extra = [x.xp.asarray(fz[q], dtype=x.dtype) for q in range(3)]
    return Quimera3D(bl), cfg
