"""vivo.npz con todas las piezas desde reanudar.npz de un run multielemento antiguo (sin tocar eventos
ni historia). Copia el viejo a vivo_viejo.npz.

    PYTHONPATH=. python scripts/rehacer_vivo.py runs/estudio/<run>
"""
import json, shutil, sys
from pathlib import Path
import numpy as np
from curvo.chimera import Chimera
from curvo.solver import Solver
from estudio import comun as K
from estudio.modulos import multielemento as ME
from estudio.nucleo.eventos import submuestrear

c = Path(sys.argv[1])
p = json.loads((c / "caso.json").read_text())
p = p.get("params", p)
with np.load(c / "reanudar.npz") as z:
    meta = json.loads(str(z["_meta"]))
    grupos = {}
    for k in z.files:
        if k != "_meta":
            g, n = k.split("/", 1)
            grupos.setdefault(g, {})[n] = z[k]
D = ME._drs()
ms, cuerpos, bis = ME.mallas(p, D)
kw = dict(nu=p["u_inf"] / p["re"], dt=p["dt"], xp=K.xp_de(p), dtype=np.dtype(p["dtype"]), turbulento=True,
          presion_directa=True)
solvers = []
for g, ((X, Y, i), e) in enumerate(zip(ms, p["elementos"])):
    lg = ME.ley(e) if g else None
    solvers.append(Solver(X, Y, i, **kw) if lg is None else Solver(X, Y, i, cabeceo=lg, pivote=bis[g], **kw))
for g, x in enumerate(solvers):
    x.poner_estado(grupos[f"s{g}"])
ch = Chimera(solvers, umbral=p["umbral"], t_corte=meta["meta"].get("t_corte", 0.0))
t = solvers[0].paso_n * p["dt"]
v = ME.vista(ch, t)
if not (c / "vivo_viejo.npz").exists():
    shutil.copy(c / "vivo.npz", c / "vivo_viejo.npz")
np.savez(c / "vivo.npz", **submuestrear(*v[0][:3], t, piezas=v[1:]))
print("t*", t, "piezas", len(v) - 1)
