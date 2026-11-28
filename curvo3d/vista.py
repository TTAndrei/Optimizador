r"""Visualizacion 3D de un caso de `curvo3d` con pyvista (VTK): carga, cortes, isosuperficies,
lineas de corriente y escena. La usan `python -m curvo3d.vista` (PNG sin pantalla) y el visor
de la app (`estudio/gui/visor3d.py`).

    python -m curvo3d.vista <carpeta> [--vistas solido,corte_z,corte_x,iso,corrientes]
                            [--campo U] [--x 1.5,3] [--q 5] [--sin-espejo]

Lee `<carpeta>/campos/` (o `vivo/`): un `.vts` por bloque con campos de celda (`tipo` 0 activa,
1 franja, 2 agujero) y `superficie_<bloque>.vts` (pared). El fluido es la union de las celdas
activas de todos los bloques, con los campos pasados a vertices para cortar e integrar.
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pyvista as pv

NOMBRES = {"U": "|U| / U∞", "Cp": "Cp", "p": "p", "omega": "|ω|", "Q": "Q", "nu_t_nu": "νt / ν",
           "gamma": "γ", "h": "h (tamaño de celda)", "refino": "h·|ω| / U∞ (refino)",
           "tipo": "tipo (0 activa, 1 franja, 2 agujero)", "u": "u", "v": "v", "w": "w"}
MAPAS = {"Cp": "RdBu_r", "p": "RdBu_r", "omega": "viridis", "Q": "plasma", "refino": "inferno_r",
         "tipo": "Set1", "h": "cividis"}


OMEGA_MAX = 10.0     # U/c: la pared llega a 1e3 y apaga la estela


def cargar(carpeta, dir_="campos"):
    """dict(bloques=[(nombre, StructuredGrid, entrada)], superficies=[(nombre, grid)], t)."""
    d = os.path.join(carpeta, dir_)
    ind = os.path.join(d, "indice.json")
    if os.path.exists(ind):
        indice = json.load(open(ind))
    else:      # volcados viejos, sin indice ni superficie
        indice = {"t": None, "bloques": [{"nombre": os.path.basename(f)[:-4], "fichero": os.path.basename(f),
                                          "pared": False}
                                         for f in sorted(glob.glob(os.path.join(d, "*.vts")))
                                         if not os.path.basename(f).startswith("superficie_")]}
    bloques, sup = [], []
    for e in indice["bloques"]:
        g = pv.read(os.path.join(d, e["fichero"]))
        if "u" in g.cell_data:
            g.cell_data["vel"] = np.stack([g.cell_data[k] for k in ("u", "v", "w")], -1)
            if "U" not in g.cell_data:
                g.cell_data["U"] = np.linalg.norm(g.cell_data["vel"], axis=-1)
        bloques.append((e["nombre"], g, e))
        if e.get("superficie"):
            sup.append((e["nombre"], pv.read(os.path.join(d, e["superficie"]))))
    return dict(bloques=bloques, superficies=sup, t=indice.get("t"))


def fluido(datos):
    """Union de las celdas activas, con datos en vertices (cortes, contornos, corrientes)."""
    if "fluido" not in datos:
        partes = []
        for _, g, e in datos["bloques"]:
            a = g.threshold((-0.5, 0.5), scalars="tipo", preference="cell") if "tipo" in g.cell_data else g
            a.cell_data["pared"] = np.full(a.n_cells, int(bool(e.get("pared"))), np.int8)
            partes.append(a)
        f = pv.merge(partes, merge_points=False) if len(partes) > 1 else partes[0].cast_to_unstructured_grid()
        datos["fluido"] = f.cell_data_to_point_data(pass_cell_data=True)
    return datos["fluido"]


def q_auto(datos, fraccion=0.5):
    """Valor de Q para la isosuperficie: la mitad del maximo en la estela (aguas abajo del cuerpo).
    Con el maximo global manda la capa limite, que tiene Q ~ 10 veces el del torbellino."""
    f = fluido(datos)
    b = caja_cuerpo(datos)
    z = np.reshape(zona(datos), (3, 2))     # sin la zona: el torbellino de arranque, lejos, da el maximo
    m = (f.points[:, 0] > b[1] + 0.25 * (b[1] - b[0])) & ((f.points >= z[:, 0]) & (f.points <= z[:, 1])).all(1)
    return fraccion * float(f.point_data["Q"][m].max()) if "Q" in f.point_data and m.any() else None


def espejo(m, si=True):
    """El semimodelo y su reflejo en z = 0 (para ver el avion entero)."""
    return m.merge(m.reflect((0, 0, 1), point=(0, 0, 0))) if si and m.n_points else m


def zona(datos, margen=1.0):
    """Caja de interes: el cuerpo con `margen` cuerdas (z desde 0) y la estela 3x mas larga."""
    b = caja_cuerpo(datos)
    L = max(b[1] - b[0], 1e-3)
    return (b[0] - margen * L, b[1] + 3 * margen * L, b[2] - margen * L, b[3] + margen * L,
            0.0, b[5] + margen * L)


def recortar(datos, m):
    """Las celdas de `m` con el centro en la zona de interes (sin teselar, a diferencia de clip_box)."""
    if not m.n_cells:
        return m
    z = np.reshape(zona(datos), (3, 2))
    c = m.cell_centers().points
    return m.extract_cells(np.flatnonzero(((c >= z[:, 0]) & (c <= z[:, 1])).all(1)))


def cortar(datos, normal, origen, recorte=True):
    s = fluido(datos).slice(normal=normal, origin=origen, generate_triangles=False)
    return recortar(datos, s) if recorte else s


def iso(datos, campo, valor, recorte=True):
    """Isosuperficie; con `recorte`, solo en la zona del cuerpo y su estela (lejos solo hay el
    torbellino de arranque y ruido del fondo grueso)."""
    f = fluido(datos)
    if campo == "Q":     # fuera la capa limite: celdas de bloques de pared sobre el cuerpo
        if "Q_iso" not in f.point_data:
            fuera = (f.point_data["pared"] > 0) & (f.points[:, 0] < caja_cuerpo(datos)[1])
            f.point_data["Q_iso"] = np.where(fuera, 0.0, f.point_data["Q"])
        campo = "Q_iso"
    s = f.contour([valor], scalars=campo)
    return recortar(datos, s) if recorte else s


def corrientes(datos, a, b, n=40, direccion="forward"):
    """Lineas de corriente sembradas en el segmento a-b hasta salir del dominio.
    Interpolador por celdas: el de puntos no pasa de un bloque a otro (los vertices no se comparten)
    y las lineas morian en la primera frontera de la quimera."""
    f = fluido(datos)
    semillas = pv.Line(a, b, resolution=max(n - 1, 1))
    largo = 3.0 * float(np.linalg.norm(np.ptp(np.reshape(f.bounds, (3, 2)), axis=1)))
    return f.streamlines_from_source(semillas, vectors="vel", integration_direction=direccion,
                                     max_length=largo, initial_step_length=0.2, max_steps=20000,
                                     integrator_type=45, interpolator_type="cell")


def caja_cuerpo(datos):
    """Limites de las paredes (o del primer bloque si no hay superficie)."""
    if datos["superficies"]:
        b = np.array([s.bounds for _, s in datos["superficies"]])
        return np.r_[b[:, 0].min(), b[:, 1].max(), b[:, 2].min(), b[:, 3].max(), b[:, 4].min(), b[:, 5].max()]
    return np.array(datos["bloques"][0][1].bounds)


def rango(m, campo, pct=(1, 99)):
    v = m[campo]
    v = v[np.isfinite(v)]
    if not len(v):
        return None
    lo, hi = np.percentile(v, pct)
    if campo in ("Cp", "p"):
        return (lo, hi)
    return (min(lo, 0.0) if campo in ("U", "omega", "Q", "nu_t_nu", "refino", "h") else lo, hi)


def anadir_solido(pl, datos, campo="Cp", malla=True, espejar=True, color=None):
    for _, s in datos["superficies"]:
        s = espejo(s, espejar)
        kw = dict(color=color or "#b9bec6") if campo is None or campo not in s.cell_data else dict(
            scalars=campo, cmap=MAPAS.get(campo, "viridis"), clim=(-1.2, 1.0) if campo == "Cp" else None,
            scalar_bar_args=dict(title=NOMBRES.get(campo, campo)))
        pl.add_mesh(s, show_edges=malla, edge_color="#202020", line_width=0.4, smooth_shading=False, **kw)


DIRECCIONES = {"iso": (1, 0.8, 1.3), "planta": (0, 1, 0.001), "frente": (-1, 0, 0.001), "lado": (0.001, 0, 1)}


def camara(pl, datos, vista="iso", escala=1.6):
    b = caja_cuerpo(datos)
    c = 0.5 * (b[0::2] + b[1::2])
    L = escala * max(b[1] - b[0], b[3] - b[2], 2 * b[5])
    c[2] = 0.0 if vista != "lado" else c[2]
    d = DIRECCIONES[vista]
    up = {"planta": (1, 0, 0)}.get(vista, (0, 1, 0))
    d = np.asarray(d, float) / np.linalg.norm(d)
    pl.camera_position = [tuple(c + 2.2 * L * d), tuple(c), up]


def render(carpeta, vistas, campo="U", xs=(1.5, 3.0), q=None, espejar=True, dir_="campos", salida=None):
    pv.OFF_SCREEN = True
    datos = cargar(carpeta, dir_)
    salida = salida or os.path.join(carpeta, "vistas")
    os.makedirs(salida, exist_ok=True)
    b = caja_cuerpo(datos)
    hechos = []

    def nuevo():
        pl = pv.Plotter(off_screen=True, window_size=(1600, 1000))
        pl.set_background("white")
        return pl

    for v in vistas:
        pl = nuevo()
        if v == "solido":
            anadir_solido(pl, datos, "Cp", malla=True, espejar=espejar)
            camara(pl, datos, "iso", 0.9)
        elif v == "gamma":
            if not any("gamma" in sp.cell_data for _, sp in datos["superficies"]):
                pl.close()
                continue
            anadir_solido(pl, datos, "gamma", malla=False, espejar=espejar)
            camara(pl, datos, "planta", 0.9)
        elif v == "corte_z":
            zc = 1e-3 if b[4] <= 1e-6 else 0.5 * (b[4] + b[5])
            zc = 0.5 * b[5] if b[5] > 2 * (b[3] - b[2]) else zc     # ala: corte a media envergadura
            s = cortar(datos, "z", (0, 0, zc))
            pl.add_mesh(s, scalars=campo, cmap=MAPAS.get(campo, "viridis"), clim=rango(s, campo),
                        show_edges=True, edge_color="#00000030", line_width=0.2,
                        scalar_bar_args=dict(title=NOMBRES.get(campo, campo)))
            anadir_solido(pl, datos, None, malla=False, espejar=False)
            camara(pl, datos, "lado", 0.8)
            pl.camera.focal_point = (0.5 * (b[0] + b[1]) + 0.5, 0.5 * (b[2] + b[3]), zc)
            pl.camera.position = (0.5 * (b[0] + b[1]) + 0.5, 0.5 * (b[2] + b[3]), zc + 5.0)
        elif v == "corte_x":
            for x in xs:
                s = cortar(datos, "x", (x, 0, 0))
                pl.add_mesh(espejo(s, espejar), scalars="omega", cmap=MAPAS["omega"],
                            clim=(0, OMEGA_MAX), scalar_bar_args=dict(title=NOMBRES["omega"]))
            anadir_solido(pl, datos, None, malla=False, espejar=espejar)
            camara(pl, datos, "iso", 1.0)
        elif v == "malla":
            # corte x por la punta (ala) o el centro (esfera) con la malla encima, por bloques
            x = xs[0]
            s = cortar(datos, "x", (x, 0, 0))
            campo_m = "refino" if "refino" in s.array_names else "omega"
            ala = b[5] > 2 * (b[3] - b[2])
            pl.add_mesh(espejo(s, espejar and not ala), scalars=campo_m, cmap=MAPAS.get(campo_m, "viridis"),
                        clim=rango(s, campo_m, (1, 99)), show_edges=True, edge_color="black", edge_opacity=0.35,
                        line_width=0.5, scalar_bar_args=dict(title=NOMBRES.get(campo_m, campo_m)))
            anadir_solido(pl, datos, None, malla=True, espejar=espejar and not ala)
            zc = b[5] if ala else 0.0
            yc = 0.5 * (b[2] + b[3])
            pl.camera_position = [(x - 6.0, yc, zc), (x, yc, zc), (0, 1, 0)]
            pl.camera.zoom(2.5 if b[5] > 2 * (b[3] - b[2]) else 1.2)
        elif v == "iso":
            qv = q if q is not None else q_auto(datos)
            if qv is None:
                continue
            s = iso(datos, "Q", qv)
            if s.n_points:
                pl.add_mesh(espejo(s, espejar), scalars="U", cmap="coolwarm", clim=rango(s, "U"),
                            scalar_bar_args=dict(title=f"|U| sobre Q = {qv:.3g}"))
            anadir_solido(pl, datos, None, malla=False, espejar=espejar)
            camara(pl, datos, "iso", 1.2)
        elif v == "corrientes":
            y0 = 0.5 * (b[2] + b[3])
            a = (b[0] - 0.5, y0 - 0.02 * (b[3] - b[2] + 1), 0.02)
            e = (b[0] - 0.5, y0 + 0.02 * (b[3] - b[2] + 1), 1.15 * b[5])
            s = corrientes(datos, a, e, n=60)
            if s.n_points:
                pl.add_mesh(espejo(s.tube(radius=0.004 * max(b[1] - b[0], 1)), espejar), scalars="U",
                            cmap="coolwarm", clim=rango(s, "U"), scalar_bar_args=dict(title=NOMBRES["U"]))
            anadir_solido(pl, datos, None, malla=False, espejar=espejar)
            camara(pl, datos, "iso", 1.2)
        ruta = os.path.join(salida, f"{v}.png")
        pl.screenshot(ruta)
        pl.close()
        hechos.append(ruta)
    return hechos


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("carpeta")
    ap.add_argument("--vistas", default="solido,malla,corte_z,corte_x,iso,corrientes,gamma")
    ap.add_argument("--campo", default="U")
    ap.add_argument("--x", default="1.5,3.0")
    ap.add_argument("--q", type=float)
    ap.add_argument("--dir", default="campos")
    ap.add_argument("--sin-espejo", action="store_true")
    a = ap.parse_args(argv)
    for r in render(a.carpeta, a.vistas.split(","), a.campo, [float(x) for x in a.x.split(",")], a.q,
                    not a.sin_espejo, a.dir):
        print(r)


if __name__ == "__main__":
    main()
