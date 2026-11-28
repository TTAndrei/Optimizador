r"""Lanzar un caso 3D por piezas.

    python -m curvo3d.correr <plantilla|config.json> <carpeta> [--t 15] [--alfa A] [--re R]
                             [--dt DT] [--cada 50] [--min-t 10]

Escribe en `<carpeta>`: `historia.json` (t, CL, CD, CY y por bloque), `resultados.json`
(media de la ventana de `ParadaFuerzas`, y+ por pared, celdas, tiempos), `campos/*.vts`
por bloque (ParaView) y `cortes.png` (Cp en z = cte y |omega| en x = cte del fondo).
Para cuando CL y CD dejan de moverse (tol 1e-3 sobre CL, ventana 1, minimo `--min-t`).
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from curvo.convergencia import ParadaFuerzas

from . import aeronave as ae


def escribir_vts(ruta, X, Y, Z, celdas):
    """StructuredGrid XML ASCII-base64-free (binario 'appended' sin comprimir)."""
    nk, ny, nx = (n - 1 for n in X.shape)
    pts = np.stack([X, Y, Z], -1).astype(np.float32).reshape(-1, 3)
    bloques, off = [], 0
    cab = []
    datos = [("Points", pts)] + [(k, np.asarray(v, np.float32).ravel()) for k, v in celdas.items()]
    for nombre, a in datos:
        b = a.tobytes()
        bloques.append(np.uint32(len(b)).tobytes() + b)
        cab.append((nombre, a, off))
        off += 4 + len(b)
    ext = f"0 {nx} 0 {ny} 0 {nk}"
    with open(ruta, "wb") as f:
        f.write(f'<?xml version="1.0"?>\n<VTKFile type="StructuredGrid" version="0.1" '
                f'byte_order="LittleEndian" header_type="UInt32">\n<StructuredGrid WholeExtent="{ext}">'
                f'\n<Piece Extent="{ext}">\n<Points>\n'.encode())
        n, a, o = cab[0]
        f.write(f'<DataArray type="Float32" NumberOfComponents="3" format="appended" offset="{o}"/>\n'
                f'</Points>\n<CellData>\n'.encode())
        for n, a, o in cab[1:]:
            f.write(f'<DataArray type="Float32" Name="{n}" format="appended" offset="{o}"/>\n'.encode())
        f.write(b'</CellData>\n</Piece>\n</StructuredGrid>\n<AppendedData encoding="raw">\n_')
        for b in bloques:
            f.write(b)
        f.write(b'\n</AppendedData>\n</VTKFile>\n')


def _cada(n, sub):
    """Indices de vertices cada `sub` (con el ultimo) y de las celdas que empiezan en ellos."""
    v = np.unique(np.r_[0:n + 1:sub, n])
    return v, v[:-1]


def volcar_campos(q, carpeta, sub=1, dir_="campos"):
    """Un .vts por bloque con los campos de celda, `superficie_<bloque>.vts` (la pared j0 con Cp y
    la malla del solido) e `indice.json`. `sub` > 1 submuestrea en los tres indices (vista en vivo).
    Se escribe en una carpeta temporal y se renombra: el visor nunca lee un volcado a medias."""
    import shutil
    final = os.path.join(carpeta, dir_)
    tmp = final + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    indice = []
    for x, tp in zip(q.b, q.tipo):
        a = x.xp.asnumpy
        with x.dev:
            G = x.gradientes()
            om = a(x.vorticidad(G))
            h = np.cbrt(x.m64.V)
            c = {"p": a(x.p), "Cp": 2.0 * a(x.p) / x.u_inf ** 2, "u": a(x.u[0]), "v": a(x.u[1]),
                 "w": a(x.u[2]), "U": a(x.xp.sqrt(x.u[0] ** 2 + x.u[1] ** 2 + x.u[2] ** 2)) / x.u_inf,
                 "omega": om, "Q": a(x.q_criterio(G)), "tipo": tp, "h": h, "refino": h * om / x.u_inf}
            if x.nt is not None:
                c["nu_t_nu"] = a(x.nu_t) / x.nu
            if getattr(x, "gamma", None) is not None:
                c["gamma"] = a(x.gamma)
        nk, ny, nx = x.m64.V.shape
        (vk, ck), (vj, cj), (vi, ci) = _cada(nk, sub), _cada(ny, sub), _cada(nx, sub)
        sv, sc = np.ix_(vk, vj, vi), np.ix_(ck, cj, ci)
        escribir_vts(os.path.join(tmp, f"{x.nombre}.vts"), x.m64.X[sv], x.m64.Y[sv], x.m64.Z[sv],
                     {k: v[sc] for k, v in c.items()})
        e = {"nombre": x.nombre, "fichero": f"{x.nombre}.vts", "pared": bool(x.hay_pared),
             "celdas": int(x.m64.V.size)}
        if x.hay_pared:
            # pared = fila j0 fuera del corte de estela; en C, el tramo [i0, i1] del perfil
            ip = np.flatnonzero(~x.m64.corte[0])
            i0, i1 = int(ip[0]), int(ip[-1])
            sl = (slice(None), slice(0, 1), slice(i0, i1 + 2))
            cs = (slice(None), slice(0, 1), slice(i0, i1 + 1))
            escribir_vts(os.path.join(tmp, f"superficie_{x.nombre}.vts"),
                         x.m64.X[sl], x.m64.Y[sl], x.m64.Z[sl],
                         {**{k: v[cs] for k, v in c.items()}, "tipo": tp[cs]})
            e["superficie"] = f"superficie_{x.nombre}.vts"
        indice.append(e)
    json.dump({"t": q.t, "bloques": indice}, open(os.path.join(tmp, "indice.json"), "w"), indent=1)
    shutil.rmtree(final, ignore_errors=True)
    os.rename(tmp, final)


def figura(q, carpeta, cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fo = q.b[-1]
    a = fo.xp.asnumpy
    tp = q.tipo[-1]
    c = fo.m64.c
    p = np.where(tp == 0, a(fo.p), np.nan)
    with fo.dev:
        om = np.where(tp == 0, a(fo.vorticidad()), np.nan)
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    k = 0
    ax[0].pcolormesh(c[k, :, :, 0], c[k, :, :, 1], 2 * p[k], cmap="RdBu_r", vmin=-1.5, vmax=1.0, shading="auto")
    for x, t in zip(q.b[:-1], q.tipo[:-1]):
        pc = np.where(t == 0, a(x.p), np.nan)
        cc = x.m64.c
        ax[0].pcolormesh(cc[0, :, :, 0], cc[0, :, :, 1], 2 * pc[0], cmap="RdBu_r", vmin=-1.5, vmax=1.0, shading="auto")
    ax[0].set_title("Cp, plano de simetria (z = 0)")
    ax[0].set_aspect("equal")
    ax[0].set_xlim(c[..., 0][tp == 0].min() * 0 - 1.5, 5.0)
    ax[0].set_ylim(-1.5, 1.5)
    # |omega| en un plano x = cte detras del ala (fondo)
    xs = c[0, 0, :, 0]
    for n, xc in enumerate((1.5, 3.0)):
        i = int(np.argmin(np.abs(xs - xc)))
        m = ax[1 + n].pcolormesh(c[:, :, i, 2], c[:, :, i, 1], om[:, :, i], cmap="magma",
                                 vmin=0, vmax=np.nanpercentile(om[:, :, i], 99.5), shading="auto")
        ax[1 + n].set_title(f"|omega| fondo, x = {xs[i]:.2f}")
        ax[1 + n].set_aspect("equal")
        ax[1 + n].set_xlim(0, c[..., 2].max() * 0 + 5)
        ax[1 + n].set_ylim(-1.5, 1.5)
        fig.colorbar(m, ax=ax[1 + n])
    fig.tight_layout()
    fig.savefig(os.path.join(carpeta, "cortes.png"), dpi=110)
    plt.close(fig)


def carga_envergadura(q, nombre="ala"):
    """Cl(z) seccional de un bloque de ala: fuerza normal a la corriente por plano k / (q c(z))."""
    x = next(b for b in q.b if b.nombre == nombre)
    with x.dev:
        return _carga(x)


def _carga(x):
    xp = x.xp
    a = np.radians(x.alfa)
    m = x.m
    pared = (~m.corte_d) & x.activo[:, 0]
    w = pared.astype(x.dtype)
    p0 = x.p[:, 0]
    Fy = -(w * p0 * m.Sc[1][1][:, 0]).sum(1) + (w * x.nu * m.a[1][:, 0] * x.u[1][:, 0]).sum(1)
    Fx = -(w * p0 * m.Sc[1][0][:, 0]).sum(1) + (w * x.nu * m.a[1][:, 0] * x.u[0][:, 0]).sum(1)
    L = xp.asnumpy(-Fx * np.sin(a) + Fy * np.cos(a))
    Z = x.m64.Z[:, 0, 0]
    dz = np.diff(Z)
    zc = 0.5 * (Z[1:] + Z[:-1])
    X0 = x.m64.X[:, 0]
    cuerda = X0.max(1) - X0.min(1)
    c = 0.5 * (cuerda[1:] + cuerda[:-1])
    xr = x.m64.X[:, 0, :]
    # la cuerda de la fila de pared: del perfil, no de la estela
    i0, i1 = np.flatnonzero(~x.m64.corte[0])[[0, -1]]
    cuerda = xr[:, i0:i1 + 2].max(1) - xr[:, i0:i1 + 2].min(1)
    c = 0.5 * (cuerda[1:] + cuerda[:-1])
    ok = c > 1e-6
    return zc[ok], (L[ok] / (0.5 * x.u_inf ** 2 * c[ok] * dz[ok]))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("carpeta")
    ap.add_argument("--t", type=float, default=15.0)
    ap.add_argument("--alfa", type=float)
    ap.add_argument("--re", type=float)
    ap.add_argument("--dt", type=float)
    ap.add_argument("--cada", type=int, default=50)
    ap.add_argument("--min-t", type=float, default=10.0)
    ap.add_argument("--f64", action="store_true")
    ap.add_argument("--gpus", default=None, help="auto (todas las visibles), o lista 0,1")
    ap.add_argument("--refino", type=int, default=None, help="cajas de refino automaticas 0/1/2")
    ap.add_argument("--transicion", choices=("none", "gamma_retheta"))
    ap.add_argument("--ncrit", type=float)
    a = ap.parse_args(argv)
    cfg = ae.cargar(a.config)
    for k in ("alfa", "re", "dt", "refino", "transicion", "ncrit"):
        if getattr(a, k) is not None:
            cfg[k] = getattr(a, k)
    if a.gpus:
        cfg["gpus"] = a.gpus if a.gpus == "auto" else [int(g) for g in a.gpus.split(",")]
    os.makedirs(a.carpeta, exist_ok=True)
    t0 = time.time()
    q, cfg = ae.construir(cfg, dtype=np.float64 if a.f64 else np.float32)
    t_mont = time.time() - t0
    print("montado en %.0fs:" % t_mont, json.dumps(q.resumen()), flush=True)
    out = marchar(q, cfg, a.carpeta, a.t, min_t=a.min_t, cada=a.cada)
    out["montaje_s"] = t_mont
    json.dump(out, open(os.path.join(a.carpeta, "resultados.json"), "w"), indent=1, default=float)
    print("fin:", json.dumps(dict(resumen=out["resumen"], y_mas=out["y_mas"]), default=float), flush=True)
    if max(out["y_mas"].values(), default=0.0) >= 1.0:
        print("AVISO: y+ >= 1, el caso no vale (docs/PROTOCOLO_SIMULACION.md)", flush=True)


def marchar(q, cfg, carpeta, t_final, min_t=10.0, tol=1e-3, cada=50, ev=None, vivo_s=None, k0=0,
            parada=None):
    """Bucle comun de la CLI y de la app (`estudio/modulos/incompresible3d.py`).

    Cada `cada` pasos: CL, CD, CY (y por bloque), parada por fuerzas, NaN. Con `ev` (Emisor de la
    app): metricas, progreso, PARAR, punto de reanudacion y volcado submuestreado en `vivo/` cada
    `vivo_s` segundos. Al acabar: campos completos en `campos/`, `cortes.png` y el dict de
    resultados (que el llamador escribe)."""
    json.dump(cfg, open(os.path.join(carpeta, "config.json"), "w"), indent=1, default=float)
    parada = parada or ParadaFuerzas(tol=tol, min_t=min_t)
    hist = []
    pasos = int(round(t_final / q.dt))
    t1 = time.time()
    t_vivo = time.time()
    motivo = "tope"
    hechos = 0
    if ev is not None and vivo_s:
        volcar_campos(q, carpeta, sub=2, dir_="vivo")
    for n in range(k0, pasos):
        q.paso()
        hechos += 1
        if (n + 1) % cada == 0 or n == pasos - 1:
            c = q.coeficientes(cfg["s_ref"])
            hist.append(dict(t=q.t, **{k: c[k] for k in ("CL", "CD", "CY")}, por_bloque=c["por_bloque"]))
            yp = q.y_mas()
            spp = (time.time() - t1) / hechos
            if ev is None:
                print(f"t={q.t:.2f} CL={c['CL']:.4f} CD={c['CD']:.5f} y+={max(yp.values(), default=0):.2f} "
                      f"ciclos_p={[x.fijos['presion'] for x in q.b]} {spp:.2f}s/paso", flush=True)
                json.dump(hist, open(os.path.join(carpeta, "historia.json"), "w"))
            else:
                m = dict(paso=n + 1, t=q.t, CL=c["CL"], CD=c["CD"], s_paso=spp,
                         y_mas=max(yp.values(), default=0.0))
                for nb, d in c["por_bloque"].items():
                    m[f"CL_{nb}"], m[f"CD_{nb}"] = d["CL"], d["CD"]
                ev.metricas(**m)
                ev.progreso((n + 1) / pasos, f"t* {q.t:.2f}  CL {c['CL']:+.4f}  CD {c['CD']:.5f}")
            if not (np.isfinite(c["CL"]) and np.isfinite(c["CD"])):
                motivo = "divergido"
                if ev is not None:
                    ev.aviso(f"divergido en t*={q.t:.3f}: baja dt o revisa la malla", "error")
                break
            if parada.anotar(q.t, c["CL"], c["CD"]).get("ok"):
                motivo = "convergido"
                break
        if ev is not None:
            if ev.parada_pedida():
                motivo = "parado"
                break
            if vivo_s and time.time() - t_vivo > vivo_s:
                volcar_campos(q, carpeta, sub=2, dir_="vivo")
                t_vivo = time.time()
            if n + 1 < pasos and ev.toca_guardar():
                grupos = {}
                for g, x in enumerate(q.b):
                    with x.dev:
                        grupos[f"s{g}"] = x.estado()
                ev.guardar(meta={"fase": "incompresible3d", "k": n + 1}, **grupos)
    yp = q.y_mas()
    out = dict(motivo=motivo, resumen=parada.resumen(), y_mas=yp, celdas=q.resumen(), s_ref=cfg["s_ref"],
               t=q.t, s_por_paso=(time.time() - t1) / max(hechos, 1),
               por_bloque=hist[-1]["por_bloque"] if hist else None, desequilibrio=q.desequilibrio())
    try:
        z, cl = carga_envergadura(q)
        out["carga"] = dict(z=z.tolist(), cl=cl.tolist())
    except StopIteration:
        pass
    volcar_campos(q, carpeta)
    figura(q, carpeta, cfg)
    return out


if __name__ == "__main__":
    main()
