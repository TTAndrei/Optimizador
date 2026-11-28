"""Campos finales a resolucion completa: un PNG por campo en <run>/figuras/, a partir del dict con el
formato de vivo.npz (X, Y, f_<campo>; piezas X<g>, Y<g>, f<g>_<campo>, pared<g>). Lo usa tambien
scripts/video_vivo.py."""
import numpy as np

ANCHO, ALTO, DPI = 3200, 1800, 200
MAPAS = {"vel": ("turbo", False), "p": ("RdBu_r", True), "cp": ("RdBu_r", True), "nu_t": ("magma", False),
         "gamma": ("viridis", False), "mach": ("turbo", False), "rho": ("viridis", False)}
NOMBRES = {"vel": "|U| / U∞", "p": "p", "cp": "Cp", "nu_t": "νt / ν", "gamma": "γ", "mach": "Mach", "rho": "ρ"}


def capas(d, campo):
    """(X, Y, Z enmascarado, pared) de cada malla, de abajo arriba."""
    g, out = 0, []
    while f"X{g or ''}" in d:
        s = str(g) if g else ""
        X, Y = d[f"X{s}"], d[f"Y{s}"]
        if f"f{s}_{campo}" in d:
            Z = d[f"f{s}_{campo}"]
            ny, nx = X.shape
            Z = Z[:ny - 1, :nx - 1]
            out.append((X[:Z.shape[0] + 1, :Z.shape[1] + 1], Y[:Z.shape[0] + 1, :Z.shape[1] + 1],
                        np.ma.masked_invalid(Z), d.get(f"pared{s}")))
        g += 1
    return out


def ventana(cuerpo):
    """Zona del cuerpo a 16:9, como la vista "Cuerpo" de la GUI."""
    bx, by = cuerpo
    cx, cy, L = 0.5 * (bx.min() + bx.max()), 0.5 * (by.min() + by.max()), max(np.ptp(bx), np.ptp(by))
    x0, x1 = cx - 0.9 * L, cx + 1.6 * L
    h = (x1 - x0) * 9 / 16
    return x0, x1, cy - 0.5 * h, cy + 0.5 * h


def recortar(X, Y, Z, ven):
    """El bloque de indices que toca la ventana (pcolormesh no recorta: asi no dibuja 100 cuerdas)."""
    x0, x1, y0, y1 = ven
    m = (X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1)
    if not m.any():
        return None
    j, i = np.flatnonzero(m.any(1)), np.flatnonzero(m.any(0))
    j0, j1 = max(j[0] - 1, 0), min(j[-1] + 2, X.shape[0])
    i0, i1 = max(i[0] - 1, 0), min(i[-1] + 2, X.shape[1])
    return X[j0:j1, i0:i1], Y[j0:j1, i0:i1], Z[j0:j1 - 1, i0:i1 - 1]


def campos_finales(carpeta, d, cuerpo, celdas):
    """Un PNG por campo de `d`. `cuerpo`: (x, y) del contorno del cuerpo principal; `celdas`: de todas las mallas."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    (carpeta / "figuras").mkdir(exist_ok=True)
    ven = ventana(cuerpo)
    t = float(d.get("t", np.nan))
    for campo in [k[2:] for k in d if k.startswith("f_")]:
        cs = capas(d, campo)
        fin = np.concatenate([Z.compressed() for _, _, Z, _ in cs])
        if not fin.size:
            continue
        mapa, div = MAPAS.get(campo, ("viridis", False))
        lo, hi = np.percentile(fin, [1, 99])
        if div:
            lo, hi = -max(abs(lo), abs(hi)), max(abs(lo), abs(hi))
        fig = plt.figure(figsize=(ANCHO / DPI, ALTO / DPI), dpi=DPI, facecolor="#0e1116")
        ax = fig.add_axes([0.02, 0.04, 0.88, 0.90])
        ax.set_xlim(ven[0], ven[1]); ax.set_ylim(ven[2], ven[3]); ax.set_aspect("equal"); ax.axis("off")
        for X, Y, Z, pared in cs:
            r = recortar(X, Y, Z, ven)
            if r is not None:
                pm = ax.pcolormesh(*r, cmap=mapa, vmin=lo, vmax=hi, shading="flat", rasterized=True)
            if pared is not None:
                ax.fill(*pared, color="#1b1f26", ec="w", lw=0.6, zorder=3)
        ax.fill(*cuerpo, color="#1b1f26", ec="w", lw=0.6, zorder=3)
        cb = fig.colorbar(pm, cax=fig.add_axes([0.92, 0.15, 0.015, 0.70]))
        cb.ax.tick_params(colors="#ccc")
        fig.text(0.02, 0.96, f"{NOMBRES.get(campo, campo)}" + ("" if np.isnan(t) else f"   t* = {t:.2f}")
                 + f"   ·   campo final, malla completa ({celdas:,} celdas)", color="w", fontsize=14)
        fig.savefig(carpeta / "figuras" / f"campo_{campo}.png", facecolor=fig.get_facecolor())
        plt.close(fig)
