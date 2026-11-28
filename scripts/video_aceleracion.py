"""Video de la aceleracion a partir de los fotogramas de scripts/acelerar.py.

    # una serie (los tramos cuasi-estacionarios se juntan por indice de fotograma)
    PYTHONPATH=. python scripts/video_aceleracion.py --serie "Cuasi-estacionario" DIR/cuasi_* --salida cuasi.mp4
    # comparacion: dos series apiladas, mismas curvas superpuestas
    PYTHONPATH=. python scripts/video_aceleracion.py --serie "Cuasi" DIR/cuasi_* --serie "Transitorio T=200" DIR/trans_T200 --salida comp.mp4

Campo: Mach local (turbo, escala fija) oscurecido por el schlieren numerico exp(-k|grad rho|/p99.5)
y linea sonica en blanco. Derecha: Cl(M), Cd(M) dibujandose y -Cp de pared con el Cp critico.
La interpolacion celda->pixel (Delaunay de centros + baricentricas) se calcula una vez.
"""
import argparse
import json
import os
import subprocess
import tempfile
from multiprocessing import Pool

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.tri as mtri  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.path import Path  # noqa: E402

G = 1.4
ANCHO, ALTO, DPI = 1920, 1080, 100
VMAX = 2.6
COLORES = ("#1f77b4", "#d62728")


def leer_serie(carpetas):
    """{n: (ruta del npz, dict del manifiesto)}; el continuado gana al frio; a igualdad manda la carpeta posterior (re-corridos `cuasi_r*`)."""
    fr = {}
    for c in carpetas:
        for f in json.load(open(os.path.join(c, "manifiesto.json"))):
            if f["n"] not in fr or fr[f["n"]][1].get("frio") or not f.get("frio"):
                fr[f["n"]] = (os.path.join(c, "f_%04d.npz" % f["n"]), f)
    return fr


def mapa_pixeles(geo, nx_px, ny_px):
    """Para cada pixel de la ventana: 3 celdas y pesos baricentricos; -1 dentro del cuerpo."""
    xc, yc = geo["xc"].astype(float), geo["yc"].astype(float)
    x0, x1, y0, y1 = geo["ventana"]
    tri = mtri.Triangulation(xc, yc)
    i0, i1 = geo["perfil"]
    cuerpo = Path(np.c_[geo["pared_x"][i0:i1], geo["pared_y"][i0:i1]])
    cx, cy = xc[tri.triangles].mean(1), yc[tri.triangles].mean(1)
    tri.set_mask(cuerpo.contains_points(np.c_[cx, cy]))
    px, py = np.meshgrid(np.linspace(x0, x1, nx_px), np.linspace(y0, y1, ny_px))
    t = tri.get_trifinder()(px.ravel(), py.ravel())
    v = tri.triangles[np.maximum(t, 0)]
    xa, ya = xc[v], yc[v]
    det = (ya[:, 1] - ya[:, 2]) * (xa[:, 0] - xa[:, 2]) + (xa[:, 2] - xa[:, 1]) * (ya[:, 0] - ya[:, 2])
    det = np.where(det == 0, 1, det)
    p_x, p_y = px.ravel(), py.ravel()
    w0 = ((ya[:, 1] - ya[:, 2]) * (p_x - xa[:, 2]) + (xa[:, 2] - xa[:, 1]) * (p_y - ya[:, 2])) / det
    w1 = ((ya[:, 2] - ya[:, 0]) * (p_x - xa[:, 2]) + (xa[:, 0] - xa[:, 2]) * (p_y - ya[:, 2])) / det
    w = np.c_[w0, w1, 1 - w0 - w1].astype(np.float32)
    v[t < 0] = -1
    return v.astype(np.int32), w


def a_pixeles(campo, v, w, forma):
    img = (campo[np.maximum(v, 0)] * w).sum(1)
    img[v[:, 0] < 0] = np.nan
    return img.reshape(forma)


def cp_critico(M):
    return 2 / (G * M * M) * (((2 + (G - 1) * M * M) / (G + 1)) ** (G / (G - 1)) - 1)


class Lienzo:
    """Figura fija; `dibujar(k)` actualiza artistas y devuelve los bytes RGBA."""

    def __init__(self, series, nombres, geo, mapa, orden):
        self.series, self.nombres, self.geo, self.orden = series, nombres, geo, orden
        self.v, self.w = mapa
        ns = len(series)
        self.fig = fig = plt.figure(figsize=(ANCHO / DPI, ALTO / DPI), dpi=DPI, facecolor="#0e1116")
        plt.rcParams.update({"text.color": "w", "axes.labelcolor": "w", "xtick.color": "#bbb",
                             "ytick.color": "#bbb", "axes.edgecolor": "#555"})
        x0, x1, y0, y1 = geo["ventana"]
        alto = 0.82 / ns
        self.ax_c, self.im, self.son, self.rot = [], [], [None] * ns, []
        i0, i1 = geo["perfil"]
        for k in range(ns):
            ax = fig.add_axes([0.01, 0.09 + (ns - 1 - k) * alto, 0.64, alto - 0.01])
            ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect("equal"); ax.axis("off")
            im = ax.imshow(np.zeros((self.forma()[0], self.forma()[1], 3)), extent=(x0, x1, y0, y1),
                           origin="lower", interpolation="bilinear")
            ax.fill(geo["pared_x"][i0:i1], geo["pared_y"][i0:i1], color="#2a2d33", zorder=3)
            self.rot.append(ax.text(0.01, 0.97, nombres[k], transform=ax.transAxes, va="top",
                                    fontsize=15, color="w", weight="bold"))
            self.ax_c.append(ax); self.im.append(im)
        self.titulo = fig.text(0.33, 0.955, "", ha="center", fontsize=30, weight="bold", color="w")
        self.sub = fig.text(0.33, 0.925, "", ha="center", fontsize=13, color="#ccc")
        cax = fig.add_axes([0.17, 0.05, 0.32, 0.014])
        sm = plt.cm.ScalarMappable(cmap="turbo", norm=plt.Normalize(0, VMAX))
        cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
        cb.set_label("Mach local  (sombreado: schlieren numérico, línea blanca: M = 1)", color="w")
        # curvas
        self.ax_l = fig.add_axes([0.70, 0.69, 0.28, 0.25])
        self.ax_d = fig.add_axes([0.70, 0.38, 0.28, 0.25])
        self.ax_p = fig.add_axes([0.70, 0.07, 0.28, 0.25])
        todas = [[s[n][1] for n in orden if n in s] for s in series]
        Ms = np.concatenate([[f["M"] for f in t] for t in todas])
        for ax, q, et in ((self.ax_l, "Cl", "$C_l$"), (self.ax_d, "Cd", "$C_d$")):
            ax.set_facecolor("#151a21"); ax.set_xlim(Ms.min(), Ms.max()); ax.grid(alpha=0.15)
            vals = np.concatenate([[f[q] for f in t] for t in todas])
            lo, hi = np.percentile(vals, 0.5), np.percentile(vals, 99.5)
            ax.set_ylim(lo - 0.08 * (hi - lo), hi + 0.08 * (hi - lo)); ax.set_ylabel(et)
            ax.axvline(1, color="#888", lw=0.8, ls="--")
        self.ax_d.set_xlabel("$M_\\infty$")
        self.lin = [(self.ax_l.plot([], [], color=c, lw=2, label=nm)[0], self.ax_d.plot([], [], color=c, lw=2)[0],
                     self.ax_l.plot([], [], "o", color=c, ms=8)[0], self.ax_d.plot([], [], "o", color=c, ms=8)[0],
                     self.ax_p.plot([], [], color=c, lw=1.6)[0]) for c, nm in zip(COLORES, nombres)]
        self.datos = [{q: np.array([f[q] for f in t]) for q in ("M", "Cl", "Cd")} for t in todas]
        if ns > 1:
            self.ax_l.legend(loc="best", fontsize=9, facecolor="#151a21", labelcolor="w")
        ax = self.ax_p
        ax.set_facecolor("#151a21"); ax.set_xlim(-0.02, 1.02); ax.set_ylim(-1.3, 2.3); ax.grid(alpha=0.15)
        ax.set_xlabel("x / c"); ax.set_ylabel("$-C_p$")
        self.cpc = ax.axhline(0, color="#ffcc00", lw=1, ls=":", label="$C_p^*$ (sónico)")
        ax.legend(loc="upper right", fontsize=9, facecolor="#151a21", labelcolor="w")

    def forma(self):
        return int(self.geo["forma_px"][0]), int(self.geo["forma_px"][1])

    def dibujar(self, n):
        M = None
        for k, s in enumerate(self.series):
            if n not in s:
                continue
            ruta, f = s[n]
            z = np.load(ruta)
            mach = a_pixeles(z["mach"].astype(np.float32), self.v, self.w, self.forma())
            g = z["grad"].astype(np.float32)
            sch = np.exp(-10 * a_pixeles(g, self.v, self.w, self.forma()) / np.percentile(g, 99.5))
            rgb = plt.cm.turbo(np.clip(np.nan_to_num(mach) / VMAX, 0, 1))[..., :3]
            rgb *= (0.22 + 0.78 * np.nan_to_num(sch, nan=1))[..., None]
            self.im[k].set_data(rgb)
            if self.son[k] is not None:
                self.son[k].remove()
            x0, x1, y0, y1 = self.geo["ventana"]
            self.son[k] = self.ax_c[k].contour(np.linspace(x0, x1, mach.shape[1]), np.linspace(y0, y1, mach.shape[0]),
                                               mach, [1.0], colors="w", linewidths=1.0)
            d = self.datos[k]
            m = d["M"] <= f["M"] + 1e-9
            l1, l2, p1, p2, cpl = self.lin[k]
            l1.set_data(d["M"][m], d["Cl"][m]); l2.set_data(d["M"][m], d["Cd"][m])
            p1.set_data([f["M"]], [f["Cl"]]); p2.set_data([f["M"]], [f["Cd"]])
            cpl.set_data(z["cp_x"], -z["cp"])
            M = f["M"]
            extra = "   t = %.1f c/a∞" % f["t"] if "t" in f else ""
            self.rot[k].set_text(self.series_nombre(k) + extra)
        if M is not None:
            self.titulo.set_text("M∞ = %.3f" % M)
            reg = "subsónico" if M < 0.8 else "transónico" if M < 1.2 else "supersónico"
            self.sub.set_text("%s  ·  %s" % (self.geo["caso"], reg))
            self.cpc.set_ydata([-cp_critico(M)] * 2)
        self.fig.canvas.draw()
        return bytes(self.fig.canvas.buffer_rgba())

    def series_nombre(self, k):
        return self.nombres[k]


def _trozo(args):
    series_c, nombres, geo, mapa, orden, tramo, ruta, fps = args
    series = [leer_serie(c) for c in series_c]
    L = Lienzo(series, nombres, geo, mapa, orden)
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
                           "-s", "%dx%d" % (ANCHO, ALTO), "-r", str(fps), "-i", "-", "-c:v", "libx264",
                           "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium", ruta],
                          stdin=subprocess.PIPE)
    for n in tramo:
        ff.stdin.write(L.dibujar(n))
    ff.stdin.close()
    ff.wait()
    return ruta


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--serie", nargs="+", action="append", required=True, metavar=("NOMBRE", "CARPETA"))
    p.add_argument("--salida", required=True)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--pausa", type=float, default=2.0, help="segundos congelado al final")
    p.add_argument("--procesos", type=int, default=6)
    p.add_argument("--solo", type=int, nargs="*", help="solo estos fotogramas (pruebas)")
    a = p.parse_args()
    nombres = [s[0] for s in a.serie]
    carpetas = [s[1:] for s in a.serie]
    series = [leer_serie(c) for c in carpetas]
    orden = sorted(set.intersection(*[set(s) for s in series]))
    if a.solo:
        orden = [n for n in orden if n in a.solo]
    geo = dict(np.load(os.path.join(carpetas[0][0], "geometria.npz")))
    arg = json.load(open(os.path.join(carpetas[0][0], "args.json")))
    nombre = os.path.basename(arg["dat"]).replace("NACA_", "NACA ").replace("_sharp", "")
    geo["caso"] = "%s, α = %g°, Euler" % ({"diamante.dat": "Rombo t/c 0.1"}.get(nombre, nombre), arg["alfa"])
    x0, x1, y0, y1 = geo["ventana"]
    alto_px = int(0.82 / len(series) * ALTO)
    ancho_px = int(alto_px * (x1 - x0) / (y1 - y0))
    geo["forma_px"] = np.array([alto_px, ancho_px])
    mapa = mapa_pixeles(geo, ancho_px, alto_px)
    orden = orden + [orden[-1]] * int(a.pausa * a.fps)
    tramos = [t for t in np.array_split(np.array(orden), a.procesos) if len(t)]
    with tempfile.TemporaryDirectory(dir=os.path.dirname(os.path.abspath(a.salida))) as tmp:
        trozos = [os.path.join(tmp, "t%02d.mp4" % i) for i in range(len(tramos))]
        with Pool(len(tramos)) as pool:
            pool.map(_trozo, [(carpetas, nombres, geo, mapa, orden, list(map(int, t)), r, a.fps)
                              for t, r in zip(tramos, trozos)])
        lista = os.path.join(tmp, "lista.txt")
        open(lista, "w").write("".join("file '%s'\n" % r for r in trozos))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lista,
                        "-c", "copy", a.salida], check=True)
    print(a.salida, len(orden), "fotogramas")


if __name__ == "__main__":
    main()
