"""Video del perfil cabeceando en transonico (validacion/v23_cabeceo_compresible/ct5.py).

    PYTHONPATH=. python scripts/video_cabeceo.py validacion/v23_cabeceo_compresible/n1_p1000 --salida ct5.mp4

Campo: Mach local relativo al perfil (turbo + schlieren + linea sonica, como video_aceleracion),
en ejes del perfil; la flecha marca la corriente libre, que es la que gira. Derecha: bucles Cl-alfa
(con el experimento de Landon si esta referencia_landon.json junto a la carpeta) y Cm-alfa del
ultimo ciclo, y -Cp de pared con el Cp critico.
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
import numpy as np  # noqa: E402

from scripts.video_aceleracion import ALTO, ANCHO, DPI, a_pixeles, cp_critico, mapa_pixeles  # noqa: E402

VMAX = 1.5


class Lienzo:
    def __init__(self, carpeta, geo, mapa):
        self.carpeta, self.geo, (self.v, self.w) = carpeta, geo, mapa
        self.man = {f["n"]: f for f in json.load(open(os.path.join(carpeta, "manifiesto.json")))}
        h = json.load(open(os.path.join(carpeta, "historia.json")))
        d, T = np.array(h["datos"]), h["T"]
        self.h = d[d[:, 0] > d[-1, 0] - T - 1e-9]               # ultimo ciclo
        ref = os.path.join(os.path.dirname(os.path.abspath(carpeta)), "referencia_landon.json")
        self.ref = json.load(open(ref)) if os.path.exists(ref) else None
        self.fig = fig = plt.figure(figsize=(ANCHO / DPI, ALTO / DPI), dpi=DPI, facecolor="#0e1116")
        plt.rcParams.update({"text.color": "w", "axes.labelcolor": "w", "xtick.color": "#bbb",
                             "ytick.color": "#bbb", "axes.edgecolor": "#555"})
        x0, x1, y0, y1 = geo["ventana"]
        i0, i1 = geo["perfil"]
        self.ax = ax = fig.add_axes([0.01, 0.09, 0.64, 0.82])
        ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect("equal"); ax.axis("off")
        self.im = ax.imshow(np.zeros(tuple(geo["forma_px"]) + (3,)), extent=(x0, x1, y0, y1),
                            origin="lower", interpolation="bilinear")
        ax.fill(geo["pared_x"][i0:i1], geo["pared_y"][i0:i1], color="#2a2d33", zorder=3)
        ax.plot([0.25], [0], "+", color="w", ms=10, zorder=4)
        self.flecha, self.son = None, None
        ax.text(x0 + 0.06, y1 - 0.08, "U∞ (ángulo ×5)", color="w", fontsize=12)
        self.titulo = fig.text(0.33, 0.955, "", ha="center", fontsize=28, weight="bold")
        fig.text(0.33, 0.925, "NACA 0012 cabeceando, M∞ 0.755, α = 0.016° + 2.51° sin ωt, k 0.0814 "
                 "(AGARD CT5) · Euler, tiempo dual · pivote c/4", ha="center", fontsize=12, color="#ccc")
        cax = fig.add_axes([0.17, 0.05, 0.32, 0.014])
        cb = fig.colorbar(plt.cm.ScalarMappable(cmap="turbo", norm=plt.Normalize(0, VMAX)), cax=cax,
                          orientation="horizontal")
        cb.set_label("Mach local relativo al perfil  (sombreado: schlieren, línea blanca: M = 1)")
        self.ax_l = fig.add_axes([0.70, 0.69, 0.28, 0.25])
        self.ax_m = fig.add_axes([0.70, 0.38, 0.28, 0.25])
        self.ax_p = fig.add_axes([0.70, 0.07, 0.28, 0.25])
        a, cl, cm = self.h[:, 1], self.h[:, 2], self.h[:, 4]
        for axx, y, et in ((self.ax_l, cl, "$C_l$"), (self.ax_m, cm, "$C_m$ (c/4)")):
            axx.set_facecolor("#151a21"); axx.grid(alpha=0.15); axx.set_ylabel(et)
            axx.plot(a, y, color="#555", lw=1)
            r = y.max() - y.min()
            axx.set_xlim(-2.8, 2.8); axx.set_ylim(y.min() - 0.12 * r, y.max() + 0.12 * r)
        self.ax_m.set_xlabel("α (grados)")
        if self.ref:
            for rama in ("rama_alta", "rama_baja"):
                p = np.array(self.ref[rama])
                self.ax_l.plot(p[:, 0], p[:, 1], "o", mfc="none", color="#ffcc00", ms=6,
                               label="Landon (exp.)" if rama == "rama_alta" else None)
            self.ax_l.legend(loc="upper left", fontsize=9, facecolor="#151a21", labelcolor="w")
        self.ll, = self.ax_l.plot([], [], color="#4fc3f7", lw=2)
        self.lm, = self.ax_m.plot([], [], color="#4fc3f7", lw=2)
        self.pl, = self.ax_l.plot([], [], "o", color="#4fc3f7", ms=8)
        self.pm, = self.ax_m.plot([], [], "o", color="#4fc3f7", ms=8)
        axp = self.ax_p
        axp.set_facecolor("#151a21"); axp.set_xlim(-0.02, 1.02); axp.set_ylim(-1.0, 1.6); axp.grid(alpha=0.15)
        axp.set_xlabel("x / c"); axp.set_ylabel("$-C_p$")
        axp.axhline(-cp_critico(0.755), color="#ffcc00", lw=1, ls=":", label="$C_p^*$ (sónico)")
        axp.legend(loc="upper right", fontsize=9, facecolor="#151a21", labelcolor="w")
        self.cpl, = axp.plot([], [], color="#4fc3f7", lw=1.6)

    def dibujar(self, n):
        f = self.man[n]
        z = np.load(os.path.join(self.carpeta, "f_%04d.npz" % n))
        forma = tuple(self.geo["forma_px"])
        mach = a_pixeles(z["mach"].astype(np.float32), self.v, self.w, forma)
        g = z["grad"].astype(np.float32)
        sch = np.exp(-10 * a_pixeles(g, self.v, self.w, forma) / np.percentile(g, 99.5))
        rgb = plt.cm.turbo(np.clip(np.nan_to_num(mach) / VMAX, 0, 1))[..., :3]
        rgb *= (0.22 + 0.78 * np.nan_to_num(sch, nan=1))[..., None]
        self.im.set_data(rgb)
        x0, x1, y0, y1 = self.geo["ventana"]
        if self.son is not None:
            self.son.remove()
        self.son = self.ax.contour(np.linspace(x0, x1, forma[1]), np.linspace(y0, y1, forma[0]), mach, [1.0],
                                   colors="w", linewidths=1.0)
        if self.flecha is not None:
            self.flecha.remove()
        a = np.radians(f["alfa"]) * 5                           # exagerado x5 para que se vea
        self.flecha = self.ax.annotate("", xy=(x0 + 0.38, y1 - 0.18), xytext=(x0 + 0.38 - 0.3 * np.cos(a),
                                       y1 - 0.18 - 0.3 * np.sin(a)),
                                       arrowprops=dict(arrowstyle="-|>", color="w", lw=2.5))
        m = self.h[:, 0] <= f["t"] + 1e-9
        self.ll.set_data(self.h[m, 1], self.h[m, 2]); self.lm.set_data(self.h[m, 1], self.h[m, 4])
        self.pl.set_data([f["alfa"]], [f["Cl"]]); self.pm.set_data([f["alfa"]], [f["Cm"]])
        self.cpl.set_data(z["cp_x"], -z["cp"])
        self.titulo.set_text("α = %+.2f°   fase %.2f   C$_l$ %+.3f" % (f["alfa"], f["fase"], f["Cl"]))
        self.fig.canvas.draw()
        return bytes(self.fig.canvas.buffer_rgba())


def _trozo(args):
    carpeta, geo, mapa, tramo, ruta, fps = args
    L = Lienzo(carpeta, geo, mapa)
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
                           "-s", "%dx%d" % (ANCHO, ALTO), "-r", str(fps), "-i", "-", "-c:v", "libx264",
                           "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium", ruta], stdin=subprocess.PIPE)
    for n in tramo:
        ff.stdin.write(L.dibujar(n))
    ff.stdin.close()
    ff.wait()
    return ruta


def main():
    p = argparse.ArgumentParser()
    p.add_argument("carpeta")
    p.add_argument("--salida", required=True)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--vueltas", type=int, default=2, help="veces que se repite el ciclo")
    p.add_argument("--procesos", type=int, default=6)
    p.add_argument("--solo", type=int, nargs="*", help="solo estos fotogramas (pruebas)")
    a = p.parse_args()
    geo = dict(np.load(os.path.join(a.carpeta, "geometria.npz")))
    x0, x1, y0, y1 = geo["ventana"]
    alto_px = int(0.82 * ALTO)
    geo["forma_px"] = np.array([alto_px, int(alto_px * (x1 - x0) / (y1 - y0))])
    mapa = mapa_pixeles(geo, geo["forma_px"][1], alto_px)
    orden = sorted(f["n"] for f in json.load(open(os.path.join(a.carpeta, "manifiesto.json"))))
    orden = [n for n in orden if n in a.solo] if a.solo else orden * a.vueltas
    tramos = [t for t in np.array_split(np.array(orden), a.procesos) if len(t)]
    with tempfile.TemporaryDirectory(dir=os.path.dirname(os.path.abspath(a.salida))) as tmp:
        trozos = [os.path.join(tmp, "t%02d.mp4" % i) for i in range(len(tramos))]
        with Pool(len(tramos)) as pool:
            pool.map(_trozo, [(a.carpeta, geo, mapa, list(map(int, t)), r, a.fps) for t, r in zip(tramos, trozos)])
        lista = os.path.join(tmp, "lista.txt")
        open(lista, "w").write("".join("file '%s'\n" % r for r in trozos))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lista,
                        "-c", "copy", a.salida], check=True)
    print(a.salida, len(orden), "fotogramas")


if __name__ == "__main__":
    main()
