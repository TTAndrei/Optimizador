"""Video del DRS (validacion/v22_drs/drs.py --mover): alerón de dos elementos, flap que abre y cierra.

    PYTHONPATH=. python scripts/video_drs.py validacion/v22_drs/movil_n1 --salida drs.mp4

Campo: |u|/U compuesto de las dos mallas de la quimera (el flap manda donde sus celdas son
activas; el resto, el fondo), oscurecido por |vorticidad| para marcar capas de cortadura y estelas.
La Delaunay del flap se hace una vez en sus ejes: en cada fotograma se giran los pixeles, no la
malla. Derecha: delta(t), Cl(t) y Cd(t) total y por elemento, -Cp de los dos elementos.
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

from curvo.chimera import girar  # noqa: E402
from scripts.video_aceleracion import ALTO, ANCHO, DPI  # noqa: E402

VMAX = 2.0
C_TOT, C_PRI, C_FLAP = "#ffffff", "#4fc3f7", "#ff8a65"


def centros(X, Y):
    return (0.25 * (X[:-1, :-1] + X[1:, :-1] + X[:-1, 1:] + X[1:, 1:]).ravel(),
            0.25 * (Y[:-1, :-1] + Y[1:, :-1] + Y[:-1, 1:] + Y[1:, 1:]).ravel())


def localizador(x, y, cuerpo):
    """Delaunay de los centros sin los triangulos dentro del cuerpo: (trifinder, triangulos)."""
    tri = mtri.Triangulation(x, y)
    tri.set_mask(cuerpo.contains_points(np.c_[x[tri.triangles].mean(1), y[tri.triangles].mean(1)]))
    return tri.get_trifinder(), tri.triangles


def baricentricas(x, y, v, px, py):
    xa, ya = x[v], y[v]
    det = (ya[:, 1] - ya[:, 2]) * (xa[:, 0] - xa[:, 2]) + (xa[:, 2] - xa[:, 1]) * (ya[:, 0] - ya[:, 2])
    det = np.where(det == 0, 1, det)
    w0 = ((ya[:, 1] - ya[:, 2]) * (px - xa[:, 2]) + (xa[:, 2] - xa[:, 1]) * (py - ya[:, 2])) / det
    w1 = ((ya[:, 2] - ya[:, 0]) * (px - xa[:, 2]) + (xa[:, 0] - xa[:, 2]) * (py - ya[:, 2])) / det
    return np.c_[w0, w1, 1 - w0 - w1]


class Lienzo:
    def __init__(self, carpeta, forma):
        self.carpeta, self.forma = carpeta, forma
        m = np.load(os.path.join(carpeta, "malla.npz"))
        self.piv = m["pivote"]
        x0, x1, y0, y1 = self.vent = m["ventana_xy"]
        a, b = m["perfil0"]
        self.pared0 = m["X0"][0, a:b], m["Y0"][0, a:b]
        a, b = m["perfil1"]
        self.pared1 = m["X1"][0, a:b], m["Y1"][0, a:b]
        xc0, yc0 = centros(m["X0"], m["Y0"])
        sel = m["ventana"]
        self.x0, self.y0 = xc0[sel], yc0[sel]
        self.x1, self.y1 = centros(m["X1"], m["Y1"])
        # celdas de pared (fila j = 0 del perfil) dentro de la seleccion del fondo
        a, b = m["perfil0"]
        self.pw0 = np.searchsorted(sel, np.arange(a, b - 1))
        a, b = m["perfil1"]
        self.pw1 = np.arange(a, b - 1)
        px, py = np.meshgrid(np.linspace(x0, x1, forma[1]), np.linspace(y0, y1, forma[0]))
        self.px, self.py = px.ravel(), py.ravel()
        tf, tr = localizador(self.x0, self.y0, Path(np.c_[self.pared0]))
        t = tf(self.px, self.py)
        self.v0 = tr[np.maximum(t, 0)]
        self.w0 = baricentricas(self.x0, self.y0, self.v0, self.px, self.py)
        self.v0[t < 0] = -1
        self.tf1, self.tr1 = localizador(self.x1, self.y1, Path(np.c_[self.pared1]))
        self.h = json.load(open(os.path.join(carpeta, "historia.json")))
        self.hk = {k: np.array([e[k] for e in self.h]) for k in self.h[0]}
        self._figura()

    def _figura(self):
        self.fig = fig = plt.figure(figsize=(ANCHO / DPI, ALTO / DPI), dpi=DPI, facecolor="#0e1116")
        plt.rcParams.update({"text.color": "w", "axes.labelcolor": "w", "xtick.color": "#bbb",
                             "ytick.color": "#bbb", "axes.edgecolor": "#555"})
        x0, x1, y0, y1 = self.vent
        self.ax = ax = fig.add_axes([0.01, 0.10, 0.64, 0.80])
        ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect("equal"); ax.axis("off")
        self.im = ax.imshow(np.zeros(self.forma + (3,)), extent=(x0, x1, y0, y1), origin="lower",
                            interpolation="bilinear")
        ax.fill(*self.pared0, color="#2a2d33", zorder=3)
        self.flap = ax.fill(*self.pared1, color="#2a2d33", zorder=3)[0]
        ax.plot(*self.piv, "+", color="w", ms=10, zorder=4)
        self.titulo = fig.text(0.33, 0.955, "", ha="center", fontsize=28, weight="bold")
        fig.text(0.33, 0.925, "Alerón trasero de 2 elementos (DRS simplificado) · Re 1.5·10⁶ por la cuerda "
                 "principal · RANS SA · quimera con malla móvil", ha="center", fontsize=12, color="#ccc")
        cax = fig.add_axes([0.17, 0.05, 0.32, 0.014])
        cb = fig.colorbar(plt.cm.ScalarMappable(cmap="turbo", norm=plt.Normalize(0, VMAX)), cax=cax,
                          orientation="horizontal")
        cb.set_label("|u| / U∞   (sombreado: |vorticidad|)")
        h = self.hk
        alto, y = 0.19, [0.775, 0.545, 0.315, 0.06]
        self.ax_d, self.ax_l, self.ax_c, self.ax_p = [fig.add_axes([0.70, yy, 0.28, alto]) for yy in y]
        self.cur = []
        for axx, campos, et in ((self.ax_d, [("delta", C_TOT, "δ")], "δ (grados)"),
                                (self.ax_l, [("total_Cl", C_TOT, "total"), ("principal_Cl", C_PRI, "principal"),
                                             ("flap_Cl", C_FLAP, "flap")], "$C_l$"),
                                (self.ax_c, [("total_Cd", C_TOT, "total"), ("principal_Cd", C_PRI, "principal"),
                                             ("flap_Cd", C_FLAP, "flap")], "$C_d$")):
            axx.set_facecolor("#151a21"); axx.grid(alpha=0.15); axx.set_ylabel(et)
            axx.set_xlim(h["t"][0], h["t"][-1])
            vals = np.concatenate([h[c] for c, _, _ in campos])
            lo, hi = np.percentile(vals, 0.5), np.percentile(vals, 99.5)
            axx.set_ylim(lo - 0.1 * (hi - lo + 1e-9), hi + 0.1 * (hi - lo + 1e-9))
            for c, col, nm in campos:
                axx.plot(h["t"], h[c], color=col, lw=0.8, alpha=0.25)
                self.cur.append((c, axx.plot([], [], color=col, lw=2, label=nm)[0]))
            self.cur.append(("|", axx.axvline(h["t"][0], color="#888", lw=0.8)))
        self.ax_l.legend(loc="lower left", fontsize=9, facecolor="#151a21", labelcolor="w", ncol=3)
        self.ax_c.set_xlabel("t U / c")
        axp = self.ax_p
        axp.set_facecolor("#151a21"); axp.grid(alpha=0.15)
        axp.set_xlim(-0.05, 1.6); axp.set_ylim(-1.5, 4.0)
        axp.set_xlabel("x / c"); axp.set_ylabel("$-C_p$")
        self.cp0, = axp.plot([], [], color=C_PRI, lw=1.5, label="principal")
        self.cp1, = axp.plot([], [], color=C_FLAP, lw=1.5, label="flap")
        axp.legend(loc="upper right", fontsize=9, facecolor="#151a21", labelcolor="w")

    def componer(self, z, d):
        """|u| y |w| en pixeles: flap donde sus 3 celdas son activas, fondo donde no son agujero."""
        def interp(v, w, campo):
            return (campo[np.maximum(v, 0)] * w).sum(1)
        t0 = z["tipo0"]
        ok0 = (self.v0[:, 0] >= 0) & (t0[np.maximum(self.v0, 0)] != 2).all(1)
        sp0 = np.hypot(z["u0"].astype(np.float32), z["v0"].astype(np.float32))
        vel = np.where(ok0, interp(self.v0, self.w0, sp0), np.nan)
        vor = np.where(ok0, interp(self.v0, self.w0, np.abs(z["w0"].astype(np.float32))), np.nan)
        qx, qy = girar(self.px, self.py, self.piv, d)               # pixeles -> ejes del flap cerrado
        t = self.tf1(qx, qy)
        v1 = self.tr1[np.maximum(t, 0)]
        ok1 = (t >= 0) & (z["tipo1"][v1] == 0).all(1)
        w1 = baricentricas(self.x1, self.y1, v1[ok1], qx[ok1], qy[ok1])
        sp1 = np.hypot(z["u1"].astype(np.float32), z["v1"].astype(np.float32))
        vel[ok1] = interp(v1[ok1], w1, sp1)
        vor[ok1] = interp(v1[ok1], w1, np.abs(z["w1"].astype(np.float32)))
        return vel.reshape(self.forma), vor.reshape(self.forma)

    def dibujar(self, n):
        z = np.load(os.path.join(self.carpeta, "f_%04d.npz" % n))
        t, deg = float(z["t"]), float(z["delta"])
        d = np.radians(deg)
        vel, vor = self.componer(z, d)
        rgb = plt.cm.turbo(np.clip(np.nan_to_num(vel) / VMAX, 0, 1))[..., :3]
        rgb *= (0.25 + 0.75 * np.exp(-np.nan_to_num(vor) / 20.0))[..., None]
        rgb[np.isnan(vel)] = (0.055, 0.067, 0.086)
        self.im.set_data(rgb)
        self.flap.set_xy(np.c_[girar(*self.pared1, self.piv, -d)])
        k = self.hk["t"] <= t + 1e-9
        for c, ln in self.cur:
            if c == "|":
                ln.set_xdata([t, t])
            else:
                ln.set_data(self.hk["t"][k], self.hk[c][k])
        # Cp: presion de remanso del principal = p_inf + 1/2 (U = 1, incompresible)
        p0, p1 = z["p0"].astype(float)[self.pw0], z["p1"].astype(float)[self.pw1]
        pinf = p0.max() - 0.5
        self.cp0.set_data(self.x0[self.pw0], -(p0 - pinf) / 0.5)
        xf, _ = girar(self.x1[self.pw1], self.y1[self.pw1], self.piv, -d)
        self.cp1.set_data(xf, -(p1 - pinf) / 0.5)
        estado = "cerrado" if deg < 0.05 else "abierto" if deg > 24.95 else "moviéndose"
        self.titulo.set_text("t = %5.1f c/U    δ = %4.1f°  (%s)" % (t, deg, estado))
        self.fig.canvas.draw()
        return bytes(self.fig.canvas.buffer_rgba())


def _trozo(args):
    carpeta, forma, tramo, ruta, fps = args
    L = Lienzo(carpeta, forma)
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
    p.add_argument("--procesos", type=int, default=6)
    p.add_argument("--solo", type=int, nargs="*", help="solo estos fotogramas (pruebas)")
    a = p.parse_args()
    x0, x1, y0, y1 = np.load(os.path.join(a.carpeta, "malla.npz"))["ventana_xy"]
    alto = int(0.80 * ALTO)
    forma = (alto, int(alto * (x1 - x0) / (y1 - y0)))
    orden = sorted(int(f[2:6]) for f in os.listdir(a.carpeta) if f.startswith("f_") and f.endswith(".npz"))
    if a.solo:
        orden = [n for n in orden if n in a.solo]
    tramos = [t for t in np.array_split(np.array(orden), a.procesos) if len(t)]
    with tempfile.TemporaryDirectory(dir=os.path.dirname(os.path.abspath(a.salida))) as tmp:
        trozos = [os.path.join(tmp, "t%02d.mp4" % i) for i in range(len(tramos))]
        with Pool(len(tramos)) as pool:
            pool.map(_trozo, [(a.carpeta, forma, list(map(int, t)), r, a.fps) for t, r in zip(tramos, trozos)])
        lista = os.path.join(tmp, "lista.txt")
        open(lista, "w").write("".join("file '%s'\n" % r for r in trozos))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lista,
                        "-c", "copy", a.salida], check=True)
    print(a.salida, len(orden), "fotogramas")


if __name__ == "__main__":
    main()
