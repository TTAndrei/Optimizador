"""Video de un run del estudio a partir de sus fotogramas (carpeta/fotogramas/f_*.npz, formato de vivo.npz:
el fondo con NaN donde lo tapa otra malla y cada elemento de la quimera encima, ya girado).

    PYTHONPATH=. python scripts/video_vivo.py ~/.local/share/estudio/runs/<run> --campo vel --salida flap.mp4

Los fotogramas los guarda el modulo cada `cada_campo` pasos (0 = ninguno).
"""
import argparse
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from estudio.nucleo.figuras import MAPAS, capas  # noqa: E402

ANCHO, ALTO, DPI = 1920, 1080, 120


def main():
    a = argparse.ArgumentParser()
    a.add_argument("carpeta", type=Path)
    a.add_argument("--campo", default="vel", choices=list(MAPAS))
    a.add_argument("--salida", type=Path, default=None)
    a.add_argument("--fps", type=int, default=30)
    a.add_argument("--ventana", type=float, nargs=4, metavar=("X0", "X1", "Y0", "Y1"), default=None)
    a = a.parse_args()
    fot = sorted((a.carpeta / "fotogramas").glob("f_*.npz"))
    if not fot:
        raise SystemExit(f"sin fotogramas en {a.carpeta / 'fotogramas'} (cada_campo = 0?)")
    salida = a.salida or a.carpeta / f"video_{a.campo}.mp4"
    with np.load(a.carpeta / "malla.npz") as m:
        i0, i1 = m["perfil"]
        cuerpo0 = m["X"][0, i0:i1], m["Y"][0, i0:i1]
    # niveles fijos para todo el video: percentiles del ultimo fotograma
    with np.load(fot[-1]) as d:
        fin = np.concatenate([Z.compressed() for _, _, Z, _ in capas(d, a.campo)])
    mapa, div = MAPAS[a.campo]
    lo, hi = np.percentile(fin, [1, 99])
    if div:
        lo, hi = -max(abs(lo), abs(hi)), max(abs(lo), abs(hi))
    if a.ventana:
        x0, x1, y0, y1 = a.ventana
    else:       # como "Cuerpo" en la GUI, a 16:9
        cx, L = 0.5 * (cuerpo0[0].min() + cuerpo0[0].max()), np.ptp(cuerpo0[0])
        x0, x1 = cx - 0.9 * L, cx + 1.6 * L
        h = (x1 - x0) * 9 / 16
        y0, y1 = -0.55 * h, 0.45 * h

    fig = plt.figure(figsize=(ANCHO / DPI, ALTO / DPI), dpi=DPI, facecolor="#0e1116")
    ax = fig.add_axes([0, 0, 1, 1])
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
                           "-s", f"{ANCHO}x{ALTO}", "-r", str(a.fps), "-i", "-", "-c:v", "libx264",
                           "-pix_fmt", "yuv420p", "-crf", "18", str(salida)], stdin=subprocess.PIPE)
    for n, f in enumerate(fot):
        ax.clear()
        ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect("equal"); ax.axis("off")
        with np.load(f) as d:
            for X, Y, Z, pared in capas(d, a.campo):
                ax.pcolormesh(X, Y, Z, cmap=mapa, vmin=lo, vmax=hi, shading="flat", rasterized=True)
                if pared is not None:
                    ax.fill(*pared, color="#1b1f26", ec="w", lw=0.8, zorder=3)
            t, mov = float(d["t"]), float(d["mov"]) if "mov" in d else 0.0
        ax.fill(*cuerpo0, color="#1b1f26", ec="w", lw=0.8, zorder=3)
        ax.text(0.02, 0.95, f"t* = {t:6.2f}" + (f"    giro {mov:+5.1f}°" if mov else ""),
                transform=ax.transAxes, color="w", fontsize=20, family="monospace")
        fig.canvas.draw()
        ff.stdin.write(bytes(fig.canvas.buffer_rgba()))
        print(f"\r{n + 1}/{len(fot)}", end="", flush=True)
    ff.stdin.close()
    ff.wait()
    print(f"\n{salida}")


if __name__ == "__main__":
    main()
